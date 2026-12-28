"""Unified model-agnostic multi-turn worker and adaptive vLLM concurrency controller."""

from __future__ import annotations

import asyncio
import copy
import inspect
import json
import math
import os
import re
import time
from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Literal
from urllib.parse import urlsplit, urlunsplit

import httpx

from colab_worker.core.client import (
    ClientConfig,
    ClientHTTPStatusError,
    InferenceClient,
    ProfileRegistry,
    parse_env_file,
)
from colab_worker.core.context import ContextPolicy, TokenEstimator, compact_messages_async
from colab_worker.core.schema import (
    format_retry_diagnostic,
    strip_code_fence,
    unwrap_finish_payload,
    validate_arguments,
)
from colab_worker.core.tools.builtins import (
    ProcessTracker,
    ShellMode,
    _is_within_root,
    register_builtin_tools,
)
from colab_worker.core.tools.registry import PermissionMode, ToolRegistry
from colab_worker.core.trajectory import TrajectoryWriter, TurnMetrics, WorkerSummary

# Verified vLLM Prometheus exposition metric names (docs/research/01-qwen4-multiturn-benchmark.md §8)
METRIC_KV_USAGE = "vllm:kv_cache_usage_perc"  # [VERIFIED]
METRIC_WAITING = "vllm:num_requests_waiting"  # [VERIFIED]
METRIC_RUNNING = "vllm:num_requests_running"  # [VERIFIED]

_PROM_LINE_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([^\s]+)")
_MAX_SAMPLE_ERRORS = 5
_MAX_ERROR_CHARS = 200
_DEFAULT_SYSTEM_PROMPT = (
    "You are a concise, evidence-driven assistant. Use the provided tools to inspect the "
    "workspace before drawing conclusions. When done, respond with the requested result."
)
_PROJECT_INSTRUCTION_CANDIDATES: tuple[str, ...] = ("AGENTS.md", "CLAUDE.md", "GEMINI.md")
MAX_PROJECT_INSTRUCTION_BYTES = 32768
_DEFAULT_TRANSIENT_COOLDOWN_S = 5.0


@dataclass(frozen=True)
class RuntimeHooks:
    """Compact runtime hook bundle threaded through worker, dispatch, and workflow layers."""

    shell_mode: ShellMode | None = None
    on_event: Callable[[dict[str, Any]], Any] | None = None
    process_tracker: ProcessTracker | None = None
    load_project_instructions: bool = True


def _truncate_utf8_bytes(data: bytes, max_bytes: int) -> tuple[str, bool]:
    if len(data) <= max_bytes:
        return data.decode("utf-8", errors="replace"), False
    clipped = data[:max_bytes].decode("utf-8", errors="ignore")
    return clipped, True


def load_workspace_instructions(target_root: str | Path) -> str:
    """Load target-repo ``AGENTS.md`` -> ``CLAUDE.md`` -> ``GEMINI.md`` (deduped, 32 KB cap).

    Strictly confined to ``target_root`` via realpath check; never reads host global rules.
    """
    root_real = os.path.realpath(str(target_root))
    if not os.path.isdir(root_real):
        return ""
    seen: set[str] = set()
    sections: list[str] = []
    for filename in _PROJECT_INSTRUCTION_CANDIDATES:
        candidate = os.path.join(root_real, filename)
        if not os.path.exists(candidate):
            continue
        cand_real = os.path.realpath(candidate)
        if not _is_within_root(cand_real, root_real) or not os.path.isfile(cand_real):
            continue
        dedup_key = os.path.normcase(cand_real)
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        try:
            raw = Path(cand_real).read_bytes()
        except OSError:
            continue
        if not raw.strip():
            continue
        text, truncated = _truncate_utf8_bytes(raw, MAX_PROJECT_INSTRUCTION_BYTES)
        if truncated:
            text += f"\n[truncated at {MAX_PROJECT_INSTRUCTION_BYTES} bytes]"
        sections.append(f"## Project Instructions ({filename})\n\n{text.strip()}")
    return "\n\n".join(sections)


def sanitize_messages_for_resume(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return a deep-copied message list with every unclosed ``tool_call_id`` closed."""
    copied = copy.deepcopy(list(messages))
    repaired: list[dict[str, Any]] = []
    idx = 0
    total = len(copied)
    while idx < total:
        msg = copied[idx]
        repaired.append(msg)
        idx += 1
        if msg.get("role") != "assistant":
            continue
        raw_tcs = msg.get("tool_calls")
        if not isinstance(raw_tcs, list) or not raw_tcs:
            continue
        expected_ids: list[str] = []
        for tc in raw_tcs:
            if isinstance(tc, dict):
                call_id = str(tc.get("id") or "")
                if call_id:
                    expected_ids.append(call_id)
        answered_ids: set[str] = set()
        while idx < total and copied[idx].get("role") == "tool":
            tool_msg = copied[idx]
            answered_id = str(tool_msg.get("tool_call_id") or "")
            if answered_id:
                answered_ids.add(answered_id)
            repaired.append(tool_msg)
            idx += 1
        for call_id in expected_ids:
            if call_id not in answered_ids:
                repaired.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": "[Tool call interrupted before completion.]",
                    }
                )
    return repaired


@dataclass(frozen=True)
class WorkerPolicy:
    """Execution guardrails and timeouts for ``run_worker``."""

    max_turns: int = 120  # [VERIFIED] (A100 peak 69, G4 peak 58) — see docs/research/02-live-calibration-and-qwen38-27b.md §10
    turn_budget_notice_window: int = 10  # [VERIFIED] — see docs/research/02-live-calibration-and-qwen38-27b.md §10
    request_timeout_s: float = 1800.0  # [VERIFIED] unified with ClientConfig — see docs/research/02-live-calibration-and-qwen38-27b.md §2
    worker_timeout_s: float | None = None  # [VERIFIED] — see docs/research/02-live-calibration-and-qwen38-27b.md §10
    schema_max_retries: int = 5  # [VERIFIED] (lower bound >= 4) — see docs/research/02-live-calibration-and-qwen38-27b.md §10
    loop_window: int = 8  # [VERIFIED] (zero false aborts across 4,000+ turns) — see docs/research/02-live-calibration-and-qwen38-27b.md §10
    loop_warn_count: int = 3  # [VERIFIED] — see docs/research/02-live-calibration-and-qwen38-27b.md §10
    loop_abort_count: int = 4  # [VERIFIED] — see docs/research/02-live-calibration-and-qwen38-27b.md §10
    context_policy: ContextPolicy = field(default_factory=ContextPolicy)
    compaction_preset: str | None = None
    trajectory_flush_each_turn: bool = True  # [VERIFIED] — see docs/research/02-live-calibration-and-qwen38-27b.md §10
    client_config: ClientConfig | None = None

    def resolved_client_config(self, base_url: str, *, api_key: str | None = None) -> ClientConfig:
        """Return an effective ``ClientConfig`` bound to ``base_url``."""
        if self.client_config is not None:
            return ClientConfig(
                base_url=base_url,
                api_key=api_key if api_key is not None else self.client_config.api_key,
                stream=self.client_config.stream,
                connect_timeout_s=self.client_config.connect_timeout_s,
                first_token_timeout_s=self.client_config.first_token_timeout_s,
                stream_idle_timeout_s=self.client_config.stream_idle_timeout_s,
                request_timeout_s=self.client_config.request_timeout_s,
                transport_max_retries=self.client_config.transport_max_retries,
                retry_base_delay_s=self.client_config.retry_base_delay_s,
                min_thinking_budget=self.client_config.min_thinking_budget,
                min_body_reserve=self.client_config.min_body_reserve,
                safety_margin_tokens=self.client_config.safety_margin_tokens,
                compress_requests=self.client_config.compress_requests,
            )
        return ClientConfig(
            base_url=base_url,
            api_key=api_key if api_key is not None else "EMPTY",
            request_timeout_s=self.request_timeout_s,
        )


@dataclass(frozen=True)
class ConcurrencyPolicy:
    """Closed-loop Prometheus /metrics gating and AIMD fallback thresholds."""

    refresh_interval_s: float = 1.0  # [VERIFIED] — see docs/research/02-live-calibration-and-qwen38-27b.md §10
    kv_pause_threshold: float = 0.80  # [UNVERIFIED] conservative small-GPU default; override per-GPU via .env (Ticket 05 sets G4)
    kv_resume_threshold: float = 0.75  # [UNVERIFIED] conservative small-GPU default; override per-GPU via .env (Ticket 05 sets G4)
    waiting_kv_gate: float = 0.65  # [UNVERIFIED] conservative small-GPU default; override per-GPU via .env (Ticket 05 sets G4)
    max_admit_per_window: int = 2  # [UNVERIFIED] conservative small-GPU default; override per-GPU via .env (Ticket 05 sets G4)
    min_concurrency: int = 1  # [VERIFIED] — see docs/research/02-live-calibration-and-qwen38-27b.md §10
    max_concurrency: int = 64  # [VERIFIED] client-side safety fuse — see docs/research/02-live-calibration-and-qwen38-27b.md §9.6
    aimd_wins_per_increment: int = 8  # [UNVERIFIED] fallback for commercial APIs without /metrics
    aimd_backoff_base_s: float = 2.0  # [UNVERIFIED] fallback for commercial APIs without /metrics
    aimd_backoff_max_s: float = 30.0  # [UNVERIFIED] fallback for commercial APIs without /metrics
    metrics_timeout_s: float = 5.0  # [VERIFIED] — see docs/research/02-live-calibration-and-qwen38-27b.md §11.3

    @classmethod
    def from_env(cls, env: Mapping[str, str], **overrides: Any) -> ConcurrencyPolicy:
        """Merge optional per-GPU env overrides over conservative code defaults."""
        kwargs: dict[str, Any] = {}
        for env_key, field_name in (
            ("KV_PAUSE_THRESHOLD", "kv_pause_threshold"),
            ("KV_RESUME_THRESHOLD", "kv_resume_threshold"),
            ("WAITING_KV_GATE", "waiting_kv_gate"),
        ):
            raw = env.get(env_key)
            if raw is not None and raw.strip() != "":
                try:
                    kwargs[field_name] = float(raw.strip())
                except ValueError as exc:
                    raise ValueError(f"Invalid float value for {env_key}: {raw!r}") from exc
        raw_admit = env.get("MAX_ADMIT_PER_WINDOW")
        if raw_admit is not None and raw_admit.strip() != "":
            try:
                kwargs["max_admit_per_window"] = int(raw_admit.strip())
            except ValueError as exc:
                raise ValueError(
                    f"Invalid integer value for MAX_ADMIT_PER_WINDOW: {raw_admit!r}"
                ) from exc
        kwargs.update(overrides)
        return cls(**kwargs)

    @classmethod
    def from_env_file(cls, path: str | Path, **overrides: Any) -> ConcurrencyPolicy:
        """Load optional per-GPU concurrency overrides from a declarative ``.env`` file."""
        return cls.from_env(parse_env_file(path), **overrides)


@dataclass(frozen=True)
class MetricsSnapshot:
    """Parsed vLLM Prometheus load snapshot."""

    kv_cache_usage: float
    requests_waiting: int
    requests_running: int = 0
    fetched_at: float = 0.0


def parse_vllm_metrics(text: str) -> MetricsSnapshot | None:
    """Parse vLLM Prometheus exposition text into a ``MetricsSnapshot``.

    Returns ``None`` when neither ``vllm:kv_cache_usage_perc`` nor
    ``vllm:num_requests_waiting`` is present.
    """
    kv_values: list[float] = []
    waiting_values: list[float] = []
    running_values: list[float] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _PROM_LINE_RE.match(line)
        if not match:
            continue
        name, val_str = match.group(1), match.group(2)
        if name not in (METRIC_KV_USAGE, METRIC_WAITING, METRIC_RUNNING):
            continue
        try:
            value = float(val_str)
        except ValueError:
            continue
        if not math.isfinite(value):
            continue
        if name == METRIC_KV_USAGE:
            kv_values.append(value)
        elif name == METRIC_WAITING:
            waiting_values.append(value)
        elif name == METRIC_RUNNING:
            running_values.append(value)

    if not kv_values and not waiting_values:
        return None

    return MetricsSnapshot(
        kv_cache_usage=max(kv_values) if kv_values else 0.0,
        requests_waiting=max(0, int(round(sum(waiting_values)))) if waiting_values else 0,
        requests_running=max(0, int(round(sum(running_values)))) if running_values else 0,
    )


def normalize_backend_origin(base_url: str) -> str:
    """Normalize an OpenAI ``base_url`` to the backend root used for ``/metrics`` and singletons."""
    raw = base_url.strip()
    parts = urlsplit(raw)
    if not parts.scheme or not parts.netloc:
        stripped = raw.rstrip("/")
        if stripped.endswith("/v1"):
            stripped = stripped[:-3].rstrip("/")
        return stripped
    path = parts.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[:-3].rstrip("/")
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, "", ""))


def _normalize_bearer_key(api_key: str | None) -> str | None:
    if api_key is None:
        return None
    stripped = api_key.strip()
    if not stripped or stripped == "EMPTY":
        return None
    return stripped


class AdaptiveConcurrencyController:
    """Decouples caller fan-out from inference VRAM via ``/metrics`` gating and 429 AIMD."""

    def __init__(
        self,
        base_url: str,
        policy: ConcurrencyPolicy | None = None,
        *,
        api_key: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep_fn: Callable[[float], Awaitable[Any]] | None = None,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self.policy = policy or ConcurrencyPolicy()
        self.origin = normalize_backend_origin(base_url)
        self.metrics_url = f"{self.origin}/metrics"
        self._api_key: str | None = _normalize_bearer_key(api_key)
        self._transport = transport
        self._sleep_fn = sleep_fn or asyncio.sleep
        self._clock_fn = clock_fn or time.monotonic

        self._lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None
        self._fetch_lock: asyncio.Lock | None = None
        self._fetch_lock_loop: asyncio.AbstractEventLoop | None = None
        self._http_client: httpx.AsyncClient | None = None
        self._http_client_loop: asyncio.AbstractEventLoop | None = None
        self._stale_clients: list[httpx.AsyncClient] = []

        self._in_flight: int = 0
        self._paused: bool = False
        self._metrics_available: bool | None = None
        self._last_snapshot: MetricsSnapshot | None = None
        self._last_fetch_at: float | None = None
        self._transient_retry_after: float = 0.0
        self._window_start_at: float | None = None
        self._window_admits: int = 0

        self._aimd_limit: int = max(self.policy.min_concurrency, self.policy.max_concurrency)
        self._consecutive_wins: int = 0
        self._rate_limit_streak: int = 0
        self._backoff_until: float = 0.0

    def _invalidate_http_client(self) -> None:
        if self._http_client is not None:
            self._stale_clients.append(self._http_client)
            self._http_client = None
            self._http_client_loop = None

    def set_api_key(self, api_key: str | None) -> None:
        normalized = _normalize_bearer_key(api_key)
        if normalized != self._api_key:
            self._api_key = normalized
            self._invalidate_http_client()

    def update_policy(self, policy: ConcurrencyPolicy) -> None:
        old_policy = self.policy
        self.policy = policy
        if self._rate_limit_streak == 0 and self._aimd_limit == max(
            old_policy.min_concurrency, old_policy.max_concurrency
        ):
            self._aimd_limit = max(policy.min_concurrency, policy.max_concurrency)
        else:
            self._aimd_limit = max(
                policy.min_concurrency,
                min(policy.max_concurrency, self._aimd_limit),
            )
        if old_policy.metrics_timeout_s != policy.metrics_timeout_s:
            self._invalidate_http_client()

    async def _close_stale_clients(self) -> None:
        while self._stale_clients:
            stale = self._stale_clients.pop()
            try:
                await stale.aclose()
            except Exception:
                pass

    def _get_http_client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        if self._http_client is None or self._http_client_loop is not loop:
            self._invalidate_http_client()
            headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
            self._http_client = httpx.AsyncClient(
                timeout=self.policy.metrics_timeout_s,
                headers=headers,
                transport=self._transport,
            )
            self._http_client_loop = loop
        return self._http_client

    async def aclose(self) -> None:
        """Close the persistent keep-alive ``/metrics`` HTTP client."""
        self._invalidate_http_client()
        await self._close_stale_clients()

    def _get_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._lock is None or self._lock_loop is not loop:
            self._lock = asyncio.Lock()
            self._lock_loop = loop
        return self._lock

    def _get_fetch_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._fetch_lock is None or self._fetch_lock_loop is not loop:
            self._fetch_lock = asyncio.Lock()
            self._fetch_lock_loop = loop
        return self._fetch_lock

    @property
    def in_flight(self) -> int:
        return self._in_flight

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def metrics_available(self) -> bool | None:
        return self._metrics_available

    @property
    def aimd_limit(self) -> int:
        return self._aimd_limit

    @property
    def last_snapshot(self) -> MetricsSnapshot | None:
        return self._last_snapshot

    @property
    def consecutive_wins(self) -> int:
        return self._consecutive_wins

    def report_rate_limit(self) -> float:
        """Apply multiplicative decrease on HTTP 429 and return bounded backoff seconds."""
        floor = max(1, self.policy.min_concurrency)
        self._aimd_limit = max(floor, self._aimd_limit // 2)
        self._consecutive_wins = 0
        backoff = min(
            self.policy.aimd_backoff_max_s,
            self.policy.aimd_backoff_base_s * (2**self._rate_limit_streak),
        )
        self._rate_limit_streak += 1
        now = self._clock_fn()
        self._backoff_until = max(self._backoff_until, now + backoff)
        return backoff

    def report_success(self) -> int:
        """Record a successful request and apply additive increase after consecutive wins."""
        self._rate_limit_streak = 0
        self._consecutive_wins += 1
        if self._consecutive_wins >= max(1, self.policy.aimd_wins_per_increment):
            self._consecutive_wins = 0
            self._aimd_limit = min(self.policy.max_concurrency, self._aimd_limit + 1)
        return self._aimd_limit

    async def _fetch_metrics(
        self,
    ) -> tuple[Literal["ok", "unsupported", "transient"], MetricsSnapshot | None]:
        await self._close_stale_clients()
        http_client = self._get_http_client()
        try:
            resp = await http_client.get(self.metrics_url)
        except (httpx.HTTPError, OSError):
            return "transient", None
        if resp.status_code in (404, 405):
            return "unsupported", None
        if resp.status_code >= 500 or resp.status_code == 429:
            return "transient", None
        if resp.status_code != 200:
            return "unsupported", None
        snap = parse_vllm_metrics(resp.text)
        if snap is None:
            return "unsupported", None
        return "ok", snap

    def _apply_fetch_result_locked(
        self,
        status: Literal["ok", "unsupported", "transient"],
        snap: MetricsSnapshot | None,
        fetched_at: float,
    ) -> None:
        self._last_fetch_at = fetched_at
        if status == "unsupported":
            self._metrics_available = False
            self._paused = False
            self._last_snapshot = None
            return
        if status == "transient":
            # Preserve prior availability/KV hysteresis state; retry after brief cooldown.
            self._transient_retry_after = fetched_at + max(
                self.policy.refresh_interval_s, _DEFAULT_TRANSIENT_COOLDOWN_S
            )
            return
        assert snap is not None
        self._transient_retry_after = 0.0
        self._metrics_available = True
        self._last_snapshot = MetricsSnapshot(
            kv_cache_usage=snap.kv_cache_usage,
            requests_waiting=snap.requests_waiting,
            requests_running=snap.requests_running,
            fetched_at=fetched_at,
        )
        waiting_throttle = (
            snap.requests_waiting > 0 and snap.kv_cache_usage >= self.policy.waiting_kv_gate
        )
        if snap.kv_cache_usage >= self.policy.kv_pause_threshold or waiting_throttle:
            self._paused = True
        elif snap.kv_cache_usage < self.policy.kv_resume_threshold and not waiting_throttle:
            self._paused = False

    def _reset_window_if_expired_locked(self, now: float) -> None:
        if (
            self._window_start_at is None
            or (now - self._window_start_at) >= self.policy.refresh_interval_s
        ):
            self._window_start_at = now
            self._window_admits = 0

    def _admit_locked(self, now: float) -> None:
        self._reset_window_if_expired_locked(now)
        self._in_flight += 1
        self._window_admits += 1

    def _can_admit_locked(self, now: float) -> bool:
        if self._in_flight >= self.policy.max_concurrency:
            return False
        if now < self._backoff_until:
            return False
        if self._in_flight >= self._aimd_limit:
            return False
        if self._metrics_available is False:
            return True
        if self._paused:
            return False
        self._reset_window_if_expired_locked(now)
        return self._window_admits < max(1, self.policy.max_admit_per_window)

    def _next_wait_s_locked(self, now: float) -> float:
        wait_s = max(0.01, self.policy.refresh_interval_s)
        if now < self._backoff_until:
            wait_s = min(wait_s, max(0.01, self._backoff_until - now))
        elif (
            self._metrics_available is True
            and not self._paused
            and self._window_start_at is not None
            and self._window_admits >= max(1, self.policy.max_admit_per_window)
        ):
            remaining = self.policy.refresh_interval_s - (now - self._window_start_at)
            wait_s = max(0.01, remaining)
        return wait_s

    async def _maybe_refresh_metrics(self) -> None:
        # Lock ordering is always _fetch_lock -> _lock to prevent deadlocks.
        async with self._get_fetch_lock():
            now = self._clock_fn()
            async with self._get_lock():
                if self._metrics_available is False:
                    return
                if now < self._transient_retry_after:
                    return
                if (
                    self._last_fetch_at is not None
                    and (now - self._last_fetch_at) < self.policy.refresh_interval_s
                ):
                    return
            status, snap = await self._fetch_metrics()
            fetched_at = self._clock_fn()
            async with self._get_lock():
                self._apply_fetch_result_locked(status, snap, fetched_at)

    async def acquire(self) -> None:
        """Acquire an execution slot respecting KV hysteresis, window cap, and AIMD limits."""
        while True:
            lock = self._get_lock()
            now = self._clock_fn()
            async with lock:
                if self._in_flight < self.policy.min_concurrency:
                    self._admit_locked(now)
                    return

            await self._maybe_refresh_metrics()

            now = self._clock_fn()
            async with lock:
                if self._in_flight < self.policy.min_concurrency:
                    self._admit_locked(now)
                    return
                if self._can_admit_locked(now):
                    self._admit_locked(now)
                    return
                wait_s = self._next_wait_s_locked(now)

            await self._sleep_fn(wait_s)

    async def release(self) -> None:
        """Release a previously acquired execution slot."""
        async with self._get_lock():
            self._in_flight = max(0, self._in_flight - 1)

    @asynccontextmanager
    async def slot(self) -> AsyncIterator[None]:
        """Async context manager acquiring and releasing an adaptive concurrency slot."""
        await self.acquire()
        try:
            yield
        finally:
            await self.release()


_CONTROLLERS: dict[str, AdaptiveConcurrencyController] = {}


def get_concurrency_controller(
    base_url: str,
    policy: ConcurrencyPolicy | None = None,
    *,
    api_key: str | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    sleep_fn: Callable[[float], Awaitable[Any]] | None = None,
    clock_fn: Callable[[], float] | None = None,
) -> AdaptiveConcurrencyController:
    """Return the process-wide singleton controller keyed by normalized backend origin."""
    origin = normalize_backend_origin(base_url)
    controller = _CONTROLLERS.get(origin)
    if controller is None:
        controller = AdaptiveConcurrencyController(
            base_url,
            policy=policy,
            api_key=api_key,
            transport=transport,
            sleep_fn=sleep_fn,
            clock_fn=clock_fn,
        )
        _CONTROLLERS[origin] = controller
    else:
        if policy is not None:
            controller.update_policy(policy)
        if api_key is not None:
            controller.set_api_key(api_key)
    return controller


def reset_concurrency_controllers() -> None:
    """Clear the process-wide singleton registry (primarily for test isolation)."""
    _CONTROLLERS.clear()


class WorkerExecutionError(RuntimeError):
    """Error raised when a worker terminates without completing its task."""

    def __init__(
        self,
        message: str,
        *,
        error_kind: str,
        summary: WorkerSummary,
        loop_detected: bool = False,
        messages: list[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(message)
        self.error_kind = error_kind
        self.summary = summary
        self.loop_detected = loop_detected
        self.messages: list[dict[str, Any]] = list(messages) if messages is not None else []


class WorkerLoopError(WorkerExecutionError):
    """Raised when the sliding-window loop guard aborts a repeating call cycle."""

    def __init__(
        self,
        message: str,
        *,
        summary: WorkerSummary,
        messages: list[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(
            message,
            error_kind="loop_abort",
            summary=summary,
            loop_detected=True,
            messages=messages,
        )


@dataclass
class WorkerResult:
    """Structured outcome returned by ``run_worker``."""

    status: str
    result: Any
    text: str
    summary: WorkerSummary
    turns: list[TurnMetrics]
    finish_unwrapped: bool = False
    loop_detected: bool = False
    role: str = "worker"
    preset: str = ""
    elapsed_s: float = 0.0
    messages: list[dict[str, Any]] = field(default_factory=list)


def _build_finish_tool(json_schema: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "finish",
            "description": (
                "Submit the final structured result matching the required JSON Schema and end the task."
            ),
            "parameters": {
                "type": "object",
                "properties": {"result": json_schema},
                "required": ["result"],
                "additionalProperties": False,
            },
        },
    }


def _canonical_call_key(name: str, raw_args: Any) -> tuple[str, str]:
    if isinstance(raw_args, str):
        cleaned = strip_code_fence(raw_args)
        if cleaned:
            try:
                parsed = json.loads(cleaned)
                canonical = json.dumps(parsed, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                return (name, canonical)
            except json.JSONDecodeError:
                return (name, cleaned)
        return (name, "{}")
    if isinstance(raw_args, dict):
        return (name, json.dumps(raw_args, sort_keys=True, ensure_ascii=False, separators=(",", ":")))
    return (name, str(raw_args).strip())


def _record_sample_error(summary: WorkerSummary, raw_err: str) -> None:
    text = raw_err.strip()
    if not text:
        return
    truncated = text[:_MAX_ERROR_CHARS]
    if truncated not in summary.sample_tool_errors and len(summary.sample_tool_errors) < _MAX_SAMPLE_ERRORS:
        summary.sample_tool_errors.append(truncated)


def _extract_finish_candidate(raw_args: Any) -> tuple[bool, Any, list[str]]:
    if isinstance(raw_args, str):
        cleaned = strip_code_fence(raw_args)
        if not cleaned:
            return False, None, ["<root>: empty arguments for finish tool"]
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            return False, None, [f"<root>: invalid JSON arguments for finish tool ({exc})"]
    else:
        parsed = raw_args

    if not isinstance(parsed, dict):
        return False, None, [f"<root>: finish arguments must be a JSON object, got {type(parsed).__name__}"]
    if "result" not in parsed:
        return False, None, ["<root>: 'result' is a required property"]
    return True, parsed["result"], []


def _parse_tool_call(tc: dict[str, Any]) -> tuple[str, str, Any]:
    call_id = str(tc.get("id") or "")
    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
    name = str(fn.get("name") or "")
    raw_args = fn.get("arguments")
    if raw_args is None:
        raw_args = "{}"
    return call_id, name, raw_args


async def run_worker(
    base_url: str,
    target_root: str | Path,
    preset: str,
    prompt: str,
    json_schema: dict[str, Any] | None = None,
    permission_mode: PermissionMode = "read_only",
    registry: ToolRegistry | None = None,
    policy: WorkerPolicy | None = None,
    *,
    system_prompt: str | None = None,
    role: str = "worker",
    operator: str = "worker",
    allowed_roots: Sequence[str | Path] | None = None,
    include_batch_search_alias: bool = False,
    profile_registry: ProfileRegistry | None = None,
    client: InferenceClient | None = None,
    controller: AdaptiveConcurrencyController | None = None,
    trajectory_writer: TrajectoryWriter | None = None,
    api_key: str | None = None,
    model: str | None = None,
    hooks: RuntimeHooks | None = None,
    initial_messages: Sequence[dict[str, Any]] | None = None,
) -> WorkerResult:
    """Execute a single model-agnostic, task-agnostic multi-turn worker loop."""
    worker_policy = policy or WorkerPolicy()
    active_hooks = hooks or RuntimeHooks()
    active_tracker = active_hooks.process_tracker
    active_controller = (
        controller
        if controller is not None
        else get_concurrency_controller(base_url, api_key=api_key)
    )

    if registry is None:
        active_registry = ToolRegistry(permission_mode=permission_mode)
        roots = allowed_roots if allowed_roots is not None else [target_root]
        register_builtin_tools(
            active_registry,
            roots,
            include_batch_search_alias=include_batch_search_alias,
            shell_mode=active_hooks.shell_mode,
            process_tracker=active_tracker,
        )
    else:
        active_registry = registry

    owns_client = client is None
    if owns_client:
        client_cfg = worker_policy.resolved_client_config(base_url, api_key=api_key)
        active_client = InferenceClient(client_cfg, registry=profile_registry)
    else:
        active_client = client

    summary = WorkerSummary(operator=operator)
    turns: list[TurnMetrics] = []
    started = time.monotonic()
    terminal_status = "error"
    terminal_error_kind: str | None = None
    terminal_error_message: str | None = None
    finish_unwrapped = False
    loop_detected = False
    latest_messages: list[dict[str, Any]] = []

    def _emit_trajectory(event: dict[str, Any]) -> None:
        if trajectory_writer is None:
            return
        if trajectory_writer.flush_each_turn != worker_policy.trajectory_flush_each_turn:
            trajectory_writer.flush_each_turn = worker_policy.trajectory_flush_each_turn
        trajectory_writer.record(event)

    async def _emit_hook(event: dict[str, Any], messages_snapshot: list[dict[str, Any]] | None = None) -> None:
        cb = active_hooks.on_event
        if cb is None:
            return
        payload = dict(event)
        if messages_snapshot is not None:
            payload["messages"] = copy.deepcopy(messages_snapshot)
        maybe = cb(payload)
        if inspect.isawaitable(maybe):
            await maybe

    async def _run_loop() -> WorkerResult:
        nonlocal finish_unwrapped, loop_detected, latest_messages

        preset_spec = active_client.registry.get_preset(preset)
        # Pass-3 Guard #1: fail fast on typos in explicit WorkerPolicy.compaction_preset.
        if worker_policy.compaction_preset is not None:
            active_client.registry.get_preset(worker_policy.compaction_preset)

        echo_reasoning = bool(
            getattr(preset_spec, "echo_reasoning", False)
            or preset_spec.extra_body.get("echo_reasoning", False)
        )

        model_info = await active_client.detect_model_info()
        max_model_len = model_info.max_model_len
        effective_model = model if model is not None else model_info.model_id

        ctx_pol = worker_policy.context_policy
        estimator = TokenEstimator(ctx_pol.initial_bytes_per_token)
        if initial_messages is not None:
            # Freeze existing prefix byte-for-byte on resume to preserve Prefix Cache.
            messages: list[dict[str, Any]] = sanitize_messages_for_resume(initial_messages)
            messages.append({"role": "user", "content": prompt})
        else:
            sys_text = system_prompt or _DEFAULT_SYSTEM_PROMPT
            if system_prompt is None and active_hooks.load_project_instructions:
                project_instr = load_workspace_instructions(target_root)
                if project_instr:
                    sys_text = f"{sys_text}\n\n{project_instr}"
            messages = [
                {"role": "system", "content": sys_text},
                {"role": "user", "content": prompt},
            ]
        latest_messages = messages
        recent_calls: deque[tuple[str, str]] = deque(maxlen=max(1, worker_policy.loop_window))
        finish_tool = _build_finish_tool(json_schema) if json_schema is not None else None

        resolved_summary_preset = (
            worker_policy.compaction_preset
            or active_client.registry.get_compaction_preset(preset)
        )
        if resolved_summary_preset is not None and resolved_summary_preset in active_client.registry.list_presets():
            summary_spec = active_client.registry.get_preset(resolved_summary_preset)
            if summary_spec.thinking_token_budget is None:
                summary_override: dict[str, Any] = {"max_tokens": ctx_pol.stage2_summary_max_tokens}
                summary_output_reserve = ctx_pol.stage2_summary_max_tokens
            else:
                capped_thinking = min(
                    summary_spec.thinking_token_budget,
                    ctx_pol.stage2_summary_thinking_cap,
                )
                summary_total = capped_thinking + ctx_pol.stage2_summary_max_tokens
                summary_override = {
                    "thinking_token_budget": capped_thinking,
                    "max_tokens": summary_total,
                }
                summary_output_reserve = summary_total
        else:
            resolved_summary_preset = None
            summary_override = {"max_tokens": ctx_pol.stage2_summary_max_tokens}
            summary_output_reserve = ctx_pol.stage2_summary_max_tokens

        context_summary_preset: str | None = None

        async def _summarize_for_compaction(
            summary_messages: Sequence[dict[str, Any]],
            max_summary_tokens: int,
        ) -> str:
            nonlocal context_summary_preset
            target_preset = resolved_summary_preset if resolved_summary_preset is not None else preset
            context_summary_preset = target_preset
            resp = await active_client.chat_with_override(
                list(summary_messages),
                preset=target_preset,
                preset_override=summary_override,
                tools=None,
                max_model_len=max_model_len,
                estimated_prompt_tokens=estimator.estimate_messages(summary_messages),
                model=effective_model,
            )
            return resp.content

        for turn_idx in range(1, worker_policy.max_turns + 1):
            context_edited = False
            compaction_stage = 0
            context_summarized = False
            context_summary_fallback = False
            context_summary_preset = None
            est_before = estimator.estimate_messages(messages)
            est_prompt_tokens = est_before
            if max_model_len is not None:
                compaction = await compact_messages_async(
                    messages,
                    max_model_len,
                    preset_spec.max_tokens,
                    estimator,
                    ctx_pol,
                    summarizer=_summarize_for_compaction,
                    summary_output_reserve=summary_output_reserve,
                )
                messages = compaction.messages
                latest_messages = messages
                context_edited = compaction.edited
                compaction_stage = compaction.stage
                context_summarized = compaction.summarized
                context_summary_fallback = compaction.summary_fallback
                est_before = compaction.est_tokens_before
                est_prompt_tokens = compaction.est_tokens_after
                if context_edited:
                    summary.context_edits_count += 1

            measured_bytes = estimator.measure_bytes(messages)
            request_tools = active_registry.openai_tools()
            if finish_tool is not None:
                request_tools.append(finish_tool)

            try:
                response = await active_client.chat(
                    messages,
                    preset=preset,
                    tools=request_tools or None,
                    max_model_len=max_model_len,
                    estimated_prompt_tokens=est_prompt_tokens,
                    model=effective_model,
                )
            except ClientHTTPStatusError as exc:
                if exc.status_code == 429:
                    active_controller.report_rate_limit()
                raise
            active_controller.report_success()

            if response.prompt_tokens > 0:
                estimator.calibrate(measured_bytes, response.prompt_tokens)

            turn_metric = TurnMetrics(
                operator=operator,
                reasoning_tokens=response.reasoning_tokens,
                prompt_tokens=response.prompt_tokens,
                completion_tokens=response.completion_tokens,
                budget_saturated=response.budget_saturated,
                context_edited=context_edited,
            )
            if response.budget_saturated:
                summary.budget_saturation_count += 1

            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": response.content,
            }
            if response.tool_calls:
                assistant_msg["tool_calls"] = response.tool_calls
            if echo_reasoning and response.reasoning:
                assistant_msg["reasoning"] = response.reasoning
            messages.append(assistant_msg)

            async def _commit_turn(extra: dict[str, Any] | None = None) -> None:
                turns.append(turn_metric)
                summary.turns.append(turn_metric)
                event: dict[str, Any] = {
                    "event": "turn",
                    "role": role,
                    "operator": operator,
                    "preset": preset,
                    "turn": turn_idx,
                    "prompt_tokens": turn_metric.prompt_tokens,
                    "completion_tokens": turn_metric.completion_tokens,
                    "reasoning_tokens": turn_metric.reasoning_tokens,
                    "budget_saturated": turn_metric.budget_saturated,
                    "context_edited": turn_metric.context_edited,
                    "context_compaction_stage": compaction_stage,
                    "context_summarized": context_summarized,
                    "context_summary_fallback": context_summary_fallback,
                    "context_summary_preset": context_summary_preset if compaction_stage == 2 else None,
                    "context_est_before": est_before,
                    "context_est_after": est_prompt_tokens,
                    "arg_norm_count": turn_metric.arg_norm_count,
                    "schema_retry": turn_metric.schema_retry,
                    "tool_errors": list(turn_metric.tool_errors),
                    "latency_s": response.latency_s,
                }
                if extra:
                    event.update(extra)
                _emit_trajectory(event)
                await _emit_hook(event, messages)

            # Case 1: Plain-text response (no tool calls).
            if not response.tool_calls:
                if json_schema is None:
                    await _commit_turn({"finish": "text"})
                    return WorkerResult(
                        status="ok",
                        result=response.content,
                        text=response.content,
                        summary=summary,
                        turns=turns,
                        finish_unwrapped=False,
                        loop_detected=False,
                        role=role,
                        preset=preset,
                        elapsed_s=time.monotonic() - started,
                        messages=copy.deepcopy(messages),
                    )

                candidate, norm_count = unwrap_finish_payload(response.content, json_schema)
                if norm_count > 0:
                    finish_unwrapped = True
                    turn_metric.arg_norm_count += norm_count
                    summary.arg_norm_count += norm_count
                errors = validate_arguments(candidate, json_schema)
                if not errors:
                    await _commit_turn({"finish": "text_structured"})
                    return WorkerResult(
                        status="ok",
                        result=candidate,
                        text=json.dumps(candidate, ensure_ascii=False),
                        summary=summary,
                        turns=turns,
                        finish_unwrapped=finish_unwrapped,
                        loop_detected=False,
                        role=role,
                        preset=preset,
                        elapsed_s=time.monotonic() - started,
                        messages=copy.deepcopy(messages),
                    )

                summary.schema_retries += 1
                turn_metric.schema_retry = True
                diag = format_retry_diagnostic(errors)
                await _commit_turn({"schema_errors": errors})
                if summary.schema_retries > worker_policy.schema_max_retries:
                    raise WorkerExecutionError(
                        f"Exceeded schema_max_retries ({worker_policy.schema_max_retries}): {diag}",
                        error_kind="schema_retries_exceeded",
                        summary=summary,
                        messages=copy.deepcopy(messages),
                    )
                notice = _turn_budget_notice(turn_idx, worker_policy)
                user_msg = f"{diag}\n\n{notice}" if notice else diag
                messages.append({"role": "user", "content": user_msg})
                continue

            # Case 2: One or more tool calls.
            last_tool_msg_idx: int | None = None
            for tc_idx, tc in enumerate(response.tool_calls):
                call_id, name, raw_args = _parse_tool_call(tc)

                if json_schema is not None and name == "finish":
                    ok_wrap, raw_payload, wrap_errors = _extract_finish_candidate(raw_args)
                    if not ok_wrap:
                        summary.schema_retries += 1
                        turn_metric.schema_retry = True
                        diag = format_retry_diagnostic(wrap_errors)
                        if summary.schema_retries > worker_policy.schema_max_retries:
                            await _commit_turn({"schema_errors": wrap_errors})
                            raise WorkerExecutionError(
                                f"Exceeded schema_max_retries ({worker_policy.schema_max_retries}): {diag}",
                                error_kind="schema_retries_exceeded",
                                summary=summary,
                                messages=copy.deepcopy(messages),
                            )
                        messages.append({"role": "tool", "tool_call_id": call_id, "content": diag})
                        last_tool_msg_idx = len(messages) - 1
                        continue

                    candidate, norm_count = unwrap_finish_payload(raw_payload, json_schema)
                    if norm_count > 0:
                        finish_unwrapped = True
                        turn_metric.arg_norm_count += norm_count
                        summary.arg_norm_count += norm_count
                    errors = validate_arguments(candidate, json_schema)
                    if not errors:
                        messages.append({"role": "tool", "tool_call_id": call_id, "content": "Accepted."})
                        for trailing_tc in response.tool_calls[tc_idx + 1 :]:
                            trailing_id, _, _ = _parse_tool_call(trailing_tc)
                            if trailing_id:
                                messages.append(
                                    {
                                        "role": "tool",
                                        "tool_call_id": trailing_id,
                                        "content": "Skipped because task finished.",
                                    }
                                )
                        await _commit_turn({"finish": "tool"})
                        return WorkerResult(
                            status="ok",
                            result=candidate,
                            text=json.dumps(candidate, ensure_ascii=False),
                            summary=summary,
                            turns=turns,
                            finish_unwrapped=finish_unwrapped,
                            loop_detected=False,
                            role=role,
                            preset=preset,
                            elapsed_s=time.monotonic() - started,
                            messages=copy.deepcopy(messages),
                        )

                    summary.schema_retries += 1
                    turn_metric.schema_retry = True
                    diag = format_retry_diagnostic(errors)
                    if summary.schema_retries > worker_policy.schema_max_retries:
                        await _commit_turn({"schema_errors": errors})
                        raise WorkerExecutionError(
                            f"Exceeded schema_max_retries ({worker_policy.schema_max_retries}): {diag}",
                            error_kind="schema_retries_exceeded",
                            summary=summary,
                            messages=copy.deepcopy(messages),
                        )
                    messages.append({"role": "tool", "tool_call_id": call_id, "content": diag})
                    last_tool_msg_idx = len(messages) - 1
                    continue

                call_key = _canonical_call_key(name, raw_args)
                recent_calls.append(call_key)
                repeat_count = recent_calls.count(call_key)
                if repeat_count >= worker_policy.loop_abort_count:
                    loop_detected = True
                    await _commit_turn({"loop_abort": {"tool": name, "count": repeat_count}})
                    raise WorkerLoopError(
                        f"Loop detected: tool '{name}' repeated {repeat_count} times "
                        f"within the last {worker_policy.loop_window} calls.",
                        summary=summary,
                        messages=copy.deepcopy(messages),
                    )

                await _emit_hook({"event": "tool_start", "tool": name, "turn": turn_idx})
                tool_res = await active_registry.call(name, raw_args)
                turn_metric.arg_norm_count += tool_res.norm_count
                summary.arg_norm_count += tool_res.norm_count
                if tool_res.is_error:
                    err_text = tool_res.error_message or tool_res.output
                    turn_metric.tool_errors.append(err_text)
                    summary.tool_error_count += 1
                    _record_sample_error(summary, err_text)

                output_text = tool_res.output
                if repeat_count == worker_policy.loop_warn_count:
                    output_text += (
                        f"\n\n[LOOP_WARNING] You have called '{name}' with identical arguments "
                        f"{repeat_count} times in the last {worker_policy.loop_window} calls. "
                        "Change your approach or wrap up; one more repeat will abort this worker."
                    )

                messages.append(
                    {"role": "tool", "tool_call_id": call_id, "content": output_text}
                )
                last_tool_msg_idx = len(messages) - 1

            notice = _turn_budget_notice(turn_idx, worker_policy)
            if notice:
                if last_tool_msg_idx is not None:
                    messages[last_tool_msg_idx]["content"] += f"\n\n{notice}"
                else:
                    messages.append({"role": "user", "content": notice})

            await _commit_turn()

        raise WorkerExecutionError(
            f"Worker exceeded max_turns ({worker_policy.max_turns}).",
            error_kind="max_turns_exceeded",
            summary=summary,
            messages=copy.deepcopy(messages),
        )

    try:
        async with active_controller.slot():
            try:
                if worker_policy.worker_timeout_s is not None:
                    try:
                        res = await asyncio.wait_for(
                            _run_loop(),
                            timeout=worker_policy.worker_timeout_s,
                        )
                    except TimeoutError as exc:
                        if active_tracker is not None:
                            active_tracker.kill_all()
                        raise WorkerExecutionError(
                            f"Worker exceeded worker_timeout_s={worker_policy.worker_timeout_s}s.",
                            error_kind="worker_timeout",
                            summary=summary,
                            messages=copy.deepcopy(latest_messages),
                        ) from exc
                else:
                    res = await _run_loop()
            finally:
                if owns_client:
                    await active_client.aclose()
        terminal_status = res.status
        return res
    except asyncio.CancelledError:
        terminal_status = "cancelled"
        terminal_error_kind = "cancelled"
        terminal_error_message = "Worker cancelled."
        if active_tracker is not None:
            active_tracker.kill_all()
        raise
    except WorkerExecutionError as exc:
        terminal_error_kind = exc.error_kind
        terminal_error_message = str(exc)
        loop_detected = loop_detected or exc.loop_detected
        if not exc.messages and latest_messages:
            exc.messages = copy.deepcopy(latest_messages)
        raise
    except Exception as exc:
        terminal_error_kind = "client_error"
        terminal_error_message = f"{type(exc).__name__}: {exc}"
        raise WorkerExecutionError(
            terminal_error_message,
            error_kind="client_error",
            summary=summary,
            messages=copy.deepcopy(latest_messages),
        ) from exc
    finally:
        elapsed = time.monotonic() - started
        end_event = {
            "event": "worker_end",
            "status": terminal_status,
            "error_kind": terminal_error_kind,
            "error_message": terminal_error_message,
            "role": role,
            "operator": operator,
            "preset": preset,
            "turns": len(summary.turns),
            "elapsed_s": elapsed,
            "finish_unwrapped": finish_unwrapped,
            "loop_detected": loop_detected,
            "summary": summary.to_dict(),
        }
        _emit_trajectory(end_event)
        try:
            await _emit_hook(end_event, latest_messages)
        except Exception:
            pass


def _turn_budget_notice(turn_idx: int, policy: WorkerPolicy) -> str | None:
    if turn_idx >= policy.max_turns:
        return None
    remaining = policy.max_turns - turn_idx
    if remaining <= policy.turn_budget_notice_window:
        return (
            f"[TURN_BUDGET_NOTICE] {remaining} turn(s) remaining before max_turns "
            f"({policy.max_turns}). Wrap up cleanly and emit your final answer."
        )
    return None
