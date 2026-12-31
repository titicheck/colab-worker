"""Unified model-agnostic multi-turn worker and read-only vLLM metrics helpers."""

from __future__ import annotations

import asyncio
import copy
import dataclasses
import inspect
import json
import math
import os
import re
import time
import types
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Union, get_args, get_origin, get_type_hints
from urllib.parse import urlsplit, urlunsplit

from colab_worker.core.client import (
    ClientConfig,
    InferenceClient,
    ProfileRegistry,
    _normalize_bearer_key,
)
from colab_worker.core.context import ContextPolicy, TokenEstimator, compact_messages_async
from colab_worker.core.schema import (
    format_retry_diagnostic,
    normalize_arguments,
    parse_json_strict,
    strip_code_fence,
    unwrap_finish_payload,
    validate_arguments,
)
from colab_worker.core.tools.builtins import (
    ProcessTracker,
    ShellMode,
    bind_process_tracker,
    is_within_root,
    register_builtin_tools,
)
from colab_worker.core.tools.registry import PermissionMode, ToolRegistry
from colab_worker.core.trajectory import TrajectoryWriter, TurnMetrics, WorkerSummary, _record_error

# Verified vLLM Prometheus exposition metric names (docs/research/01-qwen4-multiturn-benchmark.md §8)
METRIC_KV_USAGE = "vllm:kv_cache_usage_perc"  # [VERIFIED]
METRIC_WAITING = "vllm:num_requests_waiting"  # [VERIFIED]
METRIC_RUNNING = "vllm:num_requests_running"  # [VERIFIED]

_PROM_LINE_RE = re.compile(
    r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(?:[^}"]|"(?:\\.|[^"\\])*")*\})?\s+([^\s]+)'
)
_DEFAULT_SYSTEM_PROMPT = (
    "You are a concise, evidence-driven assistant. Use the provided tools to inspect the "
    "workspace before drawing conclusions. When done, respond with the requested result."
)
_PROJECT_INSTRUCTION_CANDIDATES: tuple[str, ...] = ("AGENTS.md", "CLAUDE.md", "GEMINI.md")
MAX_PROJECT_INSTRUCTION_BYTES = 32768


@dataclass(frozen=True)
class RuntimeHooks:
    """Compact runtime hook bundle threaded through worker, dispatch, and workflow layers."""

    shell_mode: ShellMode | None = None
    on_event: Callable[[dict[str, Any]], Any] | None = None
    on_summary: Callable[[WorkerSummary], None] | None = None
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
        if not is_within_root(cand_real, root_real) or not os.path.isfile(cand_real):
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


_REDACTED_CLIENT_FIELDS: frozenset[str] = frozenset({"base_url", "api_key"})


def _dataclass_to_remote_dict(
    obj: Any,
    *,
    omit_fields: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Serialize non-default fields of ``obj``, omitting redacted ``ClientConfig`` fields."""
    defaults = type(obj)()
    out: dict[str, Any] = {}
    for f in dataclasses.fields(obj):
        if f.name in omit_fields:
            continue
        val = getattr(obj, f.name)
        default_val = getattr(defaults, f.name)
        if isinstance(val, ClientConfig):
            nested = _dataclass_to_remote_dict(val, omit_fields=_REDACTED_CLIENT_FIELDS)
            if nested:
                out[f.name] = nested
        elif isinstance(val, ContextPolicy):
            nested = _dataclass_to_remote_dict(val)
            if nested:
                out[f.name] = nested
        elif val != default_val:
            out[f.name] = val
    return out


def _coerce_policy_value(val: Any, hint: Any, *, field_path: str) -> Any:
    origin = get_origin(hint)
    if origin in (Union, types.UnionType):
        args = get_args(hint)
        allows_none = type(None) in args
        if val is None:
            if allows_none:
                return None
            raise ValueError(f"Field {field_path!r} cannot be None.")
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            return _coerce_policy_value(val, non_none[0], field_path=field_path)
    if hint is bool:
        if not isinstance(val, bool):
            raise ValueError(
                f"Invalid bool for {field_path!r}: expected bool, got {type(val).__name__}."
            )
        return val
    if hint is int:
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(
                f"Invalid int for {field_path!r}: expected int, got {type(val).__name__}."
            )
        return val
    if hint is float:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(
                f"Invalid float for {field_path!r}: expected number, got {type(val).__name__}."
            )
        try:
            fval = float(val)
        except OverflowError as exc:
            raise ValueError(f"Invalid float for {field_path!r}: value out of range.") from exc
        if not math.isfinite(fval):
            raise ValueError(f"Invalid float for {field_path!r}: must be finite, got {val!r}.")
        return fval
    if hint is str:
        if not isinstance(val, str):
            raise ValueError(
                f"Invalid str for {field_path!r}: expected str, got {type(val).__name__}."
            )
        return val
    if hint is ClientConfig:
        return _dataclass_from_remote_dict(
            ClientConfig, val, reject_fields=_REDACTED_CLIENT_FIELDS, prefix=field_path
        )
    if hint is ContextPolicy:
        return _dataclass_from_remote_dict(ContextPolicy, val, prefix=field_path)
    raise ValueError(f"Unsupported field type {hint!r} for {field_path!r}.")


def _dataclass_from_remote_dict(
    cls: type[Any],
    data: Mapping[str, Any],
    *,
    reject_fields: frozenset[str] = frozenset(),
    prefix: str = "",
) -> Any:
    """Strictly deserialize a remote policy mapping with fail-closed key/type checks."""
    label = prefix or cls.__name__
    if not isinstance(data, Mapping):
        raise ValueError(f"Expected mapping for {label}, got {type(data).__name__}.")
    hints = get_type_hints(cls)
    allowed = {f.name for f in dataclasses.fields(cls)} - reject_fields
    kwargs: dict[str, Any] = {}
    for key, val in data.items():
        fpath = f"{label}.{key}"
        if not isinstance(key, str):
            raise ValueError(f"Invalid non-string key {key!r} in {label}.")
        if key in reject_fields:
            raise ValueError(f"Disallowed field {fpath!r} in remote policy.")
        if key not in allowed:
            raise ValueError(f"Unknown field {fpath!r} in remote policy.")
        kwargs[key] = _coerce_policy_value(val, hints[key], field_path=fpath)
    return cls(**kwargs)


@dataclass(frozen=True)
class WorkerPolicy:
    """Execution guardrails and timeouts for ``run_worker``."""

    max_turns: int = 120  # [VERIFIED] (A100 peak 69, G4 peak 58) — see docs/research/02-live-calibration-and-qwen38-27b.md §10
    turn_budget_notice_window: int = 10  # [VERIFIED] — see docs/research/02-live-calibration-and-qwen38-27b.md §10
    worker_timeout_s: float | None = None  # [VERIFIED] — see docs/research/02-live-calibration-and-qwen38-27b.md §10
    schema_max_retries: int = 5  # [VERIFIED] (lower bound >= 4) — see docs/research/02-live-calibration-and-qwen38-27b.md §10
    loop_window: int = 8  # [VERIFIED] (zero false aborts across 4,000+ turns) — see docs/research/02-live-calibration-and-qwen38-27b.md §10
    loop_warn_count: int = 3  # [VERIFIED] — see docs/research/02-live-calibration-and-qwen38-27b.md §10
    loop_abort_count: int = 4  # [VERIFIED] — see docs/research/02-live-calibration-and-qwen38-27b.md §10
    context_policy: ContextPolicy = field(default_factory=ContextPolicy)
    compaction_preset: str | None = None
    trajectory_flush_each_turn: bool = True  # [VERIFIED] — see docs/research/02-live-calibration-and-qwen38-27b.md §10
    client_config: ClientConfig | None = None

    def to_remote_dict(self) -> dict[str, Any]:
        """Serialize only non-default policy fields, always omitting ``base_url`` and ``api_key``."""
        return _dataclass_to_remote_dict(self)

    @classmethod
    def from_remote_dict(cls, data: Mapping[str, Any]) -> WorkerPolicy:
        """Strictly validate and deserialize a remote ``WorkerPolicy`` mapping."""
        return _dataclass_from_remote_dict(cls, data, prefix="WorkerPolicy")

    def resolved_client_config(self, base_url: str, *, api_key: str | None = None) -> ClientConfig:
        """Return an effective ``ClientConfig`` bound to ``base_url``."""
        norm_arg = _normalize_bearer_key(api_key)
        if self.client_config is not None:
            norm_cfg = _normalize_bearer_key(self.client_config.api_key)
            return dataclasses.replace(
                self.client_config,
                base_url=base_url,
                api_key=norm_arg or norm_cfg or "EMPTY",
            )
        return ClientConfig(
            base_url=base_url,
            api_key=norm_arg or "EMPTY",
        )


@dataclass(frozen=True)
class MetricsSnapshot:
    """Parsed vLLM Prometheus load snapshot."""

    kv_cache_usage: float
    requests_waiting: int
    requests_running: int = 0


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
        if name == METRIC_KV_USAGE:
            if not math.isfinite(value) or value < 0:
                return None
            kv_values.append(value)
        elif name == METRIC_WAITING:
            if not math.isfinite(value) or value < 0:
                return None
            waiting_values.append(value)
        elif name == METRIC_RUNNING:
            if not math.isfinite(value):
                continue
            running_values.append(value)

    if not kv_values and not waiting_values:
        return None

    waiting_sum = sum(waiting_values) if waiting_values else 0.0
    running_sum = sum(running_values) if running_values else 0.0
    if not math.isfinite(waiting_sum) or not math.isfinite(running_sum):
        return None

    return MetricsSnapshot(
        kv_cache_usage=max(kv_values) if kv_values else 0.0,
        requests_waiting=max(0, int(round(waiting_sum))),
        requests_running=max(0, int(round(running_sum))),
    )


def normalize_backend_origin(base_url: str) -> str:
    """Normalize an OpenAI ``base_url`` to the backend root, stripping userinfo and trailing ``/v1``."""
    raw = base_url.strip()
    parts = urlsplit(raw)
    if not parts.scheme or not parts.netloc:
        if "@" in raw:
            authority, _, rest = raw.partition("/")
            if "@" in authority:
                host_part = authority.rsplit("@", 1)[1]
                raw = f"{host_part}/{rest}" if rest else host_part
        stripped = raw.rstrip("/")
        if stripped.endswith("/v1"):
            stripped = stripped[:-3].rstrip("/")
        return stripped
    host = parts.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    port = parts.port
    netloc = f"{host}:{port}" if port is not None else host
    path = parts.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[:-3].rstrip("/")
    return urlunsplit((parts.scheme.lower(), netloc.lower(), path, "", ""))


def resolve_effective_api_key(
    *,
    api_key: str | None = None,
    client: InferenceClient | None = None,
    policy: WorkerPolicy | None = None,
) -> str | None:
    candidates = (
        api_key,
        client.config.api_key if client is not None else None,
        policy.client_config.api_key if (policy is not None and policy.client_config is not None) else None,
    )
    for raw in candidates:
        normalized = _normalize_bearer_key(raw)
        if normalized is not None:
            return normalized
    return None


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


def _canonical_call_key(
    name: str,
    raw_args: Any,
    schema: Mapping[str, Any] | None = None,
) -> tuple[str, str]:
    parsed: Any
    if isinstance(raw_args, str):
        cleaned = strip_code_fence(raw_args)
        if not cleaned:
            return (name, "{}")
        try:
            parsed = parse_json_strict(cleaned)
        except json.JSONDecodeError:
            return (name, cleaned)
    elif isinstance(raw_args, dict):
        parsed = raw_args
    else:
        return (name, str(raw_args).strip())

    if isinstance(parsed, dict) and isinstance(schema, Mapping):
        parsed, _ = normalize_arguments(parsed, schema if isinstance(schema, dict) else dict(schema))
    return (name, json.dumps(parsed, sort_keys=True, ensure_ascii=False, separators=(",", ":")))


def _extract_finish_candidate(raw_args: Any) -> tuple[bool, Any, list[str]]:
    if isinstance(raw_args, str):
        cleaned = strip_code_fence(raw_args)
        if not cleaned:
            return False, None, ["<root>: empty arguments for finish tool"]
        try:
            parsed = parse_json_strict(cleaned)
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
    profile_registry: ProfileRegistry | None = None,
    client: InferenceClient | None = None,
    trajectory_writer: TrajectoryWriter | None = None,
    api_key: str | None = None,
    model: str | None = None,
    hooks: RuntimeHooks | None = None,
    initial_messages: Sequence[dict[str, Any]] | None = None,
) -> WorkerResult:
    """Execute a single model-agnostic, task-agnostic multi-turn worker loop."""
    if json_schema is not None and registry is not None and "finish" in registry._tools:
        raise ValueError("Tool name 'finish' is reserved when json_schema is provided.")
    worker_policy = policy or WorkerPolicy()
    active_hooks = hooks or RuntimeHooks()
    active_client: InferenceClient | None = None
    owns_client = False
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
        trajectory_writer.record(event, flush=worker_policy.trajectory_flush_each_turn)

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

    try:
        with bind_process_tracker(active_hooks.process_tracker) as worker_tracker:
            effective_api_key = resolve_effective_api_key(
                api_key=api_key,
                client=client,
                policy=worker_policy,
            )

            if registry is None:
                active_registry = ToolRegistry(permission_mode=permission_mode)
                roots = allowed_roots if allowed_roots is not None else [target_root]
                register_builtin_tools(
                    active_registry,
                    roots,
                    shell_mode=active_hooks.shell_mode,
                    process_tracker=worker_tracker,
                )
            else:
                active_registry = registry

            owns_client = client is None
            if owns_client:
                client_cfg = worker_policy.resolved_client_config(base_url, api_key=effective_api_key)
                active_client = InferenceClient(client_cfg, registry=profile_registry)
            else:
                active_client = client

            async def _run_loop() -> WorkerResult:
                nonlocal finish_unwrapped, loop_detected, latest_messages
                assert active_client is not None

                preset_spec = active_client.registry.get_preset(preset)
                # Pass-3 Guard #1: fail fast on typos in explicit WorkerPolicy.compaction_preset.
                if worker_policy.compaction_preset is not None:
                    active_client.registry.get_preset(worker_policy.compaction_preset)

                echo_reasoning = bool(preset_spec.echo_reasoning)

                model_info = await active_client.detect_model_info(preferred_model=model)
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
                target_summary_preset = resolved_summary_preset or preset
                summary_spec = active_client.registry.get_preset(target_summary_preset)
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

                watermark_max_tokens = preset_spec.max_tokens
                if max_model_len is not None:
                    usable = max_model_len - ctx_pol.reserve_safety_margin
                    if usable <= 0:
                        raise ValueError(
                            f"max_model_len ({max_model_len}) must exceed "
                            f"reserve_safety_margin ({ctx_pol.reserve_safety_margin})."
                        )
                    min_in = min(usable // 2, max(2048, usable // 4))
                    max_output_cap = max(1, usable - min_in)
                    watermark_max_tokens = min(preset_spec.max_tokens, max_output_cap)
                    capped_summary_reserve = min(summary_output_reserve, max_output_cap)
                    if capped_summary_reserve < summary_output_reserve:
                        summary_output_reserve = capped_summary_reserve
                        summary_override["max_tokens"] = summary_output_reserve
                        existing_thinking = summary_override.get("thinking_token_budget")
                        if isinstance(existing_thinking, int) and not isinstance(existing_thinking, bool):
                            capped_t = min(
                                existing_thinking,
                                max(0, summary_output_reserve - active_client.config.min_body_reserve),
                            )
                            if capped_t < active_client.config.min_thinking_budget:
                                summary_override["thinking_token_budget"] = None
                            else:
                                summary_override["thinking_token_budget"] = capped_t

                context_summary_preset: str | None = None
                current_turn_idx = 0

                async def _summarize_for_compaction(
                    summary_messages: Sequence[dict[str, Any]],
                    max_summary_tokens: int,
                ) -> str:
                    nonlocal context_summary_preset
                    context_summary_preset = target_summary_preset
                    resp = await active_client.chat_with_override(
                        list(summary_messages),
                        preset=target_summary_preset,
                        preset_override=summary_override,
                        tools=None,
                        max_model_len=max_model_len,
                        estimated_prompt_tokens=estimator.estimate_messages(summary_messages),
                        model=effective_model,
                    )
                    summary.compaction_prompt_tokens += resp.prompt_tokens
                    summary.compaction_completion_tokens += resp.completion_tokens
                    summary.compaction_reasoning_tokens += resp.reasoning_tokens
                    compaction_event: dict[str, Any] = {
                        "event": "compaction",
                        "role": role,
                        "operator": operator,
                        "preset": target_summary_preset,
                        "turn": current_turn_idx,
                        "prompt_tokens": resp.prompt_tokens,
                        "completion_tokens": resp.completion_tokens,
                        "reasoning_tokens": resp.reasoning_tokens,
                        "latency_s": resp.latency_s,
                    }
                    _emit_trajectory(compaction_event)
                    await _emit_hook(compaction_event, None)
                    return resp.content

                for turn_idx in range(1, worker_policy.max_turns + 1):
                    current_turn_idx = turn_idx
                    context_edited = False
                    compaction_stage = 0
                    context_summarized = False
                    context_summary_fallback = False
                    context_summary_preset = None
                    request_tools = active_registry.openai_tools()
                    if finish_tool is not None:
                        request_tools.append(finish_tool)
                    tools_for_est = request_tools or None

                    if max_model_len is not None:
                        compaction = await compact_messages_async(
                            messages,
                            max_model_len,
                            watermark_max_tokens,
                            estimator,
                            ctx_pol,
                            summarizer=_summarize_for_compaction,
                            summary_output_reserve=summary_output_reserve,
                            tools=tools_for_est,
                        )
                        messages = compaction.messages
                        latest_messages = messages
                        context_edited = compaction.edited
                        compaction_stage = compaction.stage
                        context_summarized = compaction.summarized
                        context_summary_fallback = compaction.summary_fallback
                        est_before = compaction.est_tokens_before
                        est_prompt_tokens = compaction.est_tokens_after
                        measured_bytes = compaction.bytes_after
                        if context_edited:
                            summary.context_edits_count += 1
                    else:
                        measured_bytes = estimator.measure_bytes(messages, tools=tools_for_est)
                        est_before = estimator.tokens_for_bytes(measured_bytes)
                        est_prompt_tokens = est_before

                    response = await active_client.chat(
                        messages,
                        preset=preset,
                        tools=tools_for_est,
                        max_model_len=max_model_len,
                        estimated_prompt_tokens=est_prompt_tokens,
                        model=effective_model,
                    )

                    if response.prompt_tokens > 0:
                        estimator.calibrate(measured_bytes, response.prompt_tokens)

                    turn_metric = TurnMetrics(
                        reasoning_tokens=response.reasoning_tokens,
                        prompt_tokens=response.prompt_tokens,
                        completion_tokens=response.completion_tokens,
                        budget_saturated=response.budget_saturated,
                        context_edited=context_edited,
                    )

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
                        if turn_metric.budget_saturated:
                            summary.budget_saturation_count += 1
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

                    def _validate_finish_candidate(raw_payload: Any) -> tuple[bool, Any, list[str]]:
                        nonlocal finish_unwrapped
                        assert json_schema is not None
                        candidate, norm_count = unwrap_finish_payload(raw_payload, json_schema)
                        if norm_count > 0:
                            turn_metric.arg_norm_count += norm_count
                            summary.arg_norm_count += norm_count
                        errors = validate_arguments(candidate, json_schema)
                        if not errors:
                            finish_unwrapped = norm_count > 0
                        return (not errors), candidate, errors

                    async def _record_schema_retry(
                        errors: list[str], *, commit_always: bool = False
                    ) -> str:
                        summary.schema_retries += 1
                        turn_metric.schema_retry = True
                        diag = format_retry_diagnostic(errors)
                        exceeded = summary.schema_retries > worker_policy.schema_max_retries
                        if commit_always or exceeded:
                            await _commit_turn({"schema_errors": errors})
                        if exceeded:
                            raise WorkerExecutionError(
                                f"Exceeded schema_max_retries ({worker_policy.schema_max_retries}): {diag}",
                                error_kind="schema_retries_exceeded",
                                summary=summary,
                                messages=copy.deepcopy(messages),
                            )
                        return diag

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

                        ok_finish, candidate, errors = _validate_finish_candidate(response.content)
                        if ok_finish:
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

                        diag = await _record_schema_retry(errors, commit_always=True)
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
                                diag = await _record_schema_retry(wrap_errors)
                                messages.append({"role": "tool", "tool_call_id": call_id, "content": diag})
                                last_tool_msg_idx = len(messages) - 1
                                continue

                            ok_finish, candidate, errors = _validate_finish_candidate(raw_payload)
                            if ok_finish:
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

                            diag = await _record_schema_retry(errors)
                            messages.append({"role": "tool", "tool_call_id": call_id, "content": diag})
                            last_tool_msg_idx = len(messages) - 1
                            continue

                        tool_spec = active_registry._tools.get(name)
                        call_key = _canonical_call_key(
                            name,
                            raw_args,
                            tool_spec.parameters if tool_spec is not None else None,
                        )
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
                            _record_error(summary, err_text)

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
                        assert last_tool_msg_idx is not None
                        messages[last_tool_msg_idx]["content"] += f"\n\n{notice}"

                    await _commit_turn()

                raise WorkerExecutionError(
                    f"Worker exceeded max_turns ({worker_policy.max_turns}).",
                    error_kind="max_turns_exceeded",
                    summary=summary,
                    messages=copy.deepcopy(messages),
                )

            if worker_policy.worker_timeout_s is not None:
                timeout_cm = asyncio.timeout(worker_policy.worker_timeout_s)
                try:
                    async with timeout_cm:
                        res = await _run_loop()
                except TimeoutError as exc:
                    if not timeout_cm.expired():
                        raise
                    raise WorkerExecutionError(
                        f"Worker exceeded worker_timeout_s={worker_policy.worker_timeout_s}s.",
                        error_kind="worker_timeout",
                        summary=summary,
                        messages=copy.deepcopy(latest_messages),
                    ) from exc
            else:
                res = await _run_loop()
            terminal_status = res.status
            return res
    except asyncio.CancelledError:
        terminal_status = "cancelled"
        terminal_error_kind = "cancelled"
        terminal_error_message = "Worker cancelled."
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
        if active_hooks.on_summary is not None:
            try:
                active_hooks.on_summary(summary)
            except Exception:
                pass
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
        try:
            _emit_trajectory(end_event)
        except Exception:
            pass
        if owns_client and active_client is not None:
            try:
                await active_client.aclose()
            except Exception:
                pass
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
