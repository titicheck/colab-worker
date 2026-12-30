"""Async OpenAI-compatible inference client with black-box Preset control and SSE resilience."""

from __future__ import annotations

import asyncio
import gzip
import json
import os
import random
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Sequence

import httpx

from colab_worker.core.schema import parse_json_strict

_RETRYABLE_STATUS_CODES = frozenset({429, 502, 503, 504})
_RESERVED_EXTRA_BODY_KEYS: frozenset[str] = frozenset(
    {
        "model",
        "messages",
        "max_tokens",
        "stream",
        "stream_options",
        "tools",
        "thinking_token_budget",
        "echo_reasoning",
        "temperature",
        "top_p",
        "top_k",
        "presence_penalty",
        "reasoning_effort",
    }
)
DEFAULT_GZIP_COMPRESSLEVEL = 1
DEFAULT_GZIP_MIN_BYTES = 4096
_MAX_MODELS_RESPONSE_BYTES = 2 * 1024 * 1024
_MAX_JSON_RESPONSE_BYTES = 16 * 1024 * 1024
_MAX_ERROR_BODY_BYTES = 64 * 1024


def _normalize_bearer_key(api_key: str | None) -> str | None:
    if api_key is None:
        return None
    stripped = api_key.strip()
    if not stripped or stripped == "EMPTY":
        return None
    return stripped


class ClientHTTPStatusError(RuntimeError):
    """HTTP error returned by the inference server."""

    def __init__(self, status_code: int, message: str, body: str = "") -> None:
        snippet = body.strip()[:512] if body else ""
        detail = f"HTTP {status_code}: {message}" + (f" — {snippet}" if snippet else "")
        super().__init__(detail)
        self.status_code = status_code
        self.body = body


class ClientTimeoutError(RuntimeError):
    """Timeout attributed to one of the four network timeout stages."""

    def __init__(self, stage: str, timeout_s: float) -> None:
        super().__init__(f"Inference request timed out during '{stage}' after {timeout_s:.1f}s")
        self.stage = stage
        self.timeout_s = timeout_s


@dataclass(frozen=True)
class PresetSpec:
    """Declarative inference tier loaded from a Profile's ``presets.json``."""

    name: str
    reasoning_effort: str | None = None
    thinking_token_budget: int | None = None
    max_tokens: int = 4096
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    presence_penalty: float | None = None
    echo_reasoning: bool = False
    extra_body: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        collisions = sorted(_RESERVED_EXTRA_BODY_KEYS.intersection(self.extra_body))
        if collisions:
            raise ValueError(
                f"PresetSpec {self.name!r} extra_body contains reserved key(s): "
                f"{', '.join(collisions)}"
            )

    @classmethod
    def from_dict(cls, name: str, data: dict[str, Any]) -> PresetSpec:
        known = {
            "reasoning_effort",
            "thinking_token_budget",
            "max_tokens",
            "temperature",
            "top_p",
            "top_k",
            "presence_penalty",
            "echo_reasoning",
            "extra_body",
        }
        extra = dict(data.get("extra_body") or {})
        for key, val in data.items():
            if key not in known and not key.startswith("_"):
                extra[key] = val
        return cls(
            name=name,
            reasoning_effort=data.get("reasoning_effort"),
            thinking_token_budget=data.get("thinking_token_budget"),
            max_tokens=int(data.get("max_tokens", 4096)),
            temperature=data.get("temperature"),
            top_p=data.get("top_p"),
            top_k=data.get("top_k"),
            presence_penalty=data.get("presence_penalty"),
            echo_reasoning=bool(data.get("echo_reasoning", False)),
            extra_body=extra,
        )

    def with_override(self, override: dict[str, Any]) -> PresetSpec:
        data = asdict(self)
        data.update(override)
        data.pop("name", None)
        return PresetSpec.from_dict(self.name, data)


def _resolve_bundled_dir(rel: str) -> Path | None:
    """Resolve ``rel`` from wheel-bundled ``_bundled/`` first, then editable repo root."""
    pkg_root = Path(__file__).resolve().parents[1]
    bundled = pkg_root / "_bundled" / rel
    if bundled.is_dir():
        return bundled
    parents = Path(__file__).resolve().parents
    if len(parents) >= 4 and (parents[3] / "pyproject.toml").is_file():
        candidate = parents[3] / rel
        if candidate.is_dir():
            return candidate
    return None


def _default_profiles_dir() -> Path | None:
    env_dir = os.environ.get("COLAB_WORKER_PROFILES_DIR")
    if env_dir:
        candidate = Path(env_dir)
        return candidate if candidate.is_dir() else None
    return _resolve_bundled_dir("profiles")


class ProfileRegistry:
    """Registry loading declarative ``presets.json`` files with zero hardcoded model presets."""

    def __init__(self, profiles_dir: str | Path | None = None, *, auto_discover: bool = True) -> None:
        self._presets: dict[str, PresetSpec] = {}
        self._compaction_presets: dict[str, str] = {}
        if profiles_dir is not None:
            self.load_directory(profiles_dir)
        elif auto_discover:
            discovered = _default_profiles_dir()
            if discovered is not None:
                self.load_directory(discovered)

    def register_preset(self, spec: PresetSpec, *, compaction_preset: str | None = None) -> None:
        self._presets[spec.name] = spec
        if isinstance(compaction_preset, str) and compaction_preset.strip():
            self._compaction_presets[spec.name] = compaction_preset.strip()
        else:
            self._compaction_presets.pop(spec.name, None)

    def load_presets_file(self, path: str | Path) -> int:
        file_path = Path(path)
        raw = parse_json_strict(file_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return 0
        raw_compaction = raw.get("compaction_preset")
        compaction_preset = raw_compaction.strip() if isinstance(raw_compaction, str) else ""
        entries = raw.get("presets") if isinstance(raw.get("presets"), dict) else raw
        loaded = 0
        for name, cfg in entries.items():
            if not isinstance(name, str) or name.startswith("_") or not isinstance(cfg, dict):
                continue
            self._presets[name] = PresetSpec.from_dict(name, cfg)
            if compaction_preset:
                self._compaction_presets[name] = compaction_preset
            else:
                self._compaction_presets.pop(name, None)
            loaded += 1
        return loaded

    def get_compaction_preset(self, name: str) -> str | None:
        target = self._compaction_presets.get(name)
        if target and target in self._presets:
            return target
        return None

    def load_directory(self, directory: str | Path) -> int:
        root = Path(directory)
        if not root.is_dir():
            return 0
        loaded = 0
        for presets_file in sorted(root.glob("*/presets.json")):
            loaded += self.load_presets_file(presets_file)
        return loaded

    def get_preset(self, name: str) -> PresetSpec:
        if name not in self._presets:
            available = ", ".join(sorted(self._presets)) or "<none>"
            raise KeyError(f"Unknown Preset {name!r}. Registered Presets: {available}")
        return self._presets[name]

    def list_presets(self) -> list[str]:
        return sorted(self._presets)


def _strip_inline_comment(value: str) -> str:
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(value):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_double:
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            continue
        if ch == '"' and not in_single:
            in_double = not in_double
            continue
        if ch == "#" and not in_single and not in_double:
            if idx == 0 or value[idx - 1].isspace():
                return value[:idx].rstrip()
    return value.strip()


def parse_env_file(path: str | Path) -> dict[str, str]:
    """Parse a declarative shell ``.env`` Profile file without executing shell code."""
    values: dict[str, str] = {}
    for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, raw_val = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        val = _strip_inline_comment(raw_val.strip())
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            quote = val[0]
            val = val[1:-1]
            if quote == '"':
                val = re.sub(r'\\([\\"$`])', r"\1", val)
        values[key] = val
    return values


@dataclass(frozen=True)
class ClientConfig:
    """Network, streaming, retry, and budget-clamping configuration."""

    base_url: str = "http://127.0.0.1:8000/v1"
    api_key: str = "EMPTY"
    stream: bool = True  # [VERIFIED] — see docs/research/02-live-calibration-and-qwen38-27b.md §2
    connect_timeout_s: float = 15.0  # [VERIFIED] — see docs/research/02-live-calibration-and-qwen38-27b.md §10
    first_token_timeout_s: float = 600.0  # [VERIFIED] — see docs/research/02-live-calibration-and-qwen38-27b.md §2
    stream_idle_timeout_s: float = 600.0  # [VERIFIED] — see docs/research/02-live-calibration-and-qwen38-27b.md §2
    request_timeout_s: float = 1800.0  # [VERIFIED] — see docs/research/02-live-calibration-and-qwen38-27b.md §2
    transport_max_retries: int = 3  # [VERIFIED] — see docs/research/02-live-calibration-and-qwen38-27b.md §10
    retry_base_delay_s: float = 2.0  # [VERIFIED] — see docs/research/02-live-calibration-and-qwen38-27b.md §10
    min_thinking_budget: int = 1024  # [VERIFIED] vLLM ThinkingTokenBudgetLogitsProcessor floor
    min_body_reserve: int = 512
    safety_margin_tokens: int = 2048  # [VERIFIED] — see docs/research/02-live-calibration-and-qwen38-27b.md §10
    compress_requests: bool = False


@dataclass(frozen=True)
class ModelInfo:
    """Runtime model metadata discovered from ``GET /v1/models``."""

    model_id: str
    max_model_len: int | None = None


@dataclass(frozen=True)
class ChatResponse:
    """Normalized inference response returned by ``InferenceClient``."""

    content: str
    reasoning: str
    tool_calls: list[dict[str, Any]]
    finish_reason: str | None
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    budget_effective: int | None
    budget_saturated: bool
    latency_s: float


def clamp_budgets(
    requested_max_tokens: int,
    requested_budget: int | None,
    max_model_len: int | None,
    estimated_prompt_tokens: int = 0,
    *,
    min_thinking_budget: int = 1024,
    min_body_reserve: int = 512,
    safety_margin_tokens: int = 2048,
) -> tuple[int, int | None, bool]:
    """Clamp ``max_tokens`` and ``thinking_token_budget`` to remaining context capacity.

    Omits ``thinking_token_budget`` (returns ``None``) if clamping pushes it below
    ``min_thinking_budget``.
    """
    clamped = False
    effective_max_tokens = requested_max_tokens

    if max_model_len is not None:
        available = max(1, max_model_len - estimated_prompt_tokens - safety_margin_tokens)
        if available < effective_max_tokens:
            effective_max_tokens = available
            clamped = True

    if requested_budget is None:
        return effective_max_tokens, None, clamped

    max_allowed_budget = effective_max_tokens - min_body_reserve
    candidate = min(requested_budget, max_allowed_budget)
    if candidate < min_thinking_budget:
        return effective_max_tokens, None, True
    if candidate < requested_budget:
        clamped = True
    return effective_max_tokens, candidate, clamped


def _extract_reasoning(obj: dict[str, Any]) -> str:
    """Prefer vLLM ``reasoning`` field, falling back to ``reasoning_content``."""
    primary = obj.get("reasoning")
    if isinstance(primary, str) and primary:
        return primary
    fallback = obj.get("reasoning_content")
    if isinstance(fallback, str) and fallback:
        return fallback
    return ""


def _as_nonbool_int(val: Any, default: int = 0) -> int:
    if isinstance(val, bool) or val is None:
        return default
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        stripped = val.strip()
        if not stripped:
            return default
        try:
            return int(stripped)
        except ValueError:
            return default
    return default


def _extract_reasoning_tokens(usage: dict[str, Any]) -> int:
    details = usage.get("completion_tokens_details")
    if isinstance(details, dict) and details.get("reasoning_tokens") is not None:
        parsed = _as_nonbool_int(details.get("reasoning_tokens"), -1)
        if parsed >= 0:
            return parsed
    if usage.get("reasoning_tokens") is not None:
        return max(0, _as_nonbool_int(usage.get("reasoning_tokens"), 0))
    return 0


def _merge_tool_call_delta(
    acc: dict[int, dict[str, Any]],
    deltas: Sequence[dict[str, Any]],
    slot_map: dict[int, int] | None = None,
) -> None:
    if slot_map is None:
        slot_map = {}
    for item in deltas:
        if not isinstance(item, dict):
            continue
        raw_idx = _as_nonbool_int(item.get("index"), default=0)
        slot = slot_map.get(raw_idx, raw_idx)
        raw_id = item.get("id")
        delta_id = raw_id if isinstance(raw_id, str) and raw_id else ""
        existing = acc.get(slot)
        if existing is not None and delta_id:
            existing_id = existing.get("id") or ""
            if existing_id and existing_id != delta_id:
                matched_slot = next(
                    (s for s, entry in acc.items() if entry.get("id") == delta_id),
                    None,
                )
                slot = matched_slot if matched_slot is not None else (max(acc) + 1)
        slot_map[raw_idx] = slot
        entry = acc.setdefault(
            slot,
            {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
        )
        if delta_id:
            entry["id"] = delta_id
        if isinstance(item.get("type"), str) and item["type"]:
            entry["type"] = item["type"]
        fn = item.get("function")
        if isinstance(fn, dict):
            if isinstance(fn.get("name"), str) and fn["name"]:
                entry["function"]["name"] += fn["name"]
            if isinstance(fn.get("arguments"), str) and fn["arguments"]:
                entry["function"]["arguments"] += fn["arguments"]


def _build_chat_response(
    *,
    content: str,
    reasoning: str,
    tool_calls: list[dict[str, Any]],
    finish_reason: str | None,
    usage: dict[str, Any],
    budget_effective: int | None,
    latency_s: float,
) -> ChatResponse:
    prompt_tokens = max(0, _as_nonbool_int(usage.get("prompt_tokens"), 0))
    completion_tokens = max(0, _as_nonbool_int(usage.get("completion_tokens"), 0))
    reasoning_tokens = _extract_reasoning_tokens(usage)
    # vLLM ThinkingTokenBudgetLogitsProcessor stops at budget - {0, 1, 2} [VERIFIED]
    # — see docs/research/02-live-calibration-and-qwen38-27b.md §9.3 (A4).
    budget_saturated = (budget_effective is not None) and (
        reasoning_tokens >= (budget_effective if budget_effective <= 2 else budget_effective - 2)
    )
    return ChatResponse(
        content=content,
        reasoning=reasoning,
        tool_calls=tool_calls,
        finish_reason=finish_reason,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        reasoning_tokens=reasoning_tokens,
        budget_effective=budget_effective,
        budget_saturated=budget_saturated,
        latency_s=latency_s,
    )


class InferenceClient:
    """Async HTTP client for OpenAI-compatible ``/v1`` inference servers."""

    def __init__(
        self,
        config: ClientConfig | None = None,
        *,
        registry: ProfileRegistry | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep_fn: Callable[[float], Awaitable[Any]] | None = None,
        jitter_fn: Callable[[float], float] | None = None,
    ) -> None:
        self.config = config or ClientConfig()
        self.registry = registry if registry is not None else ProfileRegistry()
        self._sleep_fn = sleep_fn or asyncio.sleep
        self._jitter_fn = jitter_fn or (lambda delay: random.uniform(0.0, delay * 0.25))
        self._model_info_cache: dict[str, ModelInfo] = {}
        self._default_model_id: str | None = None

        norm_key = _normalize_bearer_key(self.config.api_key)
        headers = {"Authorization": f"Bearer {norm_key}"} if norm_key else {}
        read_floor = max(
            self.config.first_token_timeout_s,
            self.config.stream_idle_timeout_s,
            self.config.request_timeout_s,
        )
        timeout = httpx.Timeout(
            connect=self.config.connect_timeout_s,
            read=read_floor,
            write=self.config.connect_timeout_s,
            pool=self.config.connect_timeout_s,
        )
        # Retain trust_env=True intentionally for client-side remote proxy compatibility
        # (unlike loopback ops/tunnel.py which uses trust_env=False).
        self._client = httpx.AsyncClient(
            base_url=self.config.base_url.rstrip("/"),
            headers=headers,
            timeout=timeout,
            transport=transport,
        )

    async def __aenter__(self) -> InferenceClient:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    def _normalize_httpx_timeout(self, exc: httpx.TimeoutException) -> ClientTimeoutError:
        if isinstance(exc, (httpx.ConnectTimeout, httpx.PoolTimeout, httpx.WriteTimeout)):
            return ClientTimeoutError("connect", self.config.connect_timeout_s)
        if isinstance(exc, httpx.ReadTimeout):
            return ClientTimeoutError("first_token", self.config.first_token_timeout_s)
        return ClientTimeoutError("request", self.config.request_timeout_s)

    @staticmethod
    def _decode_json_dict(raw: str | bytes, *, context: str) -> dict[str, Any]:
        try:
            data = parse_json_strict(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Invalid JSON payload from {context}: {exc}") from exc
        if not isinstance(data, dict):
            raise RuntimeError(
                f"Expected JSON object from {context}, got {type(data).__name__}."
            )
        return data

    async def detect_model_info(self, *, preferred_model: str | None = None) -> ModelInfo:
        """Query ``GET /v1/models`` to discover ``model_id`` and ``max_model_len``."""
        started_at = time.monotonic()
        stream_ctx = self._client.stream("GET", "/models")
        try:
            async with asyncio.timeout(self.config.first_token_timeout_s):
                resp = await stream_ctx.__aenter__()
        except httpx.TimeoutException as exc:
            raise self._normalize_httpx_timeout(exc) from exc
        except TimeoutError as exc:
            raise ClientTimeoutError("first_token", self.config.first_token_timeout_s) from exc

        try:
            if resp.status_code >= 400:
                err_body = await self._read_response_body_bounded(
                    resp,
                    started_at=started_at,
                    max_bytes=_MAX_ERROR_BODY_BYTES,
                )
                raise ClientHTTPStatusError(
                    resp.status_code,
                    resp.reason_phrase or "Error",
                    err_body.decode("utf-8", errors="replace"),
                )
            raw_body = await self._read_response_body_bounded(
                resp,
                started_at=started_at,
                max_bytes=_MAX_MODELS_RESPONSE_BYTES,
                raise_on_overflow=True,
                context="/v1/models",
            )
        finally:
            await stream_ctx.__aexit__(None, None, None)

        data = self._decode_json_dict(raw_body, context="/v1/models")
        models = data.get("data")
        if not isinstance(models, list) or not models:
            raise RuntimeError("No models returned by /v1/models")

        first_valid_id: str | None = None
        for candidate in models:
            if not isinstance(candidate, dict):
                continue
            raw_id = candidate.get("id")
            cand_id = raw_id.strip() if isinstance(raw_id, str) else ""
            if not cand_id:
                continue
            raw_max_len = candidate.get("max_model_len")
            max_model_len = (
                raw_max_len
                if isinstance(raw_max_len, int)
                and not isinstance(raw_max_len, bool)
                and raw_max_len > 0
                else None
            )
            self._model_info_cache[cand_id] = ModelInfo(
                model_id=cand_id,
                max_model_len=max_model_len,
            )
            if first_valid_id is None:
                first_valid_id = cand_id

        if first_valid_id is not None:
            self._default_model_id = first_valid_id

        if preferred_model is not None:
            cached = self._model_info_cache.get(preferred_model)
            if cached is not None:
                return cached
            return ModelInfo(model_id=preferred_model, max_model_len=None)

        if first_valid_id is None:
            raise RuntimeError("No valid model entries returned by /v1/models")
        return self._model_info_cache[first_valid_id]

    async def chat(
        self,
        messages: Sequence[dict[str, Any]],
        preset: str,
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        max_model_len: int | None = None,
        estimated_prompt_tokens: int = 0,
        model: str | None = None,
        on_rate_limit: Callable[[], None] | None = None,
    ) -> ChatResponse:
        """Production black-box inference call accepting only a named ``Preset``."""
        spec = self.registry.get_preset(preset)
        return await self._dispatch(
            messages=messages,
            spec=spec,
            tools=tools,
            max_model_len=max_model_len,
            estimated_prompt_tokens=estimated_prompt_tokens,
            model=model,
            on_rate_limit=on_rate_limit,
        )

    async def chat_with_override(
        self,
        messages: Sequence[dict[str, Any]],
        preset: str,
        *,
        preset_override: dict[str, Any] | None = None,
        tools: Sequence[dict[str, Any]] | None = None,
        max_model_len: int | None = None,
        estimated_prompt_tokens: int = 0,
        model: str | None = None,
        on_rate_limit: Callable[[], None] | None = None,
    ) -> ChatResponse:
        """Internal/benchmark-only inference call allowing raw Preset overrides."""
        spec = self.registry.get_preset(preset)
        if preset_override:
            spec = spec.with_override(preset_override)
        return await self._dispatch(
            messages=messages,
            spec=spec,
            tools=tools,
            max_model_len=max_model_len,
            estimated_prompt_tokens=estimated_prompt_tokens,
            model=model,
            on_rate_limit=on_rate_limit,
        )

    async def _dispatch(
        self,
        *,
        messages: Sequence[dict[str, Any]],
        spec: PresetSpec,
        tools: Sequence[dict[str, Any]] | None,
        max_model_len: int | None,
        estimated_prompt_tokens: int,
        model: str | None,
        on_rate_limit: Callable[[], None] | None = None,
    ) -> ChatResponse:
        effective_max_len = max_model_len
        if effective_max_len is None and model is not None:
            cached = self._model_info_cache.get(model)
            if cached is not None:
                effective_max_len = cached.max_model_len
        elif effective_max_len is None and model is None and self._default_model_id is not None:
            cached = self._model_info_cache.get(self._default_model_id)
            if cached is not None:
                effective_max_len = cached.max_model_len

        model_id = model
        if model_id is None:
            if self._default_model_id is not None:
                model_id = self._default_model_id
            else:
                info = await self.detect_model_info()
                model_id = info.model_id
                if effective_max_len is None:
                    effective_max_len = info.max_model_len
        elif (
            effective_max_len is None
            and self._default_model_id is None
            and estimated_prompt_tokens > 0
        ):
            try:
                info = await self.detect_model_info(preferred_model=model_id)
                effective_max_len = info.max_model_len
            except Exception:
                pass

        effective_max_tokens, effective_budget, _ = clamp_budgets(
            spec.max_tokens,
            spec.thinking_token_budget,
            effective_max_len,
            estimated_prompt_tokens,
            min_thinking_budget=self.config.min_thinking_budget,
            min_body_reserve=self.config.min_body_reserve,
            safety_margin_tokens=self.config.safety_margin_tokens,
        )

        payload: dict[str, Any] = {
            k: v for k, v in spec.extra_body.items() if k not in _RESERVED_EXTRA_BODY_KEYS
        }
        if spec.temperature is not None:
            payload["temperature"] = spec.temperature
        if spec.top_p is not None:
            payload["top_p"] = spec.top_p
        if spec.top_k is not None:
            payload["top_k"] = spec.top_k
        if spec.presence_penalty is not None:
            payload["presence_penalty"] = spec.presence_penalty
        if spec.reasoning_effort is not None:
            payload["reasoning_effort"] = spec.reasoning_effort
        payload["model"] = model_id
        payload["messages"] = list(messages)
        payload["max_tokens"] = effective_max_tokens
        payload["stream"] = self.config.stream
        if self.config.stream:
            payload["stream_options"] = {"include_usage": True}
        if tools:
            payload["tools"] = list(tools)
        # Never forward an invalid (< min_thinking_budget) thinking budget.
        if effective_budget is not None:
            payload["thinking_token_budget"] = effective_budget

        started = time.monotonic()
        max_retries = max(0, self.config.transport_max_retries)
        body, headers = self._encode_request_body(payload)
        is_stream = bool(payload.get("stream"))

        for attempt in range(max_retries + 1):
            try:
                parsed = await self._execute_attempt(body, headers, is_stream=is_stream)
                return _build_chat_response(
                    content=parsed["content"],
                    reasoning=parsed["reasoning"],
                    tool_calls=parsed["tool_calls"],
                    finish_reason=parsed["finish_reason"],
                    usage=parsed["usage"],
                    budget_effective=effective_budget,
                    latency_s=time.monotonic() - started,
                )
            except ClientHTTPStatusError as exc:
                if exc.status_code == 429 and on_rate_limit is not None:
                    on_rate_limit()
                if exc.status_code not in _RETRYABLE_STATUS_CODES or attempt >= max_retries:
                    raise
                delay = self.config.retry_base_delay_s * (2**attempt)
                await self._sleep_fn(delay + self._jitter_fn(delay))
            except httpx.TransportError as exc:
                if attempt >= max_retries:
                    if isinstance(exc, httpx.TimeoutException):
                        raise self._normalize_httpx_timeout(exc) from exc
                    raise
                delay = self.config.retry_base_delay_s * (2**attempt)
                await self._sleep_fn(delay + self._jitter_fn(delay))

        raise RuntimeError("Unreachable retry loop exit")

    async def _execute_attempt(
        self,
        body: bytes,
        headers: dict[str, str],
        *,
        is_stream: bool,
    ) -> dict[str, Any]:
        try:
            async with asyncio.timeout(self.config.request_timeout_s):
                if is_stream:
                    return await self._post_stream(body, headers)
                return await self._post_json(body, headers)
        except TimeoutError as exc:
            raise ClientTimeoutError("request", self.config.request_timeout_s) from exc

    def _encode_request_body(self, payload: dict[str, Any]) -> tuple[bytes, dict[str, str]]:
        raw_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if self.config.compress_requests and len(raw_body) > DEFAULT_GZIP_MIN_BYTES:
            compressed = gzip.compress(raw_body, compresslevel=DEFAULT_GZIP_COMPRESSLEVEL)
            return compressed, {"Content-Type": "application/json", "Content-Encoding": "gzip"}
        return raw_body, {"Content-Type": "application/json"}

    async def _post_json(self, body: bytes, headers: dict[str, str]) -> dict[str, Any]:
        started_at = time.monotonic()
        stream_ctx = self._client.stream("POST", "/chat/completions", content=body, headers=headers)
        try:
            async with asyncio.timeout(self.config.first_token_timeout_s):
                resp = await stream_ctx.__aenter__()
        except TimeoutError as exc:
            raise ClientTimeoutError("first_token", self.config.first_token_timeout_s) from exc

        try:
            if resp.status_code >= 400:
                err_body = await self._read_response_body_bounded(
                    resp,
                    started_at=started_at,
                    max_bytes=_MAX_ERROR_BODY_BYTES,
                )
                raise ClientHTTPStatusError(
                    resp.status_code,
                    resp.reason_phrase or "Error",
                    err_body.decode("utf-8", errors="replace"),
                )
            content_type = resp.headers.get("content-type", "").lower()
            if "application/json" not in content_type:
                raise RuntimeError(
                    f"Unexpected Content-Type {content_type!r} for non-streaming /chat/completions response."
                )
            raw_body = await self._read_response_body_bounded(
                resp,
                started_at=started_at,
                max_bytes=_MAX_JSON_RESPONSE_BYTES,
                raise_on_overflow=True,
                context="/chat/completions",
            )
            return self._parse_non_stream(
                self._decode_json_dict(raw_body, context="/chat/completions")
            )
        finally:
            await stream_ctx.__aexit__(None, None, None)

    async def _read_response_body_bounded(
        self,
        resp: httpx.Response,
        *,
        started_at: float,
        max_bytes: int | None,
        raise_on_overflow: bool = False,
        context: str = "response",
    ) -> bytes:
        remaining = self.config.first_token_timeout_s - (time.monotonic() - started_at)
        if remaining <= 0:
            raise ClientTimeoutError("first_token", self.config.first_token_timeout_s)
        buf = bytearray()
        try:
            async with asyncio.timeout(remaining):
                async for chunk in resp.aiter_bytes():
                    if not chunk:
                        continue
                    if max_bytes is not None:
                        need = max_bytes - len(buf)
                        if raise_on_overflow and len(chunk) > need:
                            raise RuntimeError(
                                f"Response body from {context} exceeded {max_bytes} bytes."
                            )
                        if need <= 0:
                            break
                        buf.extend(chunk[:need])
                        if not raise_on_overflow and len(buf) >= max_bytes:
                            break
                    else:
                        buf.extend(chunk)
        except (TimeoutError, httpx.TimeoutException) as exc:
            raise ClientTimeoutError("first_token", self.config.first_token_timeout_s) from exc
        return bytes(buf)

    async def _post_stream(self, body: bytes, headers: dict[str, str]) -> dict[str, Any]:
        started_at = time.monotonic()
        stream_ctx = self._client.stream("POST", "/chat/completions", content=body, headers=headers)
        try:
            async with asyncio.timeout(self.config.first_token_timeout_s):
                resp = await stream_ctx.__aenter__()
        except TimeoutError as exc:
            raise ClientTimeoutError("first_token", self.config.first_token_timeout_s) from exc

        try:
            if resp.status_code >= 400:
                raw_body = await self._read_response_body_bounded(
                    resp,
                    started_at=started_at,
                    max_bytes=64 * 1024,
                )
                raise ClientHTTPStatusError(
                    resp.status_code,
                    resp.reason_phrase or "Error",
                    raw_body.decode("utf-8", errors="replace"),
                )

            content_type = resp.headers.get("content-type", "").lower()
            if "application/json" in content_type and "text/event-stream" not in content_type:
                raw_body = await self._read_response_body_bounded(
                    resp,
                    started_at=started_at,
                    max_bytes=_MAX_JSON_RESPONSE_BYTES,
                    raise_on_overflow=True,
                    context="/chat/completions",
                )
                return self._parse_non_stream(
                    self._decode_json_dict(raw_body, context="/chat/completions")
                )
            if "text/event-stream" not in content_type:
                raw_body = await self._read_response_body_bounded(
                    resp,
                    started_at=started_at,
                    max_bytes=4 * 1024,
                )
                snippet = raw_body[:256].decode("utf-8", errors="replace")
                raise RuntimeError(
                    f"Unexpected Content-Type {content_type!r} for streaming /chat/completions response: {snippet}"
                )

            return await self._consume_sse(resp, first_token_started_at=started_at)
        finally:
            await stream_ctx.__aexit__(None, None, None)

    async def _consume_sse(
        self,
        resp: httpx.Response,
        *,
        first_token_started_at: float | None = None,
    ) -> dict[str, Any]:
        cap = _MAX_JSON_RESPONSE_BYTES
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_acc: dict[int, dict[str, Any]] = {}
        tool_slot_map: dict[int, int] = {}
        finish_reason: str | None = None
        usage: dict[str, Any] = {}
        saw_done = False
        line_buf = bytearray()
        total_delta_bytes = 0

        byte_iter = resp.aiter_bytes().__aiter__()
        saw_first = False
        last_data_at = (
            first_token_started_at if first_token_started_at is not None else time.monotonic()
        )

        def _add_delta_bytes(text: str) -> None:
            nonlocal total_delta_bytes
            total_delta_bytes += len(text.encode("utf-8"))
            if total_delta_bytes > cap:
                raise RuntimeError(f"Response body from SSE stream exceeded {cap} bytes.")

        def _process_sse_line(raw_line: bytes) -> None:
            nonlocal finish_reason, last_data_at, saw_done, saw_first, usage
            if raw_line.endswith(b"\r"):
                raw_line = raw_line[:-1]
            line = raw_line.decode("utf-8", errors="replace")
            if not line.startswith("data:"):
                return

            last_data_at = time.monotonic()
            saw_first = True
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                saw_done = True
                return

            chunk = self._decode_json_dict(data_str, context="SSE stream chunk")
            if chunk.get("error") is not None:
                raise RuntimeError(f"Inference stream error: {chunk['error']}")
            raw_usage = chunk.get("usage")
            if isinstance(raw_usage, dict) and any(v is not None for v in raw_usage.values()):
                usage = raw_usage

            choices = chunk.get("choices")
            if not isinstance(choices, list) or not choices:
                return
            choice = choices[0]
            if not isinstance(choice, dict):
                return
            raw_fr = choice.get("finish_reason")
            if isinstance(raw_fr, str) and raw_fr.strip():
                finish_reason = raw_fr.strip()
            delta = choice.get("delta")
            if not isinstance(delta, dict):
                return

            delta_content = delta.get("content")
            if isinstance(delta_content, str) and delta_content:
                _add_delta_bytes(delta_content)
                content_parts.append(delta_content)
            delta_reasoning = _extract_reasoning(delta)
            if delta_reasoning:
                _add_delta_bytes(delta_reasoning)
                reasoning_parts.append(delta_reasoning)
            delta_tool_calls = delta.get("tool_calls")
            if isinstance(delta_tool_calls, list):
                for item in delta_tool_calls:
                    if not isinstance(item, dict):
                        continue
                    fn = item.get("function")
                    if isinstance(fn, dict):
                        fn_name = fn.get("name")
                        if isinstance(fn_name, str) and fn_name:
                            _add_delta_bytes(fn_name)
                        fn_args = fn.get("arguments")
                        if isinstance(fn_args, str) and fn_args:
                            _add_delta_bytes(fn_args)
                _merge_tool_call_delta(tool_acc, delta_tool_calls, tool_slot_map)

        while not saw_done:
            stage = "stream_idle" if saw_first else "first_token"
            limit = self.config.stream_idle_timeout_s if saw_first else self.config.first_token_timeout_s
            remaining = limit - (time.monotonic() - last_data_at)
            if remaining <= 0:
                raise ClientTimeoutError(stage, limit)
            try:
                async with asyncio.timeout(remaining):
                    raw_chunk = await byte_iter.__anext__()
            except StopAsyncIteration:
                if line_buf:
                    _process_sse_line(bytes(line_buf))
                    line_buf.clear()
                break
            except (TimeoutError, httpx.TimeoutException) as exc:
                raise ClientTimeoutError(stage, limit) from exc

            if not raw_chunk:
                continue
            pos = 0
            chunk_len = len(raw_chunk)
            while pos < chunk_len:
                nl = raw_chunk.find(b"\n", pos)
                seg_end = chunk_len if nl == -1 else nl
                seg_len = seg_end - pos
                if len(line_buf) + seg_len > cap:
                    raise RuntimeError(f"Response body from SSE stream exceeded {cap} bytes.")
                if nl == -1:
                    line_buf.extend(raw_chunk[pos:seg_end])
                    break
                if line_buf:
                    line_buf.extend(raw_chunk[pos:seg_end])
                    raw_line = bytes(line_buf)
                    line_buf.clear()
                else:
                    raw_line = raw_chunk[pos:seg_end]
                _process_sse_line(raw_line)
                if saw_done:
                    break
                pos = nl + 1

        if not saw_done and finish_reason is None:
            raise RuntimeError("SSE stream truncated: EOF reached without [DONE] or finish_reason.")

        return {
            "content": "".join(content_parts),
            "reasoning": "".join(reasoning_parts),
            "tool_calls": [tool_acc[k] for k in sorted(tool_acc)],
            "finish_reason": finish_reason,
            "usage": usage,
        }

    @staticmethod
    def _parse_non_stream(data: dict[str, Any]) -> dict[str, Any]:
        if data.get("error") is not None:
            raise RuntimeError(f"Inference response error: {data['error']}")
        raw_choices = data.get("choices")
        if raw_choices is None:
            choices: list[Any] = []
        elif isinstance(raw_choices, list):
            choices = raw_choices
        else:
            raise RuntimeError(
                f"Invalid 'choices' field in inference response: expected list, got {type(raw_choices).__name__}."
            )
        choice: dict[str, Any] = {}
        if choices:
            if not isinstance(choices[0], dict):
                raise RuntimeError(
                    f"Invalid choice entry in inference response: expected dict, got {type(choices[0]).__name__}."
                )
            choice = choices[0]
        raw_message = choice.get("message")
        if raw_message is None:
            message: dict[str, Any] = {}
        elif isinstance(raw_message, dict):
            message = raw_message
        else:
            raise RuntimeError(
                f"Invalid 'message' field in inference response: expected dict, got {type(raw_message).__name__}."
            )
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        raw_tc = message.get("tool_calls")
        tool_calls = list(raw_tc) if isinstance(raw_tc, list) else []
        return {
            "content": str(message.get("content") or ""),
            "reasoning": _extract_reasoning(message),
            "tool_calls": tool_calls,
            "finish_reason": choice.get("finish_reason"),
            "usage": usage,
        }
