"""Async OpenAI-compatible inference client with black-box Preset control and SSE resilience."""

from __future__ import annotations

import asyncio
import gzip
import json
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Sequence

import httpx

_RETRYABLE_STATUS_CODES = frozenset({429, 502, 503, 504})
DEFAULT_GZIP_COMPRESSLEVEL = 1
DEFAULT_GZIP_MIN_BYTES = 4096


class ClientHTTPStatusError(RuntimeError):
    """HTTP error returned by the inference server."""

    def __init__(self, status_code: int, message: str, body: str = "") -> None:
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code
        self.body = body


class ClientTimeoutError(TimeoutError):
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
        data = {
            "reasoning_effort": self.reasoning_effort,
            "thinking_token_budget": self.thinking_token_budget,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "presence_penalty": self.presence_penalty,
            "echo_reasoning": self.echo_reasoning,
            "extra_body": dict(self.extra_body),
        }
        data.update(override)
        return PresetSpec.from_dict(self.name, data)


def _default_profiles_dir() -> Path | None:
    env_dir = os.environ.get("COLAB_WORKER_PROFILES_DIR")
    if env_dir:
        candidate = Path(env_dir)
        return candidate if candidate.is_dir() else None
    repo_root = Path(__file__).resolve().parents[3]
    candidate = repo_root / "profiles"
    return candidate if candidate.is_dir() else None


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

    def load_presets_file(self, path: str | Path) -> int:
        file_path = Path(path)
        raw = json.loads(file_path.read_text(encoding="utf-8"))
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
            val = val[1:-1]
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
    raw: dict[str, Any] = field(default_factory=dict)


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
    budget_requested: int | None
    budget_effective: int | None
    budget_clamped: bool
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


def _extract_reasoning_tokens(usage: dict[str, Any]) -> int:
    details = usage.get("completion_tokens_details")
    if isinstance(details, dict) and isinstance(details.get("reasoning_tokens"), int):
        return details["reasoning_tokens"]
    if isinstance(usage.get("reasoning_tokens"), int):
        return usage["reasoning_tokens"]
    return 0


def _merge_tool_call_delta(acc: dict[int, dict[str, Any]], deltas: Sequence[dict[str, Any]]) -> None:
    for item in deltas:
        if not isinstance(item, dict):
            continue
        idx = int(item.get("index", 0))
        entry = acc.setdefault(
            idx,
            {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
        )
        if isinstance(item.get("id"), str) and item["id"]:
            entry["id"] = item["id"]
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
    budget_requested: int | None,
    budget_effective: int | None,
    budget_clamped: bool,
    latency_s: float,
) -> ChatResponse:
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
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
        budget_requested=budget_requested,
        budget_effective=budget_effective,
        budget_clamped=budget_clamped,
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
        self._cached_model_info: ModelInfo | None = None

        headers = {"Authorization": f"Bearer {self.config.api_key}"} if self.config.api_key else {}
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

    async def detect_model_info(self) -> ModelInfo:
        """Query ``GET /v1/models`` to discover ``model_id`` and ``max_model_len``."""
        try:
            resp = await self._client.get("/models")
        except httpx.ConnectTimeout as exc:
            raise ClientTimeoutError("connect", self.config.connect_timeout_s) from exc
        if resp.status_code >= 400:
            raise ClientHTTPStatusError(resp.status_code, resp.reason_phrase or "Error", resp.text)
        data = resp.json()
        models = data.get("data") if isinstance(data, dict) else None
        if not isinstance(models, list) or not models:
            raise RuntimeError("No models returned by /v1/models")
        entry = models[0]
        raw_max_len = entry.get("max_model_len")
        max_model_len = int(raw_max_len) if isinstance(raw_max_len, int) else None
        info = ModelInfo(
            model_id=str(entry.get("id") or ""),
            max_model_len=max_model_len,
            raw=dict(entry),
        )
        self._cached_model_info = info
        return info

    async def chat(
        self,
        messages: Sequence[dict[str, Any]],
        preset: str,
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        max_model_len: int | None = None,
        estimated_prompt_tokens: int = 0,
        model: str | None = None,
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
    ) -> ChatResponse:
        effective_max_len = max_model_len
        if effective_max_len is None and self._cached_model_info is not None:
            effective_max_len = self._cached_model_info.max_model_len

        model_id = model
        if model_id is None:
            if self._cached_model_info is not None:
                model_id = self._cached_model_info.model_id
            else:
                info = await self.detect_model_info()
                model_id = info.model_id
                if effective_max_len is None:
                    effective_max_len = info.max_model_len

        effective_max_tokens, effective_budget, budget_clamped = clamp_budgets(
            spec.max_tokens,
            spec.thinking_token_budget,
            effective_max_len,
            estimated_prompt_tokens,
            min_thinking_budget=self.config.min_thinking_budget,
            min_body_reserve=self.config.min_body_reserve,
            safety_margin_tokens=self.config.safety_margin_tokens,
        )

        payload: dict[str, Any] = {
            "model": model_id,
            "messages": list(messages),
            "max_tokens": effective_max_tokens,
            "stream": self.config.stream,
        }
        if self.config.stream:
            payload["stream_options"] = {"include_usage": True}
        if tools:
            payload["tools"] = list(tools)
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
        for key, val in spec.extra_body.items():
            payload[key] = val
        # Never forward an invalid (< min_thinking_budget) thinking budget.
        if effective_budget is not None:
            payload["thinking_token_budget"] = effective_budget
        else:
            payload.pop("thinking_token_budget", None)

        started = time.monotonic()
        max_retries = max(0, self.config.transport_max_retries)

        for attempt in range(max_retries + 1):
            try:
                parsed = await self._execute_attempt(payload)
                return _build_chat_response(
                    content=parsed["content"],
                    reasoning=parsed["reasoning"],
                    tool_calls=parsed["tool_calls"],
                    finish_reason=parsed["finish_reason"],
                    usage=parsed["usage"],
                    budget_requested=spec.thinking_token_budget,
                    budget_effective=effective_budget,
                    budget_clamped=budget_clamped,
                    latency_s=time.monotonic() - started,
                )
            except ClientHTTPStatusError as exc:
                if exc.status_code not in _RETRYABLE_STATUS_CODES or attempt >= max_retries:
                    raise
                delay = self.config.retry_base_delay_s * (2**attempt)
                await self._sleep_fn(delay + self._jitter_fn(delay))
            except httpx.TransportError:
                if attempt >= max_retries:
                    raise
                delay = self.config.retry_base_delay_s * (2**attempt)
                await self._sleep_fn(delay + self._jitter_fn(delay))

        raise RuntimeError("Unreachable retry loop exit")

    async def _execute_attempt(self, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            async with asyncio.timeout(self.config.request_timeout_s):
                if payload.get("stream"):
                    return await self._post_stream(payload)
                return await self._post_json(payload)
        except TimeoutError as exc:
            if isinstance(exc, ClientTimeoutError):
                raise
            raise ClientTimeoutError("request", self.config.request_timeout_s) from exc

    def _encode_request_body(self, payload: dict[str, Any]) -> tuple[bytes, dict[str, str]]:
        raw_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if self.config.compress_requests and len(raw_body) > DEFAULT_GZIP_MIN_BYTES:
            compressed = gzip.compress(raw_body, compresslevel=DEFAULT_GZIP_COMPRESSLEVEL)
            return compressed, {"Content-Type": "application/json", "Content-Encoding": "gzip"}
        return raw_body, {"Content-Type": "application/json"}

    async def _post_json(self, payload: dict[str, Any]) -> dict[str, Any]:
        body, headers = self._encode_request_body(payload)
        try:
            resp = await asyncio.wait_for(
                self._client.post("/chat/completions", content=body, headers=headers),
                timeout=self.config.first_token_timeout_s,
            )
        except httpx.ConnectTimeout as exc:
            raise ClientTimeoutError("connect", self.config.connect_timeout_s) from exc
        except TimeoutError as exc:
            raise ClientTimeoutError("first_token", self.config.first_token_timeout_s) from exc

        if resp.status_code >= 400:
            raise ClientHTTPStatusError(resp.status_code, resp.reason_phrase or "Error", resp.text)
        return self._parse_non_stream(resp.json())

    async def _post_stream(self, payload: dict[str, Any]) -> dict[str, Any]:
        body, headers = self._encode_request_body(payload)
        try:
            stream_ctx = self._client.stream("POST", "/chat/completions", content=body, headers=headers)
            resp = await stream_ctx.__aenter__()
        except httpx.ConnectTimeout as exc:
            raise ClientTimeoutError("connect", self.config.connect_timeout_s) from exc

        try:
            if resp.status_code >= 400:
                raw_body = await resp.aread()
                raise ClientHTTPStatusError(
                    resp.status_code,
                    resp.reason_phrase or "Error",
                    raw_body.decode("utf-8", errors="replace"),
                )

            content_type = resp.headers.get("content-type", "").lower()
            if "application/json" in content_type and "text/event-stream" not in content_type:
                raw_body = await resp.aread()
                return self._parse_non_stream(json.loads(raw_body.decode("utf-8")))

            return await self._consume_sse(resp)
        finally:
            await stream_ctx.__aexit__(None, None, None)

    async def _consume_sse(self, resp: httpx.Response) -> dict[str, Any]:
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_acc: dict[int, dict[str, Any]] = {}
        finish_reason: str | None = None
        usage: dict[str, Any] = {}

        line_iter = resp.aiter_lines().__aiter__()
        saw_first = False
        last_data_at = time.monotonic()

        while True:
            stage = "stream_idle" if saw_first else "first_token"
            limit = self.config.stream_idle_timeout_s if saw_first else self.config.first_token_timeout_s
            remaining = limit - (time.monotonic() - last_data_at)
            if remaining <= 0:
                raise ClientTimeoutError(stage, limit)
            try:
                line = await asyncio.wait_for(line_iter.__anext__(), timeout=remaining)
            except StopAsyncIteration:
                break
            except TimeoutError as exc:
                raise ClientTimeoutError(stage, limit) from exc

            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue

            last_data_at = time.monotonic()
            saw_first = True
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break

            chunk = json.loads(data_str)
            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]

            choices = chunk.get("choices")
            if not isinstance(choices, list) or not choices:
                continue
            choice = choices[0]
            if choice.get("finish_reason") is not None:
                finish_reason = str(choice["finish_reason"])
            delta = choice.get("delta")
            if not isinstance(delta, dict):
                continue

            if isinstance(delta.get("content"), str) and delta["content"]:
                content_parts.append(delta["content"])
            delta_reasoning = _extract_reasoning(delta)
            if delta_reasoning:
                reasoning_parts.append(delta_reasoning)
            if isinstance(delta.get("tool_calls"), list):
                _merge_tool_call_delta(tool_acc, delta["tool_calls"])

        return {
            "content": "".join(content_parts),
            "reasoning": "".join(reasoning_parts),
            "tool_calls": [tool_acc[k] for k in sorted(tool_acc)],
            "finish_reason": finish_reason,
            "usage": usage,
        }

    @staticmethod
    def _parse_non_stream(data: dict[str, Any]) -> dict[str, Any]:
        choices = data.get("choices") or []
        choice = choices[0] if choices else {}
        message = choice.get("message") or {}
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
