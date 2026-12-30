"""Offline unit tests for colab_worker.core.client and package version."""

from __future__ import annotations

import asyncio
import gzip
import json
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
import pytest
from conftest import run_async

from colab_worker import __version__
from colab_worker.core import client as client_mod
from colab_worker.core.client import (
    DEFAULT_GZIP_COMPRESSLEVEL,
    DEFAULT_GZIP_MIN_BYTES,
    ChatResponse,
    ClientConfig,
    ClientHTTPStatusError,
    ClientTimeoutError,
    InferenceClient,
    ModelInfo,
    PresetSpec,
    ProfileRegistry,
    _as_nonbool_int,
    _build_chat_response,
    _merge_tool_call_delta,
    _normalize_bearer_key,
    clamp_budgets,
    parse_env_file,
)


def _make_registry(tmp_path: Path) -> ProfileRegistry:
    model_dir = tmp_path / "profiles" / "sample-model"
    model_dir.mkdir(parents=True)
    (model_dir / "presets.json").write_text(
        json.dumps(
            {
                "presets": {
                    "sample-high": {
                        "reasoning_effort": "high",
                        "thinking_token_budget": 16384,
                        "max_tokens": 32768,
                        "temperature": 1.0,
                        "top_p": 0.95,
                        "top_k": 20,
                    },
                    "sample-none": {
                        "reasoning_effort": "none",
                        "thinking_token_budget": None,
                        "max_tokens": 4096,
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    return ProfileRegistry(tmp_path / "profiles")


def _single_preset_reg(name: str = "p-test", *, max_tokens: int = 2048, thinking_token_budget: int | None = 1024) -> ProfileRegistry:
    reg = ProfileRegistry(auto_discover=False)
    reg.register_preset(
        PresetSpec(name=name, reasoning_effort=None, thinking_token_budget=thinking_token_budget, max_tokens=max_tokens)
    )
    return reg


def _models_resp(max_model_len: int = 131072, model_id: str = "mock") -> httpx.Response:
    return httpx.Response(200, json={"object": "list", "data": [{"id": model_id, "max_model_len": max_model_len}]})


def _chat_resp(content: str = "ok", *, prompt_tokens: int = 10, completion_tokens: int = 5, reasoning_tokens: int = 1) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "c",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
            },
        },
        headers={"content-type": "application/json"},
    )


class _ChunkStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes], *, delay_after: dict[int, float] | None = None, delay_s: float = 0.0) -> None:
        self._chunks = chunks
        self._delay_after = delay_after or {}
        self._delay_s = delay_s

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for idx, chunk in enumerate(self._chunks):
            delay = self._delay_after.get(idx, self._delay_s)
            if delay > 0:
                await asyncio.sleep(delay)
            yield chunk


def test_package_version() -> None:
    assert __version__ == "0.1.0"


def test_budget_clamping_and_omission_below_floor() -> None:
    assert clamp_budgets(32768, 16384, max_model_len=262144, estimated_prompt_tokens=10000) == (32768, 16384, False)
    assert clamp_budgets(32768, 16384, max_model_len=10000, estimated_prompt_tokens=4000) == (3952, 3440, True)
    assert clamp_budgets(32768, 16384, max_model_len=5000, estimated_prompt_tokens=2000) == (952, None, True)


def test_client_preset_contract_and_model_detection(tmp_path: Path) -> None:
    reg = _make_registry(tmp_path)
    assert reg.list_presets() == ["sample-high", "sample-none"]
    with pytest.raises(KeyError, match="Unknown Preset"):
        reg.get_preset("does-not-exist")

    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "served-id", "max_model_len": 262144}]})
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": "ok", "reasoning_content": "fallback think", "tool_calls": []}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 30, "completion_tokens_details": {"reasoning_tokens": 12}},
            },
        )

    async def _run() -> None:
        async with InferenceClient(ClientConfig(stream=False), registry=reg, transport=httpx.MockTransport(handler)) as client:
            info = await client.detect_model_info()
            assert (info.model_id, info.max_model_len) == ("served-id", 262144)

            resp = await client.chat([{"role": "user", "content": "hi"}], preset="sample-high")
            assert (resp.content, resp.reasoning, resp.prompt_tokens, resp.reasoning_tokens) == ("ok", "fallback think", 120, 12)
            assert resp.budget_effective == 16384 and resp.budget_saturated is False

            with pytest.raises(TypeError):
                await client.chat(
                    [{"role": "user", "content": "hi"}],
                    preset="sample-high",
                    thinking_token_budget=2048,  # type: ignore[call-arg]
                )

            await client.chat_with_override(
                [{"role": "user", "content": "hi"}],
                preset="sample-high",
                preset_override={"thinking_token_budget": 16384, "max_tokens": 32768},
                estimated_prompt_tokens=259_000,
            )

    run_async(_run())
    assert captured[0]["thinking_token_budget"] == 16384
    assert "thinking_token_budget" not in captured[1]


def test_client_sse_aggregation_and_reasoning_precedence(tmp_path: Path) -> None:
    reg = _make_registry(tmp_path)
    raw_chunks = [
        line.encode("utf-8")
        for line in (
            'data: {"choices":[{"delta":{"reasoning":"primary "}}]}\n\n',
            'data: {"choices":[{"delta":{"reasoning":"think","reasoning_content":"ignored"}}]}\n\n',
            'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n',
            'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n',
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"tc1","type":"function","function":{"name":"read_","arguments":"{\\"Path\\":"}}]}}]}\n\n',
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"file","arguments":"\\"a.py\\"}"}}]}}]}\n\n',
            'data: {"choices":[{"finish_reason":"tool_calls","delta":{}}]}\n\n',
            'data: {"choices":[],"usage":{"prompt_tokens":50,"completion_tokens":20,"completion_tokens_details":{"reasoning_tokens":16384}}}\n\n',
            "data: [DONE]\n\n",
        )
    ]
    captured_body: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_body.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_ChunkStream(raw_chunks))

    async def _run() -> None:
        async with InferenceClient(ClientConfig(stream=True), registry=reg, transport=httpx.MockTransport(handler)) as client:
            resp = await client.chat([{"role": "user", "content": "hi"}], preset="sample-high", model="mock-model", max_model_len=262144)
            assert (resp.content, resp.reasoning, resp.finish_reason) == ("Hello", "primary think", "tool_calls")
            assert resp.tool_calls == [{"id": "tc1", "type": "function", "function": {"name": "read_file", "arguments": '{"Path":"a.py"}'}}]
            assert (resp.prompt_tokens, resp.completion_tokens, resp.reasoning_tokens) == (50, 20, 16384)
            assert resp.budget_saturated is True

    run_async(_run())
    assert captured_body["stream"] is True and captured_body["stream_options"] == {"include_usage": True}


def test_client_first_token_and_stream_idle_timeouts(tmp_path: Path) -> None:
    reg = _make_registry(tmp_path)

    def ft_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"},
            stream=_ChunkStream([b'data: {"choices":[{"delta":{"content":"late"}}]}\n\n'], delay_after={0: 0.25}),
        )

    def idle_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"},
            stream=_ChunkStream(
                [b'data: {"choices":[{"delta":{"content":"start"}}]}\n\n', b'data: {"choices":[{"delta":{"content":"stalled"}}]}\n\n'],
                delay_after={1: 0.25},
            ),
        )

    async def _run() -> None:
        async with InferenceClient(ClientConfig(stream=True, first_token_timeout_s=0.05, stream_idle_timeout_s=1.0, request_timeout_s=2.0), registry=reg, transport=httpx.MockTransport(ft_handler)) as c1:
            with pytest.raises(ClientTimeoutError) as exc1:
                await c1.chat([{"role": "user", "content": "hi"}], preset="sample-none", model="m")
            assert exc1.value.stage == "first_token"

        async with InferenceClient(ClientConfig(stream=True, first_token_timeout_s=1.0, stream_idle_timeout_s=0.05, request_timeout_s=2.0), registry=reg, transport=httpx.MockTransport(idle_handler)) as c2:
            with pytest.raises(ClientTimeoutError) as exc2:
                await c2.chat([{"role": "user", "content": "hi"}], preset="sample-none", model="m")
            assert exc2.value.stage == "stream_idle"

    run_async(_run())


def test_client_retry_classification(tmp_path: Path) -> None:
    reg = _make_registry(tmp_path)
    sleeps: list[float] = []
    attempts = {"count": 0}

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    def retryable_handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(503, text="unavailable")
        if attempts["count"] == 2:
            return httpx.Response(429, text="rate limited")
        if attempts["count"] == 3:
            raise httpx.ReadError("connection reset", request=request)
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": "recovered"}}], "usage": {}})

    async def _run_retry() -> None:
        cfg = ClientConfig(stream=False, transport_max_retries=3, retry_base_delay_s=2.0)
        async with InferenceClient(cfg, registry=reg, transport=httpx.MockTransport(retryable_handler), sleep_fn=fake_sleep, jitter_fn=lambda _: 0.0) as client:
            resp = await client.chat([{"role": "user", "content": "hi"}], preset="sample-none", model="m")
            assert resp.content == "recovered"

    run_async(_run_retry())
    assert attempts["count"] == 4 and sleeps == [2.0, 4.0, 8.0]


@pytest.mark.parametrize("code", [400, 401, 403, 404])
def test_client_non_retryable_4xx_fails_immediately(tmp_path: Path, code: int) -> None:
    reg = _make_registry(tmp_path)
    seen = {"count": 0}

    def bad_handler(_req: httpx.Request) -> httpx.Response:
        seen["count"] += 1
        return httpx.Response(code, text="client error")

    async def _run() -> None:
        async with InferenceClient(
            ClientConfig(stream=False, transport_max_retries=3),
            registry=reg,
            transport=httpx.MockTransport(bad_handler),
            sleep_fn=lambda _d: asyncio.sleep(0),
        ) as client:
            with pytest.raises(ClientHTTPStatusError) as exc:
                await client.chat([{"role": "user", "content": "hi"}], preset="sample-none", model="m")
            assert exc.value.status_code == code

    run_async(_run())
    assert seen["count"] == 1


@pytest.mark.parametrize(("delta", "expected"), [(0, True), (1, True), (2, True), (3, False)])
def test_client_unified_timeout_defaults_and_budget_saturated_tolerance(delta: int, expected: bool) -> None:
    cfg = ClientConfig()
    assert (cfg.connect_timeout_s, cfg.first_token_timeout_s, cfg.stream_idle_timeout_s, cfg.request_timeout_s) == (15.0, 600.0, 600.0, 1800.0)
    assert (cfg.transport_max_retries, cfg.retry_base_delay_s, cfg.safety_margin_tokens) == (3, 2.0, 2048)

    resp = _build_chat_response(
        content="ok", reasoning="r", tool_calls=[], finish_reason="stop",
        usage={"prompt_tokens": 10, "completion_tokens": 20, "completion_tokens_details": {"reasoning_tokens": 16384 - delta}},
        budget_effective=16384, latency_s=0.1,
    )
    assert resp.budget_saturated is expected

    resp_none = _build_chat_response(
        content="ok", reasoning="r", tool_calls=[], finish_reason="stop",
        usage={"prompt_tokens": 10, "completion_tokens": 20, "completion_tokens_details": {"reasoning_tokens": 16384}},
        budget_effective=None, latency_s=0.1,
    )
    assert resp_none.budget_saturated is False


def test_profile_registry_compaction_preset(tmp_path: Path) -> None:
    model_dir = tmp_path / "profiles" / "acme-model"
    model_dir.mkdir(parents=True)
    (model_dir / "presets.json").write_text(
        json.dumps({"compaction_preset": "acme-fast", "presets": {"acme-fast": {"max_tokens": 4096, "temperature": 0.2}, "acme-deep": {"max_tokens": 32768, "thinking_token_budget": 8192}}}),
        encoding="utf-8",
    )
    reg = ProfileRegistry(tmp_path / "profiles")
    assert reg.get_compaction_preset("acme-deep") == "acme-fast"
    assert reg.get_compaction_preset("acme-fast") == "acme-fast"
    assert reg.get_compaction_preset("missing") is None

    reg.register_preset(PresetSpec(name="orphan", max_tokens=2048), compaction_preset="does-not-exist")
    assert reg.get_compaction_preset("orphan") is None
    reg.register_preset(PresetSpec(name="custom-fast", max_tokens=4096))
    reg.register_preset(PresetSpec(name="custom-main", max_tokens=16384), compaction_preset="custom-fast")
    assert reg.get_compaction_preset("custom-main") == "custom-fast"

    real_presets_path = Path(__file__).resolve().parents[1] / "profiles" / "qwen4-35b-a3b" / "presets.json"
    real_reg = ProfileRegistry(auto_discover=False)
    real_reg.load_presets_file(real_presets_path)
    for tier in ("qwen4-none", "qwen4-low", "qwen4-high", "qwen4-xhigh"):
        assert real_reg.get_compaction_preset(tier) == "qwen4-low"
    assert (real_reg.get_preset("qwen4-none").thinking_token_budget, real_reg.get_preset("qwen4-none").max_tokens) == (None, 4096)
    assert (real_reg.get_preset("qwen4-low").thinking_token_budget, real_reg.get_preset("qwen4-low").max_tokens) == (24576, 40960)
    assert (real_reg.get_preset("qwen4-high").thinking_token_budget, real_reg.get_preset("qwen4-high").max_tokens) == (32768, 49152)
    assert (real_reg.get_preset("qwen4-xhigh").thinking_token_budget, real_reg.get_preset("qwen4-xhigh").max_tokens) == (49152, 65536)


def test_client_preset_deepcopy_retry_envelope_and_fail_closed_decoder(tmp_path: Path) -> None:
    # S1:W-10: PresetSpec deep-copy & spoofed 'name' dropped.
    assert issubclass(ClientTimeoutError, RuntimeError) and not issubclass(ClientTimeoutError, TimeoutError)
    reg = _make_registry(tmp_path)
    reg.register_preset(PresetSpec(name="nested", max_tokens=2048, extra_body={"nested": {"k": 1}}))
    base_spec = reg.get_preset("nested")
    ov = base_spec.with_override({"name": "spoof"})
    assert ov.name == "nested" and "name" not in ov.extra_body
    ov.extra_body["nested"]["k"] = 99
    assert base_spec.extra_body["nested"]["k"] == 1

    attempts = {"n": 0}
    encode_calls = {"n": 0}
    mid_attempts = {"n": 0}

    def connect_timeout_handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        raise httpx.ConnectTimeout("connect timed out", request=request)

    class MidStreamReadTimeoutStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"choices":[{"delta":{"content":"hi"}}],"error":null}\n\n'
            raise httpx.ReadTimeout("stream stalled")

    def mid_stream_handler(_req: httpx.Request) -> httpx.Response:
        mid_attempts["n"] += 1
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=MidStreamReadTimeoutStream())

    async def _run() -> None:
        cfg = ClientConfig(stream=False, connect_timeout_s=0.1, transport_max_retries=2, retry_base_delay_s=0.01)
        async with InferenceClient(cfg, registry=reg, transport=httpx.MockTransport(connect_timeout_handler), sleep_fn=lambda _d: asyncio.sleep(0), jitter_fn=lambda _: 0.0) as c_ct:
            real_encode = c_ct._encode_request_body

            def spy_encode(payload: dict[str, Any]) -> tuple[bytes, dict[str, str]]:
                encode_calls["n"] += 1
                return real_encode(payload)

            c_ct._encode_request_body = spy_encode  # type: ignore[method-assign]
            with pytest.raises(ClientTimeoutError) as exc_ct:
                await c_ct.chat([{"role": "user", "content": "hi"}], preset="sample-none", model="m")
            assert exc_ct.value.stage == "connect" and attempts["n"] == 3 and encode_calls["n"] == 1

        cfg_s = ClientConfig(stream=True, transport_max_retries=3, retry_base_delay_s=0.01)
        async with InferenceClient(cfg_s, registry=reg, transport=httpx.MockTransport(mid_stream_handler), sleep_fn=lambda _d: asyncio.sleep(0)) as c_rt:
            with pytest.raises(ClientTimeoutError) as exc_rt:
                await c_rt.chat([{"role": "user", "content": "hi"}], preset="sample-none", model="m")
            assert exc_rt.value.stage == "stream_idle" and mid_attempts["n"] == 1

        async with InferenceClient(cfg_s, registry=reg, transport=httpx.MockTransport(lambda _r: httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_ChunkStream([b'data: {"choices":[{"delta":{"content":"healthy"},"finish_reason":"stop"}],"error":null}\n\n', b"data: [DONE]\n\n"])))) as c_ok:
            assert (await c_ok.chat([{"role": "user", "content": "hi"}], preset="sample-none", model="m")).content == "healthy"

        async with InferenceClient(cfg_s, registry=reg, transport=httpx.MockTransport(lambda _r: httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_ChunkStream([b'data: {"error":{"message":"upstream boom"}}\n\n'])))) as c_err:
            with pytest.raises(RuntimeError, match="upstream boom"):
                await c_err.chat([{"role": "user", "content": "hi"}], preset="sample-none", model="m")

        async with InferenceClient(cfg_s, registry=reg, transport=httpx.MockTransport(lambda _r: httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_ChunkStream([b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'])))) as c_trunc:
            with pytest.raises(RuntimeError, match="truncated"):
                await c_trunc.chat([{"role": "user", "content": "hi"}], preset="sample-none", model="m")

        async with InferenceClient(ClientConfig(stream=False, transport_max_retries=0), registry=reg, transport=httpx.MockTransport(lambda _r: httpx.Response(200, headers={"content-type": "application/json"}, text="[1, 2, 3]"))) as c_list:
            with pytest.raises(RuntimeError, match="Expected JSON object"):
                await c_list.chat([{"role": "user", "content": "hi"}], preset="sample-none", model="m")

        async with InferenceClient(ClientConfig(stream=True, transport_max_retries=0), registry=reg, transport=httpx.MockTransport(lambda _r: httpx.Response(200, headers={"content-type": "text/html"}, text="<html>oops</html>"))) as c_html:
            with pytest.raises(RuntimeError, match="Unexpected Content-Type"):
                await c_html.chat([{"role": "user", "content": "hi"}], preset="sample-none", model="m")

    run_async(_run())


def test_client_leaf_helpers_t14_preferred_model_and_strict_json(tmp_path: Path) -> None:
    # S1:W-14: tool_call delta index=None/missing defaults to 0.
    acc: dict[int, dict[str, Any]] = {}
    _merge_tool_call_delta(acc, [{"index": None, "id": "tc1", "function": {"name": "read_file", "arguments": '{"p":'}}, {"function": {"arguments": '"a"}'}}])
    assert acc[0] == {"id": "tc1", "type": "function", "function": {"name": "read_file", "arguments": '{"p":"a"}'}}

    env_p = tmp_path / "escapes.env"
    env_p.write_text('DQ="a\\"b\\\\c\\$d\\`e\\\\\\"f\\n"\nSQ=\'a\\"b\\\\c\\$d\\`e\'\n', encoding="utf-8", newline="\n")
    parsed = parse_env_file(env_p)
    assert parsed["DQ"] == 'a"b\\c$d`e\\"f\\n' and parsed["SQ"] == 'a\\"b\\\\c\\$d\\`e'

    bad_preset = tmp_path / "presets.json"
    bad_preset.write_text('{"p": {"temperature": NaN}}', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        ProfileRegistry(auto_discover=False).load_presets_file(bad_preset)
    with pytest.raises(RuntimeError, match="Invalid JSON"):
        InferenceClient._decode_json_dict(b'{"max_model_len": Infinity}', context="/v1/models")

    # _as_nonbool_int rejects bool/malformed ints in usage and tool_call delta.
    assert (_as_nonbool_int(True, default=7), _as_nonbool_int("abc", default=7), _as_nonbool_int(1.9, default=7), _as_nonbool_int("42", default=7)) == (7, 7, 7, 42)
    acc2: dict[int, dict[str, Any]] = {}
    _merge_tool_call_delta(acc2, [{"index": True, "id": "b", "function": {"name": "f", "arguments": "{}"}}, {"index": "oops", "function": {"arguments": ""}}])
    assert list(acc2.keys()) == [0]
    resp_obj = _build_chat_response(
        content="", reasoning="", tool_calls=[], finish_reason="stop",
        usage={"prompt_tokens": True, "completion_tokens": "bad", "completion_tokens_details": {"reasoning_tokens": True}},
        budget_effective=None, latency_s=0.1,
    )
    assert (resp_obj.prompt_tokens, resp_obj.completion_tokens, resp_obj.reasoning_tokens) == (0, 0, 0)

    # S1:W-09 / T-14: detect_model_info(preferred_model=...) & skip /v1/models when model given and est==0.
    calls: list[str] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        calls.append(req.url.path)
        if req.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "first-model", "max_model_len": True}, {"id": "pref-model", "max_model_len": 32768}, {"id": "neg-model", "max_model_len": -100}]})
        return _chat_resp("ok", prompt_tokens=1, completion_tokens=1, reasoning_tokens=0)

    reg = _single_preset_reg("tier-a")

    async def _run_t14() -> None:
        async with InferenceClient(ClientConfig(stream=False), registry=reg, transport=httpx.MockTransport(_handler)) as client:
            assert (await client.detect_model_info(preferred_model="pref-model")).max_model_len == 32768
            assert (await client.detect_model_info(preferred_model="first-model")).max_model_len is None
            assert (await client.detect_model_info(preferred_model="neg-model")).max_model_len is None
            missing = await client.detect_model_info(preferred_model="no-such-model")
            assert (missing.model_id, missing.max_model_len) == ("no-such-model", None)

        calls.clear()
        async with InferenceClient(ClientConfig(stream=False), registry=reg, transport=httpx.MockTransport(_handler)) as client2:
            await client2.chat([{"role": "user", "content": "hi"}], preset="tier-a", model="pref-model", estimated_prompt_tokens=0)
            assert "/v1/models" not in calls

    run_async(_run_t14())


def test_client_errors_preset_clear_and_post_stream_branches(tmp_path: Path) -> None:
    assert str(ClientHTTPStatusError(502, "Bad Gateway", "   ")) == "HTTP 502: Bad Gateway"
    long_body = "  " + ("E" * 600) + "  "
    err_long = ClientHTTPStatusError(400, "Bad Request", long_body)
    assert str(err_long) == f"HTTP 400: Bad Request — {'E' * 512}" and err_long.body == long_body

    reg = ProfileRegistry(auto_discover=False)
    reg.register_preset(PresetSpec(name="low", max_tokens=1024))
    reg.register_preset(PresetSpec(name="main", max_tokens=2048), compaction_preset="low")
    assert reg.get_compaction_preset("main") == "low"
    reg.register_preset(PresetSpec(name="main", max_tokens=4096))
    assert reg.get_compaction_preset("main") is None

    pfile = tmp_path / "presets.json"
    pfile.write_text(json.dumps({"compaction_preset": "low", "presets": {"main": {"max_tokens": 2048}}}), encoding="utf-8")
    reg.load_presets_file(pfile)
    assert reg.get_compaction_preset("main") == "low"
    pfile.write_text(json.dumps({"presets": {"main": {"max_tokens": 3072}}}), encoding="utf-8")
    reg.load_presets_file(pfile)
    assert reg.get_compaction_preset("main") is None

    async def _run() -> None:
        # detect_model_info timeout attribution.
        async with InferenceClient(ClientConfig(connect_timeout_s=0.1, first_token_timeout_s=0.2), registry=reg, transport=httpx.MockTransport(lambda r: (_ for _ in ()).throw(httpx.ConnectTimeout("ct", request=r)))) as c:
            with pytest.raises(ClientTimeoutError) as exc:
                await c.detect_model_info()
            assert exc.value.stage == "connect"

        async with InferenceClient(ClientConfig(connect_timeout_s=0.1, first_token_timeout_s=0.2), registry=reg, transport=httpx.MockTransport(lambda r: (_ for _ in ()).throw(httpx.ReadTimeout("rt", request=r)))) as c:
            with pytest.raises(ClientTimeoutError) as exc:
                await c.detect_model_info()
            assert exc.value.stage == "first_token"

        async def _hang_models(_req: httpx.Request) -> httpx.Response:
            await asyncio.sleep(2.0)
            return httpx.Response(200, json={"data": [{"id": "m"}]})

        async with InferenceClient(ClientConfig(connect_timeout_s=0.5, first_token_timeout_s=0.08), registry=reg, transport=httpx.MockTransport(_hang_models)) as c:
            with pytest.raises(ClientTimeoutError) as exc:
                await c.detect_model_info()
            assert exc.value.stage == "first_token"

        # _post_stream branch 1: >=400 capped to 64 KiB + remaining timeout.
        async with InferenceClient(ClientConfig(stream=True, transport_max_retries=0, first_token_timeout_s=0.5), registry=reg, transport=httpx.MockTransport(lambda _r: httpx.Response(500, headers={"content-type": "text/plain"}, stream=_ChunkStream([b"A" * 40000, b"B" * 40000, b"C" * 40000])))) as c:
            with pytest.raises(ClientHTTPStatusError) as exc:
                await c.chat([{"role": "user", "content": "x"}], preset="main", model="m")
            assert exc.value.status_code == 500 and len(exc.value.body) == 64 * 1024

        async with InferenceClient(ClientConfig(stream=True, transport_max_retries=0, first_token_timeout_s=0.12), registry=reg, transport=httpx.MockTransport(lambda _r: httpx.Response(500, headers={"content-type": "text/plain"}, stream=_ChunkStream([b"A" * 100, b"B" * 100], delay_s=0.15)))) as c:
            with pytest.raises(ClientTimeoutError) as exc:
                await c.chat([{"role": "user", "content": "x"}], preset="main", model="m")
            assert exc.value.stage == "first_token"

        # S1:W-09: _post_stream branch 2: valid application/json > 64 KiB NOT truncated (max_bytes=None).
        big_text = "J" * (128 * 1024)
        big_json = json.dumps({"choices": [{"message": {"role": "assistant", "content": big_text}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 20}}).encode("utf-8")
        async with InferenceClient(ClientConfig(stream=True, transport_max_retries=0, first_token_timeout_s=2.0), registry=reg, transport=httpx.MockTransport(lambda _r: httpx.Response(200, headers={"content-type": "application/json"}, stream=_ChunkStream([big_json[:50000], big_json[50000:]])))) as c:
            assert len((await c.chat([{"role": "user", "content": "x"}], preset="main", model="m")).content) == 128 * 1024

        # _post_stream branch 3: unexpected content-type slow read + SSE missing usage.
        async with InferenceClient(ClientConfig(stream=True, transport_max_retries=0, first_token_timeout_s=0.12), registry=reg, transport=httpx.MockTransport(lambda _r: httpx.Response(200, headers={"content-type": "text/html"}, stream=_ChunkStream([b"<html>", b"slow"], delay_s=0.15)))) as c:
            with pytest.raises(ClientTimeoutError) as exc:
                await c.chat([{"role": "user", "content": "x"}], preset="main", model="m")
            assert exc.value.stage == "first_token"

        async with InferenceClient(ClientConfig(stream=True, transport_max_retries=0, first_token_timeout_s=1.0), registry=reg, transport=httpx.MockTransport(lambda _r: httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_ChunkStream([b'data: {"choices":[{"delta":{"content":"done"},"finish_reason":"stop"}]}\n\n'])))) as c:
            resp = await c.chat([{"role": "user", "content": "x"}], preset="main", model="m")
            assert (resp.content, resp.finish_reason, resp.prompt_tokens) == ("done", "stop", 0)

    run_async(_run())


def test_client_w1_bearer_choices_collision_and_models_hardening() -> None:
    # S1:DEF-08: whitespace / EMPTY api keys omit Authorization header.
    assert _normalize_bearer_key("   ") is None and _normalize_bearer_key("EMPTY") is None
    c_ws = InferenceClient(ClientConfig(api_key="   "))
    assert "authorization" not in {k.lower() for k in c_ws._client.headers}
    run_async(c_ws.aclose())

    # S1:DEF-05: malformed choices/message raise RuntimeError.
    for payload, msg in (({"choices": "bad"}, "choices"), ({"choices": ["bad"]}, "choice"), ({"choices": [{"message": []}]}, "message")):
        with pytest.raises(RuntimeError, match=msg):
            InferenceClient._parse_non_stream(payload)

    # S1:DEF-18: distinct colliding tool_call id allocates new slot.
    acc: dict[int, dict[str, Any]] = {}
    _merge_tool_call_delta(
        acc,
        [
            {"index": 0, "id": "tc-a", "function": {"name": "read_file", "arguments": '{"p":"a"}'}},
            {"index": 0, "id": "tc-b", "function": {"name": "grep", "arguments": '{"q":'}},
            {"index": 0, "id": "tc-b", "function": {"arguments": '"x"}'}},
        ],
    )
    assert acc[0]["id"] == "tc-a" and acc[0]["function"]["name"] == "read_file"
    assert acc[1]["id"] == "tc-b" and acc[1]["function"]["arguments"] == '{"q":"x"}'

    # S1:DEF-07 / S1:DEF-17 / S1:DEF-39 / S1:DEF-20.
    reg = _single_preset_reg("p", max_tokens=64, thinking_token_budget=None)

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": ["bad", {"id": "  "}, {"id": "good-m", "max_model_len": 8192}]})
        sse = 'data: {"choices":[{"delta":{"content":"hi"},"finish_reason":"   "}],"usage":{"prompt_tokens":null}}\n\ndata: {"choices":[{"delta":{},"finish_reason":false}]}\n\n'
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse.encode("utf-8"))

    async def _run() -> None:
        async with InferenceClient(ClientConfig(stream=True), registry=reg, transport=httpx.MockTransport(_handler)) as cli:
            info = await cli.detect_model_info()
            assert (info.model_id, info.max_model_len) == ("good-m", 8192)
            with pytest.raises(RuntimeError, match="truncated"):
                await cli.chat([{"role": "user", "content": "x"}], preset="p")

        async with InferenceClient(ClientConfig(stream=False), registry=reg, transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"data": ["bad", {"id": " "}]}))) as cli_empty:
            with pytest.raises(RuntimeError, match="No valid model"):
                await cli_empty.detect_model_info()

        attempts = {"post": 0}

        def _timeout_handler(req: httpx.Request) -> httpx.Response:
            if req.url.path.endswith("/models"):
                raise httpx.ReadTimeout("models timeout")
            attempts["post"] += 1
            if attempts["post"] == 1:
                raise httpx.ReadTimeout("post timeout")
            return _chat_resp("ok")

        async with InferenceClient(ClientConfig(stream=False, transport_max_retries=1, retry_base_delay_s=0.0), registry=reg, transport=httpx.MockTransport(_timeout_handler), sleep_fn=lambda _d: asyncio.sleep(0)) as cli_to:
            with pytest.raises(ClientTimeoutError):
                await cli_to.detect_model_info()
            assert (await cli_to.chat([{"role": "user", "content": "hi"}], preset="p", model="m")).content == "ok"
            assert attempts["post"] == 2

    run_async(_run())


def test_client_compress_requests_threshold_and_skip_get() -> None:
    reg = _single_preset_reg()
    seen: list[tuple[str, str, str | None, bytes]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append((req.method, req.url.path, req.headers.get("content-encoding"), req.content))
        return _models_resp() if req.url.path.endswith("/models") else _chat_resp("ok")

    async def _run() -> None:
        assert (DEFAULT_GZIP_COMPRESSLEVEL, DEFAULT_GZIP_MIN_BYTES) == (1, 4096)
        async with InferenceClient(ClientConfig(base_url="http://mock/v1", stream=False, compress_requests=True), registry=reg, transport=httpx.MockTransport(handler)) as c:
            await c.chat([{"role": "user", "content": "short"}], preset="p-test")
            await c.chat([{"role": "user", "content": "X" * 8000}], preset="p-test")
        async with InferenceClient(ClientConfig(base_url="http://mock/v1", stream=False, compress_requests=False), registry=reg, transport=httpx.MockTransport(handler)) as c_off:
            await c_off.chat([{"role": "user", "content": "X" * 8000}], preset="p-test")

    run_async(_run())
    assert seen[0][0] == "GET" and seen[0][2] is None
    assert seen[1][1].endswith("/chat/completions") and seen[1][2] is None
    assert seen[2][2] == "gzip"
    assert json.loads(gzip.decompress(seen[2][3]).decode("utf-8"))["messages"][0]["content"] == "X" * 8000
    assert seen[4][2] is None


def test_client_sse_keepalive_comments_do_not_reset_data_timeout() -> None:
    reg = _single_preset_reg()
    chunks = [b": keepalive\n\n"] * 20

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/models"):
            return _models_resp()
        return httpx.Response(200, stream=_ChunkStream(chunks, delay_s=0.03), headers={"content-type": "text/event-stream"})

    async def _run() -> None:
        async with InferenceClient(ClientConfig(base_url="http://mock/v1", stream=True, first_token_timeout_s=0.12, stream_idle_timeout_s=0.12, transport_max_retries=0), registry=reg, transport=httpx.MockTransport(handler)) as c:
            with pytest.raises(ClientTimeoutError) as exc_info:
                await c.chat([{"role": "user", "content": "wait"}], preset="p-test")
            assert exc_info.value.stage == "first_token"

    run_async(_run())


def test_client_tool_slot_remap_and_removed_fields() -> None:
    assert "raw" not in ModelInfo.__dataclass_fields__
    assert "budget_requested" not in ChatResponse.__dataclass_fields__
    assert "budget_clamped" not in ChatResponse.__dataclass_fields__

    acc: dict[int, dict[str, Any]] = {}
    slot_map: dict[int, int] = {}
    _merge_tool_call_delta(
        acc,
        [{"index": 0, "id": "tc-a", "function": {"name": "read_file", "arguments": '{"a":'}}],
        slot_map,
    )
    _merge_tool_call_delta(
        acc,
        [{"index": 0, "id": "tc-b", "function": {"name": "grep", "arguments": '{"b":'}}],
        slot_map,
    )
    _merge_tool_call_delta(
        acc,
        [{"index": 0, "function": {"arguments": "1}"}}],
        slot_map,
    )
    _merge_tool_call_delta(
        acc,
        [{"index": 0, "id": "tc-a", "function": {"arguments": "2}"}}],
        slot_map,
    )
    assert acc[0]["id"] == "tc-a" and acc[0]["function"]["arguments"] == '{"a":2}'
    assert acc[1]["id"] == "tc-b" and acc[1]["function"]["arguments"] == '{"b":1}'


def test_client_post_stream_json_and_sse_byte_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(client_mod, "_MAX_JSON_RESPONSE_BYTES", 128)
    reg = _single_preset_reg()

    async def _run() -> None:
        # Non-stream JSON returned on stream=True enforces _MAX_JSON_RESPONSE_BYTES.
        def _big_json_handler(req: httpx.Request) -> httpx.Response:
            if req.url.path.endswith("/models"):
                return _models_resp()
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                content=b'{"choices":[{"message":{"content":"' + (b"x" * 200) + b'"}}]}',
            )

        async with InferenceClient(
            ClientConfig(base_url="http://mock/v1", stream=True, transport_max_retries=0),
            registry=reg,
            transport=httpx.MockTransport(_big_json_handler),
        ) as c:
            with pytest.raises(RuntimeError, match="exceeded 128 bytes"):
                await c.chat([{"role": "user", "content": "hi"}], preset="p-test", model="m")

        # Oversized single SSE line fails before UTF-8 decode.
        def _oversized_line_handler(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_ChunkStream([b"data: " + (b"\xff" * 200)]),
            )

        async with InferenceClient(
            ClientConfig(base_url="http://mock/v1", stream=True, transport_max_retries=0),
            registry=reg,
            transport=httpx.MockTransport(_oversized_line_handler),
        ) as c:
            with pytest.raises(RuntimeError, match="exceeded 128 bytes"):
                await c.chat([{"role": "user", "content": "hi"}], preset="p-test", model="m")

        # Cumulative delta byte cap stops multi-chunk streams that fit per line.
        delta_chunks = [
            b'data: {"choices":[{"delta":{"content":"' + (b"a" * 50) + b'"}}]}\n',
            b'data: {"choices":[{"delta":{"content":"' + (b"b" * 50) + b'"}}]}\n',
            b'data: {"choices":[{"delta":{"content":"' + (b"c" * 50) + b'"}}]}\n',
            b"data: [DONE]\n",
        ]

        async with InferenceClient(
            ClientConfig(base_url="http://mock/v1", stream=True, transport_max_retries=0),
            registry=reg,
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    stream=_ChunkStream(delta_chunks),
                )
            ),
        ) as c:
            with pytest.raises(RuntimeError, match="exceeded 128 bytes"):
                await c.chat([{"role": "user", "content": "hi"}], preset="p-test", model="m")

        # [DONE] breaks both inner and outer loops immediately even with trailing invalid JSON.
        done_trailing = [
            b'data: {"choices":[{"delta":{"content":"ok"}}]}\r\n'
            b"data: [DONE]\r\n"
            b"data: {not-valid-json\r\n"
        ]
        async with InferenceClient(
            ClientConfig(base_url="http://mock/v1", stream=True, transport_max_retries=0),
            registry=reg,
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    stream=_ChunkStream(done_trailing),
                )
            ),
        ) as c:
            resp = await c.chat([{"role": "user", "content": "hi"}], preset="p-test", model="m")
            assert resp.content == "ok"

        # EOF flushes trailing line without newline before truncation check.
        eof_no_nl = [b'data: {"choices":[{"delta":{"content":"tail"},"finish_reason":"stop"}]}']
        async with InferenceClient(
            ClientConfig(base_url="http://mock/v1", stream=True, transport_max_retries=0),
            registry=reg,
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    stream=_ChunkStream(eof_no_nl),
                )
            ),
        ) as c:
            resp = await c.chat([{"role": "user", "content": "hi"}], preset="p-test", model="m")
            assert resp.content == "tail" and resp.finish_reason == "stop"

    run_async(_run())
