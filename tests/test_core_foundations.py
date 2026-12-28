"""Offline unit tests for colab_worker.core foundations (zero network calls)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import AsyncIterator

import httpx
import pytest

from colab_worker import __version__
from colab_worker.core import (
    ClientConfig,
    ClientHTTPStatusError,
    ClientTimeoutError,
    ContextPolicy,
    InferenceClient,
    PresetSpec,
    ProfileRegistry,
    TokenEstimator,
    TrajectoryWriter,
    TurnMetrics,
    WorkerSummary,
    clamp_budgets,
    compact_messages,
    compute_watermarks,
    format_retry_diagnostic,
    normalize_arguments,
    percentile,
    strip_code_fence,
    summarize_workers,
    unwrap_finish_payload,
    validate_arguments,
)


def test_package_version() -> None:
    assert __version__ == "0.1.0"


# ---------------------------------------------------------------------------
# schema.py
# ---------------------------------------------------------------------------


def test_schema_validation_pass_and_concise_diagnostics() -> None:
    schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "StartLine": {"type": "integer", "minimum": 1},
        },
        "required": ["path"],
        "additionalProperties": False,
    }
    assert validate_arguments({"path": "a.py", "StartLine": 10}, schema) == []

    errors = validate_arguments({"StartLine": 0, "extra": True}, schema)
    assert len(errors) == 3
    assert any("<root>:" in e and "'path' is a required property" in e for e in errors)
    assert any("StartLine:" in e for e in errors)
    diag = format_retry_diagnostic(errors)
    assert "StartLine:" in diag
    assert "Fix only the reported field(s)" in diag


def test_schema_normalization_keys_ints_numbers_and_string_arrays() -> None:
    schema = {
        "type": "object",
        "properties": {
            "StartLine": {"type": "integer"},
            "EndLine": {"type": "integer"},
            "Ratio": {"type": "number"},
            "queries": {"type": "array", "items": {"type": "string"}},
            "tags": {"type": "array", "items": {"type": "string"}},
        },
    }
    raw = {
        "start_line": "1564",
        "endline": "-5",
        "ratio": "0.75",
        "queries": "def foo",
        "tags": '["alpha", "beta"]',
    }
    norm, count = normalize_arguments(raw, schema)
    # Original input is never mutated.
    assert "start_line" in raw and raw["start_line"] == "1564"
    assert norm == {
        "StartLine": 1564,
        "EndLine": -5,
        "Ratio": 0.75,
        "queries": ["def foo"],
        "tags": ["alpha", "beta"],
    }
    assert count == 8  # 3 key renames + 5 value coercions
    assert validate_arguments(norm, schema) == []


def test_schema_rejects_bool_float_and_nondigit_into_int_and_nonfinite_number() -> None:
    schema = {
        "type": "object",
        "properties": {
            "count": {"type": "integer"},
            "weight": {"type": "number"},
        },
    }
    for bad in (True, False, "1.5", "abc", 1.5):
        norm, count = normalize_arguments({"count": bad}, schema)
        assert count == 0
        assert norm["count"] is bad
        errs = validate_arguments(norm, schema)
        assert errs and errs[0].startswith("count:")

    for bad_num in ("NaN", "inf", "-Infinity", True):
        norm, count = normalize_arguments({"weight": bad_num}, schema)
        assert count == 0
        assert validate_arguments(norm, schema)


def test_schema_code_fence_and_finish_unwrap() -> None:
    fenced = '```json\n{"status": "done", "count": "3"}\n```'
    assert strip_code_fence(fenced) == '{"status": "done", "count": "3"}'

    schema = {
        "type": "object",
        "properties": {
            "status": {"type": "string"},
            "count": {"type": "integer"},
        },
        "required": ["status", "count"],
    }
    unwrapped, count = unwrap_finish_payload(fenced, schema)
    assert unwrapped == {"status": "done", "count": 3}
    assert count == 2
    assert validate_arguments(unwrapped, schema) == []


# ---------------------------------------------------------------------------
# context.py
# ---------------------------------------------------------------------------


def test_context_watermarks_262k_vs_131k() -> None:
    pol = ContextPolicy()
    # 512K with 32768 max_tokens -> flat 0.70 / 0.85 dominates both stages
    s1_512, s2_512 = compute_watermarks(524_288, 32_768, pol)
    assert s1_512 == int(0.70 * 524_288)
    assert s2_512 == int(0.85 * 524_288)

    # 262K with 28672 max_tokens -> Stage-1 hits flat 0.70, Stage-2 trims slightly to honor reserve
    s1_262, s2_262 = compute_watermarks(262_144, 28_672, pol)
    eff_cap_262 = 262_144 - 28_672 - 2048
    assert s1_262 == int(0.70 * 262_144)
    assert s2_262 == min(int(0.85 * 262_144), int(0.92 * eff_cap_262))
    assert s2_262 == 212_910

    # 131K with 36864 max_tokens -> reserve-aware cap tightens below flat ratios on both stages
    s1_131, s2_131 = compute_watermarks(131_072, 36_864, pol)
    eff_cap = 131_072 - 36_864 - 2048
    assert s1_131 == int(0.80 * eff_cap)
    assert s2_131 == int(0.92 * eff_cap)
    assert s1_131 < int(0.70 * 131_072)
    assert s2_131 < int(0.85 * 131_072)


def test_token_estimator_dynamic_calibration() -> None:
    est = TokenEstimator(bytes_per_token=3.2)
    assert est.bytes_per_token == pytest.approx(3.2)
    # First calibration updates directly
    ratio = est.calibrate(4000, 1000)
    assert ratio == pytest.approx(4.0)
    # Second calibration blends EMA
    ratio2 = est.calibrate(2000, 1000)
    assert ratio2 == pytest.approx(3.0)
    # Extreme values are clamped
    assert est.calibrate(100_000, 10) <= 8.0
    assert est.calibrate(10, 100_000) >= 1.0


def _build_conversation(num_turns: int, tool_len: int) -> list[dict]:
    msgs: list[dict] = [
        {"role": "system", "content": "You are a worker."},
        {"role": "user", "content": "Turn 0 task prompt."},
    ]
    for i in range(num_turns):
        call_id = f"call_{i}"
        path = "dup.py" if i in (0, 2) else f"file_{i}.py"
        msgs.append(
            {
                "role": "assistant",
                "content": f"Step {i}",
                "reasoning": f"long thinking {i} " * 40,
                "reasoning_content": f"fallback thinking {i}",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": "read_file",
                            "arguments": json.dumps({"Path": path, "StartLine": 1, "EndLine": 50}),
                        },
                    }
                ],
            }
        )
        body = (f"HEAD_{i}_" + ("x" * tool_len) + f"_TAIL_{i}")
        msgs.append({"role": "tool", "tool_call_id": call_id, "content": body})
    return msgs


def test_context_append_only_below_stage1() -> None:
    msgs = _build_conversation(num_turns=6, tool_len=500)
    before_json = json.dumps(msgs, ensure_ascii=False, separators=(",", ":"))
    est = TokenEstimator()
    res = compact_messages(msgs, max_model_len=262_144, max_tokens=28_672, estimator=est)
    assert res.edited is False
    assert res.stage == 0
    assert res.messages is msgs
    assert json.dumps(res.messages, ensure_ascii=False, separators=(",", ":")) == before_json


def test_context_stage1_batch_edit_and_stage2_fallback() -> None:
    msgs = _build_conversation(num_turns=8, tool_len=6000)
    orig_snapshot = json.dumps(msgs, ensure_ascii=False)
    est = TokenEstimator(bytes_per_token=1.0)
    # Choose window so Stage-1 triggers cleanly, leaving Stage-2 above compacted size.
    pol = ContextPolicy(keep_recent_turns=4, middle_head_chars=2000, middle_tail_chars=2000)
    full_tokens = est.estimate_messages(msgs)
    max_len = int(full_tokens / 0.72)

    res = compact_messages(msgs, max_model_len=max_len, max_tokens=4096, estimator=est, policy=pol)
    # Original list was never mutated
    assert json.dumps(msgs, ensure_ascii=False) == orig_snapshot
    assert res.edited is True
    assert res.stage == 1
    assert res.reasoning_stripped == 4  # turns 0..3 stripped, turns 4..7 preserved
    assert res.deduped_reads == 1  # turn 0 dup.py superseded by turn 2 dup.py
    assert res.trimmed_tool_outputs == 3  # turns 1, 2, 3 trimmed head+tail

    # Turn 0 preserved, roles/alternation intact
    assert [m["role"] for m in res.messages] == [m["role"] for m in msgs]
    assert res.messages[1]["content"] == "Turn 0 task prompt."
    # Deduplicated stub on turn 0 tool output
    assert "DEDUPLICATED read_file: dup.py" in res.messages[3]["content"]
    # Head+tail preserved on turn 1 tool output
    t1_content = res.messages[5]["content"]
    assert t1_content.startswith("HEAD_1_")
    assert t1_content.endswith("_TAIL_1")
    assert "...[truncated " in t1_content
    # Recent 4 turns keep their reasoning verbatim
    for turn_idx in (4, 5, 6, 7):
        msg_idx = 2 + turn_idx * 2
        assert "reasoning" in res.messages[msg_idx]

    # Force Stage-2 emergency fallback by setting an artificially tight window.
    s2_max_len = int(res.est_tokens_after / 0.90)
    res_s2 = compact_messages(msgs, max_model_len=s2_max_len, max_tokens=2048, estimator=est, policy=pol)
    assert res_s2.edited is True
    assert res_s2.stage == 2
    assert res_s2.reasoning_stripped == 6  # keeps only last 2 turns (6, 7)
    # Turn 4 (now middle under Stage-2) gets 750+750 head+tail trim
    t4_content = res_s2.messages[2 + 4 * 2 + 1]["content"]
    assert t4_content.startswith("HEAD_4_") and t4_content.endswith("_TAIL_4")
    assert len(t4_content) < 1600
    # Last 2 turns keep reasoning
    for turn_idx in (6, 7):
        assert "reasoning" in res_s2.messages[2 + turn_idx * 2]


# ---------------------------------------------------------------------------
# trajectory.py
# ---------------------------------------------------------------------------


def test_trajectory_writer_and_pareto_summary(tmp_path: Path) -> None:
    log_path = tmp_path / "traj" / "run.jsonl"
    with TrajectoryWriter(log_path, flush_each_turn=True) as writer:
        writer.record({"event": "start", "operator": "op_a"})
        writer.record({"event": "turn", "reasoning_tokens": 1200})

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    parsed = [json.loads(line) for line in lines]
    assert parsed[0]["event"] == "start" and "ts" in parsed[0]
    assert parsed[1]["reasoning_tokens"] == 1200
    assert b"\r" not in log_path.read_bytes()

    assert percentile([], 50) is None
    assert percentile([10, 20, 30, 40], 50) == pytest.approx(25.0)
    assert percentile([10, 20, 30, 40], 95) == pytest.approx(38.5)

    w1 = WorkerSummary(
        operator="alpha",
        turns=[
            TurnMetrics(operator="alpha", reasoning_tokens=100, arg_norm_count=2, tool_errors=["err1", "err1", "err2"]),
            TurnMetrics(operator="alpha", reasoning_tokens=200, budget_saturated=True, context_edited=True, schema_retry=True),
        ],
    )
    w2 = {
        "operator": "beta",
        "turns": [
            {"reasoning_tokens": 500, "tool_errors": ["e3", "e4", "e5", "e6", "e7", "e8"]},
        ],
    }
    summary = summarize_workers([w1, w2])
    alpha = summary["operators"]["alpha"]
    assert alpha["calls"] == 1
    assert alpha["turns"] == 2
    assert alpha["reasoning_tokens"]["p50"] == pytest.approx(150.0)
    assert alpha["reasoning_tokens"]["max"] == pytest.approx(200.0)
    assert alpha["budget_saturation_count"] == 1
    assert alpha["saturation_rate"] == pytest.approx(0.5)
    assert alpha["context_edits_count"] == 1
    assert alpha["arg_norm_count"] == 2
    assert alpha["schema_retries"] == 1
    assert alpha["tool_error_count"] == 3
    assert alpha["sample_tool_errors"] == ["err1", "err2"]

    beta = summary["operators"]["beta"]
    assert len(beta["sample_tool_errors"]) == 5  # capped at 5 distinct samples
    assert summary["overall"]["turns"] == 3


# ---------------------------------------------------------------------------
# client.py
# ---------------------------------------------------------------------------


def _make_registry(tmp_path: Path) -> ProfileRegistry:
    model_dir = tmp_path / "profiles" / "sample-model"
    model_dir.mkdir(parents=True)
    presets_file = model_dir / "presets.json"
    presets_file.write_text(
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


def test_budget_clamping_and_omission_below_floor() -> None:
    max_tok, budget, clamped = clamp_budgets(32768, 16384, max_model_len=262144, estimated_prompt_tokens=10000)
    assert (max_tok, budget, clamped) == (32768, 16384, False)

    # Tight remaining context clamps both max_tokens and budget
    max_tok2, budget2, clamped2 = clamp_budgets(32768, 16384, max_model_len=10000, estimated_prompt_tokens=4000)
    assert clamped2 is True
    assert max_tok2 == 3952  # 10000 - 4000 - 2048
    assert budget2 == 3440  # 3952 - 512

    # Extremely tight context drops budget below 1024 -> omit cleanly
    max_tok3, budget3, clamped3 = clamp_budgets(32768, 16384, max_model_len=5000, estimated_prompt_tokens=2000)
    assert clamped3 is True
    assert max_tok3 == 952
    assert budget3 is None


def test_client_preset_contract_and_model_detection(tmp_path: Path) -> None:
    reg = _make_registry(tmp_path)
    assert reg.list_presets() == ["sample-high", "sample-none"]
    with pytest.raises(KeyError, match="Unknown Preset"):
        reg.get_preset("does-not-exist")

    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "served-id", "max_model_len": 262144}]})
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": "ok",
                            "reasoning_content": "fallback think",
                            "tool_calls": [],
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 30,
                    "completion_tokens_details": {"reasoning_tokens": 12},
                },
            },
        )

    async def run() -> None:
        cfg = ClientConfig(stream=False)
        async with InferenceClient(cfg, registry=reg, transport=httpx.MockTransport(handler)) as client:
            info = await client.detect_model_info()
            assert info.model_id == "served-id"
            assert info.max_model_len == 262144

            resp = await client.chat([{"role": "user", "content": "hi"}], preset="sample-high")
            assert resp.content == "ok"
            assert resp.reasoning == "fallback think"
            assert resp.prompt_tokens == 120
            assert resp.reasoning_tokens == 12
            assert resp.budget_effective == 16384
            assert resp.budget_saturated is False

            # Production chat() rejects raw sampling/budget overrides.
            with pytest.raises(TypeError):
                await client.chat(
                    [{"role": "user", "content": "hi"}],
                    preset="sample-high",
                    thinking_token_budget=2048,  # type: ignore[call-arg]
                )

            # Internal override path supports calibration overrides and omits <1024 budgets.
            await client.chat_with_override(
                [{"role": "user", "content": "hi"}],
                preset="sample-high",
                preset_override={"thinking_token_budget": 16384, "max_tokens": 32768},
                estimated_prompt_tokens=259_000,
            )

    asyncio.run(run())
    assert captured[0]["thinking_token_budget"] == 16384
    assert "thinking_token_budget" not in captured[1]


class _SSEStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes], delay_after: dict[int, float] | None = None) -> None:
        self._chunks = chunks
        self._delay_after = delay_after or {}

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for idx, chunk in enumerate(self._chunks):
            delay = self._delay_after.get(idx)
            if delay:
                await asyncio.sleep(delay)
            yield chunk


def test_client_sse_aggregation_and_reasoning_precedence(tmp_path: Path) -> None:
    reg = _make_registry(tmp_path)
    sse_lines = [
        'data: {"choices":[{"delta":{"reasoning":"primary "}}]}\n\n',
        'data: {"choices":[{"delta":{"reasoning":"think","reasoning_content":"ignored"}}]}\n\n',
        'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n',
        'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"tc1","type":"function","function":{"name":"read_","arguments":"{\\"Path\\":"}}]}}]}\n\n',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"file","arguments":"\\"a.py\\"}"}}]}}]}\n\n',
        'data: {"choices":[{"finish_reason":"tool_calls","delta":{}}]}\n\n',
        'data: {"choices":[],"usage":{"prompt_tokens":50,"completion_tokens":20,"completion_tokens_details":{"reasoning_tokens":16384}}}\n\n',
        "data: [DONE]\n\n",
    ]
    raw_chunks = [line.encode("utf-8") for line in sse_lines]
    captured_body: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_body.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_SSEStream(raw_chunks),
        )

    async def run() -> None:
        cfg = ClientConfig(stream=True)
        async with InferenceClient(cfg, registry=reg, transport=httpx.MockTransport(handler)) as client:
            resp = await client.chat(
                [{"role": "user", "content": "hi"}],
                preset="sample-high",
                model="mock-model",
                max_model_len=262144,
            )
            assert resp.content == "Hello"
            assert resp.reasoning == "primary think"
            assert resp.finish_reason == "tool_calls"
            assert resp.tool_calls == [
                {
                    "id": "tc1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"Path":"a.py"}'},
                }
            ]
            assert resp.prompt_tokens == 50
            assert resp.completion_tokens == 20
            assert resp.reasoning_tokens == 16384
            assert resp.budget_saturated is True

    asyncio.run(run())
    assert captured_body["stream"] is True
    assert captured_body["stream_options"] == {"include_usage": True}


def test_client_first_token_and_stream_idle_timeouts(tmp_path: Path) -> None:
    reg = _make_registry(tmp_path)

    def first_token_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_SSEStream([b'data: {"choices":[{"delta":{"content":"late"}}]}\n\n'], delay_after={0: 0.25}),
        )

    def idle_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_SSEStream(
                [
                    b'data: {"choices":[{"delta":{"content":"start"}}]}\n\n',
                    b'data: {"choices":[{"delta":{"content":"stalled"}}]}\n\n',
                ],
                delay_after={1: 0.25},
            ),
        )

    async def run() -> None:
        cfg_ft = ClientConfig(stream=True, first_token_timeout_s=0.05, stream_idle_timeout_s=1.0, request_timeout_s=2.0)
        async with InferenceClient(cfg_ft, registry=reg, transport=httpx.MockTransport(first_token_handler)) as c1:
            with pytest.raises(ClientTimeoutError) as exc1:
                await c1.chat([{"role": "user", "content": "hi"}], preset="sample-none", model="m")
            assert exc1.value.stage == "first_token"

        cfg_idle = ClientConfig(stream=True, first_token_timeout_s=1.0, stream_idle_timeout_s=0.05, request_timeout_s=2.0)
        async with InferenceClient(cfg_idle, registry=reg, transport=httpx.MockTransport(idle_handler)) as c2:
            with pytest.raises(ClientTimeoutError) as exc2:
                await c2.chat([{"role": "user", "content": "hi"}], preset="sample-none", model="m")
            assert exc2.value.stage == "stream_idle"

    asyncio.run(run())


def test_client_retry_classification(tmp_path: Path) -> None:
    reg = _make_registry(tmp_path)
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    # 503 -> 429 -> disconnect -> 200 (3 retries total)
    attempts = {"count": 0}

    def retryable_handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(503, text="unavailable")
        if attempts["count"] == 2:
            return httpx.Response(429, text="rate limited")
        if attempts["count"] == 3:
            raise httpx.ReadError("connection reset", request=request)
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "stop", "message": {"content": "recovered"}}], "usage": {}},
        )

    async def run_retryable() -> None:
        cfg = ClientConfig(stream=False, transport_max_retries=3, retry_base_delay_s=2.0)
        async with InferenceClient(
            cfg,
            registry=reg,
            transport=httpx.MockTransport(retryable_handler),
            sleep_fn=fake_sleep,
            jitter_fn=lambda _: 0.0,
        ) as client:
            resp = await client.chat([{"role": "user", "content": "hi"}], preset="sample-none", model="m")
            assert resp.content == "recovered"

    asyncio.run(run_retryable())
    assert attempts["count"] == 4
    assert sleeps == [2.0, 4.0, 8.0]

    # Non-retryable 4xx statuses must fail immediately with zero retries.
    for code in (400, 401, 403, 404):
        seen = {"count": 0}

        def bad_handler(request: httpx.Request, status: int = code, counter: dict = seen) -> httpx.Response:
            counter["count"] += 1
            return httpx.Response(status, text="client error")

        async def run_non_retryable() -> None:
            cfg = ClientConfig(stream=False, transport_max_retries=3)
            async with InferenceClient(
                cfg,
                registry=reg,
                transport=httpx.MockTransport(bad_handler),
                sleep_fn=fake_sleep,
            ) as client:
                with pytest.raises(ClientHTTPStatusError) as exc:
                    await client.chat([{"role": "user", "content": "hi"}], preset="sample-none", model="m")
                assert exc.value.status_code == code

        asyncio.run(run_non_retryable())
        assert seen["count"] == 1


def test_client_unified_timeout_defaults_and_budget_saturated_tolerance(tmp_path: Path) -> None:
    cfg = ClientConfig()
    assert cfg.connect_timeout_s == 15.0
    assert cfg.first_token_timeout_s == 600.0
    assert cfg.stream_idle_timeout_s == 600.0
    assert cfg.request_timeout_s == 1800.0
    assert cfg.transport_max_retries == 3
    assert cfg.retry_base_delay_s == 2.0
    assert cfg.safety_margin_tokens == 2048

    from colab_worker.core.client import _build_chat_response

    for delta, expected in ((0, True), (1, True), (2, True), (3, False)):
        resp = _build_chat_response(
            content="ok",
            reasoning="r",
            tool_calls=[],
            finish_reason="stop",
            usage={
                "prompt_tokens": 10,
                "completion_tokens": 20,
                "completion_tokens_details": {"reasoning_tokens": 16384 - delta},
            },
            budget_requested=16384,
            budget_effective=16384,
            budget_clamped=False,
            latency_s=0.1,
        )
        assert resp.budget_saturated is expected, f"delta={delta} expected {expected}"

    resp_none = _build_chat_response(
        content="ok",
        reasoning="r",
        tool_calls=[],
        finish_reason="stop",
        usage={
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "completion_tokens_details": {"reasoning_tokens": 16384},
        },
        budget_requested=None,
        budget_effective=None,
        budget_clamped=False,
        latency_s=0.1,
    )
    assert resp_none.budget_saturated is False
