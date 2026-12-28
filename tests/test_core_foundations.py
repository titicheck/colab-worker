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
    build_compaction_summary_messages,
    clamp_budgets,
    compact_messages,
    compact_messages_async,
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
    assert pol.stage1_eff_ratio == pytest.approx(0.85)
    assert pol.stage2_eff_ratio == pytest.approx(0.92)
    assert pol.reserve_safety_margin == 2048
    assert pol.stage2_summary_max_tokens == 8192
    assert pol.initial_bytes_per_token == pytest.approx(2.4)
    assert TokenEstimator().bytes_per_token == pytest.approx(2.4)

    # Monotonic eff_input_cap = max_model_len - max_tokens - 2048 across 131K / 262K / 512K.
    s1_131, s2_131 = compute_watermarks(131_072, 36_864, pol)
    s1_262, s2_262 = compute_watermarks(262_144, 28_672, pol)
    s1_512, s2_512 = compute_watermarks(524_288, 32_768, pol)

    eff_131 = 131_072 - 36_864 - 2048
    eff_262 = 262_144 - 28_672 - 2048
    eff_512 = 524_288 - 32_768 - 2048

    assert (s1_131, s2_131) == (int(0.85 * eff_131), int(0.92 * eff_131))
    assert (s1_262, s2_262) == (int(0.85 * eff_262), int(0.92 * eff_262))
    assert (s1_512, s2_512) == (int(0.85 * eff_512), int(0.92 * eff_512))
    assert s1_131 < s1_262 < s1_512
    assert s2_131 < s2_262 < s2_512
    assert s1_131 < s2_131 and s1_262 < s2_262 and s1_512 < s2_512


def test_token_estimator_dynamic_calibration() -> None:
    est = TokenEstimator()
    assert est.bytes_per_token == pytest.approx(2.4)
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
    # Choose window so Stage-1 (0.85 * eff_input_cap) triggers cleanly, leaving Stage-2 above compacted size.
    pol = ContextPolicy(keep_recent_turns=4, middle_head_chars=2000, middle_tail_chars=2000)
    full_tokens = est.estimate_messages(msgs)
    max_len = int(full_tokens / 0.86) + 4096 + pol.reserve_safety_margin

    res = compact_messages(msgs, max_model_len=max_len, max_tokens=4096, estimator=est, policy=pol)
    # Original list was never mutated
    assert json.dumps(msgs, ensure_ascii=False) == orig_snapshot
    assert res.edited is True
    assert res.stage == 1
    assert res.summarized is False
    assert res.summary_fallback is False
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
    s2_max_len = int(res.est_tokens_after / 0.94) + 2048 + pol.reserve_safety_margin
    res_s2 = compact_messages(msgs, max_model_len=s2_max_len, max_tokens=2048, estimator=est, policy=pol)
    assert res_s2.edited is True
    assert res_s2.stage == 2
    assert res_s2.summarized is False
    assert res_s2.summary_fallback is True
    assert res_s2.reasoning_stripped == 6  # keeps only last 2 turns (6, 7)
    # Turn 4 (now middle under Stage-2) gets 750+750 head+tail trim
    t4_content = res_s2.messages[2 + 4 * 2 + 1]["content"]
    assert t4_content.startswith("HEAD_4_") and t4_content.endswith("_TAIL_4")
    assert len(t4_content) < 1600
    # Last 2 turns keep reasoning
    for turn_idx in (6, 7):
        assert "reasoning" in res_s2.messages[2 + turn_idx * 2]


def test_context_async_hybrid_compaction_summary_and_fallbacks() -> None:
    pol = ContextPolicy(keep_recent_turns=4, middle_head_chars=2000, middle_tail_chars=2000)
    est = TokenEstimator(bytes_per_token=1.0)
    msgs = _build_conversation(num_turns=8, tool_len=6000)
    full_tokens = est.estimate_messages(msgs)

    # 1. Strictly append-only below 0.85 * eff_input_cap
    async def _never_called(summary_msgs, max_tok):
        raise AssertionError("summarizer must not be called below Stage-2")

    res_s0 = asyncio.run(
        compact_messages_async(
            msgs,
            max_model_len=int(full_tokens / 0.50) + 4096 + pol.reserve_safety_margin,
            max_tokens=4096,
            estimator=est,
            policy=pol,
            summarizer=_never_called,
        )
    )
    assert res_s0.stage == 0 and res_s0.edited is False and res_s0.messages is msgs

    # 2. Stage-1 micro-compaction does NOT invoke summarizer
    s1_max_len = int(full_tokens / 0.86) + 4096 + pol.reserve_safety_margin
    res_s1 = asyncio.run(
        compact_messages_async(
            msgs,
            max_model_len=s1_max_len,
            max_tokens=4096,
            estimator=est,
            policy=pol,
            summarizer=_never_called,
        )
    )
    assert res_s1.stage == 1 and res_s1.edited is True and res_s1.summarized is False

    # 3. Stage-2 happy path with assistant-starting kept tail (needs trailing user bridge)
    s2_max_len = int(res_s1.est_tokens_after / 0.94) + 2048 + pol.reserve_safety_margin
    captured_msgs: list[dict] = []
    captured_max_tok: list[int] = []
    handoff_body = (
        "## Goal & Constraints\nAudit files.\n"
        "## Verified Facts & Evidence (file:line)\nfile_1.py:1 clean.\n"
        "## Eliminated Branches / Checked & Clean\ndup.py checked.\n"
        "## Open Clues & Anomalies\nNone.\n"
        "## Immediate Next Steps\nFinish review."
    )

    async def _ok_summarizer(summary_msgs, max_tok):
        captured_msgs.extend(summary_msgs)
        captured_max_tok.append(max_tok)
        return handoff_body

    res_s2 = asyncio.run(
        compact_messages_async(
            msgs,
            max_model_len=s2_max_len,
            max_tokens=2048,
            estimator=est,
            policy=pol,
            summarizer=_ok_summarizer,
        )
    )
    assert res_s2.stage == 2
    assert res_s2.edited is True
    assert res_s2.summarized is True
    assert res_s2.summary_fallback is False
    assert res_s2.summarized_message_count == 12  # 6 turns * 2 msgs
    assert captured_max_tok == [8192]
    # Summary prompt requests all 5 sections and strips raw reasoning
    sys_prompt = captured_msgs[0]["content"]
    for heading in (
        "## Goal & Constraints",
        "## Verified Facts & Evidence (file:line)",
        "## Eliminated Branches / Checked & Clean",
        "## Open Clues & Anomalies",
        "## Immediate Next Steps",
    ):
        assert heading in sys_prompt
    assert "long thinking" not in captured_msgs[1]["content"]

    # Preserves system, Turn 0, handoff assistant, user bridge, and recent 2 assistant+tool turns
    roles = [m["role"] for m in res_s2.messages]
    assert roles == ["system", "user", "assistant", "user", "assistant", "tool", "assistant", "tool"]
    assert res_s2.messages[1]["content"] == "Turn 0 task prompt."
    assert "[CONTEXT COMPACTION HANDOFF" in res_s2.messages[2]["content"]
    assert handoff_body in res_s2.messages[2]["content"]
    assert "reasoning" in res_s2.messages[4]
    assert "reasoning" in res_s2.messages[6]

    # 4. Stage-2 happy path when kept tail starts with a user message (no duplicate user bridge)
    msgs_user_tail = _build_conversation(num_turns=6, tool_len=6000)
    msgs_user_tail.append({"role": "user", "content": "Follow-up A"})
    msgs_user_tail.append({"role": "assistant", "content": "Answer A"})
    res_s1_u = compact_messages(msgs_user_tail, max_model_len=int(est.estimate_messages(msgs_user_tail) / 0.86) + 4096 + 2048, max_tokens=4096, estimator=est, policy=pol)
    res_s2_u = asyncio.run(
        compact_messages_async(
            msgs_user_tail,
            max_model_len=int(res_s1_u.est_tokens_after / 0.94) + 2048 + 2048,
            max_tokens=2048,
            estimator=est,
            policy=pol,
            summarizer=_ok_summarizer,
        )
    )
    assert res_s2_u.summarized is True
    assert [m["role"] for m in res_s2_u.messages] == ["system", "user", "assistant", "user", "assistant"]
    assert res_s2_u.messages[3]["content"] == "Follow-up A"

    # 5. build_compaction_summary_messages respects max_input_chars
    capped = build_compaction_summary_messages(msgs[2:14], max_input_chars=2500)
    assert len(capped[1]["content"]) <= 2500

    # 6. Fail-closed fallback on summarizer exception
    async def _boom_summarizer(summary_msgs, max_tok):
        raise RuntimeError("backend down")

    res_err = asyncio.run(
        compact_messages_async(
            msgs,
            max_model_len=s2_max_len,
            max_tokens=2048,
            estimator=est,
            policy=pol,
            summarizer=_boom_summarizer,
        )
    )
    assert res_err.stage == 2 and res_err.summarized is False and res_err.summary_fallback is True
    assert len(res_err.messages[2 + 4 * 2 + 1]["content"]) < 1600

    # 7. Fail-closed fallback on empty/whitespace summary
    async def _empty_summarizer(summary_msgs, max_tok):
        return "   \n  "

    res_empty = asyncio.run(
        compact_messages_async(
            msgs,
            max_model_len=s2_max_len,
            max_tokens=2048,
            estimator=est,
            policy=pol,
            summarizer=_empty_summarizer,
        )
    )
    assert res_empty.stage == 2 and res_empty.summarized is False and res_empty.summary_fallback is True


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


def test_profile_registry_compaction_preset(tmp_path: Path) -> None:
    model_dir = tmp_path / "profiles" / "acme-model"
    model_dir.mkdir(parents=True)
    (model_dir / "presets.json").write_text(
        json.dumps(
            {
                "compaction_preset": "acme-fast",
                "presets": {
                    "acme-fast": {"max_tokens": 4096, "temperature": 0.2},
                    "acme-deep": {"max_tokens": 32768, "thinking_token_budget": 8192},
                },
            }
        ),
        encoding="utf-8",
    )
    reg = ProfileRegistry(tmp_path / "profiles")
    assert reg.get_compaction_preset("acme-deep") == "acme-fast"
    assert reg.get_compaction_preset("acme-fast") == "acme-fast"
    assert reg.get_compaction_preset("missing") is None

    # Unregistered target returns None safely.
    reg.register_preset(PresetSpec(name="orphan", max_tokens=2048), compaction_preset="does-not-exist")
    assert reg.get_compaction_preset("orphan") is None

    # Registered target via register_preset().
    reg.register_preset(PresetSpec(name="custom-fast", max_tokens=4096))
    reg.register_preset(PresetSpec(name="custom-main", max_tokens=16384), compaction_preset="custom-fast")
    assert reg.get_compaction_preset("custom-main") == "custom-fast"

    # Real repo profile declares qwen4-low compaction preset and locked Ticket 05 stop-loss budgets.
    real_presets_path = Path(__file__).resolve().parents[1] / "profiles" / "qwen4-35b-a3b" / "presets.json"
    real_reg = ProfileRegistry(auto_discover=False)
    real_reg.load_presets_file(real_presets_path)
    for tier in ("qwen4-none", "qwen4-low", "qwen4-high", "qwen4-xhigh"):
        assert real_reg.get_compaction_preset(tier) == "qwen4-low"
    assert real_reg.get_preset("qwen4-none").thinking_token_budget is None
    assert real_reg.get_preset("qwen4-none").max_tokens == 4096
    assert real_reg.get_preset("qwen4-low").thinking_token_budget == 24576
    assert real_reg.get_preset("qwen4-low").max_tokens == 40960
    assert real_reg.get_preset("qwen4-high").thinking_token_budget == 32768
    assert real_reg.get_preset("qwen4-high").max_tokens == 49152
    assert real_reg.get_preset("qwen4-xhigh").thinking_token_budget == 49152
    assert real_reg.get_preset("qwen4-xhigh").max_tokens == 65536


def test_context_upgrades_goal_utf8_handoff_antithrash_and_fallback_trim() -> None:
    from colab_worker.core.context import _cap_summary_entries, _utf8_len

    pol = ContextPolicy()
    assert pol.stage1_relief_ratio == pytest.approx(0.80)
    assert pol.stage2_summary_thinking_cap == 4096
    assert pol.stage2_goal_max_bytes == 8192

    # Upgrade A: Turn-0 <task_goal> included and capped to 8192 UTF-8 bytes.
    oversized_goal = "目标" * 3000  # 18,000 UTF-8 bytes
    sample_middle = [
        {"role": "assistant", "content": "Checked module A."},
        {"role": "user", "content": "Continue."},
    ]
    goal_msgs = build_compaction_summary_messages(sample_middle, goal_prompt=oversized_goal)
    user_text = goal_msgs[1]["content"]
    assert user_text.index("<task_goal>") < user_text.index("<history>")
    inner_goal = user_text.split("<task_goal>\n", 1)[1].split("\n</task_goal>", 1)[0]
    assert _utf8_len(inner_goal) <= 8192

    # Upgrade B1: Strict UTF-8 byte capping on dense CJK text.
    cjk_msgs = [
        {"role": "assistant", "content": "中文审计记录" * 500},
        {"role": "tool", "tool_call_id": "c1", "content": "详细证据行" * 500},
    ]
    cjk_capped = build_compaction_summary_messages(
        cjk_msgs,
        goal_prompt="排查全部中文注释里的边界问题" * 200,
        max_input_bytes=3000,
    )
    assert _utf8_len(cjk_capped[1]["content"]) <= 3000

    # Upgrade B2: Protect existing [CONTEXT COMPACTION HANDOFF ...] entries before ordinary blobs.
    prior_handoff = (
        "[1] ASSISTANT\n"
        "[CONTEXT COMPACTION HANDOFF — 10 earlier messages summarized]\n"
        "## Goal & Constraints\nKeep critical evidence intact.\n"
        "## Verified Facts & Evidence (file:line)\nfoo.py:42 verified."
    )
    ordinary_1 = "[2] TOOL (read_file, id=t1)\n" + ("X" * 4000)
    ordinary_2 = "[3] TOOL (read_file, id=t2)\n" + ("Y" * 4000)
    capped_entries = _cap_summary_entries([prior_handoff, ordinary_1, ordinary_2], max_input_bytes=1200)
    assert _utf8_len(capped_entries) <= 1200
    assert prior_handoff in capped_entries
    assert "...[truncated " in capped_entries

    # Upgrade A + Upgrade D: Stage-1 anti-thrash escalates to Stage-2 when est_after >= 0.80 * eff_input_cap
    # even though est_after < 0.92 * eff_input_cap!
    msgs = _build_conversation(num_turns=8, tool_len=600)
    est = TokenEstimator(bytes_per_token=1.0)
    s1_only, _, _, _ = (
        compact_messages(
            msgs,
            max_model_len=int(est.estimate_messages(msgs) / 0.86) + 2048 + pol.reserve_safety_margin,
            max_tokens=2048,
            estimator=est,
            policy=pol,
        ).messages,
        0,
        0,
        0,
    )
    # Build a case where Stage-1 saves only a small amount (<5%) so est_after sits between 0.80 and 0.92.
    tiny_save_msgs: list[dict] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Exact Turn-0 user goal for compaction."},
    ]
    for i in range(6):
        tiny_save_msgs.append(
            {
                "role": "assistant",
                "content": f"Step {i} " + ("a" * 3000),
                "tool_calls": [
                    {
                        "id": f"tc_{i}",
                        "type": "function",
                        "function": {"name": "grep", "arguments": "{}"},
                    }
                ],
            }
        )
        # Body length <= 4000 chars so Stage-1 cannot trim it; only small reasoning on oldest turns.
        tiny_save_msgs.append(
            {"role": "tool", "tool_call_id": f"tc_{i}", "content": f"out_{i}_" + ("b" * 3500)}
        )
    tiny_save_msgs[2]["reasoning"] = "r" * 400  # small savings only
    before_est = est.estimate_messages(tiny_save_msgs)
    # Set max_model_len so eff_input_cap makes before_est ~ 0.86 and after_est ~ 0.85 (> 0.80, < 0.92).
    eff_target = int(before_est / 0.86)
    thrash_max_len = eff_target + 2048 + pol.reserve_safety_margin
    seen_summary_user: list[str] = []

    async def _capture_summarizer(summary_msgs, max_tok):
        seen_summary_user.append(summary_msgs[1]["content"])
        return "## Goal & Constraints\nKept goal.\n## Verified Facts & Evidence (file:line)\nDone."

    res_escalated = asyncio.run(
        compact_messages_async(
            tiny_save_msgs,
            max_model_len=thrash_max_len,
            max_tokens=2048,
            estimator=est,
            policy=pol,
            summarizer=_capture_summarizer,
            summary_output_reserve=12288,
        )
    )
    assert res_escalated.stage == 2
    assert res_escalated.summarized is True
    assert seen_summary_user
    assert "<task_goal>\nExact Turn-0 user goal for compaction.\n</task_goal>" in seen_summary_user[0]

    # Pass-3 Guard #2: fallback-branch tail-trim parity when oversized recent tool output pushes est_s2 >= stage2.
    fb_msgs: list[dict] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Turn 0"},
    ]
    for i in range(4):
        fb_msgs.append(
            {
                "role": "assistant",
                "content": f"s{i}",
                "tool_calls": [
                    {"id": f"f{i}", "type": "function", "function": {"name": "read_file", "arguments": f'{{"path":"p{i}.py"}}'}}
                ],
            }
        )
        fb_msgs.append(
            {"role": "tool", "tool_call_id": f"f{i}", "content": f"H{i}_" + ("Q" * 12000) + f"_T{i}"}
        )
    fb_est = TokenEstimator(bytes_per_token=1.0)
    fb_res = asyncio.run(
        compact_messages_async(
            fb_msgs,
            max_model_len=22000,
            max_tokens=2048,
            estimator=fb_est,
            policy=pol,
            summarizer=None,
        )
    )
    assert fb_res.stage == 2
    assert fb_res.summary_fallback is True
    # The very last kept-tail tool message (originally 12,000+ chars) must have been trimmed to 750+750.
    assert "...[truncated " in fb_res.messages[-1]["content"]
    assert len(fb_res.messages[-1]["content"]) < 2000
    assert fb_res.messages[-1]["content"].startswith("H3_")
    assert fb_res.messages[-1]["content"].endswith("_T3")
    _ = s1_only
