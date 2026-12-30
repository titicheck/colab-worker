"""Offline unit tests for colab_worker.core.{schema,context,trajectory}."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest
from conftest import run_async

from colab_worker.core.context import (
    _HANDOFF_MARKER,
    ContextPolicy,
    TokenEstimator,
    _apply_compaction_pass,
    _cap_summary_entries,
    _compute_last_read_pos,
    _extract_read_file_key,
    _head_tail_trim,
    _index_tool_calls,
    _is_read_file_error_msg,
    _json_wire_len,
    _trim_tail_tool_outputs,
    build_compaction_summary_messages,
    compact_messages_async,
    compute_watermarks,
)
from colab_worker.core.schema import (
    _normalize_value,
    _try_parse_json,
    format_retry_diagnostic,
    normalize_arguments,
    parse_json_strict,
    strip_code_fence,
    unwrap_finish_payload,
    validate_arguments,
)
from colab_worker.core.trajectory import (
    TrajectoryWriter,
    TurnMetrics,
    WorkerSummary,
    _record_error,
    percentile,
    summarize_workers,
)


def _build_conversation(num_turns: int, tool_len: int) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = [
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
        msgs.append({"role": "tool", "tool_call_id": call_id, "content": f"HEAD_{i}_" + ("x" * tool_len) + f"_TAIL_{i}"})
    return msgs


# ---------------------------------------------------------------------------
# schema.py
# ---------------------------------------------------------------------------


def test_schema_validation_pass_and_concise_diagnostics() -> None:
    schema = {
        "type": "object",
        "properties": {"path": {"type": "string"}, "StartLine": {"type": "integer", "minimum": 1}},
        "required": ["path"],
        "additionalProperties": False,
    }
    assert validate_arguments({"path": "a.py", "StartLine": 10}, schema) == []
    errors = validate_arguments({"StartLine": 0, "extra": True}, schema)
    assert len(errors) == 3
    assert any("<root>:" in e and "'path' is a required property" in e for e in errors)
    assert any("StartLine:" in e for e in errors)
    diag = format_retry_diagnostic(errors)
    assert "StartLine:" in diag and "Fix only the reported field(s)" in diag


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
    raw = {"start_line": "1564", "endline": "-5", "ratio": "0.75", "queries": "def foo", "tags": '["alpha", "beta"]'}
    norm, count = normalize_arguments(raw, schema)
    assert "start_line" in raw and raw["start_line"] == "1564"
    assert norm == {"StartLine": 1564, "EndLine": -5, "Ratio": 0.75, "queries": ["def foo"], "tags": ["alpha", "beta"]}
    assert count == 8 and validate_arguments(norm, schema) == []


def test_schema_rejects_bool_float_and_nondigit_into_int_and_nonfinite_number() -> None:
    schema = {"type": "object", "properties": {"count": {"type": "integer"}, "weight": {"type": "number"}}}
    for bad in (True, False, "1.5", "abc", 1.5):
        norm, count = normalize_arguments({"count": bad}, schema)
        assert count == 0 and norm["count"] is bad
        errs = validate_arguments(norm, schema)
        assert errs and errs[0].startswith("count:")

    for bad_num in ("NaN", "inf", "-Infinity", True):
        norm, count = normalize_arguments({"weight": bad_num}, schema)
        assert count == 0 and validate_arguments(norm, schema)


def test_schema_code_fence_and_finish_unwrap() -> None:
    fenced = '```json\n{"status": "done", "count": "3"}\n```'
    assert strip_code_fence(fenced) == '{"status": "done", "count": "3"}'
    schema = {"type": "object", "properties": {"status": {"type": "string"}, "count": {"type": "integer"}}, "required": ["status", "count"]}
    unwrapped, count = unwrap_finish_payload(fenced, schema)
    assert unwrapped == {"status": "done", "count": 3} and count == 2 and validate_arguments(unwrapped, schema) == []

    # Depth cap & typeless unwrap.
    nested_schema: dict[str, Any] = {"type": "object", "properties": {}}
    cur = nested_schema
    deep_val: dict[str, Any] = {"leaf": "42"}
    for i in range(40):
        nxt: dict[str, Any] = {"type": "object", "properties": {}}
        cur["properties"][f"k{i}"] = nxt
        cur = nxt
    cur["properties"]["leaf"] = {"type": "integer"}
    deep_payload: Any = deep_val
    for i in range(39, -1, -1):
        deep_payload = {f"k{i}": deep_payload}
    assert isinstance(_normalize_value(deep_payload, nested_schema)[0], dict)
    assert unwrap_finish_payload("[1, 2]", None) == ([1, 2], 1)
    assert unwrap_finish_payload('{"count": "7"}', {"properties": {"count": {"type": "integer"}}}) == ({"count": 7}, 2)


def test_schema_strict_json_linear_fence_ascii_and_anyof() -> None:
    # S1:DEF-19: non-finite & >4300-digit ints raise json.JSONDecodeError.
    for bad in ("NaN", "Infinity", "-Infinity", '{"x": NaN}', b'{"x": Infinity}', "9" * 5000):
        with pytest.raises(json.JSONDecodeError):
            parse_json_strict(bad)
    assert parse_json_strict('{"ok": 1.5}') == {"ok": 1.5}
    assert _try_parse_json('{"a": NaN}') == (False, None)

    schema = {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "array"}}}
    assert validate_arguments({"a": float("nan")}, schema)
    assert validate_arguments({"a": float("inf")}, schema)
    assert validate_arguments({"b": [1.0, float("-inf")]}, schema)
    assert validate_arguments({"a": 1.25, "b": [1.0, 2.0]}, schema) == []

    # Oversized integer strings do not crash normalize_arguments.
    huge = "9" * 5000
    norm_args, norm_count = normalize_arguments(
        {"n": huge, "num": huge},
        {"type": "object", "properties": {"n": {"type": "integer"}, "num": {"type": ["integer", "number"]}}},
    )
    assert (norm_args["n"], norm_args["num"], norm_count) == (huge, huge, 0)

    # S1:DEF-33: linear fence scanner.
    assert strip_code_fence('```c++\r\n{"a":1}\r\n  ```  ') == '{"a":1}'
    assert strip_code_fence("```\n```") == ""
    assert strip_code_fence("```py\n```nested\nx\n```\n```") == "```nested\nx\n```"
    unclosed = "```json\n" + ("a" * 10000)
    assert strip_code_fence(unclosed) == unclosed

    # re.ASCII / no-'_' / unique anyOf & oneOf.
    assert normalize_arguments({"n": "1_000", "i": "٣"}, {"type": "object", "properties": {"n": {"type": "number"}, "i": {"type": "integer"}}}) == ({"n": "1_000", "i": "٣"}, 0)
    one_obj = {"anyOf": [{"type": "null"}, {"type": "object", "properties": {"count": {"type": "integer"}}}]}
    two_obj = {"anyOf": [{"type": "object", "properties": {"count": {"type": "integer"}}}, {"type": "object", "properties": {"count": {"type": "string"}}}]}
    assert normalize_arguments({"x": {"count": "5"}}, {"type": "object", "properties": {"x": one_obj}}) == ({"x": {"count": 5}}, 1)
    assert normalize_arguments({"x": {"count": "5"}}, {"type": "object", "properties": {"x": two_obj}}) == ({"x": {"count": "5"}}, 0)


# ---------------------------------------------------------------------------
# context.py
# ---------------------------------------------------------------------------


def test_context_watermarks_262k_vs_131k() -> None:
    # S1:W-04: compute_watermarks returns 2-tuple.
    pol = ContextPolicy()
    assert pol.stage1_eff_ratio == pytest.approx(0.85)
    assert pol.stage2_eff_ratio == pytest.approx(0.92)
    assert (pol.reserve_safety_margin, pol.stage2_summary_max_tokens) == (2048, 8192)
    assert pol.initial_bytes_per_token == pytest.approx(2.4)
    assert TokenEstimator().bytes_per_token == pytest.approx(2.4)

    s1_131, s2_131 = compute_watermarks(131_072, 36_864, pol)
    s1_262, s2_262 = compute_watermarks(262_144, 28_672, pol)
    s1_512, s2_512 = compute_watermarks(524_288, 32_768, pol)
    assert (s1_131, s2_131) == (int(0.85 * (131_072 - 36_864 - 2048)), int(0.92 * (131_072 - 36_864 - 2048)))
    assert (s1_262, s2_262) == (int(0.85 * (262_144 - 28_672 - 2048)), int(0.92 * (262_144 - 28_672 - 2048)))
    assert (s1_512, s2_512) == (int(0.85 * (524_288 - 32_768 - 2048)), int(0.92 * (524_288 - 32_768 - 2048)))
    assert s1_131 < s1_262 < s1_512 and s2_131 < s2_262 < s2_512


def test_token_estimator_calibration_and_tokens_for_bytes() -> None:
    est = TokenEstimator()
    assert est.bytes_per_token == pytest.approx(2.4)
    assert est.tokens_for_bytes(240) == est.estimate_messages([]) + 100 or est.tokens_for_bytes(240) >= 100
    assert est.calibrate(4000, 1000) == pytest.approx(4.0)
    assert est.calibrate(2000, 1000) == pytest.approx(3.0)
    assert est.calibrate(100_000, 10) <= 8.0
    assert est.calibrate(10, 100_000) >= 1.0


def test_context_append_only_below_stage1() -> None:
    msgs = _build_conversation(num_turns=6, tool_len=500)
    before_json = json.dumps(msgs, ensure_ascii=False, separators=(",", ":"))
    res = run_async(compact_messages_async(msgs, max_model_len=262_144, max_tokens=28_672, estimator=TokenEstimator()))
    assert res.edited is False and res.stage == 0 and res.messages is msgs
    assert json.dumps(res.messages, ensure_ascii=False, separators=(",", ":")) == before_json


def test_context_stage1_batch_edit_and_stage2_fallback() -> None:
    msgs = _build_conversation(num_turns=8, tool_len=6000)
    orig_snapshot = json.dumps(msgs, ensure_ascii=False)
    est = TokenEstimator(bytes_per_token=1.0)
    pol = ContextPolicy(keep_recent_turns=4, middle_head_chars=2000, middle_tail_chars=2000)
    max_len = int(est.estimate_messages(msgs) / 0.86) + 4096 + pol.reserve_safety_margin

    res = run_async(compact_messages_async(msgs, max_model_len=max_len, max_tokens=4096, estimator=est, policy=pol))
    assert json.dumps(msgs, ensure_ascii=False) == orig_snapshot
    assert (res.edited, res.stage, res.summarized, res.summary_fallback) == (True, 1, False, False)
    assert (res.reasoning_stripped, res.deduped_reads, res.trimmed_tool_outputs) == (4, 1, 3)
    assert [m["role"] for m in res.messages] == [m["role"] for m in msgs]
    assert res.messages[1]["content"] == "Turn 0 task prompt."
    assert "DEDUPLICATED read_file: dup.py" in res.messages[3]["content"]
    t1_content = res.messages[5]["content"]
    assert t1_content.startswith("HEAD_1_") and t1_content.endswith("_TAIL_1") and "...[truncated " in t1_content
    for turn_idx in (4, 5, 6, 7):
        assert "reasoning" in res.messages[2 + turn_idx * 2]

    # S1:CUT-09: Stage-2 emergency fallback.
    s2_max_len = int(res.est_tokens_after / 0.94) + 2048 + pol.reserve_safety_margin
    res_s2 = run_async(compact_messages_async(msgs, max_model_len=s2_max_len, max_tokens=2048, estimator=est, policy=pol))
    assert (res_s2.edited, res_s2.stage, res_s2.summarized, res_s2.summary_fallback) == (True, 2, False, True)
    assert res_s2.reasoning_stripped == 6
    t4_content = res_s2.messages[2 + 4 * 2 + 1]["content"]
    assert t4_content.startswith("HEAD_4_") and t4_content.endswith("_TAIL_4") and len(t4_content) < 1600
    for turn_idx in (6, 7):
        assert "reasoning" in res_s2.messages[2 + turn_idx * 2]


def test_context_async_hybrid_compaction_summary_and_fallbacks() -> None:
    pol = ContextPolicy(keep_recent_turns=4, middle_head_chars=2000, middle_tail_chars=2000)
    est = TokenEstimator(bytes_per_token=1.0)
    msgs = _build_conversation(num_turns=8, tool_len=6000)
    full_tokens = est.estimate_messages(msgs)

    async def _never_called(_summary_msgs: Any, _max_tok: int) -> str:
        raise AssertionError("summarizer must not be called below Stage-2")

    res_s0 = run_async(compact_messages_async(msgs, max_model_len=int(full_tokens / 0.50) + 4096 + pol.reserve_safety_margin, max_tokens=4096, estimator=est, policy=pol, summarizer=_never_called))
    assert (res_s0.stage, res_s0.edited) == (0, False) and res_s0.messages is msgs

    s1_max_len = int(full_tokens / 0.86) + 4096 + pol.reserve_safety_margin
    res_s1 = run_async(compact_messages_async(msgs, max_model_len=s1_max_len, max_tokens=4096, estimator=est, policy=pol, summarizer=_never_called))
    assert (res_s1.stage, res_s1.edited, res_s1.summarized) == (1, True, False)

    s2_max_len = int(res_s1.est_tokens_after / 0.94) + 2048 + pol.reserve_safety_margin
    captured_msgs: list[dict[str, Any]] = []
    captured_max_tok: list[int] = []
    handoff_body = (
        "## Goal & Constraints\nAudit files.\n"
        "## Verified Facts & Evidence (file:line)\nfile_1.py:1 clean.\n"
        "## Eliminated Branches / Checked & Clean\ndup.py checked.\n"
        "## Open Clues & Anomalies\nNone.\n"
        "## Immediate Next Steps\nFinish review."
    )

    async def _ok_summarizer(summary_msgs: Any, max_tok: int) -> str:
        captured_msgs.extend(summary_msgs)
        captured_max_tok.append(max_tok)
        return handoff_body

    res_s2 = run_async(compact_messages_async(msgs, max_model_len=s2_max_len, max_tokens=2048, estimator=est, policy=pol, summarizer=_ok_summarizer))
    assert (res_s2.stage, res_s2.edited, res_s2.summarized, res_s2.summary_fallback, res_s2.summarized_message_count) == (2, True, True, False, 12)
    assert captured_max_tok == [8192]
    for heading in ("## Goal & Constraints", "## Verified Facts & Evidence (file:line)", "## Eliminated Branches / Checked & Clean", "## Open Clues & Anomalies", "## Immediate Next Steps"):
        assert heading in captured_msgs[0]["content"]
    assert "long thinking" not in captured_msgs[1]["content"]
    assert [m["role"] for m in res_s2.messages] == ["system", "user", "assistant", "user", "assistant", "tool", "assistant", "tool"]
    assert "[CONTEXT COMPACTION HANDOFF" in res_s2.messages[2]["content"] and handoff_body in res_s2.messages[2]["content"]

    msgs_user_tail = _build_conversation(num_turns=6, tool_len=6000) + [{"role": "user", "content": "Follow-up A"}, {"role": "assistant", "content": "Answer A"}]
    res_s1_u = run_async(compact_messages_async(msgs_user_tail, max_model_len=int(est.estimate_messages(msgs_user_tail) / 0.86) + 4096 + 2048, max_tokens=4096, estimator=est, policy=pol))
    res_s2_u = run_async(compact_messages_async(msgs_user_tail, max_model_len=int(res_s1_u.est_tokens_after / 0.94) + 2048 + 2048, max_tokens=2048, estimator=est, policy=pol, summarizer=_ok_summarizer))
    assert res_s2_u.summarized is True and [m["role"] for m in res_s2_u.messages] == ["system", "user", "assistant", "user", "assistant"]
    assert res_s2_u.messages[3]["content"] == "Follow-up A"
    assert len(build_compaction_summary_messages(msgs[2:14], max_input_bytes=2500)[1]["content"]) <= 2500

    async def _boom(_m: Any, _t: int) -> str:
        raise RuntimeError("backend down")

    async def _empty(_m: Any, _t: int) -> str:
        return "   \n  "

    for fn in (_boom, _empty):
        r_fb = run_async(compact_messages_async(msgs, max_model_len=s2_max_len, max_tokens=2048, estimator=est, policy=pol, summarizer=fn))
        assert (r_fb.stage, r_fb.summarized, r_fb.summary_fallback) == (2, False, True)


def test_context_upgrades_goal_utf8_handoff_antithrash_and_fallback_trim() -> None:
    pol = ContextPolicy()
    assert pol.stage1_relief_ratio == pytest.approx(0.80)
    assert (pol.stage2_summary_thinking_cap, pol.stage2_goal_max_bytes) == (4096, 8192)

    goal_msgs = build_compaction_summary_messages([{"role": "assistant", "content": "Checked module A."}, {"role": "user", "content": "Continue."}], goal_prompt="目标" * 3000)
    user_text = goal_msgs[1]["content"]
    assert user_text.index("<task_goal>") < user_text.index("<history>")
    inner_goal = user_text.split("<task_goal>\n", 1)[1].split("\n</task_goal>", 1)[0]
    assert len(inner_goal.encode("utf-8")) <= 8192

    cjk_capped = build_compaction_summary_messages([{"role": "assistant", "content": "中文审计记录" * 500}, {"role": "tool", "tool_call_id": "c1", "content": "详细证据行" * 500}], goal_prompt="排查全部中文注释里的边界问题" * 200, max_input_bytes=3000)
    assert len(cjk_capped[1]["content"].encode("utf-8")) <= 3000

    prior_handoff = "[1] ASSISTANT\n[CONTEXT COMPACTION HANDOFF — 10 earlier messages summarized]\n## Goal & Constraints\nKeep critical evidence intact.\n## Verified Facts & Evidence (file:line)\nfoo.py:42 verified."
    capped_entries = _cap_summary_entries([prior_handoff, "[2] TOOL (read_file, id=t1)\n" + ("X" * 4000), "[3] TOOL (read_file, id=t2)\n" + ("Y" * 4000)], max_input_bytes=1200, handoff_flags=[True, False, False])
    assert len(capped_entries.encode("utf-8")) <= 1200 and prior_handoff in capped_entries and "...[truncated " in capped_entries

    # Stage-1 anti-thrash escalates to Stage-2.
    est = TokenEstimator(bytes_per_token=1.0)
    tiny_save_msgs: list[dict[str, Any]] = [{"role": "system", "content": "sys"}, {"role": "user", "content": "Exact Turn-0 user goal for compaction."}]
    for i in range(6):
        tiny_save_msgs.append({"role": "assistant", "content": f"Step {i} " + ("a" * 3000), "tool_calls": [{"id": f"tc_{i}", "type": "function", "function": {"name": "grep", "arguments": "{}"}}]})
        tiny_save_msgs.append({"role": "tool", "tool_call_id": f"tc_{i}", "content": f"out_{i}_" + ("b" * 3500)})
    tiny_save_msgs[2]["reasoning"] = "r" * 400
    thrash_max_len = int(est.estimate_messages(tiny_save_msgs) / 0.86) + 2048 + pol.reserve_safety_margin
    seen_summary_user: list[str] = []

    async def _cap_sum(summary_msgs: Any, _max_tok: int) -> str:
        seen_summary_user.append(summary_msgs[1]["content"])
        return "## Goal & Constraints\nKept goal.\n## Verified Facts & Evidence (file:line)\nDone."

    res_esc = run_async(compact_messages_async(tiny_save_msgs, max_model_len=thrash_max_len, max_tokens=2048, estimator=est, policy=pol, summarizer=_cap_sum, summary_output_reserve=12288))
    assert (res_esc.stage, res_esc.summarized) == (2, True)
    assert "<task_goal>\nExact Turn-0 user goal for compaction.\n</task_goal>" in seen_summary_user[0]

    # Fallback-branch tail-trim parity.
    fb_msgs: list[dict[str, Any]] = [{"role": "system", "content": "sys"}, {"role": "user", "content": "Turn 0"}]
    for i in range(4):
        fb_msgs.append({"role": "assistant", "content": f"s{i}", "tool_calls": [{"id": f"f{i}", "type": "function", "function": {"name": "read_file", "arguments": f'{{"path":"p{i}.py"}}'}}]})
        fb_msgs.append({"role": "tool", "tool_call_id": f"f{i}", "content": f"H{i}_" + ("Q" * 12000) + f"_T{i}"})
    fb_res = run_async(compact_messages_async(fb_msgs, max_model_len=22000, max_tokens=2048, estimator=TokenEstimator(bytes_per_token=1.0), policy=pol, summarizer=None))
    assert (fb_res.stage, fb_res.summary_fallback) == (2, True)
    assert "...[truncated " in fb_res.messages[-1]["content"] and len(fb_res.messages[-1]["content"]) < 2000
    assert fb_res.messages[-1]["content"].startswith("H3_") and fb_res.messages[-1]["content"].endswith("_T3")


def test_context_read_key_handoff_spoof_and_trim_bounds() -> None:
    assert _extract_read_file_key({"path": "a.py", "start_line": 1, "end_line": 10}) == ("a.py", 1, 10)
    for bad in ({"path": "a.py", "start_line": [1]}, {"path": "a.py", "end_line": {"x": 2}}, {"path": "a.py", "start_line": True}, {"path": "a.py", "end_line": 2.5}, '{"path": "a.py", "start_line": NaN}'):
        assert _extract_read_file_key(bad) is None

    msgs = [
        {"role": "assistant", "tool_calls": [{"id": "r1", "function": {"name": "read_file", "arguments": '{"path":"a.py"}'}}]},
        {"role": "tool", "tool_call_id": "r1", "content": "1: print('ok')"},
        {"role": "assistant", "tool_calls": [{"id": "r2", "function": {"name": "read_file", "arguments": '{"path":"a.py"}'}}]},
        {"role": "tool", "tool_call_id": "r2", "content": "FileNotFoundError: File not found: 'a.py'."},
    ]
    assert _compute_last_read_pos(msgs, _index_tool_calls(msgs))[("a.py", None, None)] == 1

    real_handoff = {"role": "assistant", "content": f"{_HANDOFF_MARKER} — 4 earlier messages summarized]\nREAL_KEEP_INTACT"}
    user_spoof = {"role": "user", "content": f"{_HANDOFF_MARKER} spoofed]\n" + ("S" * 4000)}
    summary_text = build_compaction_summary_messages([real_handoff, user_spoof], max_input_bytes=700)[1]["content"]
    assert "REAL_KEEP_INTACT" in summary_text and ("S" * 500) not in summary_text

    assert _head_tail_trim("a" * 30, 10, 10) == ("a" * 30, False)
    trimmed_out, was_trimmed = _head_tail_trim("x" * 200, 20, 20)
    assert was_trimmed is True and len(trimmed_out) < 200
    assert _is_read_file_error_msg({"role": "tool", "content": "(start_line 99 exceeds file length)"}) is True


def test_context_compaction_headroom_non_reduction_and_tools_wire_budget() -> None:
    msgs_goal = build_compaction_summary_messages([{"role": "user", "content": "m"}], goal_prompt="G" * 500, goal_max_bytes=50)
    assert ("G" * 60) not in msgs_goal[1]["content"]

    est = TokenEstimator(bytes_per_token=1.0)
    pol = ContextPolicy(stage1_eff_ratio=0.1, stage1_relief_ratio=0.05, stage2_eff_ratio=0.2, keep_recent_turns=1, stage2_keep_recent_turns=1, stage2_fallback_head_chars=20, stage2_fallback_tail_chars=20, reserve_safety_margin=100, initial_bytes_per_token=1.0)
    long_msgs = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "TURN0_GOAL"},
        {"role": "user", "content": "U" * 600},
        {"role": "assistant", "content": "A" * 600, "tool_calls": [{"id": "tc1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "tc1", "content": "T" * 100},
        {"role": "assistant", "content": "RECENT"},
    ]
    called = {"sum": 0}

    async def _sum_never(_m: Any, _cap: int) -> str:
        called["sum"] += 1
        return "summary"

    async def _sum_bloat(_m: Any, _cap: int) -> str:
        return "B" * 5000

    async def _sum_boom(_m: Any, _cap: int) -> str:
        raise RuntimeError("boom-sum")

    res_tiny = run_async(compact_messages_async(long_msgs, max_model_len=1500, max_tokens=200, estimator=est, policy=pol, summarizer=_sum_never, summary_output_reserve=1200))
    assert called["sum"] == 0 and res_tiny.summary_fallback is True and "insufficient_headroom" in (res_tiny.summary_error or "")
    assert res_tiny.messages[0]["content"] == "SYS" and res_tiny.messages[1]["content"] == "TURN0_GOAL"
    assert len(res_tiny.messages[2]["content"]) < 600 and len(res_tiny.messages[3]["content"]) < 600
    assert res_tiny.messages[3]["tool_calls"][0]["id"] == "tc1"

    res_bloat = run_async(compact_messages_async(long_msgs, max_model_len=8000, max_tokens=200, estimator=est, policy=pol, summarizer=_sum_bloat, summary_output_reserve=500))
    assert res_bloat.summarized is False and res_bloat.summary_fallback is True and "non_reduction" in (res_bloat.summary_error or "")

    res_err = run_async(compact_messages_async(long_msgs, max_model_len=8000, max_tokens=200, estimator=est, policy=pol, summarizer=_sum_boom, summary_output_reserve=500))
    assert res_err.summary_error == "RuntimeError: boom-sum"

    # Tools wire budget & escape-heavy JSON wire byte capping.
    est2 = TokenEstimator(bytes_per_token=2.0)
    tools = [{"type": "function", "function": {"name": "big_tool", "description": "D" * 1000, "parameters": {"type": "object", "properties": {}}}}]
    assert est2.measure_bytes([{"role": "user", "content": "hello"}], tools=tools) > est2.measure_bytes([{"role": "user", "content": "hello"}]) + 900
    assert est2.estimate_messages([{"role": "user", "content": "hello"}], tools=tools) > est2.estimate_messages([{"role": "user", "content": "hello"}])

    hostile = '\\"\\\n\x00中文🚀' * 200
    capped = build_compaction_summary_messages([{"role": "assistant", "content": hostile}, {"role": "tool", "tool_call_id": "t1", "content": hostile}, {"role": "user", "content": hostile}], goal_prompt=hostile, max_input_bytes=600)
    assert _json_wire_len(capped[1]["content"]) <= 600
    assert _json_wire_len(_cap_summary_entries(['"' * 40 for _ in range(10)], 200)) <= 200

    seen_summary_msgs: list[list[dict[str, Any]]] = []

    async def _cap_summarizer(summary_msgs: Any, _max_tok: int) -> str:
        seen_summary_msgs.append(list(summary_msgs))
        return "## Goal & Constraints\nok"

    big_msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "goal"}] + [
        {"role": "assistant", "content": "A" * 1200}, {"role": "user", "content": "U" * 1200},
        {"role": "assistant", "content": "B" * 1200}, {"role": "user", "content": "V" * 1200},
        {"role": "assistant", "content": "C" * 1200}, {"role": "user", "content": "W" * 1200},
    ]
    huge_tools = [{"type": "function", "function": {"name": "t", "description": "T" * 16000, "parameters": {"type": "object"}}}]
    res_no = run_async(compact_messages_async(big_msgs, max_model_len=12000, max_tokens=1000, estimator=est, policy=ContextPolicy(reserve_safety_margin=1000, stage2_summary_max_tokens=500), summarizer=_cap_summarizer))
    res_with = run_async(compact_messages_async(big_msgs, max_model_len=12000, max_tokens=1000, estimator=est, policy=ContextPolicy(reserve_safety_margin=1000, stage2_summary_max_tokens=500), summarizer=_cap_summarizer, tools=huge_tools))
    assert res_no.stage == 0 and res_with.stage == 2 and seen_summary_msgs
    assert est.measure_bytes(seen_summary_msgs[0]) <= int((12000 - 500 - 1000) * 1.0 * 0.85)


# ---------------------------------------------------------------------------
# trajectory.py
# ---------------------------------------------------------------------------


def test_trajectory_writer_and_pareto_summary(tmp_path: Path) -> None:
    log_path = tmp_path / "traj" / "run.jsonl"
    with TrajectoryWriter(log_path, flush_each_turn=True) as writer:
        writer.record({"event": "start", "operator": "op_a"})
        writer.record({"event": "turn", "reasoning_tokens": 1200})

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and b"\r" not in log_path.read_bytes()
    parsed = [json.loads(line) for line in lines]
    assert parsed[0]["event"] == "start" and "ts" in parsed[0] and parsed[1]["reasoning_tokens"] == 1200

    assert percentile([], 50) is None
    assert percentile([10, 20, 30, 40], 50) == pytest.approx(25.0)
    assert percentile([10, 20, 30, 40], 95) == pytest.approx(38.5)

    w1 = WorkerSummary(
        operator="alpha",
        turns=[
            TurnMetrics(reasoning_tokens=100, arg_norm_count=2, tool_errors=["err1", "err1", "err2"]),
            TurnMetrics(reasoning_tokens=200, budget_saturated=True, context_edited=True, schema_retry=True),
        ],
    )
    w2 = {"operator": "beta", "turns": [{"reasoning_tokens": 500, "tool_errors": ["e3", "e4", "e5", "e6", "e7", "e8"]}]}
    summary = summarize_workers([w1, w2])
    alpha = summary["operators"]["alpha"]
    assert (alpha["calls"], alpha["turns"], alpha["budget_saturation_count"], alpha["context_edits_count"], alpha["arg_norm_count"], alpha["schema_retries"], alpha["tool_error_count"]) == (1, 2, 1, 1, 2, 1, 3)
    assert alpha["reasoning_tokens"]["p50"] == pytest.approx(150.0) and alpha["reasoning_tokens"]["max"] == pytest.approx(200.0)
    assert alpha["saturation_rate"] == pytest.approx(0.5) and alpha["sample_tool_errors"] == ["err1", "err2"]
    assert len(summary["operators"]["beta"]["sample_tool_errors"]) == 5 and summary["overall"]["turns"] == 3


def test_trajectory_bounds_default_str_record_error_and_enospc_close(tmp_path: Path) -> None:
    agg = summarize_workers(
        [
            {"operator": "op_a", "turns": [{"reasoning_tokens": 100}, {"reasoning_tokens": 200}]},
            {"operator": "op_b", "turns": [{"reasoning_tokens": 50}, {"reasoning_tokens": 70}]},
        ]
    )
    assert agg["operators"]["op_a"]["reasoning_tokens"]["count"] == 2 and agg["operators"]["op_b"]["reasoning_tokens"]["count"] == 2

    traj_path = tmp_path / "traj_default_str.jsonl"
    with TrajectoryWriter(traj_path) as writer:
        writer.record({"event": "custom", "path_obj": tmp_path / "x.py"})
    assert json.loads(traj_path.read_text(encoding="utf-8").strip())["path_obj"] == str(tmp_path / "x.py")

    ws = WorkerSummary()
    for i in range(7):
        _record_error(ws, f"err-{i}-" + ("z" * 250))
    _record_error(ws, "err-0-" + ("z" * 250))
    assert len(ws.sample_tool_errors) == 5 and all(len(e) == 200 for e in ws.sample_tool_errors)

    # Compaction tokens tracked separately while turns/saturation stay pure.
    ws_cmp = WorkerSummary(
        operator="op1",
        turns=[TurnMetrics(prompt_tokens=10, completion_tokens=5, reasoning_tokens=2, budget_saturated=True)],
        budget_saturation_count=1,
        compaction_prompt_tokens=100,
        compaction_completion_tokens=40,
        compaction_reasoning_tokens=9,
    )
    op1 = summarize_workers([ws_cmp])["operators"]["op1"]
    assert (op1["turns"], op1["compaction_prompt_tokens"], op1["compaction_completion_tokens"], op1["compaction_reasoning_tokens"], op1["prompt_tokens"], op1["completion_tokens"]) == (1, 100, 40, 9, 110, 45)
    assert op1["saturation_rate"] == pytest.approx(1.0)

    # TrajectoryWriter.close() releases raw FD even when flush raises ENOSPC.
    enospc_path = tmp_path / "enospc_close.jsonl"
    raw = io.FileIO(enospc_path, "a")
    buf = io.BufferedWriter(raw)

    class _FailFlushWrapper(io.TextIOWrapper):
        def flush(self) -> None:
            raise OSError(28, "No space left on device")

    writer_enospc = TrajectoryWriter(enospc_path, flush_each_turn=False)
    writer_enospc._fh.close()
    wrapper = _FailFlushWrapper(buf, encoding="utf-8", newline="\n")
    writer_enospc._fh = wrapper
    writer_enospc.record({"event": "x"}, flush=False)
    with pytest.raises(OSError):
        writer_enospc.close()
    assert raw.closed is True and wrapper.closed is True


def test_parse_json_strict_rejects_overflow_floats() -> None:
    for raw in ("1e400", "-1e400", '{"x": 1e309}'):
        with pytest.raises(json.JSONDecodeError, match="Non-finite JSON float"):
            parse_json_strict(raw)
    assert parse_json_strict("1.5e2") == 150.0


def test_context_duplicate_tool_call_id_and_stage2_arg_stub_regression() -> None:
    # Reused tool_call_id across two turns must map by 0-based position without leakage.
    dup_msgs: list[dict[str, Any]] = [
        {"role": "assistant", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"dup.py"}'}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "1: first"},
        {"role": "assistant", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "grep", "arguments": '{"pattern":"x"}'}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "match"},
    ]
    tool_idx = _index_tool_calls(dup_msgs)
    assert tool_idx == {1: ("read_file", ("dup.py", None, None)), 3: ("grep", None)}
    assert _compute_last_read_pos(dup_msgs, tool_idx) == {("dup.py", None, None): 1}

    # Verify summary entry numbering [2]/[4] lines up with 0-based tool_index positions 1/3.
    summary_body = build_compaction_summary_messages(dup_msgs)[1]["content"]
    assert "[2] TOOL (read_file, id=call_1)" in summary_body
    assert "[4] TOOL (grep, id=call_1)" in summary_body

    # Non-adjacent user message resets active call map so stale IDs cannot leak.
    leaked_msgs = [
        {"role": "assistant", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a.py"}'}}]},
        {"role": "user", "content": "interrupt"},
        {"role": "tool", "tool_call_id": "call_1", "content": "1: orphan"},
    ]
    assert _index_tool_calls(leaked_msgs) == {}

    # Stage-2 deduplication + middle/tail oversized tool_calls[].function.arguments stub parity.
    big_args = json.dumps({"payload": "X" * 200})
    conv: list[dict[str, Any]] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "goal"},
        {"role": "assistant", "content": "m", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"dup.py"}'}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "1: old"},
        {"role": "assistant", "content": "m2", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "edit_file", "arguments": big_args}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
        {"role": "assistant", "content": "t1", "tool_calls": [{"id": "call_2", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"dup.py"}'}}]},
        {"role": "tool", "tool_call_id": "call_2", "content": "1: latest"},
        {"role": "assistant", "content": "t2", "tool_calls": [{"id": "call_3", "type": "function", "function": {"name": "write_file", "arguments": big_args}}]},
        {"role": "tool", "tool_call_id": "call_3", "content": "written"},
    ]
    orig_mid_args = conv[4]["tool_calls"][0]["function"]["arguments"]
    orig_tail_args = conv[8]["tool_calls"][0]["function"]["arguments"]

    c_idx = _index_tool_calls(conv)
    last_read = _compute_last_read_pos(conv, c_idx)
    assert last_read == {("dup.py", None, None): 7}
    compacted, _, deduped, trimmed = _apply_compaction_pass(conv, 2, 20, 20, c_idx, last_read, trim_non_tool=True)
    assert deduped == 1 and trimmed == 1
    assert "[DEDUPLICATED read_file: dup.py" in compacted[3]["content"]
    mid_stub_str = compacted[4]["tool_calls"][0]["function"]["arguments"]
    assert mid_stub_str == json.dumps({"_truncated": True, "original_chars": len(big_args)}, separators=(",", ":"))
    assert json.loads(mid_stub_str) == {"_truncated": True, "original_chars": len(big_args)}
    assert conv[4]["tool_calls"][0]["function"]["arguments"] == orig_mid_args

    tail_in = conv[8:]
    trimmed_tail, tail_trimmed = _trim_tail_tool_outputs(tail_in, 20, 20)
    assert tail_trimmed == 1
    tail_stub_str = trimmed_tail[0]["tool_calls"][0]["function"]["arguments"]
    assert tail_stub_str == mid_stub_str
    assert json.loads(tail_stub_str) == {"_truncated": True, "original_chars": len(big_args)}
    assert conv[8]["tool_calls"][0]["function"]["arguments"] == orig_tail_args
