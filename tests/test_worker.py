"""Offline tests for colab_worker.core.worker."""

from __future__ import annotations

import ast, asyncio, json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx, pytest
from conftest import chat_resp, models_resp, read_jsonl, scripted_transport, tool_call

from colab_worker.core import (
    AdaptiveConcurrencyController, ClientConfig, InferenceClient, PresetSpec,
    ProfileRegistry, TrajectoryWriter, WorkerExecutionError, WorkerLoopError,
    WorkerPolicy, get_concurrency_controller, reset_concurrency_controllers, run_worker,
)
from colab_worker.core import worker as worker_mod
from colab_worker.core.client import ClientTimeoutError
from colab_worker.core.context import CompactionResult, ContextPolicy, compute_watermarks
from colab_worker.core.tools import ToolRegistry, ToolSpec, register_builtin_tools
from colab_worker.core.tools.builtins import _ACTIVE_PROCESS_TRACKER, ProcessTracker
from colab_worker.core.trajectory import WorkerSummary
from colab_worker.core.worker import (
    RuntimeHooks, WorkerResult, _canonical_call_key, _extract_finish_candidate,
    _resolve_effective_api_key, load_workspace_instructions, sanitize_messages_for_resume,
)


def _make_profile_registry(
    *preset_names: str, reasoning_effort: str | None = "low",
    thinking_token_budget: int | None = 2048, max_tokens: int = 4096, echo_reasoning: bool = False,
) -> ProfileRegistry:
    reg = ProfileRegistry(auto_discover=False)
    for name in preset_names:
        reg.register_preset(PresetSpec(name=name, reasoning_effort=reasoning_effort, thinking_token_budget=thinking_token_budget, max_tokens=max_tokens, echo_reasoning=echo_reasoning))
    return reg


def _make_registry(preset_name: str = "test-tier", *, echo_reasoning: bool = False) -> ProfileRegistry:
    return _make_profile_registry(preset_name, echo_reasoning=echo_reasoning)


def _tr(chat: Any = None, *, models: Any = None, recorded: list[dict[str, Any]] | None = None) -> httpx.MockTransport:
    return scripted_transport(chat=chat, models=models_resp(262144) if models is None else models, metrics=httpx.Response(404), recorded=recorded)


@asynccontextmanager
async def _open_worker(base_url: str, tr: httpx.MockTransport, reg: ProfileRegistry | None = None, **cfg_kw: Any):
    cfg = ClientConfig(base_url=base_url, stream=False, **cfg_kw)
    ctrl = AdaptiveConcurrencyController(base_url, transport=tr)
    async with InferenceClient(cfg, registry=reg or _make_registry(), transport=tr) as cli:
        yield cli, ctrl


async def test_run_worker_multiturn_read_file_and_finish_unwrap(tmp_path: Path) -> None:
    reset_concurrency_controllers()
    (tmp_path / "notes.txt").write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
    traj_path = tmp_path / "traj.jsonl"
    recorded: list[dict[str, Any]] = []
    step = 0

    def chat(_req: httpx.Request) -> httpx.Response:
        nonlocal step
        step += 1
        if step == 1:
            return chat_resp("", reasoning="Checking notes.txt first.", tool_calls=[tool_call("c1", "read_file", {"Path": "notes.txt", "StartLine": "2", "EndLine": "2"})], prompt_tokens=100, completion_tokens=40, reasoning_tokens=10)
        return chat_resp("", tool_calls=[tool_call("c2", "finish", {"result": json.dumps({"line": "beta", "count": "1"})})], prompt_tokens=100, completion_tokens=40, reasoning_tokens=10)

    tr = _tr(chat=chat, recorded=recorded)
    schema = {"type": "object", "properties": {"line": {"type": "string"}, "count": {"type": "integer"}}, "required": ["line", "count"], "additionalProperties": False}
    tool_reg = ToolRegistry(permission_mode="read_only")
    register_builtin_tools(tool_reg, [tmp_path])
    url = "http://127.0.0.1:8000/v1"
    async with _open_worker(url, tr, _make_registry(echo_reasoning=True)) as (client, ctrl):
        with TrajectoryWriter(traj_path) as writer:
            result = await run_worker(url, tmp_path, "test-tier", "Read line 2 of notes.txt and finish.", json_schema=schema, registry=tool_reg, role="reader", operator="op-read", client=client, controller=ctrl, trajectory_writer=writer)
    assert "finish" not in tool_reg.active_tool_names()
    chat_reqs = [r["json"] for r in recorded if r["path"].endswith("/chat/completions")]
    assert (result.status, result.result, result.finish_unwrapped, result.loop_detected) == ("ok", {"line": "beta", "count": 1}, True, False)
    assert result.summary.arg_norm_count >= 5 and len(result.turns) == 2
    assert any(m.get("role") == "tool" and "2: beta" in m.get("content", "") for m in chat_reqs[1]["messages"])
    assert any(m.get("role") == "assistant" and m.get("reasoning") == "Checking notes.txt first." for m in chat_reqs[1]["messages"])
    assert "finish" in [t["function"]["name"] for t in chat_reqs[0]["tools"]]
    assert b"\r" not in traj_path.read_bytes()
    events = read_jsonl(traj_path)
    assert [e["event"] for e in events] == ["turn", "turn", "worker_end"]
    assert events[-1]["status"] == "ok" and events[-1]["finish_unwrapped"] is True


async def test_run_worker_schema_retry_succeeds_then_exhaustion_aborts(tmp_path: Path) -> None:
    reset_concurrency_controllers()
    schema = {"type": "object", "properties": {"answer": {"type": "integer"}}, "required": ["answer"], "additionalProperties": False}
    attempt = 0

    def chat_recover(_req: httpx.Request) -> httpx.Response:
        nonlocal attempt
        attempt += 1
        return chat_resp("", tool_calls=[tool_call(f"f{attempt}", "finish", {"result": {"answer": "oops" if attempt < 3 else 42}})])

    u_ok = "http://127.0.0.1:8001/v1"
    async with _open_worker(u_ok, _tr(chat=chat_recover)) as (client, ctrl):
        res = await run_worker(u_ok, tmp_path, "test-tier", "Give integer answer.", json_schema=schema, policy=WorkerPolicy(schema_max_retries=5), client=client, controller=ctrl)
    assert res.result == {"answer": 42} and res.summary.schema_retries == 2

    traj_path = tmp_path / "retry_fail.jsonl"
    u_fail = "http://127.0.0.1:8002/v1"
    async with _open_worker(u_fail, _tr(chat=chat_resp("", tool_calls=[tool_call("bad", "finish", {"result": {"wrong": True}})]))) as (client, ctrl):
        with TrajectoryWriter(traj_path) as writer:
            with pytest.raises(WorkerExecutionError) as exc_info:
                await run_worker(u_fail, tmp_path, "test-tier", "Always fail schema.", json_schema=schema, policy=WorkerPolicy(schema_max_retries=2), client=client, controller=ctrl, trajectory_writer=writer)
    assert exc_info.value.error_kind == "schema_retries_exceeded" and exc_info.value.summary.schema_retries == 3
    events = read_jsonl(traj_path)
    assert (events[-1]["event"], events[-1]["status"], events[-1]["error_kind"]) == ("worker_end", "error", "schema_retries_exceeded")


async def test_turn_budget_notice_and_sliding_window_loop_guard(tmp_path: Path) -> None:
    reset_concurrency_controllers()
    (tmp_path / "a.txt").write_text("file A", encoding="utf-8")
    (tmp_path / "b.txt").write_text("file B", encoding="utf-8")
    default_pol = WorkerPolicy()
    assert (default_pol.max_turns, default_pol.turn_budget_notice_window, default_pol.worker_timeout_s) == (120, 10, None)
    assert (default_pol.schema_max_retries, default_pol.loop_window, default_pol.loop_warn_count, default_pol.loop_abort_count) == (5, 8, 3, 4)

    rec_notice: list[dict[str, Any]] = []
    turn = 0

    def notice_chat(_req: httpx.Request) -> httpx.Response:
        nonlocal turn
        turn += 1
        return chat_resp("", tool_calls=[tool_call(f"t{turn}", "read_file", {"path": "a.txt", "start_line": turn, "end_line": turn})]) if turn < 4 else chat_resp("done")

    u_n = "http://127.0.0.1:8003/v1"
    async with _open_worker(u_n, _tr(chat=notice_chat, recorded=rec_notice)) as (client, ctrl):
        res = await run_worker(u_n, tmp_path, "test-tier", "Keep reading.", policy=WorkerPolicy(max_turns=4, turn_budget_notice_window=2), client=client, controller=ctrl)
    seen_notice = [r["json"]["messages"] for r in rec_notice if r["path"].endswith("/chat/completions")]
    assert res.result == "done" and not any("[TURN_BUDGET_NOTICE]" in m.get("content", "") for m in seen_notice[1])
    assert any("[TURN_BUDGET_NOTICE] 2 turn(s) remaining" in m.get("content", "") for m in seen_notice[2])
    assert any("[TURN_BUDGET_NOTICE] 1 turn(s) remaining" in m.get("content", "") for m in seen_notice[3])

    traj_path = tmp_path / "loop.jsonl"
    rec_loop: list[dict[str, Any]] = []
    sequence, idx = ["a.txt", "b.txt", "a.txt", "b.txt", "a.txt", "b.txt", "a.txt"], 0

    def loop_chat(_req: httpx.Request) -> httpx.Response:
        nonlocal idx
        target = sequence[idx]
        idx += 1
        return chat_resp("", tool_calls=[tool_call(f"tc{idx}", "read_file", {"path": target})])

    u_l = "http://127.0.0.1:8004/v1"
    async with _open_worker(u_l, _tr(chat=loop_chat, recorded=rec_loop)) as (client, ctrl):
        with TrajectoryWriter(traj_path) as writer:
            with pytest.raises(WorkerLoopError) as exc_loop:
                await run_worker(u_l, tmp_path, "test-tier", "Oscillate.", policy=WorkerPolicy(loop_window=8, loop_warn_count=3, loop_abort_count=4), client=client, controller=ctrl, trajectory_writer=writer)
    seen_loop = [r["json"]["messages"] for r in rec_loop if r["path"].endswith("/chat/completions")]
    assert exc_loop.value.error_kind == "loop_abort" and exc_loop.value.loop_detected is True and idx == 7
    assert any("[LOOP_WARNING]" in m.get("content", "") for m in seen_loop[5]) and read_jsonl(traj_path)[-1]["loop_detected"] is True


async def test_split_timeouts_request_propagation_and_worker_timeout(tmp_path: Path) -> None:
    reset_concurrency_controllers()
    pol = WorkerPolicy(client_config=ClientConfig(request_timeout_s=600.0), worker_timeout_s=None)
    assert pol.resolved_client_config("http://127.0.0.1:8005/v1").request_timeout_s == 600.0 and pol.worker_timeout_s is None

    custom_cfg = ClientConfig(
        base_url="http://old/v1", api_key="orig-key", stream=False, connect_timeout_s=7.0,
        first_token_timeout_s=11.0, stream_idle_timeout_s=13.0, request_timeout_s=19.0,
        transport_max_retries=1, retry_base_delay_s=0.5, min_thinking_budget=2048,
        min_body_reserve=256, safety_margin_tokens=1024, compress_requests=True,
    )
    resolved = WorkerPolicy(client_config=custom_cfg).resolved_client_config("http://new/v1")
    assert (resolved.base_url, resolved.api_key, resolved.connect_timeout_s, resolved.compress_requests) == ("http://new/v1", "orig-key", 7.0, True)

    async def slow_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return models_resp(262144)
        if request.url.path == "/metrics":
            return httpx.Response(404)
        await asyncio.sleep(0.2)
        return chat_resp("too late")

    u_slow = "http://127.0.0.1:8005/v1"
    async with _open_worker(u_slow, httpx.MockTransport(slow_handler)) as (client, ctrl):
        with pytest.raises(WorkerExecutionError) as exc_info:
            await run_worker(u_slow, tmp_path, "test-tier", "Slow request.", policy=WorkerPolicy(worker_timeout_s=0.05), client=client, controller=ctrl)
    assert exc_info.value.error_kind == "worker_timeout"

    def timeout_chat(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=req)

    u_to = "http://127.0.0.1:8152/v1"
    async with _open_worker(u_to, _tr(chat=timeout_chat), transport_max_retries=0) as (client, ctrl):
        with pytest.raises(WorkerExecutionError) as exc_to:
            await run_worker(u_to, tmp_path, "test-tier", "hit timeout", policy=WorkerPolicy(worker_timeout_s=30.0), client=client, controller=ctrl)
    assert exc_to.value.error_kind == "client_error" and isinstance(exc_to.value.__cause__, ClientTimeoutError)


async def test_run_worker_stage2_llm_compaction_override_and_trajectory(tmp_path: Path) -> None:
    (tmp_path / "big.txt").write_text("Z" * 18000, encoding="utf-8", newline="\n")
    handoff = "## Goal & Constraints\nRead big.txt.\n## Verified Facts & Evidence (file:line)\nbig.txt read.\n## Eliminated Branches / Checked & Clean\nNone.\n## Open Clues & Anomalies\nNone.\n## Immediate Next Steps\nConclude."
    ctx_pol = ContextPolicy(stage1_eff_ratio=0.30, stage2_eff_ratio=0.35, keep_recent_turns=1, stage2_keep_recent_turns=1, initial_bytes_per_token=1.0)

    async def _run_case(name: str, reg: ProfileRegistry, ovr: str | None, port: int) -> tuple[WorkerResult, dict[str, Any], list[dict[str, Any]]]:
        reset_concurrency_controllers()
        traj_path, reqs, step = tmp_path / f"compaction_{name}.jsonl", [], 0

        def chat(req: httpx.Request) -> httpx.Response:
            nonlocal step
            payload = json.loads(req.content.decode("utf-8"))
            reqs.append(payload)
            if "tools" not in payload:
                return chat_resp(handoff, prompt_tokens=2000, completion_tokens=60, reasoning_tokens=0)
            step += 1
            return chat_resp("", tool_calls=[tool_call(f"c{step}", "read_file", {"path": "big.txt"})], prompt_tokens=1000 * step, completion_tokens=20, reasoning_tokens=5) if step <= 3 else chat_resp("compaction_ok", prompt_tokens=2500, completion_tokens=15, reasoning_tokens=5)

        url = f"http://127.0.0.1:{port}/v1"
        async with _open_worker(url, _tr(chat=chat, models=models_resp(16000)), reg) as (client, ctrl):
            with TrajectoryWriter(traj_path) as writer:
                res = await run_worker(url, tmp_path, "sample-main", "Read big.txt three times then finish.", policy=WorkerPolicy(context_policy=ctx_pol, compaction_preset=ovr), client=client, controller=ctrl, trajectory_writer=writer)
        return res, [r for r in reqs if "tools" not in r][0], read_jsonl(traj_path)

    reg_d = ProfileRegistry(auto_discover=False)
    reg_d.register_preset(PresetSpec(name="sample-fast", thinking_token_budget=None, max_tokens=4096, temperature=0.25, extra_body={"vendor_mode": "compact-fast"}))
    reg_d.register_preset(PresetSpec(name="sample-low", thinking_token_budget=2048, max_tokens=4096, temperature=0.6, extra_body={"vendor_mode": "compact-low"}))
    reg_d.register_preset(PresetSpec(name="sample-main", thinking_token_budget=4096, max_tokens=8192, temperature=1.0, extra_body={"vendor_mode": "main"}), compaction_preset="sample-fast")

    res1, sreq1, ev1 = await _run_case("declared", reg_d, None, 8120)
    assert (res1.status, res1.result, sreq1["vendor_mode"]) == ("ok", "compaction_ok", "compact-fast") and "thinking_token_budget" not in sreq1 and sreq1["max_tokens"] >= 8192
    assert any(e["event"] == "turn" and e["context_compaction_stage"] == 2 and e["context_summarized"] and e["context_summary_preset"] == "sample-fast" for e in ev1)

    res2, sreq2, ev2 = await _run_case("override_low", reg_d, "sample-low", 8121)
    assert res2.status == "ok" and sreq2["vendor_mode"] == "compact-low" and sreq2["thinking_token_budget"] == 2048 and sreq2["max_tokens"] >= 2560
    assert any(e["event"] == "turn" and e["context_summary_preset"] == "sample-low" for e in ev2)

    reg_bare = ProfileRegistry(auto_discover=False)
    reg_bare.register_preset(PresetSpec(name="sample-main", thinking_token_budget=2048, max_tokens=16384, temperature=0.9, extra_body={"vendor_mode": "bare-main"}))
    res3, sreq3, ev3 = await _run_case("bare_fallback", reg_bare, None, 8122)
    assert res3.status == "ok" and sreq3["vendor_mode"] == "bare-main" and sreq3["thinking_token_budget"] == 2048 and sreq3["max_tokens"] <= 2048 + 8192
    assert any(e["event"] == "turn" and e["context_summary_preset"] == "sample-main" for e in ev3)


async def test_run_worker_compaction_preset_fail_fast_and_thinking_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reset_concurrency_controllers()
    chat_called = False

    def ff_chat(_req: httpx.Request) -> httpx.Response:
        nonlocal chat_called
        chat_called = True
        return chat_resp("should not run")

    u_ff = "http://127.0.0.1:8130/v1"
    async with _open_worker(u_ff, _tr(chat=ff_chat), _make_registry("sample-main")) as (client, ctrl):
        with pytest.raises(WorkerExecutionError, match="nonexistent-tier") as exc_info:
            await run_worker(u_ff, tmp_path, "sample-main", "hi", policy=WorkerPolicy(compaction_preset="nonexistent-tier"), client=client, controller=ctrl)
    assert isinstance(exc_info.value.__cause__, KeyError) and chat_called is False

    captured_reserves: list[int | None] = []
    real_compact = worker_mod.compact_messages_async

    async def spy_compact(*args: Any, **kwargs: Any) -> Any:
        captured_reserves.append(kwargs.get("summary_output_reserve"))
        return await real_compact(*args, **kwargs)

    monkeypatch.setattr(worker_mod, "compact_messages_async", spy_compact)
    ctx_pol = ContextPolicy(stage1_eff_ratio=0.05, stage1_relief_ratio=0.04, stage2_eff_ratio=0.06, keep_recent_turns=1, stage2_keep_recent_turns=1, initial_bytes_per_token=1.0)

    async def _run_capped(reg: ProfileRegistry, preset: str, fname: str, fill: str, port: int) -> list[dict[str, Any]]:
        (tmp_path / fname).write_text(fill * 18000, encoding="utf-8", newline="\n")
        reqs, step = [], 0

        def cap_chat(req: httpx.Request) -> httpx.Response:
            nonlocal step
            payload = json.loads(req.content.decode("utf-8"))
            reqs.append(payload)
            if "tools" not in payload:
                return chat_resp("## Goal & Constraints\nSummary ok.", prompt_tokens=1000)
            step += 1
            return chat_resp("", tool_calls=[tool_call(f"h{step}", "read_file", {"path": fname})], prompt_tokens=len(req.content)) if step <= 3 else chat_resp("done_capped", prompt_tokens=2000)

        url = f"http://127.0.0.1:{port}/v1"
        async with _open_worker(url, _tr(chat=cap_chat, models=models_resp(200000)), reg) as (client, ctrl):
            res = await run_worker(url, tmp_path, preset, f"Read {fname} three times.", policy=WorkerPolicy(context_policy=ctx_pol), client=client, controller=ctrl)
        assert res.result == "done_capped"
        return [r for r in reqs if "tools" not in r]

    reg_cap = ProfileRegistry(auto_discover=False)
    reg_cap.register_preset(PresetSpec(name="cap-low", thinking_token_budget=24576, max_tokens=40960, temperature=1.0))
    reg_cap.register_preset(PresetSpec(name="cap-main", thinking_token_budget=32768, max_tokens=49152, temperature=1.0), compaction_preset="cap-low")
    sum_reqs = await _run_capped(reg_cap, "cap-main", "huge.txt", "M", 8131)
    assert captured_reserves and all(r == 12288 for r in captured_reserves) and (sum_reqs[0]["thinking_token_budget"], sum_reqs[0]["max_tokens"]) == (4096, 12288)

    reg_high = ProfileRegistry(auto_discover=False)
    reg_high.register_preset(PresetSpec(name="bare-high", thinking_token_budget=32768, max_tokens=49152))
    bare_sum = await _run_capped(reg_high, "bare-high", "bare_hi.txt", "Q", 8151)
    assert bare_sum and (bare_sum[0]["thinking_token_budget"], bare_sum[0]["max_tokens"]) == (4096, 12288)


def test_worker_policy_defaults_and_module_boundaries() -> None:
    cfg = WorkerPolicy().resolved_client_config("http://127.0.0.1:8199/v1")
    assert (cfg.connect_timeout_s, cfg.first_token_timeout_s, cfg.stream_idle_timeout_s, cfg.request_timeout_s) == (15.0, 600.0, 600.0, 1800.0)
    worker_src = Path(__file__).resolve().parents[1] / "src" / "colab_worker" / "core" / "worker.py"
    text = worker_src.read_text(encoding="utf-8")
    assert "reasoning_effort" not in text and "preserve_thinking" not in text
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("colab_worker.interfaces")
        elif isinstance(node, ast.Import):
            assert all(not alias.name.startswith("colab_worker.interfaces") for alias in node.names)


async def test_worker_lifecycle_guards_and_compaction_events(tmp_path: Path) -> None:
    base_url = "http://127.0.0.1:8197/v1"
    killed: list[str] = []
    order: list[str] = []

    class _SpyTracker(ProcessTracker):
        def child(self) -> ProcessTracker:
            sub = _SpyTracker()
            sub._parent = self
            self._children.add(sub)
            return sub

        def kill_all(self) -> int:
            killed.append("kill")
            return super().kill_all()

    base_tr = _tr()
    writer = TrajectoryWriter(tmp_path / "flush_guard.jsonl", flush_each_turn=False)
    try:
        async with _open_worker(base_url, base_tr, transport_max_retries=0) as (client, ctrl):
            async def _raw_timeout(*_a: Any, **_kw: Any) -> Any:
                raise TimeoutError("unrelated inner timeout")

            client.chat = _raw_timeout  # type: ignore[method-assign]
            with pytest.raises(WorkerExecutionError) as exc_info:
                await run_worker(base_url, tmp_path, "test-tier", "go", policy=WorkerPolicy(worker_timeout_s=10.0, trajectory_flush_each_turn=True), client=client, controller=ctrl, trajectory_writer=writer)
            assert exc_info.value.error_kind == "client_error" and isinstance(exc_info.value.__cause__, TimeoutError) and writer.flush_each_turn is False
    finally:
        writer.close()

    got_summaries: list[WorkerSummary] = []

    def _kbi_chat(_req: httpx.Request) -> httpx.Response:
        raise KeyboardInterrupt("stop")

    kbi_tr = _tr(chat=_kbi_chat)
    orig_aclose, tok = InferenceClient.aclose, _ACTIVE_PROCESS_TRACKER.set(_SpyTracker())
    try:
        client = InferenceClient(ClientConfig(base_url=base_url, stream=False, transport_max_retries=0), registry=_make_registry(), transport=kbi_tr)
        try:
            with pytest.raises(KeyboardInterrupt):
                await run_worker(base_url, tmp_path, "test-tier", "go", client=client, controller=AdaptiveConcurrencyController(base_url, transport=kbi_tr), hooks=RuntimeHooks(on_summary=lambda s: (got_summaries.append(s), order.append("on_summary"))[0]))
        finally:
            order.append("aclose")
            await orig_aclose(client)
    finally:
        _ACTIVE_PROCESS_TRACKER.reset(tok)
    assert killed and len(got_summaries) == 1 and order.index("on_summary") < order.index("aclose")

    cmp_url, turn_n, events_seen = "http://127.0.0.1:8196/v1", {"n": 0}, []
    target_file = tmp_path / "big_cmp.txt"
    target_file.write_text("X" * 2400, encoding="utf-8")

    def _cmp_chat(req: httpx.Request) -> httpx.Response:
        if "tools" not in json.loads(req.content.decode("utf-8")):
            return chat_resp("## Goal\nshort summary", prompt_tokens=300, completion_tokens=50, reasoning_tokens=11)
        turn_n["n"] += 1
        return chat_resp("", tool_calls=[tool_call(f"c{turn_n['n']}", "read_file", {"path": str(target_file)})], prompt_tokens=100, completion_tokens=20) if turn_n["n"] <= 3 else chat_resp("done", prompt_tokens=80, completion_tokens=10)

    ctx_pol = ContextPolicy(stage1_eff_ratio=0.05, stage1_relief_ratio=0.04, stage2_eff_ratio=0.06, keep_recent_turns=1, stage2_keep_recent_turns=1, initial_bytes_per_token=1.0)
    with TrajectoryWriter(tmp_path / "cmp.jsonl") as w_cmp:
        async with _open_worker(cmp_url, _tr(chat=_cmp_chat, models=models_resp(16000, model_id="m1"))) as (cli_cmp, ctrl_cmp):
            res = await run_worker(cmp_url, tmp_path, "test-tier", "Read big_cmp.txt three times.", policy=WorkerPolicy(context_policy=ctx_pol), client=cli_cmp, controller=ctrl_cmp, trajectory_writer=w_cmp, hooks=RuntimeHooks(on_event=events_seen.append))
    assert len(res.summary.turns) == 4 and res.summary.compaction_prompt_tokens >= 300 and res.summary.compaction_completion_tokens >= 50 and res.summary.compaction_reasoning_tokens >= 11
    cmp_events = [e for e in events_seen if e.get("event") == "compaction"]
    assert cmp_events and all("messages" not in e for e in cmp_events)


async def test_canonical_call_key_finish_collision_and_strict_finish_json(tmp_path: Path) -> None:
    schema = {"type": "object", "properties": {"StartLine": {"type": "integer"}, "path": {"type": "string"}}}
    assert _canonical_call_key("read_file", '{"start_line": "2", "path": "a.py"}', schema) == _canonical_call_key("read_file", {"Path": "a.py", "StartLine": 2}, schema)
    assert _canonical_call_key("weird", "[1, 2]", schema) == ("weird", "[1,2]")
    ok, _, errs = _extract_finish_candidate('{"result": {"score": Infinity}}')
    assert not ok and errs and "invalid JSON" in errs[0]

    reg = ToolRegistry(permission_mode="read_only")
    reg.register(ToolSpec(name="finish", description="custom", parameters={"type": "object", "properties": {}}, handler=lambda: "ok", allowed_modes=frozenset({"read_only"})))
    before_tracker = _ACTIVE_PROCESS_TRACKER.get()
    with pytest.raises(ValueError, match="finish"):
        await run_worker("http://127.0.0.1:8199/v1", tmp_path, "test-tier", "hi", json_schema={"type": "object", "properties": {}}, registry=reg)
    assert _ACTIVE_PROCESS_TRACKER.get() is before_tracker


async def test_non_mutating_shared_writer_and_non_masking_teardown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base_url, seen_attr, flush_flags = "http://127.0.0.1:8196/v1", [], []
    writer = TrajectoryWriter(tmp_path / "shared_nonmut.jsonl", flush_each_turn=False)
    orig_record = writer.record
    writer.record = lambda event, *, flush=None: (seen_attr.append(writer.flush_each_turn), flush_flags.append(flush), orig_record(event, flush=flush))[2]  # type: ignore[method-assign]
    try:
        async with _open_worker(base_url, _tr(chat=chat_resp("ok-done")), transport_max_retries=0) as (client, ctrl):
            r1, r2 = await asyncio.gather(
                run_worker(base_url, tmp_path, "test-tier", "p1", policy=WorkerPolicy(trajectory_flush_each_turn=True), client=client, controller=ctrl, trajectory_writer=writer),
                run_worker(base_url, tmp_path, "test-tier", "p2", policy=WorkerPolicy(trajectory_flush_each_turn=False), client=client, controller=ctrl, trajectory_writer=writer),
            )
        assert r1.text == "ok-done" and r2.text == "ok-done" and writer.flush_each_turn is False
        assert seen_attr and all(v is False for v in seen_attr) and True in flush_flags and False in flush_flags
    finally:
        writer.close()

    hook_events: list[str] = []

    class _BoomWriter(TrajectoryWriter):
        def record(self, event: dict[str, Any], *, flush: bool | None = None) -> None:
            if event.get("event") == "worker_end":
                raise OSError(28, "disk full")
            super().record(event, flush=flush)

    class _FakeOwnedClient(InferenceClient):
        async def aclose(self) -> None:
            raise RuntimeError("aclose boom")

    tr2, bw = _tr(chat=chat_resp("still-ok")), _BoomWriter(tmp_path / "boom_end.jsonl", flush_each_turn=False)
    monkeypatch.setattr(worker_mod, "InferenceClient", lambda cfg, **kw: _FakeOwnedClient(cfg, transport=tr2, **kw))
    try:
        res = await run_worker("http://127.0.0.1:8195/v1", tmp_path, "test-tier", "go", profile_registry=_make_registry(), controller=AdaptiveConcurrencyController("http://127.0.0.1:8195/v1", transport=tr2), trajectory_writer=bw, hooks=RuntimeHooks(on_event=lambda e: hook_events.append(str(e.get("event")))))
    finally:
        bw.close()
    assert res.text == "still-ok" and "worker_end" in hook_events


async def test_reserved_extra_body_mutation_and_model_cache_503_resilience() -> None:
    for key in ("model", "messages", "max_tokens", "stream", "stream_options", "tools", "thinking_token_budget", "echo_reasoning", "temperature", "top_p", "top_k", "presence_penalty", "reasoning_effort"):
        with pytest.raises(ValueError, match=key):
            PresetSpec(name="bad", extra_body={key: "x"})
        with pytest.raises(ValueError, match=key):
            PresetSpec.from_dict("bad", {"extra_body": {key: "x"}})

    reg = ProfileRegistry(auto_discover=False)
    spec = PresetSpec(name="safe", reasoning_effort="low", thinking_token_budget=2048, max_tokens=4096, extra_body={"vendor_opt": 42})
    spec.extra_body.update({"stream": False, "echo_reasoning": True, "thinking_token_budget": 1, "tools": [{"type": "function"}], "stream_options": {"include_usage": False}})
    reg.register_preset(spec)
    recorded: list[dict[str, Any]] = []
    async with InferenceClient(ClientConfig(stream=False), registry=reg, transport=_tr(chat=chat_resp("ok"), models=models_resp(65536, model_id="m-primary"), recorded=recorded)) as client:
        await client.chat([{"role": "user", "content": "hi"}], preset="safe")
    wire = [r["json"] for r in recorded if r["path"].endswith("/chat/completions")][0]
    assert wire["vendor_opt"] == 42 and wire["stream"] is False and wire["thinking_token_budget"] == 2048
    assert "echo_reasoning" not in wire and "tools" not in wire and "stream_options" not in wire

    model_calls, fail_models = 0, True

    def models_seq(_req: httpx.Request) -> httpx.Response:
        nonlocal model_calls
        model_calls += 1
        return httpx.Response(503, text="starting") if fail_models else httpx.Response(200, json={"data": [{"id": "first", "max_model_len": 131072}, {"id": "no-len"}]})

    async with InferenceClient(ClientConfig(stream=False), registry=reg, transport=_tr(chat=chat_resp("ok"), models=models_seq)) as client:
        await client.chat([{"role": "user", "content": "hi"}], preset="safe", model="unlisted-alias", estimated_prompt_tokens=100)
        assert model_calls == 1 and client._default_model_id is None and client._model_info_cache == {}
        fail_models = False
        await client.chat([{"role": "user", "content": "hi"}], preset="safe", model="unlisted-alias", estimated_prompt_tokens=100)
        assert model_calls == 2 and client._default_model_id == "first" and "unlisted-alias" not in client._model_info_cache
        assert "first" in client._model_info_cache and "no-len" in client._model_info_cache
        await client.chat([{"role": "user", "content": "hi"}], preset="safe", model="unlisted-alias", estimated_prompt_tokens=100)
        await client.chat([{"role": "user", "content": "hi"}], preset="safe", model="no-len", estimated_prompt_tokens=100)
        assert model_calls == 2


async def test_worker_tools_est_zero_token_skip_and_post_commit_sat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pol_with_key = WorkerPolicy(client_config=ClientConfig(api_key="pol-secret"))
    c_with_key = InferenceClient(ClientConfig(api_key="client-secret"), registry=ProfileRegistry(auto_discover=False))
    c_empty = InferenceClient(ClientConfig(api_key="EMPTY"), registry=ProfileRegistry(auto_discover=False))
    try:
        assert _resolve_effective_api_key(api_key="arg-key", client=c_with_key, policy=pol_with_key) == "arg-key"
        assert _resolve_effective_api_key(api_key="EMPTY", client=c_with_key, policy=pol_with_key) == "client-secret"
        assert _resolve_effective_api_key(api_key=None, client=c_empty, policy=pol_with_key) == "pol-secret"
        assert _resolve_effective_api_key(api_key="EMPTY", client=c_empty, policy=WorkerPolicy()) is None
    finally:
        await c_with_key.aclose()
        await c_empty.aclose()

    reset_concurrency_controllers()
    seen_est, seen_measure, calibrate_calls = [], [], []
    orig_est, orig_measure, orig_cal = worker_mod.TokenEstimator.estimate_messages, worker_mod.TokenEstimator.measure_bytes, worker_mod.TokenEstimator.calibrate
    monkeypatch.setattr(worker_mod.TokenEstimator, "estimate_messages", lambda self, msgs, *, tools=None: (seen_est.append(tools), orig_est(self, msgs, tools=tools))[1])
    monkeypatch.setattr(worker_mod.TokenEstimator, "measure_bytes", lambda self, msgs, *, tools=None: (seen_measure.append(tools), orig_measure(self, msgs, tools=tools))[1])
    monkeypatch.setattr(worker_mod.TokenEstimator, "calibrate", lambda self, b, t: (calibrate_calls.append((b, t)), orig_cal(self, b, t))[1])

    reg = _make_profile_registry("tier-a", max_tokens=2048, thinking_token_budget=1024)
    url_tools = "http://mock-tools-est.local/v1"
    c_existing = get_concurrency_controller(url_tools, api_key="existing-secret")
    async with _open_worker(url_tools, _tr(chat=chat_resp("ok", prompt_tokens=0, completion_tokens=5, reasoning_tokens=0), models=httpx.Response(200, json={"data": [{"id": "m-nolen"}]})), reg, api_key="EMPTY") as (client, _):
        res = await run_worker(url_tools, tmp_path, "tier-a", "hi", client=client, policy=WorkerPolicy(client_config=ClientConfig(base_url=url_tools, api_key="EMPTY")))
        assert res.status == "ok" and c_existing._api_key == "existing-secret"
    assert seen_est == [] and seen_measure and seen_measure[0] and calibrate_calls == []

    reset_concurrency_controllers()
    treg = ToolRegistry(permission_mode="read_only")

    async def _hang() -> str:
        await asyncio.sleep(10.0)
        return "never"

    treg.register(ToolSpec(name="hang_tool", description="h", parameters={"type": "object", "properties": {}, "additionalProperties": False}, handler=_hang, allowed_modes=frozenset({"read_only"})))
    url_sat = "http://mock-sat.local/v1"
    async with _open_worker(url_sat, _tr(chat=chat_resp("", tool_calls=[tool_call("call_1", "hang_tool", {})], prompt_tokens=50, completion_tokens=1100, reasoning_tokens=1024), models=models_resp(16384, model_id="m")), reg, api_key="secret-xyz") as (client, _):
        with pytest.raises(WorkerExecutionError) as exc:
            await run_worker(url_sat, tmp_path, "tier-a", "go", registry=treg, client=client, policy=WorkerPolicy(worker_timeout_s=0.15))
        assert exc.value.summary.budget_saturation_count == 0 and get_concurrency_controller(url_sat)._api_key == "secret-xyz"


async def test_worker_finish_unwrapped_after_fenced_json_retry(tmp_path: Path) -> None:
    tr = _tr(chat=[chat_resp('```json\n{"wrong": 1}\n```'), chat_resp("", tool_calls=[tool_call("f1", "finish", {"result": {"ok": True}})])], models=models_resp(16384, model_id="m"))
    async with InferenceClient(ClientConfig(stream=False), registry=_make_profile_registry("p", max_tokens=128), transport=tr) as cli:
        res = await run_worker("http://mock-fu.local/v1", tmp_path, "p", "go", json_schema={"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}, client=cli)
    assert res.status == "ok" and res.finish_unwrapped is False


def test_worker_policy_remote_codec() -> None:
    assert WorkerPolicy(client_config=ClientConfig(base_url="https://secret.example", api_key="sk-x")).to_remote_dict() == {}
    pol = WorkerPolicy(
        max_turns=42, worker_timeout_s=90, compaction_preset="compact", context_policy=ContextPolicy(stage1_eff_ratio=0.8),  # type: ignore[arg-type]
        client_config=ClientConfig(base_url="https://secret.example", api_key="sk-secret", connect_timeout_s=10, first_token_timeout_s=120, stream_idle_timeout_s=120, request_timeout_s=600, retry_base_delay_s=3, compress_requests=True),  # type: ignore[arg-type]
    )
    dumped = pol.to_remote_dict()
    assert "base_url" not in dumped.get("client_config", {}) and "api_key" not in dumped.get("client_config", {})
    rebuilt = WorkerPolicy.from_remote_dict(dumped)
    assert rebuilt.max_turns == 42 and rebuilt.worker_timeout_s == 90.0 and isinstance(rebuilt.worker_timeout_s, float)
    assert rebuilt.compaction_preset == "compact" and rebuilt.client_config is not None and rebuilt.client_config.compress_requests is True

    all_floats = WorkerPolicy.from_remote_dict({"worker_timeout_s": 30, "client_config": {"connect_timeout_s": 5, "first_token_timeout_s": 10, "stream_idle_timeout_s": 20, "request_timeout_s": 30, "retry_base_delay_s": 2}, "context_policy": {"stage1_eff_ratio": 1, "stage1_relief_ratio": 0, "stage2_eff_ratio": 1, "initial_bytes_per_token": 3}})
    assert isinstance(all_floats.worker_timeout_s, float) and all_floats.worker_timeout_s == 30.0 and all_floats.client_config is not None
    assert all(isinstance(getattr(all_floats.client_config, f), float) for f in ("connect_timeout_s", "first_token_timeout_s", "stream_idle_timeout_s", "request_timeout_s", "retry_base_delay_s"))
    assert all(isinstance(getattr(all_floats.context_policy, f), float) for f in ("stage1_eff_ratio", "stage1_relief_ratio", "stage2_eff_ratio", "initial_bytes_per_token"))
    none_opts = WorkerPolicy.from_remote_dict({"worker_timeout_s": None, "compaction_preset": None, "client_config": None})
    assert none_opts.worker_timeout_s is None and none_opts.compaction_preset is None and none_opts.client_config is None
    for bad in ("not-a-dict", {"unknown_key": 1}, {"client_config": {"base_url": "http://x"}}, {"client_config": {"api_key": "sk-bad"}}, {"max_turns": True}, {"worker_timeout_s": True}, {"worker_timeout_s": float("nan")}, {"worker_timeout_s": float("inf")}, {"trajectory_flush_each_turn": 1}, {"context_policy": None}):
        with pytest.raises(ValueError):
            WorkerPolicy.from_remote_dict(bad)  # type: ignore[arg-type]


async def test_worker_small_context_cap_and_summary_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert compute_watermarks(45055, 32768) == (8703, 9419)
    captured_caps, captured_summary_overrides, orig_compact = [], [], worker_mod.compact_messages_async

    async def _spy_compact(messages: Any, mml: int, mt: int, est: Any, pol: Any = None, **kw: Any) -> Any:
        captured_caps.append((mml, mt, kw["summary_output_reserve"]))
        return await orig_compact(messages, mml, mt, est, pol, **kw)

    monkeypatch.setattr(worker_mod, "compact_messages_async", _spy_compact)

    async def _run_case(mml: int, preset_max: int, thinking: int | None = None) -> WorkerResult:
        def _chat(req: httpx.Request) -> httpx.Response:
            payload = json.loads(req.content.decode("utf-8"))
            if "tools" not in payload:
                captured_summary_overrides.append({"max_tokens": payload.get("max_tokens"), "thinking_token_budget": payload.get("thinking_token_budget")})
                return chat_resp("handoff")
            return chat_resp("done")

        async with InferenceClient(ClientConfig(stream=False), registry=_make_profile_registry("p", max_tokens=preset_max, thinking_token_budget=thinking), transport=_tr(chat=_chat, models=models_resp(mml, model_id="m"))) as cli:
            return await run_worker("http://mock-cap.local/v1", tmp_path, "p", "hi", client=cli)

    with pytest.raises(WorkerExecutionError, match="reserve_safety_margin") as mml_exc:
        await _run_case(2048, 8192)
    assert isinstance(mml_exc.value.__cause__, ValueError)
    for mml, pmax, th in ((131072, 65536, None), (16384, 8192, None), (16384, 10240, None), (45055, 32768, None), (45056, 32768, None), (8192, 8192, 4096)):
        await _run_case(mml, pmax, th)
    assert captured_caps[0][:2] == (131072, 65536) and captured_caps[1][:2] == (16384, 8192) and captured_caps[2][:2] == (16384, 10240)
    assert compute_watermarks(*captured_caps[3][:2]) == (9138, 9890) and compute_watermarks(*captured_caps[4][:2]) == (9139, 9891)
    assert captured_caps[5] == (8192, 4096, 4096)

    async def _force_summary(messages: Any, _mml: int, _mt: int, _est: Any, _pol: Any = None, **kw: Any) -> Any:
        await kw["summarizer"]([{"role": "user", "content": "summarize"}], kw["summary_output_reserve"])
        return CompactionResult(messages=messages, edited=False, stage=2, est_tokens_before=100, est_tokens_after=50, bytes_after=100)

    monkeypatch.setattr(worker_mod, "compact_messages_async", _force_summary)
    await _run_case(8192, 8192, thinking=4096)
    assert captured_summary_overrides[-1] == {"max_tokens": 4096, "thinking_token_budget": 3584}


async def test_instructions_sanitize_finish_closure_and_frozen_resume_prefix(tmp_path: Path) -> None:
    ws = tmp_path / "repo"
    ws.mkdir()
    (ws / "AGENTS.md").write_text("RULE_A " + ("x" * 40000), encoding="utf-8", newline="\n")
    (ws / "CLAUDE.md").write_text("RULE_CLAUDE", encoding="utf-8", newline="\n")
    (ws / "GEMINI.md").write_text("RULE_GEMINI", encoding="utf-8", newline="\n")
    loaded = load_workspace_instructions(ws)
    assert loaded.index("AGENTS.md") < loaded.index("CLAUDE.md") < loaded.index("GEMINI.md") and "truncated at 32768 bytes" in loaded
    dirty = [{"role": "system", "content": "sys"}, {"role": "assistant", "content": "", "tool_calls": [tool_call("id1", "read_file", {}), tool_call("id2", "grep", {}), tool_call("id3", "glob", {})]}, {"role": "tool", "tool_call_id": "id1", "content": "ok1"}, {"role": "user", "content": "continue"}]
    assert [m["tool_call_id"] for m in sanitize_messages_for_resume(dirty) if m.get("role") == "tool"] == ["id1", "id2", "id3"]

    recorded, traj_path, hook_events = [], tmp_path / "t.jsonl", []
    tr = _tr(chat=[chat_resp("", tool_calls=[tool_call("f1", "finish", {"result": {"ok": True}}), tool_call("t_after", "read_file", {"path": "AGENTS.md"})]), chat_resp("follow-up-ok")], models=models_resp(131072, model_id="mock"), recorded=recorded)
    url = "http://127.0.0.1:8781/v1"
    async with _open_worker(url, tr, _make_profile_registry("p-test", reasoning_effort=None, thinking_token_budget=1024, max_tokens=2048)) as (client, ctrl):
        with TrajectoryWriter(traj_path) as writer:
            r1 = await run_worker(url, ws, "p-test", "initial", json_schema={"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}, client=client, controller=ctrl, trajectory_writer=writer, hooks=RuntimeHooks(on_event=hook_events.append, load_project_instructions=True))
        seen_reqs = [r["json"] for r in recorded if r["path"].endswith("/chat/completions")]
        assert "RULE_A" in seen_reqs[0]["messages"][0]["content"] and [m.get("tool_call_id") for m in r1.messages if m.get("role") == "tool"] == ["f1", "t_after"]
        (ws / "AGENTS.md").write_text("MUTATED_RULE", encoding="utf-8", newline="\n")
        r2 = await run_worker(url, ws, "p-test", "follow-up", client=client, controller=ctrl, hooks=RuntimeHooks(load_project_instructions=True), initial_messages=r1.messages)
        seen_reqs = [r["json"] for r in recorded if r["path"].endswith("/chat/completions")]
        assert r2.text == "follow-up-ok" and seen_reqs[1]["messages"][0]["content"] == seen_reqs[0]["messages"][0]["content"] and "MUTATED_RULE" not in seen_reqs[1]["messages"][0]["content"]
    assert all("messages" not in e for e in read_jsonl(traj_path)) and any("messages" in ev for ev in hook_events)
