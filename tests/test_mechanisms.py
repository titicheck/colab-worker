"""Offline tests for colab_worker.mechanisms.{dispatch,workflow} (zero jobs.py imports)."""

from __future__ import annotations

import ast
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from conftest import run_async

from colab_worker.core import (
    ClientConfig,
    ConcurrencyPolicy,
    InferenceClient,
    PresetSpec,
    ProfileRegistry,
    WorkerExecutionError,
    get_concurrency_controller,
    reset_concurrency_controllers,
)
from colab_worker.core.tools import ProcessTracker, ToolRegistry, register_builtin_tools
from colab_worker.core.tools.builtins import _ACTIVE_PROCESS_TRACKER
from colab_worker.core.trajectory import TrajectoryWriter, TurnMetrics, WorkerSummary
from colab_worker.core.worker import AdaptiveConcurrencyController, RuntimeHooks, WorkerPolicy, WorkerResult
import colab_worker.mechanisms.dispatch as dispatch_mod
import colab_worker.mechanisms.workflow as workflow_mod
from colab_worker.mechanisms import (
    BudgetExceeded,
    TaskSpec,
    WorkflowExecutionError,
    dispatch_many,
    dispatch_one,
    run_workflow,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MECHANISMS_DIR = REPO_ROOT / "src" / "colab_worker" / "mechanisms"


def _make_profile_registry(
    *preset_names: str,
    reasoning_effort: str | None = "low",
    thinking_token_budget: int | None = 2048,
    max_tokens: int = 4096,
) -> ProfileRegistry:
    reg = ProfileRegistry(auto_discover=False)
    for name in preset_names:
        reg.register_preset(
            PresetSpec(name=name, reasoning_effort=reasoning_effort, thinking_token_budget=thinking_token_budget, max_tokens=max_tokens)
        )
    return reg


def _models_response(max_model_len: int = 262144, *, model_id: str = "mock-model") -> httpx.Response:
    return httpx.Response(200, json={"object": "list", "data": [{"id": model_id, "max_model_len": max_model_len}]})


def _json_chat_response(
    content: str = "",
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    prompt_tokens: int = 120,
    completion_tokens: int = 40,
    reasoning_tokens: int = 12,
) -> httpx.Response:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    return httpx.Response(
        200,
        json={
            "id": "cmpl-mech",
            "object": "chat.completion",
            "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if tool_calls else "stop"}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "completion_tokens_details": {"reasoning_tokens": reasoning_tokens}},
        },
        headers={"content-type": "application/json"},
    )


def _prom_text(kv: float = 0.2, waiting: int = 0, running: int = 1) -> str:
    return (
        f'vllm:kv_cache_usage_perc{{engine="0"}} {kv}\n'
        f'vllm:num_requests_waiting{{engine="0"}} {waiting}\n'
        f'vllm:num_requests_running{{engine="0"}} {running}\n'
    )


def _finish_tool_call(call_id: str, payload: Any) -> dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": "finish", "arguments": json.dumps({"result": payload}, ensure_ascii=False)}}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_dispatch_one_and_many_order_shared_controller_and_trajectory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reset_concurrency_controllers()
    base_url = "http://mock-dispatch.local/v1"
    traj_one, traj_many = tmp_path / "one.jsonl", tmp_path / "many.jsonl"
    seen_controllers: list[int] = []
    real_run_worker = dispatch_mod.run_worker

    async def spy_run_worker(*args: Any, **kwargs: Any) -> Any:
        seen_controllers.append(id(kwargs["controller"]))
        return await real_run_worker(*args, **kwargs)

    monkeypatch.setattr(dispatch_mod, "run_worker", spy_run_worker)

    async def _scenario() -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/models":
                return _models_response()
            prompt = json.loads(request.content.decode("utf-8"))["messages"][-1]["content"]
            if "SLOW" in prompt:
                await asyncio.sleep(0.03)
            return _json_chat_response(content=f"echo:{prompt}")

        ctrl = get_concurrency_controller(
            base_url,
            policy=ConcurrencyPolicy(max_concurrency=4, refresh_interval_s=0.05),
            transport=httpx.MockTransport(lambda _r: httpx.Response(200, text=_prom_text(0.20, 0, 1), headers={"content-type": "text/plain"})),
        )
        async with InferenceClient(ClientConfig(base_url=base_url, stream=False), registry=_make_profile_registry("tier-a", "tier-b"), transport=httpx.MockTransport(handler)) as client:
            one = await dispatch_one(base_url, tmp_path, "tier-a", "single-task", client=client, trajectory_path=traj_one)
            assert one.text == "echo:single-task" and any(e.get("event") == "worker_end" for e in _read_jsonl(traj_one))

            many = await dispatch_many(
                base_url, tmp_path,
                [TaskSpec(prompt="SLOW-first", role="r1", operator="op-a"), TaskSpec(prompt="FAST-second", preset="tier-b", role="r2", operator="op-b"), TaskSpec(prompt="third", role="r3", operator="op-a")],
                default_preset="tier-a", client=client, trajectory_path=traj_many,
            )
            assert [r.text for r in many.results] == ["echo:SLOW-first", "echo:FAST-second", "echo:third"]
            assert [r.preset for r in many.results] == ["tier-a", "tier-b", "tier-a"]
            assert many.summary["overall"]["calls"] == 3 and set(many.summary["operators"].keys()) == {"op-a", "op-b"}
            assert len(seen_controllers) == 4 and set(seen_controllers) == {id(ctrl)}
            assert sum(1 for e in _read_jsonl(traj_many) if e.get("event") == "worker_end") == 3

    run_async(_scenario())


def test_dispatch_many_cancels_siblings_and_propagates_error(tmp_path: Path) -> None:
    reset_concurrency_controllers()
    base_url = "http://mock-dispatch-err.local/v1"
    traj_path = tmp_path / "dispatch_err.jsonl"
    cancelled_flags: list[bool] = []

    async def _scenario() -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/models":
                return _models_response()
            if json.loads(request.content.decode("utf-8"))["messages"][-1]["content"] == "FAIL":
                return httpx.Response(400, json={"error": {"message": "bad request"}})
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                cancelled_flags.append(True)
                raise
            return _json_chat_response(content="unreachable")

        ctrl = get_concurrency_controller(
            base_url,
            policy=ConcurrencyPolicy(max_concurrency=4),
            transport=httpx.MockTransport(lambda _r: httpx.Response(200, text=_prom_text(0.10, 0, 1), headers={"content-type": "text/plain"})),
        )
        async with InferenceClient(ClientConfig(base_url=base_url, stream=False), registry=_make_profile_registry("tier-a"), transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(WorkerExecutionError, match="400"):
                await dispatch_many(base_url, tmp_path, [TaskSpec(prompt="HANG-1"), TaskSpec(prompt="FAIL"), TaskSpec(prompt="HANG-2")], default_preset="tier-a", client=client, controller=ctrl, trajectory_path=traj_path)
            assert any(e.get("event") == "worker_end" and e.get("status") == "error" for e in _read_jsonl(traj_path))
            assert cancelled_flags

    run_async(_scenario())


def test_workflow_end_to_end_primitives_and_routing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reset_concurrency_controllers()
    base_url = "http://mock-wf.local/v1"
    (tmp_path / "sample.txt").write_text("alpha needle\nbeta\ngamma needle\n", encoding="utf-8")
    traj_path = tmp_path / "wf.jsonl"
    seen_prompts: list[str] = []
    seen_presets: list[str] = []
    real_run_worker = workflow_mod.run_worker

    async def spy(*args: Any, **kwargs: Any) -> Any:
        seen_presets.append(kwargs["preset"])
        return await real_run_worker(*args, **kwargs)

    monkeypatch.setattr(workflow_mod, "run_worker", spy)

    async def _scenario() -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/models":
                return _models_response()
            body = json.loads(request.content.decode("utf-8"))
            prompt = body["messages"][-1]["content"]
            seen_prompts.append(prompt)
            if any(t.get("function", {}).get("name") == "finish" for t in body.get("tools", [])):
                return _json_chat_response(tool_calls=[_finish_tool_call("c1", {"label": prompt.split(":")[0], "ok": True})], prompt_tokens=150, completion_tokens=30)
            return _json_chat_response(content=f"reply[{len(seen_prompts)}]:{prompt.splitlines()[-1]}", prompt_tokens=100, completion_tokens=20)

        script = """
phase("setup")
log("arg", args["tag"])
print("hello", "workflow")
content = await call_tool("read_file", Path="sample.txt")
hits = await call_tool("batch_search", queries=["needle"])
schema_str = '{"type":"object","properties":{"label":{"type":"string"},"ok":{"type":"boolean"}},"required":["label","ok"]}'
a = agent("struct:item", schema=schema_str, role="checker", model="mapped-alias")
r1 = await a
r2 = await a
mt = agent("standing instructions", role="chat", model="preset-direct")
t1 = await mt("turn-one")
t2 = await mt("turn-two")
par = await parallel([1, 2], lambda i: agent(f"p{i}", role="par"))
pipe = await pipeline(["x", "y"], lambda s: agent(f"seq-{s}", role="seq"))
phase("done")
result = {"ws": WORKSPACES[0], "conv_len": len(CONVERSATION_ID), "step": STEP_INDEX, "content_has_needle": "needle" in content, "hits_has_needle": "needle" in hits, "r1": r1, "r2_same": r1 == r2, "t1": t1, "t2": t2, "par": par, "pipe": pipe, "agent_tokens": tokens_used(a), "total_tokens": tokens_used()}
"""
        async with InferenceClient(ClientConfig(base_url=base_url, stream=False), registry=_make_profile_registry("preset-default", "preset-mapped", "preset-direct"), transport=httpx.MockTransport(handler)) as client:
            res = await run_workflow(base_url=base_url, target_root=tmp_path, default_preset="preset-default", script=script, args={"tag": "demo"}, include_batch_search_alias=True, model_map={"mapped-alias": "preset-mapped"}, client=client, trajectory_path=traj_path)

        assert res.status == "ok" and res.output == "hello workflow\n"
        assert "[phase] setup" in res.logs and "arg demo" in res.logs and "[phase] done" in res.logs
        assert res.value["content_has_needle"] and res.value["hits_has_needle"] and res.value["r1"] == {"label": "struct", "ok": True} and res.value["r2_same"]
        assert res.value["t1"].endswith("turn-one") and res.value["t2"].endswith("turn-two")
        assert "standing instructions" in seen_prompts[2] and "Turn 1 User: turn-one" in seen_prompts[2]
        assert seen_presets == ["preset-mapped", "preset-direct", "preset-direct", "preset-default", "preset-default", "preset-default", "preset-default"]
        assert res.value["agent_tokens"]["input_tokens"] == 150
        assert res.value["total_tokens"]["total_tokens"] == sum(t.prompt_tokens + t.completion_tokens for w in res.workers for t in w.turns)
        events = _read_jsonl(traj_path)
        assert any(e.get("event") == "workflow_end" and e.get("status") == "ok" for e in events)
        assert sum(1 for e in events if e.get("event") == "worker_end") == 7

    run_async(_scenario())


def test_workflow_nested_parallel_shares_single_controller(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reset_concurrency_controllers()
    base_url = "http://mock-nested.local/v1"
    seen_ids: list[int] = []
    max_in_flight, cur_in_flight = 0, 0
    real_run_worker = workflow_mod.run_worker

    async def spy(*args: Any, **kwargs: Any) -> Any:
        seen_ids.append(id(kwargs["controller"]))
        return await real_run_worker(*args, **kwargs)

    monkeypatch.setattr(workflow_mod, "run_worker", spy)

    async def _scenario() -> None:
        nonlocal max_in_flight, cur_in_flight

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal max_in_flight, cur_in_flight
            if request.url.path == "/v1/models":
                return _models_response()
            cur_in_flight += 1
            max_in_flight = max(max_in_flight, cur_in_flight)
            try:
                await asyncio.sleep(0.03)
                return _json_chat_response(content=json.loads(request.content.decode("utf-8"))["messages"][-1]["content"])
            finally:
                cur_in_flight -= 1

        ctrl = get_concurrency_controller(
            base_url,
            policy=ConcurrencyPolicy(max_concurrency=2, min_concurrency=1, max_admit_per_window=2, refresh_interval_s=0.02),
            transport=httpx.MockTransport(lambda _r: httpx.Response(200, text=_prom_text(0.20, 0, 1), headers={"content-type": "text/plain"})),
        )
        async with InferenceClient(ClientConfig(base_url=base_url, stream=False), registry=_make_profile_registry("tier-a"), transport=httpx.MockTransport(handler)) as client:
            res = await run_workflow(base_url=base_url, target_root=tmp_path, default_preset="tier-a", script='result = await parallel([1, 2], lambda outer: parallel([1, 2], lambda inner: agent(f"{outer}-{inner}")))', client=client)
        assert res.value == [["1-1", "1-2"], ["2-1", "2-2"]]
        assert len(seen_ids) == 4 and set(seen_ids) == {id(ctrl)} and max_in_flight <= 2

    run_async(_scenario())


def test_workflow_persists_trajectory_on_failure_and_budget_errors(tmp_path: Path) -> None:
    reset_concurrency_controllers()
    base_url = "http://mock-wf-fail.local/v1"
    traj_path = tmp_path / "fail.jsonl"

    async def _scenario() -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/models":
                return _models_response()
            content = json.loads(request.content.decode("utf-8"))["messages"][-1]["content"]
            if "BOOM" in content:
                return httpx.Response(400, json={"error": {"message": "boom error"}})
            if "SLOW" in content:
                await asyncio.sleep(0.25)
            return _json_chat_response(content="ok-first")

        async with InferenceClient(ClientConfig(base_url=base_url, stream=False), registry=_make_profile_registry("tier-a"), transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(WorkflowExecutionError) as exc_info:
                await run_workflow(base_url=base_url, target_root=tmp_path, default_preset="tier-a", script='phase("first")\nfirst = await agent("OK")\nprint("after-first", first)\nphase("second")\nawait agent("BOOM")', client=client, trajectory_path=traj_path)
            err = exc_info.value
            assert isinstance(err.cause, WorkerExecutionError) and err.output == "after-first ok-first\n" and len(err.workers) == 2
            events = _read_jsonl(traj_path)
            assert any(e.get("event") == "worker_end" and e.get("status") == "ok" for e in events)
            assert any(e.get("event") == "worker_end" and e.get("status") == "error" for e in events)
            assert any(e.get("event") == "workflow_end" and e.get("status") == "error" for e in events)

            with pytest.raises(WorkflowExecutionError) as exc_agents:
                await run_workflow(base_url=base_url, target_root=tmp_path, default_preset="tier-a", script='await with_budget(lambda: parallel([1, 2], lambda i: agent(f"a{i}")), max_agents=1)', client=client)
            assert isinstance(exc_agents.value.cause, BudgetExceeded)

            with pytest.raises(WorkflowExecutionError) as exc_time:
                await run_workflow(base_url=base_url, target_root=tmp_path, default_preset="tier-a", script='await with_budget(agent("SLOW"), max_seconds=0.02)', client=client)
            assert isinstance(exc_time.value.cause, BudgetExceeded)

            res_tool = await run_workflow(base_url=base_url, target_root=tmp_path, default_preset="tier-a", script='try:\n    await call_tool("edit_file", Path="x.txt", Target="a", Replacement="b")\nexcept ToolError as exc:\n    result = {"tool": exc.tool, "denied": exc.denied}', client=client)
            assert res_tool.value == {"tool": "edit_file", "denied": True}

            with pytest.raises(ValueError):
                await run_workflow(base_url=base_url, target_root=tmp_path, default_preset="tier-a")
            with pytest.raises(ValueError):
                await run_workflow(base_url=base_url, target_root=tmp_path, default_preset="tier-a", script="x = 1", script_path=tmp_path / "wf.py")

    run_async(_scenario())


def test_mechanisms_layer_purity_no_http_or_upper_imports() -> None:
    forbidden = {"httpx", "openai", "urllib", "requests", "aiohttp"}
    files = sorted(MECHANISMS_DIR.glob("*.py"))
    assert [f.name for f in files] == ["__init__.py", "dispatch.py", "jobs.py", "workflow.py"]
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, f"{path.name} imports {alias.name}"
                    if path.name != "jobs.py":
                        assert not alias.name.startswith("colab_worker.ops"), path.name
                    assert not alias.name.startswith("colab_worker.interfaces"), path.name
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"{path.name} imports from {node.module}"
                if path.name != "jobs.py":
                    assert not node.module.startswith("colab_worker.ops"), path.name
                assert not node.module.startswith("colab_worker.interfaces"), path.name


def test_subprocess_cancel_isolation_budget_two_phase_and_lazy_reset(tmp_path: Path) -> None:
    reset_concurrency_controllers()
    calls = {"n": 0}

    async def _factory() -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            await asyncio.sleep(5.0)
        return "recovered"

    async def _run_lazy() -> None:
        lazy = workflow_mod._LazyAwaitable(_factory)
        t1 = asyncio.create_task(workflow_mod._await_any(lazy))
        await asyncio.sleep(0.02)
        t1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t1
        assert lazy._error is None and lazy._task is None and await lazy == "recovered" and calls["n"] == 2

    run_async(_run_lazy())

    async def _run_iso_and_b2p() -> None:
        shared_tracker = ProcessTracker()
        reg = ToolRegistry(permission_mode="coding")
        register_builtin_tools(reg, [tmp_path], process_tracker=shared_tracker)
        hooks = RuntimeHooks(process_tracker=shared_tracker, load_project_instructions=False)
        py_sleep = f'"{sys.executable}" -c "import time; time.sleep(30)"'
        py_42, py_99 = f'"{sys.executable}" -c "print(42)"', f'"{sys.executable}" -c "print(99)"'

        async with InferenceClient(ClientConfig(base_url="http://mock-iso.local/v1", stream=False), registry=_make_profile_registry("tier-a"), transport=httpx.MockTransport(lambda _r: _models_response())) as client:
            wr = await run_workflow(base_url="http://mock-iso.local/v1", target_root=tmp_path, default_preset="tier-a", permission_mode="coding", registry=reg, script='try:\n    await with_budget(call_tool("bash", command=args["s"], timeout_s=30), max_seconds=0.15)\nexcept BudgetExceeded:\n    pass\nresult = (await call_tool("bash", command=args["c"], timeout_s=10)).strip()', args={"s": py_sleep, "c": py_42}, client=client, hooks=hooks)
            assert wr.value == "42" and not shared_tracker.is_cancelled

            wr2 = await run_workflow(base_url="http://mock-iso.local/v1", target_root=tmp_path, default_preset="tier-a", permission_mode="coding", registry=reg, script='try:\n    await parallel([0, 1], lambda i: call_tool("bash", command=args["s"], timeout_s=30) if i == 1 else call_tool("read_file", path="missing_boom.txt"))\nexcept ToolError:\n    pass\nresult = (await call_tool("bash", command=args["c"], timeout_s=10)).strip()', args={"s": py_sleep, "c": py_99}, client=client, hooks=hooks)
            assert wr2.value == "99" and not shared_tracker.is_cancelled

        step = {"n": 0}

        def _b2p_handler(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/v1/models":
                return _models_response()
            step["n"] += 1
            return _json_chat_response(content="ok", prompt_tokens=60, completion_tokens=40) if step["n"] == 1 else _json_chat_response(content="not-json", prompt_tokens=50, completion_tokens=30)

        async with InferenceClient(ClientConfig(base_url="http://mock-b2p.local/v1", stream=False), registry=_make_profile_registry("tier-a"), transport=httpx.MockTransport(_b2p_handler)) as client:
            wr_b = await run_workflow(base_url="http://mock-b2p.local/v1", target_root=tmp_path, default_preset="tier-a", script='inner_tok = outer_tok = None\nasync def inner_body(sc):\n    global inner_tok\n    try:\n        await agent("first")\n    finally:\n        inner_tok = tokens_used(sc)\nasync def outer_body(sc):\n    global outer_tok\n    try:\n        await with_budget(inner_body, max_tokens=1000)\n    finally:\n        outer_tok = tokens_used(sc)\ntry:\n    await with_budget(outer_body, max_tokens=50)\nexcept BudgetExceeded:\n    pass\nresult = {"inner": inner_tok, "outer": outer_tok, "total": tokens_used()}', client=client)
            assert wr_b.value["inner"]["total_tokens"] == wr_b.value["outer"]["total_tokens"] == wr_b.value["total"]["total_tokens"] == 100

        async with InferenceClient(ClientConfig(base_url="http://mock-b2p.local/v1", stream=False), registry=_make_profile_registry("tier-a"), transport=httpx.MockTransport(_b2p_handler)) as client:
            wr_err = await run_workflow(base_url="http://mock-b2p.local/v1", target_root=tmp_path, default_preset="tier-a", policy=WorkerPolicy(schema_max_retries=0), script='err_tok = None\nasync def eb(sc):\n    global err_tok\n    try:\n        await agent("fail", schema={"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]})\n    except Exception:\n        pass\n    err_tok = tokens_used(sc)\nawait with_budget(eb, max_tokens=5000)\nresult = err_tok', client=client)
            assert (wr_err.value["input_tokens"], wr_err.value["output_tokens"], wr_err.value["total_tokens"]) == (50, 30, 80)

    run_async(_run_iso_and_b2p())
    assert workflow_mod._format_tokens(0, 0)["cache_read_tokens"] == 0
    assert not hasattr(workflow_mod._LazyAwaitable(lambda: asyncio.sleep(0)), "_done")


def test_dispatch_cancel_order_ctx_flush_kbi_parallel_and_usage_sink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _run() -> None:
        order: list[str] = []

        class _OrderTracker(ProcessTracker):
            def kill_all(self) -> int:
                order.append("kill_all")
                return super().kill_all()

        started_sibling = asyncio.Event()

        async def _item(idx: int) -> int:
            if idx == 0:
                await started_sibling.wait()
                raise asyncio.CancelledError()
            started_sibling.set()
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                order.append("sibling_cancelled")
                raise
            return idx

        with pytest.raises(asyncio.CancelledError):
            await dispatch_mod.run_concurrent_fail_fast([0, 1], _item, tracker=_OrderTracker())
        assert order[0] == "kill_all" and "sibling_cancelled" in order

        writer = TrajectoryWriter(tmp_path / "borrow_ctx.jsonl", flush_each_turn=False)
        try:
            async with dispatch_mod.mechanism_context("http://mock-w4-ctx.local/v1", policy=WorkerPolicy(trajectory_flush_each_turn=True), trajectory_writer=writer):
                assert writer.flush_each_turn is False
                writer.record({"event": "per_call_flush"}, flush=True)
                assert "per_call_flush" in (tmp_path / "borrow_ctx.jsonl").read_text(encoding="utf-8")
            assert writer.flush_each_turn is False
        finally:
            writer.close()

        with pytest.raises(KeyboardInterrupt):
            await run_workflow(base_url="http://mock-w4-kbi.local/v1", target_root=tmp_path, default_preset="tier-a", script="raise KeyboardInterrupt('stop')")

        with pytest.raises(WorkflowExecutionError) as exc_to:
            await run_workflow(base_url="http://mock-w4-to.local/v1", target_root=tmp_path, default_preset="tier-a", script='async def _inner():\n    raise TimeoutError("unrelated inner timeout")\nawait with_budget(_inner, max_seconds=5.0)')
        assert isinstance(exc_to.value.cause, TimeoutError) and not isinstance(exc_to.value.cause, BudgetExceeded)

        outer_killed: list[str] = []

        class _OuterTracker(ProcessTracker):
            def kill_all(self) -> int:
                outer_killed.append("outer")
                return super().kill_all()

        outer = _OuterTracker()
        seen_trackers: list[ProcessTracker | None] = []
        tok = _ACTIVE_PROCESS_TRACKER.set(outer)
        try:
            async def _wf_item(x: int) -> int:
                seen_trackers.append(_ACTIVE_PROCESS_TRACKER.get())
                if x == 1:
                    raise ValueError("branch-fail")
                await asyncio.sleep(0.05)
                return x

            with pytest.raises(WorkflowExecutionError):
                await run_workflow(base_url="http://mock-w4-par.local/v1", target_root=tmp_path, default_preset="tier-a", args={"fn": _wf_item}, script="await parallel([0, 1], args['fn'])")
        finally:
            _ACTIVE_PROCESS_TRACKER.reset(tok)
        assert seen_trackers and all(t is not None and t is not outer for t in seen_trackers) and outer_killed == []

        call_n = 0

        async def _fake_run_worker(**kwargs: Any) -> WorkerResult:
            nonlocal call_n
            call_n += 1
            ws = WorkerSummary(operator="op", turns=[TurnMetrics(prompt_tokens=10, completion_tokens=5)], compaction_prompt_tokens=40, compaction_completion_tokens=20, compaction_reasoning_tokens=3)
            if kwargs["hooks"].on_summary is not None:
                kwargs["hooks"].on_summary(ws)
            if call_n == 3:
                raise asyncio.CancelledError()
            return WorkerResult(status="ok", result="r", text="r", summary=ws, turns=list(ws.turns))

        monkeypatch.setattr(workflow_mod, "run_worker", _fake_run_worker)
        wr = await run_workflow(base_url="http://mock-w4-usage.local/v1", target_root=tmp_path, default_preset="tier-a", script='a = agent("single")\n_ = await a\nb = agent("multi")\n_ = await b("turn1")\nresult = {"single": tokens_used(a), "multi": tokens_used(b), "total": tokens_used()}')
        assert wr.value["single"] == wr.value["multi"] == {"input_tokens": 50, "output_tokens": 25, "cache_read_tokens": 0, "total_tokens": 75}
        assert wr.value["total"] == {"input_tokens": 100, "output_tokens": 50, "cache_read_tokens": 0, "total_tokens": 150}

        cancel_traj = tmp_path / "cancel_wf.jsonl"
        with pytest.raises(asyncio.CancelledError):
            await run_workflow(base_url="http://mock-w4-usage.local/v1", target_root=tmp_path, default_preset="tier-a", trajectory_path=cancel_traj, script="await agent('cancel-me')")
        wf_end = [e for e in _read_jsonl(cancel_traj) if e.get("event") == "workflow_end"][-1]
        assert (wf_end["status"], wf_end["workers"], wf_end["input_tokens"], wf_end["output_tokens"]) == ("cancelled", 1, 50, 25)

    run_async(_run())


def test_workflow_summarize_once_non_masking_end_and_reject_worktree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # S1:W-07: summarize_workers called once on ok.
    calls = {"n": 0}
    orig_summarize = workflow_mod.summarize_workers

    def _counting(workers: Any) -> dict[str, Any]:
        calls["n"] += 1
        return orig_summarize(workers)

    monkeypatch.setattr(workflow_mod, "summarize_workers", _counting)
    assert run_async(run_workflow(script="result = 42", base_url="http://mock-wf-once.local/v1", target_root=tmp_path, default_preset="tier-a")).value == 42
    assert calls["n"] == 1

    class _FailEndWriter(TrajectoryWriter):
        def record(self, event: dict[str, Any], *, flush: bool | None = None) -> None:
            if event.get("event") == "workflow_end":
                raise OSError(28, "disk full")
            super().record(event, flush=flush)

    writer = _FailEndWriter(tmp_path / "wf_end_fail.jsonl", flush_each_turn=False)
    try:
        assert run_async(run_workflow(script="result = 'kept'", base_url="http://mock-wf-end-fail.local/v1", target_root=tmp_path, default_preset="tier-a", trajectory_writer=writer)).value == "kept"
    finally:
        writer.close()

    # F3-02 Option A: workflow._agent(workspace != "inherit") raises ValueError (wrapped in WorkflowExecutionError).
    reg = _make_profile_registry("tier-a", max_tokens=1024)

    async def _run_f302() -> None:
        async with InferenceClient(ClientConfig(base_url="http://mock-w3-ws.local/v1", stream=False), registry=reg, transport=httpx.MockTransport(lambda r: _models_response(16384, model_id="m") if r.url.path.endswith("/models") else _json_chat_response("ok"))) as cli:
            with pytest.raises(WorkflowExecutionError, match="inherit"):
                await run_workflow(script="agent('go', workspace='worktree')", base_url="http://mock-w3-ws.local/v1", target_root=tmp_path, default_preset="tier-a", client=cli)

    run_async(_run_f302())


def test_api_key_propagation_empty_wall_and_runtime_hooks(tmp_path: Path) -> None:
    # L3-F12: EMPTY never overwrites existing singleton token.
    reset_concurrency_controllers()
    reg = _make_profile_registry("tier-a", max_tokens=1024)

    def _ok(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/models"):
            return _models_response(8192, model_id="m")
        if req.url.path.endswith("/metrics"):
            return httpx.Response(404)
        return _json_chat_response("ok")

    async def _run() -> None:
        for url, tok in (("http://mock-w3-d1.local/v1", "tok-d1"), ("http://mock-w3-d2.local/v1", "tok-d2"), ("http://mock-w3-wf.local/v1", "tok-wf")):
            async with InferenceClient(ClientConfig(base_url=url, api_key=tok, stream=False), registry=reg, transport=httpx.MockTransport(_ok)) as c:
                if "d1" in url:
                    await dispatch_one(url, tmp_path, "tier-a", "hi", client=c)
                    assert get_concurrency_controller(url)._api_key == "tok-d1"
                    await dispatch_one(url, tmp_path, "tier-a", "hi", client=c, api_key="EMPTY")
                    assert get_concurrency_controller(url)._api_key == "tok-d1"
                elif "d2" in url:
                    await dispatch_many(url, tmp_path, [TaskSpec(prompt="hi")], default_preset="tier-a", client=c)
                    assert get_concurrency_controller(url)._api_key == "tok-d2"
                else:
                    await run_workflow(script="result = 'ok'", base_url=url, target_root=tmp_path, default_preset="tier-a", client=c)
                    assert get_concurrency_controller(url)._api_key == "tok-wf"

        events: list[dict[str, Any]] = []
        ctrl = AdaptiveConcurrencyController("http://127.0.0.1:8783/v1", transport=httpx.MockTransport(_ok))
        hooks = RuntimeHooks(on_event=events.append, load_project_instructions=False)
        async with InferenceClient(ClientConfig(base_url="http://127.0.0.1:8783/v1", stream=False), registry=reg, transport=httpx.MockTransport(_ok)) as client:
            dr = await dispatch_many("http://127.0.0.1:8783/v1", tmp_path, [TaskSpec(prompt="t1"), TaskSpec(prompt="t2")], default_preset="tier-a", client=client, controller=ctrl, hooks=hooks)
            wr = await run_workflow(base_url="http://127.0.0.1:8783/v1", target_root=tmp_path, default_preset="tier-a", script="result = await agent('wf-task')", client=client, controller=ctrl, hooks=hooks)
            assert len(dr.results) == 2 and wr.value == "ok"
        assert sum(1 for e in events if e.get("event") == "turn") == 3

    run_async(_run())


def test_mechanism_context_close_error_and_workflow_removed_callbacks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import inspect

    # M8: on_log / on_phase removed from run_workflow signature.
    sig = inspect.signature(run_workflow)
    assert "on_log" not in sig.parameters
    assert "on_phase" not in sig.parameters

    # LF-01: primary exception is not masked when owned writer.close() raises OSError;
    # clean exit still surfaces OSError from writer.close().
    orig_close = TrajectoryWriter.close

    def _boom_close(self: Any) -> None:
        orig_close(self)
        raise OSError("disk full on close")

    monkeypatch.setattr(TrajectoryWriter, "close", _boom_close)

    async def _primary_error() -> None:
        async with dispatch_mod.mechanism_context(
            "http://127.0.0.1:8799/v1",
            trajectory_path=tmp_path / "t1.jsonl",
        ):
            raise RuntimeError("primary failure")

    with pytest.raises(RuntimeError, match="primary failure"):
        run_async(_primary_error())

    async def _clean_exit() -> None:
        async with dispatch_mod.mechanism_context(
            "http://127.0.0.1:8799/v1",
            trajectory_path=tmp_path / "t2.jsonl",
        ):
            pass

    with pytest.raises(OSError, match="disk full on close"):
        run_async(_clean_exit())
