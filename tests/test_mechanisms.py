"""Offline tests for colab_worker.mechanisms (dispatch and workflow)."""

from __future__ import annotations

import ast
import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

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


def _make_profile_registry(*preset_names: str) -> ProfileRegistry:
    reg = ProfileRegistry(auto_discover=False)
    for name in preset_names:
        reg.register_preset(
            PresetSpec(
                name=name,
                reasoning_effort="low",
                thinking_token_budget=2048,
                max_tokens=4096,
            )
        )
    return reg


def _models_response(max_model_len: int = 262144) -> httpx.Response:
    return httpx.Response(
        200,
        json={"object": "list", "data": [{"id": "mock-model", "max_model_len": max_model_len}]},
        headers={"content-type": "application/json"},
    )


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
            "choices": [
                {
                    "index": 0,
                    "message": msg,
                    "finish_reason": "tool_calls" if tool_calls else "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
            },
        },
        headers={"content-type": "application/json"},
    )


def _finish_tool_call(call_id: str, payload: Any) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": "finish",
            "arguments": json.dumps({"result": payload}, ensure_ascii=False),
        },
    }


def _metrics_response(kv: float = 0.25, waiting: int = 0, running: int = 1) -> httpx.Response:
    text = (
        f'vllm:kv_cache_usage_perc{{engine="0"}} {kv}\n'
        f'vllm:num_requests_waiting{{engine="0"}} {waiting}\n'
        f'vllm:num_requests_running{{engine="0"}} {running}\n'
    )
    return httpx.Response(200, text=text, headers={"content-type": "text/plain"})


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# dispatch_one & dispatch_many
# ---------------------------------------------------------------------------


def test_dispatch_one_and_many_order_shared_controller_and_trajectory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_concurrency_controllers()
    base_url = "http://mock-dispatch.local/v1"
    traj_one = tmp_path / "one.jsonl"
    traj_many = tmp_path / "many.jsonl"

    seen_controllers: list[int] = []
    real_run_worker = dispatch_mod.run_worker

    async def spy_run_worker(*args: Any, **kwargs: Any) -> Any:
        seen_controllers.append(id(kwargs["controller"]))
        return await real_run_worker(*args, **kwargs)

    monkeypatch.setattr(dispatch_mod, "run_worker", spy_run_worker)

    async def scenario() -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/models":
                return _models_response()
            body = json.loads(request.content.decode("utf-8"))
            user_prompt = body["messages"][-1]["content"]
            if "SLOW" in user_prompt:
                await asyncio.sleep(0.03)
            return _json_chat_response(content=f"echo:{user_prompt}")

        transport = httpx.MockTransport(handler)
        client = InferenceClient(
            ClientConfig(base_url=base_url, stream=False),
            registry=_make_profile_registry("tier-a", "tier-b"),
            transport=transport,
        )
        ctrl = get_concurrency_controller(
            base_url,
            policy=ConcurrencyPolicy(max_concurrency=4, refresh_interval_s=0.05),
            transport=httpx.MockTransport(lambda req: _metrics_response(0.20, 0)),
        )
        try:
            one = await dispatch_one(
                base_url,
                tmp_path,
                "tier-a",
                "single-task",
                client=client,
                trajectory_path=traj_one,
            )
            assert one.text == "echo:single-task"
            assert traj_one.exists()
            one_events = _read_jsonl(traj_one)
            assert any(e.get("event") == "worker_end" for e in one_events)

            many = await dispatch_many(
                base_url,
                tmp_path,
                [
                    TaskSpec(prompt="SLOW-first", role="r1", operator="op-a"),
                    TaskSpec(prompt="FAST-second", preset="tier-b", role="r2", operator="op-b"),
                    TaskSpec(prompt="third", role="r3", operator="op-a"),
                ],
                default_preset="tier-a",
                client=client,
                trajectory_path=traj_many,
            )
            assert [r.text for r in many.results] == [
                "echo:SLOW-first",
                "echo:FAST-second",
                "echo:third",
            ]
            assert [r.preset for r in many.results] == ["tier-a", "tier-b", "tier-a"]
            assert many.summary["overall"]["calls"] == 3
            assert set(many.summary["operators"].keys()) == {"op-a", "op-b"}
            assert len(seen_controllers) == 4
            assert len(set(seen_controllers)) == 1
            assert seen_controllers[0] == id(ctrl)

            many_events = _read_jsonl(traj_many)
            worker_ends = [e for e in many_events if e.get("event") == "worker_end"]
            assert len(worker_ends) == 3
        finally:
            await client.aclose()

    asyncio.run(scenario())


def test_dispatch_many_cancels_siblings_and_propagates_error(tmp_path: Path) -> None:
    reset_concurrency_controllers()
    base_url = "http://mock-dispatch-err.local/v1"
    traj_path = tmp_path / "dispatch_err.jsonl"
    cancelled_flags: list[bool] = []

    async def scenario() -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/models":
                return _models_response()
            body = json.loads(request.content.decode("utf-8"))
            prompt = body["messages"][-1]["content"]
            if prompt == "FAIL":
                return httpx.Response(400, json={"error": {"message": "bad request"}})
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                cancelled_flags.append(True)
                raise
            return _json_chat_response(content="unreachable")

        client = InferenceClient(
            ClientConfig(base_url=base_url, stream=False),
            registry=_make_profile_registry("tier-a"),
            transport=httpx.MockTransport(handler),
        )
        ctrl = get_concurrency_controller(
            base_url,
            policy=ConcurrencyPolicy(max_concurrency=4),
            transport=httpx.MockTransport(lambda req: _metrics_response(0.10, 0)),
        )
        try:
            with pytest.raises(WorkerExecutionError, match="400"):
                await dispatch_many(
                    base_url,
                    tmp_path,
                    [
                        TaskSpec(prompt="HANG-1"),
                        TaskSpec(prompt="FAIL"),
                        TaskSpec(prompt="HANG-2"),
                    ],
                    default_preset="tier-a",
                    client=client,
                    controller=ctrl,
                    trajectory_path=traj_path,
                )
            assert traj_path.exists()
            events = _read_jsonl(traj_path)
            assert any(e.get("event") == "worker_end" and e.get("status") == "error" for e in events)
        finally:
            await client.aclose()

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# workflow.py end-to-end
# ---------------------------------------------------------------------------


def test_workflow_end_to_end_primitives_and_routing(tmp_path: Path) -> None:
    reset_concurrency_controllers()
    base_url = "http://mock-wf.local/v1"
    (tmp_path / "sample.txt").write_text("alpha needle\nbeta\ngamma needle\n", encoding="utf-8")
    traj_path = tmp_path / "wf.jsonl"

    seen_prompts: list[str] = []
    seen_presets: list[str] = []

    async def scenario() -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/models":
                return _models_response()
            body = json.loads(request.content.decode("utf-8"))
            prompt = body["messages"][-1]["content"]
            seen_prompts.append(prompt)
            has_finish = any(t.get("function", {}).get("name") == "finish" for t in body.get("tools", []))
            if has_finish:
                return _json_chat_response(
                    tool_calls=[_finish_tool_call("c1", {"label": prompt.split(":")[0], "ok": True})],
                    prompt_tokens=150,
                    completion_tokens=30,
                )
            return _json_chat_response(
                content=f"reply[{len(seen_prompts)}]:{prompt.splitlines()[-1]}",
                prompt_tokens=100,
                completion_tokens=20,
            )

        client = InferenceClient(
            ClientConfig(base_url=base_url, stream=False),
            registry=_make_profile_registry("preset-default", "preset-mapped", "preset-direct"),
            transport=httpx.MockTransport(handler),
        )
        # Capture actual preset passed to run_worker via a thin spy.
        real_run_worker = workflow_mod.run_worker

        async def spy(*args: Any, **kwargs: Any) -> Any:
            seen_presets.append(kwargs["preset"])
            return await real_run_worker(*args, **kwargs)

        workflow_mod.run_worker = spy  # type: ignore[assignment]
        try:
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
result = {
    "ws": WORKSPACES[0],
    "conv_len": len(CONVERSATION_ID),
    "step": STEP_INDEX,
    "content_has_needle": "needle" in content,
    "hits_has_needle": "needle" in hits,
    "r1": r1,
    "r2_same": r1 == r2,
    "t1": t1,
    "t2": t2,
    "par": par,
    "pipe": pipe,
    "agent_tokens": tokens_used(a),
    "total_tokens": tokens_used(),
}
"""
            res = await run_workflow(
                base_url=base_url,
                target_root=tmp_path,
                default_preset="preset-default",
                script=script,
                args={"tag": "demo"},
                include_batch_search_alias=True,
                model_map={"mapped-alias": "preset-mapped"},
                client=client,
                trajectory_path=traj_path,
            )
        finally:
            workflow_mod.run_worker = real_run_worker  # type: ignore[assignment]
            await client.aclose()

        assert res.status == "ok"
        assert "hello workflow\n" == res.output
        assert "[phase] setup" in res.logs
        assert "arg demo" in res.logs
        assert "[phase] done" in res.logs
        assert res.value["content_has_needle"] is True
        assert res.value["hits_has_needle"] is True
        assert res.value["r1"] == {"label": "struct", "ok": True}
        assert res.value["r2_same"] is True
        assert res.value["t1"].endswith("turn-one")
        assert res.value["t2"].endswith("turn-two")
        assert "standing instructions" in seen_prompts[2]
        assert "Turn 1 User: turn-one" in seen_prompts[2]
        assert seen_presets == [
            "preset-mapped",
            "preset-direct",
            "preset-direct",
            "preset-default",
            "preset-default",
            "preset-default",
            "preset-default",
        ]
        assert res.value["agent_tokens"]["input_tokens"] == 150
        assert res.value["total_tokens"]["total_tokens"] == sum(
            t.prompt_tokens + t.completion_tokens for w in res.workers for t in w.turns
        )
        assert res.trajectory_path == str(traj_path)
        events = _read_jsonl(traj_path)
        assert any(e.get("event") == "workflow_end" and e.get("status") == "ok" for e in events)
        assert sum(1 for e in events if e.get("event") == "worker_end") == 7

    asyncio.run(scenario())


def test_workflow_nested_parallel_shares_single_controller(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_concurrency_controllers()
    base_url = "http://mock-nested.local/v1"
    seen_controller_ids: list[int] = []
    max_observed_in_flight = 0
    current_in_flight = 0
    real_run_worker = workflow_mod.run_worker

    async def spy_run_worker(*args: Any, **kwargs: Any) -> Any:
        seen_controller_ids.append(id(kwargs["controller"]))
        return await real_run_worker(*args, **kwargs)

    monkeypatch.setattr(workflow_mod, "run_worker", spy_run_worker)

    async def scenario() -> None:
        nonlocal max_observed_in_flight, current_in_flight

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal max_observed_in_flight, current_in_flight
            if request.url.path == "/v1/models":
                return _models_response()
            current_in_flight += 1
            max_observed_in_flight = max(max_observed_in_flight, current_in_flight)
            try:
                await asyncio.sleep(0.03)
                body = json.loads(request.content.decode("utf-8"))
                return _json_chat_response(content=body["messages"][-1]["content"])
            finally:
                current_in_flight -= 1

        # Set max_concurrency=2 so the 4 nested workers MUST share the single gate.
        ctrl = get_concurrency_controller(
            base_url,
            policy=ConcurrencyPolicy(
                max_concurrency=2,
                min_concurrency=1,
                max_admit_per_window=2,
                refresh_interval_s=0.02,
            ),
            transport=httpx.MockTransport(lambda req: _metrics_response(0.20, 0)),
        )
        client = InferenceClient(
            ClientConfig(base_url=base_url, stream=False),
            registry=_make_profile_registry("tier-a"),
            transport=httpx.MockTransport(handler),
        )
        try:
            script = """
result = await parallel([1, 2], lambda outer: parallel([1, 2], lambda inner: agent(f"{outer}-{inner}")))
"""
            res = await run_workflow(
                base_url=base_url,
                target_root=tmp_path,
                default_preset="tier-a",
                script=script,
                client=client,
            )
        finally:
            await client.aclose()

        assert res.value == [["1-1", "1-2"], ["2-1", "2-2"]]
        assert len(seen_controller_ids) == 4
        assert set(seen_controller_ids) == {id(ctrl)}
        assert max_observed_in_flight <= 2

    asyncio.run(scenario())


def test_workflow_persists_trajectory_on_failure(tmp_path: Path) -> None:
    reset_concurrency_controllers()
    base_url = "http://mock-wf-fail.local/v1"
    traj_path = tmp_path / "fail.jsonl"

    async def scenario() -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/models":
                return _models_response()
            body = json.loads(request.content.decode("utf-8"))
            if "BOOM" in body["messages"][-1]["content"]:
                return httpx.Response(400, json={"error": {"message": "boom error"}})
            return _json_chat_response(content="ok-first")

        client = InferenceClient(
            ClientConfig(base_url=base_url, stream=False),
            registry=_make_profile_registry("tier-a"),
            transport=httpx.MockTransport(handler),
        )
        try:
            script = """
phase("first")
first = await agent("OK")
print("after-first", first)
phase("second")
await agent("BOOM")
"""
            with pytest.raises(WorkflowExecutionError) as exc_info:
                await run_workflow(
                    base_url=base_url,
                    target_root=tmp_path,
                    default_preset="tier-a",
                    script=script,
                    client=client,
                    trajectory_path=traj_path,
                )
        finally:
            await client.aclose()

        err = exc_info.value
        assert isinstance(err.cause, WorkerExecutionError)
        assert err.output == "after-first ok-first\n"
        assert len(err.workers) == 1
        assert traj_path.exists()
        events = _read_jsonl(traj_path)
        assert any(e.get("event") == "turn" for e in events)
        assert any(e.get("event") == "worker_end" and e.get("status") == "ok" for e in events)
        assert any(e.get("event") == "worker_end" and e.get("status") == "error" for e in events)
        assert any(e.get("event") == "workflow_end" and e.get("status") == "error" for e in events)

    asyncio.run(scenario())


def test_workflow_with_budget_and_tool_error(tmp_path: Path) -> None:
    reset_concurrency_controllers()
    base_url = "http://mock-budget.local/v1"

    async def scenario() -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/models":
                return _models_response()
            body = json.loads(request.content.decode("utf-8"))
            if "SLOW" in body["messages"][-1]["content"]:
                await asyncio.sleep(0.25)
            return _json_chat_response(content="done")

        client = InferenceClient(
            ClientConfig(base_url=base_url, stream=False),
            registry=_make_profile_registry("tier-a"),
            transport=httpx.MockTransport(handler),
        )
        try:
            # max_agents=1 breach
            with pytest.raises(WorkflowExecutionError) as exc_agents:
                await run_workflow(
                    base_url=base_url,
                    target_root=tmp_path,
                    default_preset="tier-a",
                    script='await with_budget(lambda: parallel([1, 2], lambda i: agent(f"a{i}")), max_agents=1)',
                    client=client,
                )
            assert isinstance(exc_agents.value.cause, BudgetExceeded)

            # max_seconds breach
            with pytest.raises(WorkflowExecutionError) as exc_time:
                await run_workflow(
                    base_url=base_url,
                    target_root=tmp_path,
                    default_preset="tier-a",
                    script='await with_budget(agent("SLOW"), max_seconds=0.02)',
                    client=client,
                )
            assert isinstance(exc_time.value.cause, BudgetExceeded)

            # ToolError propagation (read_only forbids edit_file)
            script_tool = """
try:
    await call_tool("edit_file", Path="x.txt", Target="a", Replacement="b")
except ToolError as exc:
    result = {"tool": exc.tool, "denied": exc.denied}
"""
            res_tool = await run_workflow(
                base_url=base_url,
                target_root=tmp_path,
                default_preset="tier-a",
                script=script_tool,
                client=client,
            )
            assert res_tool.value["tool"] == "edit_file"
            assert res_tool.value["denied"] is True

            # Reject missing or duplicate script/script_path
            with pytest.raises(ValueError):
                await run_workflow(
                    base_url=base_url,
                    target_root=tmp_path,
                    default_preset="tier-a",
                )
            with pytest.raises(ValueError):
                await run_workflow(
                    base_url=base_url,
                    target_root=tmp_path,
                    default_preset="tier-a",
                    script="x = 1",
                    script_path=tmp_path / "wf.py",
                )
        finally:
            await client.aclose()

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# Layer purity AST check
# ---------------------------------------------------------------------------


def test_mechanisms_layer_purity_no_http_or_upper_imports() -> None:
    forbidden = {"httpx", "openai", "urllib", "requests", "aiohttp"}
    files = sorted(MECHANISMS_DIR.glob("*.py"))
    assert [f.name for f in files] == ["__init__.py", "dispatch.py", "jobs.py", "workflow.py"]

    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden, f"{path.name} imports {alias.name}"
                    if path.name != "jobs.py":
                        assert not alias.name.startswith("colab_worker.ops"), path.name
                    assert not alias.name.startswith("colab_worker.interfaces"), path.name
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in forbidden, f"{path.name} imports from {node.module}"
                if path.name != "jobs.py":
                    assert not node.module.startswith("colab_worker.ops"), path.name
                assert not node.module.startswith("colab_worker.interfaces"), path.name
