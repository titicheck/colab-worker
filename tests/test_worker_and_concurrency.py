"""Offline tests for colab_worker.core.worker and AdaptiveConcurrencyController."""

from __future__ import annotations

import ast
import asyncio
import json
import math
from pathlib import Path
from typing import Any

import httpx
import pytest
from conftest import run_async

from colab_worker.core import (
    METRIC_KV_USAGE,
    AdaptiveConcurrencyController,
    ClientConfig,
    ConcurrencyPolicy,
    InferenceClient,
    PresetSpec,
    ProfileRegistry,
    TrajectoryWriter,
    WorkerExecutionError,
    WorkerLoopError,
    WorkerPolicy,
    get_concurrency_controller,
    normalize_backend_origin,
    parse_vllm_metrics,
    reset_concurrency_controllers,
    run_worker,
)
from colab_worker.core import worker as worker_mod
from colab_worker.core.client import ClientHTTPStatusError, ClientTimeoutError
from colab_worker.core.context import CompactionResult, ContextPolicy, compute_watermarks
from colab_worker.core.tools import ToolRegistry, ToolSpec, register_builtin_tools
from colab_worker.core.tools.builtins import _ACTIVE_PROCESS_TRACKER, ProcessTracker
from colab_worker.core.trajectory import WorkerSummary
from colab_worker.core.worker import (
    METRIC_WAITING,
    MetricsSnapshot,
    RuntimeHooks,
    WorkerResult,
    _canonical_call_key,
    _extract_finish_candidate,
    _resolve_effective_api_key,
    load_workspace_instructions,
    sanitize_messages_for_resume,
)


def _make_profile_registry(
    *preset_names: str,
    reasoning_effort: str | None = "low",
    thinking_token_budget: int | None = 2048,
    max_tokens: int = 4096,
    echo_reasoning: bool = False,
) -> ProfileRegistry:
    reg = ProfileRegistry(auto_discover=False)
    for name in preset_names:
        reg.register_preset(
            PresetSpec(
                name=name,
                reasoning_effort=reasoning_effort,
                thinking_token_budget=thinking_token_budget,
                max_tokens=max_tokens,
                echo_reasoning=echo_reasoning,
            )
        )
    return reg


def _make_registry(preset_name: str = "test-tier", *, echo_reasoning: bool = False) -> ProfileRegistry:
    # S1:W-03: default preset name is 'test-tier'.
    return _make_profile_registry(preset_name, echo_reasoning=echo_reasoning)


def _models_response(max_model_len: int = 262144, *, model_id: str = "mock-model") -> httpx.Response:
    return httpx.Response(200, json={"object": "list", "data": [{"id": model_id, "max_model_len": max_model_len}]})


def _json_chat_response(
    content: str = "",
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    reasoning: str = "",
    prompt_tokens: int = 100,
    completion_tokens: int = 40,
    reasoning_tokens: int = 10,
) -> httpx.Response:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    if reasoning:
        msg["reasoning"] = reasoning
    return httpx.Response(
        200,
        json={
            "id": "cmpl-test",
            "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if tool_calls else "stop"}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "completion_tokens_details": {"reasoning_tokens": reasoning_tokens}},
        },
        headers={"content-type": "application/json"},
    )


def _prom_text(kv: float, waiting: int, running: int | None = 1) -> str:
    labels = 'engine="0",model_name="mock"'
    lines = [
        "# HELP vllm:kv_cache_usage_perc KV-cache usage.",
        "# TYPE vllm:kv_cache_usage_perc gauge",
        f"vllm:kv_cache_usage_perc{{{labels}}} {kv}",
        f"vllm:num_requests_waiting{{{labels}}} {waiting}",
    ]
    if running is not None:
        lines.append(f"vllm:num_requests_running{{{labels}}} {running}")
    return "\n".join(lines) + "\n"


def _tool_call(call_id: str, name: str, args: dict[str, Any] | str) -> dict[str, Any]:
    arg_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arg_str}}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# Multi-turn worker loop, finish unwrapping, loop guard, timeouts
# ---------------------------------------------------------------------------


def test_run_worker_multiturn_read_file_and_finish_unwrap(tmp_path: Path) -> None:
    reset_concurrency_controllers()
    (tmp_path / "notes.txt").write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
    traj_path = tmp_path / "traj.jsonl"
    seen_requests: list[dict[str, Any]] = []
    step = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal step
        if request.url.path == "/v1/models":
            return _models_response()
        if request.url.path == "/metrics":
            return httpx.Response(404)
        seen_requests.append(json.loads(request.content.decode("utf-8")))
        step += 1
        if step == 1:
            return _json_chat_response(reasoning="Checking notes.txt first.", tool_calls=[_tool_call("c1", "read_file", {"Path": "notes.txt", "StartLine": "2", "EndLine": "2"})])
        return _json_chat_response(tool_calls=[_tool_call("c2", "finish", {"result": json.dumps({"line": "beta", "count": "1"})})])

    schema = {"type": "object", "properties": {"line": {"type": "string"}, "count": {"type": "integer"}}, "required": ["line", "count"], "additionalProperties": False}

    async def _run() -> WorkerResult:
        tool_reg = ToolRegistry(permission_mode="read_only")
        register_builtin_tools(tool_reg, [tmp_path])
        ctrl = AdaptiveConcurrencyController("http://127.0.0.1:8000/v1", transport=httpx.MockTransport(handler))
        async with InferenceClient(ClientConfig(base_url="http://127.0.0.1:8000/v1", stream=False), registry=_make_registry(echo_reasoning=True), transport=httpx.MockTransport(handler)) as client:
            with TrajectoryWriter(traj_path) as writer:
                res = await run_worker("http://127.0.0.1:8000/v1", tmp_path, "test-tier", "Read line 2 of notes.txt and finish.", json_schema=schema, registry=tool_reg, role="reader", operator="op-read", client=client, controller=ctrl, trajectory_writer=writer)
        assert "finish" not in tool_reg.active_tool_names()
        return res

    result = run_async(_run())
    assert (result.status, result.result, result.finish_unwrapped, result.loop_detected) == ("ok", {"line": "beta", "count": 1}, True, False)
    assert result.summary.arg_norm_count >= 5 and len(result.turns) == 2
    assert any(m.get("role") == "tool" and "2: beta" in m.get("content", "") for m in seen_requests[1]["messages"])
    assert any(m.get("role") == "assistant" and m.get("reasoning") == "Checking notes.txt first." for m in seen_requests[1]["messages"])
    assert "finish" in [t["function"]["name"] for t in seen_requests[0]["tools"]]
    raw_bytes = traj_path.read_bytes()
    assert b"\r" not in raw_bytes
    events = _read_jsonl(traj_path)
    assert [e["event"] for e in events] == ["turn", "turn", "worker_end"]
    assert events[-1]["status"] == "ok" and events[-1]["finish_unwrapped"] is True


def test_run_worker_schema_retry_succeeds_then_exhaustion_aborts(tmp_path: Path) -> None:
    reset_concurrency_controllers()
    schema = {"type": "object", "properties": {"answer": {"type": "integer"}}, "required": ["answer"], "additionalProperties": False}
    attempt = 0

    def handler_recover(request: httpx.Request) -> httpx.Response:
        nonlocal attempt
        if request.url.path == "/v1/models":
            return _models_response()
        if request.url.path == "/metrics":
            return httpx.Response(404)
        attempt += 1
        val: Any = "oops" if attempt < 3 else 42
        return _json_chat_response(tool_calls=[_tool_call(f"f{attempt}", "finish", {"result": {"answer": val}})])

    async def _run_recover() -> WorkerResult:
        ctrl = AdaptiveConcurrencyController("http://127.0.0.1:8001/v1", transport=httpx.MockTransport(handler_recover))
        async with InferenceClient(ClientConfig(base_url="http://127.0.0.1:8001/v1", stream=False), registry=_make_registry(), transport=httpx.MockTransport(handler_recover)) as client:
            return await run_worker("http://127.0.0.1:8001/v1", tmp_path, "test-tier", "Give integer answer.", json_schema=schema, policy=WorkerPolicy(schema_max_retries=5), client=client, controller=ctrl)

    res = run_async(_run_recover())
    assert res.result == {"answer": 42} and res.summary.schema_retries == 2

    traj_path = tmp_path / "retry_fail.jsonl"

    def handler_fail(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return _models_response()
        if request.url.path == "/metrics":
            return httpx.Response(404)
        return _json_chat_response(tool_calls=[_tool_call("bad", "finish", {"result": {"wrong": True}})])

    async def _run_fail() -> None:
        ctrl = AdaptiveConcurrencyController("http://127.0.0.1:8002/v1", transport=httpx.MockTransport(handler_fail))
        async with InferenceClient(ClientConfig(base_url="http://127.0.0.1:8002/v1", stream=False), registry=_make_registry(), transport=httpx.MockTransport(handler_fail)) as client:
            with TrajectoryWriter(traj_path) as writer:
                await run_worker("http://127.0.0.1:8002/v1", tmp_path, "test-tier", "Always fail schema.", json_schema=schema, policy=WorkerPolicy(schema_max_retries=2), client=client, controller=ctrl, trajectory_writer=writer)

    with pytest.raises(WorkerExecutionError) as exc_info:
        run_async(_run_fail())
    assert exc_info.value.error_kind == "schema_retries_exceeded" and exc_info.value.summary.schema_retries == 3
    events = _read_jsonl(traj_path)
    assert (events[-1]["event"], events[-1]["status"], events[-1]["error_kind"]) == ("worker_end", "error", "schema_retries_exceeded")


def test_turn_budget_notice_and_sliding_window_loop_guard(tmp_path: Path) -> None:
    reset_concurrency_controllers()
    (tmp_path / "a.txt").write_text("file A", encoding="utf-8")
    (tmp_path / "b.txt").write_text("file B", encoding="utf-8")

    default_pol = WorkerPolicy()
    assert (default_pol.max_turns, default_pol.turn_budget_notice_window, default_pol.worker_timeout_s) == (120, 10, None)
    assert (default_pol.schema_max_retries, default_pol.loop_window, default_pol.loop_warn_count, default_pol.loop_abort_count) == (5, 8, 3, 4)

    seen_notice: list[list[dict[str, Any]]] = []
    turn = 0

    def notice_handler(request: httpx.Request) -> httpx.Response:
        nonlocal turn
        if request.url.path == "/v1/models":
            return _models_response()
        if request.url.path == "/metrics":
            return httpx.Response(404)
        seen_notice.append(json.loads(request.content.decode("utf-8"))["messages"])
        turn += 1
        if turn < 4:
            return _json_chat_response(tool_calls=[_tool_call(f"t{turn}", "read_file", {"path": "a.txt", "start_line": turn, "end_line": turn})])
        return _json_chat_response(content="done")

    async def _run_notice() -> WorkerResult:
        ctrl = AdaptiveConcurrencyController("http://127.0.0.1:8003/v1", transport=httpx.MockTransport(notice_handler))
        async with InferenceClient(ClientConfig(base_url="http://127.0.0.1:8003/v1", stream=False), registry=_make_registry(), transport=httpx.MockTransport(notice_handler)) as client:
            return await run_worker("http://127.0.0.1:8003/v1", tmp_path, "test-tier", "Keep reading.", policy=WorkerPolicy(max_turns=4, turn_budget_notice_window=2), client=client, controller=ctrl)

    assert run_async(_run_notice()).result == "done"
    assert not any("[TURN_BUDGET_NOTICE]" in m.get("content", "") for m in seen_notice[1])
    assert any("[TURN_BUDGET_NOTICE] 2 turn(s) remaining" in m.get("content", "") for m in seen_notice[2])
    assert any("[TURN_BUDGET_NOTICE] 1 turn(s) remaining" in m.get("content", "") for m in seen_notice[3])

    traj_path = tmp_path / "loop.jsonl"
    seen_loop: list[list[dict[str, Any]]] = []
    sequence = ["a.txt", "b.txt", "a.txt", "b.txt", "a.txt", "b.txt", "a.txt"]
    idx = 0

    def loop_handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        if request.url.path == "/v1/models":
            return _models_response()
        if request.url.path == "/metrics":
            return httpx.Response(404)
        seen_loop.append(json.loads(request.content.decode("utf-8"))["messages"])
        target = sequence[idx]
        idx += 1
        return _json_chat_response(tool_calls=[_tool_call(f"tc{idx}", "read_file", {"path": target})])

    async def _run_loop() -> None:
        ctrl = AdaptiveConcurrencyController("http://127.0.0.1:8004/v1", transport=httpx.MockTransport(loop_handler))
        async with InferenceClient(ClientConfig(base_url="http://127.0.0.1:8004/v1", stream=False), registry=_make_registry(), transport=httpx.MockTransport(loop_handler)) as client:
            with TrajectoryWriter(traj_path) as writer:
                await run_worker("http://127.0.0.1:8004/v1", tmp_path, "test-tier", "Oscillate.", policy=WorkerPolicy(loop_window=8, loop_warn_count=3, loop_abort_count=4), client=client, controller=ctrl, trajectory_writer=writer)

    with pytest.raises(WorkerLoopError) as exc_loop:
        run_async(_run_loop())
    assert exc_loop.value.error_kind == "loop_abort" and exc_loop.value.loop_detected is True and idx == 7
    assert any("[LOOP_WARNING]" in m.get("content", "") for m in seen_loop[5])
    assert _read_jsonl(traj_path)[-1]["loop_detected"] is True


def test_split_timeouts_request_propagation_and_worker_timeout(tmp_path: Path) -> None:
    reset_concurrency_controllers()
    pol = WorkerPolicy(client_config=ClientConfig(request_timeout_s=600.0), worker_timeout_s=None)
    assert pol.resolved_client_config("http://127.0.0.1:8005/v1").request_timeout_s == 600.0 and pol.worker_timeout_s is None

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return _models_response()
        if request.url.path == "/metrics":
            return httpx.Response(404)
        await asyncio.sleep(0.2)
        return _json_chat_response(content="too late")

    async def _run() -> None:
        ctrl = AdaptiveConcurrencyController("http://127.0.0.1:8005/v1", transport=httpx.MockTransport(handler))
        async with InferenceClient(ClientConfig(base_url="http://127.0.0.1:8005/v1", stream=False), registry=_make_registry(), transport=httpx.MockTransport(handler)) as client:
            await run_worker("http://127.0.0.1:8005/v1", tmp_path, "test-tier", "Slow request.", policy=WorkerPolicy(worker_timeout_s=0.05), client=client, controller=ctrl)

    with pytest.raises(WorkerExecutionError) as exc_info:
        run_async(_run())
    assert exc_info.value.error_kind == "worker_timeout"


# ---------------------------------------------------------------------------
# AdaptiveConcurrencyController & ConcurrencyPolicy
# ---------------------------------------------------------------------------


def test_parse_vllm_metrics_and_origin_normalization() -> None:
    snap = parse_vllm_metrics(_prom_text(0.73, 2, running=4))
    assert snap is not None and snap.kv_cache_usage == pytest.approx(0.73) and (snap.requests_waiting, snap.requests_running) == (2, 4)
    assert parse_vllm_metrics("# HELP foo bar\nother_metric 1.0\n") is None
    assert parse_vllm_metrics(f"{METRIC_KV_USAGE} NaN\n") is None
    assert normalize_backend_origin("http://127.0.0.1:8000/v1") == "http://127.0.0.1:8000"
    assert normalize_backend_origin("http://127.0.0.1:8000/v1/") == "http://127.0.0.1:8000"
    assert normalize_backend_origin("HTTP://LOCALHOST:8000/") == "http://localhost:8000"
    assert normalize_backend_origin("http://host/proxy/v1") == "http://host/proxy"

    reset_concurrency_controllers()
    c1, c2, c3 = get_concurrency_controller("http://127.0.0.1:8000/v1"), get_concurrency_controller("http://127.0.0.1:8000"), get_concurrency_controller("http://127.0.0.1:9000/v1")
    assert c1 is c2 and c1 is not c3 and c1.metrics_url == "http://127.0.0.1:8000/metrics"
    reset_concurrency_controllers()


def test_concurrency_hysteresis_waiting_gate_and_staggered_admission() -> None:
    now = 0.0
    state = {"kv": 0.82, "waiting": 0}
    sleeps: list[float] = []

    async def fake_sleep(dt: float) -> None:
        nonlocal now
        sleeps.append(dt)
        now += dt
        await asyncio.sleep(0)

    async def _run_hyst() -> None:
        nonlocal now
        ctrl = AdaptiveConcurrencyController(
            "http://127.0.0.1:8100/v1",
            ConcurrencyPolicy(refresh_interval_s=1.0, kv_pause_threshold=0.80, kv_resume_threshold=0.75, waiting_kv_gate=0.65, max_admit_per_window=2, min_concurrency=1),
            transport=httpx.MockTransport(lambda _r: httpx.Response(200, text=_prom_text(state["kv"], state["waiting"]))),
            sleep_fn=fake_sleep, clock_fn=lambda: now,
        )
        await ctrl.acquire()
        assert ctrl.in_flight == 1

        async def _transition() -> None:
            while len(sleeps) < 1:
                await asyncio.sleep(0)
            state["kv"] = 0.77
            while len(sleeps) < 2:
                await asyncio.sleep(0)
            assert ctrl.paused is True
            state["kv"] = 0.74

        t = asyncio.create_task(_transition())
        await ctrl.acquire()
        await t
        assert not ctrl.paused and ctrl.in_flight == 2 and len(sleeps) >= 2

        state["kv"], state["waiting"] = 0.45, 2
        now += 2.0
        await ctrl.acquire()
        assert not ctrl.paused and ctrl.in_flight == 3

        state["kv"], state["waiting"] = 0.70, 1
        now += 2.0
        prev_sleeps = len(sleeps)

        async def _clear_wait() -> None:
            while len(sleeps) <= prev_sleeps:
                await asyncio.sleep(0)
            assert ctrl.paused is True
            state["waiting"] = 0

        t2 = asyncio.create_task(_clear_wait())
        await ctrl.acquire()
        await t2
        assert not ctrl.paused and ctrl.in_flight == 4
        for _ in range(4):
            await ctrl.release()
        assert ctrl.in_flight == 0

    run_async(_run_hyst())

    now, sleeps = 0.0, []

    async def _run_admit() -> None:
        ctrl = AdaptiveConcurrencyController(
            "http://127.0.0.1:8101/v1",
            ConcurrencyPolicy(refresh_interval_s=1.0, max_admit_per_window=2, min_concurrency=1, max_concurrency=16),
            transport=httpx.MockTransport(lambda _r: httpx.Response(200, text=_prom_text(0.10, 0))),
            sleep_fn=fake_sleep, clock_fn=lambda: now,
        )
        await ctrl.acquire()
        await ctrl.acquire()
        assert sleeps == [] and ctrl.in_flight == 2
        await ctrl.acquire()
        assert len(sleeps) == 1 and sleeps[0] == pytest.approx(1.0) and ctrl.in_flight == 3
        with pytest.raises(RuntimeError):
            async with ctrl.slot():
                assert ctrl.in_flight == 4
                raise RuntimeError("boom")
        assert ctrl.in_flight == 3

    run_async(_run_admit())


def test_concurrency_missing_metrics_fallback_and_429_aimd(tmp_path: Path) -> None:
    async def _run_aimd() -> None:
        ctrl = AdaptiveConcurrencyController(
            "http://127.0.0.1:8102/v1",
            ConcurrencyPolicy(max_concurrency=8, min_concurrency=1, aimd_wins_per_increment=8, aimd_backoff_base_s=2.0, aimd_backoff_max_s=30.0),
            transport=httpx.MockTransport(lambda _r: httpx.Response(404)),
            clock_fn=lambda: 0.0,
        )
        await ctrl.acquire()
        await ctrl.acquire()
        assert ctrl.metrics_available is False and ctrl.aimd_limit == 8
        for expected_delay, expected_lim in ((2.0, 4), (4.0, 2), (8.0, 1), (16.0, 1), (30.0, 1)):
            assert ctrl.report_rate_limit() == pytest.approx(expected_delay) and ctrl.aimd_limit == expected_lim
        for _ in range(7):
            assert ctrl.report_success() == 1
        assert ctrl.report_success() == 2
        await ctrl.release()
        await ctrl.release()

    run_async(_run_aimd())

    def handler_429(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return _models_response()
        return httpx.Response(404) if request.url.path == "/metrics" else httpx.Response(429, text="rate limited")

    async def _run_worker_429() -> AdaptiveConcurrencyController:
        ctrl = AdaptiveConcurrencyController("http://127.0.0.1:8103/v1", ConcurrencyPolicy(max_concurrency=8, min_concurrency=1), transport=httpx.MockTransport(handler_429))
        async with InferenceClient(ClientConfig(base_url="http://127.0.0.1:8103/v1", stream=False, transport_max_retries=0), registry=_make_registry(), transport=httpx.MockTransport(handler_429)) as client:
            with pytest.raises(WorkerExecutionError) as exc_info:
                await run_worker("http://127.0.0.1:8103/v1", tmp_path, "test-tier", "Trigger 429.", client=client, controller=ctrl)
            assert exc_info.value.error_kind == "client_error"
        return ctrl

    assert run_async(_run_worker_429()).aimd_limit == 4


def test_worker_policy_unified_defaults_and_concurrency_env_loader(tmp_path: Path) -> None:
    cfg = WorkerPolicy().resolved_client_config("http://127.0.0.1:8199/v1")
    assert (cfg.connect_timeout_s, cfg.first_token_timeout_s, cfg.stream_idle_timeout_s, cfg.request_timeout_s) == (15.0, 600.0, 600.0, 1800.0)
    c_pol = ConcurrencyPolicy()
    assert (c_pol.max_concurrency, c_pol.max_admit_per_window) == (64, 2)
    assert c_pol.kv_pause_threshold == pytest.approx(0.80) and c_pol.kv_resume_threshold == pytest.approx(0.75) and c_pol.waiting_kv_gate == pytest.approx(0.65)

    loaded = ConcurrencyPolicy.from_env({"KV_PAUSE_THRESHOLD": "0.88", "KV_RESUME_THRESHOLD": "0.82", "WAITING_KV_GATE": "0.75", "MAX_ADMIT_PER_WINDOW": "4"})
    assert (loaded.max_admit_per_window, loaded.max_concurrency) == (4, 64)
    assert loaded.kv_pause_threshold == pytest.approx(0.88) and loaded.kv_resume_threshold == pytest.approx(0.82) and loaded.waiting_kv_gate == pytest.approx(0.75)

    partial = ConcurrencyPolicy.from_env({"KV_PAUSE_THRESHOLD": "0.86", "MAX_ADMIT_PER_WINDOW": "  "})
    assert partial.kv_pause_threshold == pytest.approx(0.86) and partial.max_admit_per_window == 2
    with pytest.raises(ValueError, match="KV_PAUSE_THRESHOLD"):
        ConcurrencyPolicy.from_env({"KV_PAUSE_THRESHOLD": "not-a-float"})
    with pytest.raises(ValueError, match="MAX_ADMIT_PER_WINDOW"):
        ConcurrencyPolicy.from_env({"MAX_ADMIT_PER_WINDOW": "3.5"})

    env_file = tmp_path / "gpu.env"
    env_file.write_text("# test\nKV_PAUSE_THRESHOLD=0.88  # pause\nKV_RESUME_THRESHOLD='0.82'\nWAITING_KV_GATE=\"0.75\"\nMAX_ADMIT_PER_WINDOW=4\n", encoding="utf-8")
    from_file = ConcurrencyPolicy.from_env_file(env_file)
    assert from_file.kv_pause_threshold == pytest.approx(0.88) and from_file.max_admit_per_window == 4

    worker_src = Path(__file__).resolve().parents[1] / "src" / "colab_worker" / "core" / "worker.py"
    text = worker_src.read_text(encoding="utf-8")
    assert "reasoning_effort" not in text and "preserve_thinking" not in text
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("colab_worker.interfaces")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("colab_worker.interfaces")


# ---------------------------------------------------------------------------
# Stage-2 compaction preset & thinking cap
# ---------------------------------------------------------------------------


def test_run_worker_stage2_llm_compaction_override_and_trajectory(tmp_path: Path) -> None:
    (tmp_path / "big.txt").write_text("Z" * 18000, encoding="utf-8", newline="\n")
    handoff_text = "## Goal & Constraints\nRead big.txt.\n## Verified Facts & Evidence (file:line)\nbig.txt read.\n## Eliminated Branches / Checked & Clean\nNone.\n## Open Clues & Anomalies\nNone.\n## Immediate Next Steps\nConclude."

    def _run_case(case_name: str, reg: ProfileRegistry, policy_compaction_preset: str | None, port: int) -> tuple[WorkerResult, list[dict[str, Any]], list[dict[str, Any]]]:
        reset_concurrency_controllers()
        traj_path = tmp_path / f"compaction_{case_name}.jsonl"
        chat_requests: list[dict[str, Any]] = []
        step = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal step
            if request.url.path == "/v1/models":
                return _models_response(max_model_len=16000)
            if request.url.path == "/metrics":
                return httpx.Response(404)
            payload = json.loads(request.content.decode("utf-8"))
            chat_requests.append(payload)
            if "tools" not in payload:
                return _json_chat_response(content=handoff_text, prompt_tokens=2000, completion_tokens=60, reasoning_tokens=0)
            step += 1
            if step <= 3:
                return _json_chat_response(tool_calls=[_tool_call(f"c{step}", "read_file", {"path": "big.txt"})], prompt_tokens=1000 * step, completion_tokens=20, reasoning_tokens=5)
            return _json_chat_response(content="compaction_ok", prompt_tokens=2500, completion_tokens=15, reasoning_tokens=5)

        async def _go() -> WorkerResult:
            base_url = f"http://127.0.0.1:{port}/v1"
            ctrl = AdaptiveConcurrencyController(base_url, transport=httpx.MockTransport(handler))
            ctx_pol = ContextPolicy(stage1_eff_ratio=0.30, stage2_eff_ratio=0.35, keep_recent_turns=1, stage2_keep_recent_turns=1, initial_bytes_per_token=1.0)
            async with InferenceClient(ClientConfig(base_url=base_url, stream=False), registry=reg, transport=httpx.MockTransport(handler)) as client:
                with TrajectoryWriter(traj_path) as writer:
                    return await run_worker(base_url, tmp_path, "sample-main", "Read big.txt three times then finish.", policy=WorkerPolicy(context_policy=ctx_pol, compaction_preset=policy_compaction_preset), client=client, controller=ctrl, trajectory_writer=writer)

        return run_async(_go()), chat_requests, _read_jsonl(traj_path)

    reg_declared = ProfileRegistry(auto_discover=False)
    reg_declared.register_preset(PresetSpec(name="sample-fast", thinking_token_budget=None, max_tokens=4096, temperature=0.25, extra_body={"vendor_mode": "compact-fast"}))
    reg_declared.register_preset(PresetSpec(name="sample-low", thinking_token_budget=2048, max_tokens=4096, temperature=0.6, extra_body={"vendor_mode": "compact-low"}))
    reg_declared.register_preset(PresetSpec(name="sample-main", thinking_token_budget=4096, max_tokens=8192, temperature=1.0, extra_body={"vendor_mode": "main"}), compaction_preset="sample-fast")

    res1, reqs1, events1 = _run_case("declared", reg_declared, None, 8120)
    sreq1 = [r for r in reqs1 if "tools" not in r][0]
    assert (res1.status, res1.result, sreq1["vendor_mode"]) == ("ok", "compaction_ok", "compact-fast")
    assert "thinking_token_budget" not in sreq1 and sreq1["max_tokens"] >= 8192
    assert any(e["event"] == "turn" and e["context_compaction_stage"] == 2 and e["context_summarized"] and e["context_summary_preset"] == "sample-fast" for e in events1)

    res2, reqs2, events2 = _run_case("override_low", reg_declared, "sample-low", 8121)
    sreq2 = [r for r in reqs2 if "tools" not in r][0]
    assert res2.status == "ok" and sreq2["vendor_mode"] == "compact-low" and sreq2["thinking_token_budget"] == 2048 and sreq2["max_tokens"] >= 2560
    assert any(e["event"] == "turn" and e["context_summary_preset"] == "sample-low" for e in events2)

    reg_bare = ProfileRegistry(auto_discover=False)
    reg_bare.register_preset(PresetSpec(name="sample-main", thinking_token_budget=2048, max_tokens=16384, temperature=0.9, extra_body={"vendor_mode": "bare-main"}))
    res3, reqs3, events3 = _run_case("bare_fallback", reg_bare, None, 8122)
    sreq3 = [r for r in reqs3 if "tools" not in r][0]
    assert res3.status == "ok" and sreq3["vendor_mode"] == "bare-main" and sreq3["thinking_token_budget"] == 2048 and sreq3["max_tokens"] <= 2048 + 8192
    assert any(e["event"] == "turn" and e["context_summary_preset"] == "sample-main" for e in events3)


def test_run_worker_compaction_preset_fail_fast_and_thinking_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reset_concurrency_controllers()
    chat_called = False

    def ff_handler(request: httpx.Request) -> httpx.Response:
        nonlocal chat_called
        if request.url.path == "/v1/models":
            return _models_response()
        chat_called = True
        return _json_chat_response(content="should not run")

    async def _run_ff() -> None:
        base_url = "http://127.0.0.1:8130/v1"
        ctrl = AdaptiveConcurrencyController(base_url, transport=httpx.MockTransport(ff_handler))
        async with InferenceClient(ClientConfig(base_url=base_url, stream=False), registry=_make_registry("sample-main"), transport=httpx.MockTransport(ff_handler)) as client:
            await run_worker(base_url, tmp_path, "sample-main", "hi", policy=WorkerPolicy(compaction_preset="nonexistent-tier"), client=client, controller=ctrl)

    with pytest.raises(WorkerExecutionError, match="nonexistent-tier") as exc_info:
        run_async(_run_ff())
    assert isinstance(exc_info.value.__cause__, KeyError) and chat_called is False

    captured_reserves: list[int | None] = []
    real_compact = worker_mod.compact_messages_async

    async def spy_compact(*args: Any, **kwargs: Any) -> Any:
        captured_reserves.append(kwargs.get("summary_output_reserve"))
        return await real_compact(*args, **kwargs)

    monkeypatch.setattr(worker_mod, "compact_messages_async", spy_compact)
    (tmp_path / "huge.txt").write_text("M" * 18000, encoding="utf-8", newline="\n")
    reg_cap = ProfileRegistry(auto_discover=False)
    reg_cap.register_preset(PresetSpec(name="cap-low", thinking_token_budget=24576, max_tokens=40960, temperature=1.0))
    reg_cap.register_preset(PresetSpec(name="cap-main", thinking_token_budget=32768, max_tokens=49152, temperature=1.0), compaction_preset="cap-low")
    chat_reqs: list[dict[str, Any]] = []
    step = 0

    def cap_handler(request: httpx.Request) -> httpx.Response:
        nonlocal step
        if request.url.path == "/v1/models":
            return _models_response(max_model_len=200000)
        if request.url.path == "/metrics":
            return httpx.Response(404)
        payload = json.loads(request.content.decode("utf-8"))
        chat_reqs.append(payload)
        if "tools" not in payload:
            return _json_chat_response(content="## Goal & Constraints\nSummary ok.", prompt_tokens=1000)
        step += 1
        return _json_chat_response(tool_calls=[_tool_call(f"h{step}", "read_file", {"path": "huge.txt"})], prompt_tokens=len(request.content)) if step <= 3 else _json_chat_response(content="done_capped", prompt_tokens=2000)

    async def _run_cap() -> WorkerResult:
        base_url = "http://127.0.0.1:8131/v1"
        ctrl = AdaptiveConcurrencyController(base_url, transport=httpx.MockTransport(cap_handler))
        ctx_pol = ContextPolicy(stage1_eff_ratio=0.05, stage1_relief_ratio=0.04, stage2_eff_ratio=0.06, keep_recent_turns=1, stage2_keep_recent_turns=1, initial_bytes_per_token=1.0)
        async with InferenceClient(ClientConfig(base_url=base_url, stream=False), registry=reg_cap, transport=httpx.MockTransport(cap_handler)) as client:
            return await run_worker(base_url, tmp_path, "cap-main", "Read huge.txt three times.", policy=WorkerPolicy(context_policy=ctx_pol), client=client, controller=ctrl)

    assert run_async(_run_cap()).result == "done_capped"
    assert captured_reserves and all(r == 12288 for r in captured_reserves)
    summary_req = [r for r in chat_reqs if "tools" not in r][0]
    assert (summary_req["thinking_token_budget"], summary_req["max_tokens"]) == (4096, 12288)


# ---------------------------------------------------------------------------
# Lockless controller, AIMD accounting, lifecycle & resilience
# ---------------------------------------------------------------------------


def test_controller_lockless_backoff_auth_and_d74_thinking_cap(tmp_path: Path) -> None:
    custom_cfg = ClientConfig(
        base_url="http://old/v1", api_key="orig-key", stream=False, connect_timeout_s=7.0,
        first_token_timeout_s=11.0, stream_idle_timeout_s=13.0, request_timeout_s=19.0,
        transport_max_retries=1, retry_base_delay_s=0.5, min_thinking_budget=2048,
        min_body_reserve=256, safety_margin_tokens=1024, compress_requests=True,
    )
    resolved = WorkerPolicy(client_config=custom_cfg).resolved_client_config("http://new/v1")
    assert (resolved.base_url, resolved.api_key, resolved.connect_timeout_s, resolved.compress_requests) == ("http://new/v1", "orig-key", 7.0, True)

    now, status_seq, seen_auth, sleeps = [0.0], [401, 200], [], []

    def metrics_handler(req: httpx.Request) -> httpx.Response:
        seen_auth.append(req.headers.get("authorization"))
        code = status_seq.pop(0) if status_seq else 200
        return httpx.Response(200, text=_prom_text(0.1, 0)) if code == 200 else httpx.Response(code, text="auth error")

    async def fake_sleep(dt: float) -> None:
        sleeps.append(dt)
        now[0] += dt

    async def _run_ctrl() -> None:
        ctrl = AdaptiveConcurrencyController("http://127.0.0.1:8150/v1", ConcurrencyPolicy(min_concurrency=1, refresh_interval_s=1.0), api_key="key-1", transport=httpx.MockTransport(metrics_handler), sleep_fn=fake_sleep, clock_fn=lambda: now[0])
        assert not hasattr(ctrl, "_lock")
        for noop in (None, "", "EMPTY"):
            ctrl.set_api_key(noop)
        assert ctrl._api_key == "key-1"
        await ctrl._maybe_refresh_metrics()
        assert ctrl.metrics_available is None and ctrl._next_fetch_at == pytest.approx(5.0)
        ctrl.set_api_key("key-2")
        assert ctrl._next_fetch_at == float("-inf")
        await ctrl._maybe_refresh_metrics()
        assert ctrl.metrics_available is True and seen_auth == ["Bearer key-1", "Bearer key-2"]
        ctrl.report_rate_limit()
        await ctrl.acquire()
        assert sleeps and sleeps[0] >= 1.0 and ctrl.in_flight == 1
        await ctrl.release()
        await ctrl.aclose()

    run_async(_run_ctrl())

    # D-74 bare high-thinking cap & ClientTimeoutError -> client_error.
    (tmp_path / "d74.txt").write_text("Q" * 18000, encoding="utf-8", newline="\n")
    reg_high = ProfileRegistry(auto_discover=False)
    reg_high.register_preset(PresetSpec(name="bare-high", thinking_token_budget=32768, max_tokens=49152))
    sum_reqs: list[dict[str, Any]] = []
    step = {"n": 0}

    def d74_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/models":
            return _models_response(max_model_len=200000)
        if req.url.path == "/metrics":
            return httpx.Response(404)
        payload = json.loads(req.content.decode("utf-8"))
        if "tools" not in payload:
            sum_reqs.append(payload)
            return _json_chat_response(content="## Goal & Constraints\nDone.", prompt_tokens=1000)
        step["n"] += 1
        return _json_chat_response(tool_calls=[_tool_call(f"d{step['n']}", "read_file", {"path": "d74.txt"})], prompt_tokens=len(req.content)) if step["n"] <= 3 else _json_chat_response(content="ok", prompt_tokens=2000)

    async def _run_d74_and_timeout() -> None:
        ctrl = AdaptiveConcurrencyController("http://127.0.0.1:8151/v1", transport=httpx.MockTransport(d74_handler))
        ctx_pol = ContextPolicy(stage1_eff_ratio=0.05, stage1_relief_ratio=0.04, stage2_eff_ratio=0.06, keep_recent_turns=1, stage2_keep_recent_turns=1, initial_bytes_per_token=1.0)
        async with InferenceClient(ClientConfig(base_url="http://127.0.0.1:8151/v1", stream=False), registry=reg_high, transport=httpx.MockTransport(d74_handler)) as client:
            await run_worker("http://127.0.0.1:8151/v1", tmp_path, "bare-high", "Read d74.txt three times.", policy=WorkerPolicy(context_policy=ctx_pol), client=client, controller=ctrl)

        def timeout_handler(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/v1/models":
                return _models_response()
            if req.url.path == "/metrics":
                return httpx.Response(404)
            raise httpx.ReadTimeout("slow", request=req)

        ctrl_to = AdaptiveConcurrencyController("http://127.0.0.1:8152/v1", transport=httpx.MockTransport(timeout_handler))
        async with InferenceClient(ClientConfig(base_url="http://127.0.0.1:8152/v1", stream=False, transport_max_retries=0), registry=_make_registry(), transport=httpx.MockTransport(timeout_handler)) as client:
            with pytest.raises(WorkerExecutionError) as exc_info:
                await run_worker("http://127.0.0.1:8152/v1", tmp_path, "test-tier", "hit timeout", policy=WorkerPolicy(worker_timeout_s=30.0), client=client, controller=ctrl_to)
            assert exc_info.value.error_kind == "client_error" and isinstance(exc_info.value.__cause__, ClientTimeoutError)

    run_async(_run_d74_and_timeout())
    assert sum_reqs and (sum_reqs[0]["thinking_token_budget"], sum_reqs[0]["max_tokens"]) == (4096, 12288)


def test_aimd_overflow_and_429_single_count_accounting(tmp_path: Path) -> None:
    ctrl_ovf = AdaptiveConcurrencyController("http://127.0.0.1:8199/v1")
    ctrl_ovf._rate_limit_streak = 2000
    assert ctrl_ovf.report_rate_limit() == ctrl_ovf.policy.aimd_backoff_max_s and callable(ctrl_ovf.release)

    async def _run() -> None:
        base_url = "http://127.0.0.1:8198/v1"

        class _CountingCtrl(AdaptiveConcurrencyController):
            def __init__(self) -> None:
                super().__init__(base_url, transport=httpx.MockTransport(lambda _r: httpx.Response(404)))
                self.ok_calls = 0
                self.rl_calls = 0

            def report_rate_limit(self) -> float:
                self.rl_calls += 1
                return 0.0

            def report_success(self) -> int:
                self.ok_calls += 1
                return self._aimd_limit

        attempts = {"n": 0}

        def _retry_429_then_ok(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/v1/models":
                return _models_response()
            attempts["n"] += 1
            return httpx.Response(429, json={"error": {"message": "rate limit"}}) if attempts["n"] == 1 else _json_chat_response("ok")

        def _always_429(req: httpx.Request) -> httpx.Response:
            return _models_response() if req.url.path == "/v1/models" else httpx.Response(429, json={"error": {"message": "rate limit"}})

        c1 = _CountingCtrl()
        async with InferenceClient(ClientConfig(base_url=base_url, stream=False, transport_max_retries=2, retry_base_delay_s=0.0), registry=_make_registry(), transport=httpx.MockTransport(_retry_429_then_ok), sleep_fn=lambda _: asyncio.sleep(0), jitter_fn=lambda _: 0.0) as client:
            assert (await run_worker(base_url, tmp_path, "test-tier", "hi", client=client, controller=c1)).text == "ok"
        assert (c1.rl_calls, c1.ok_calls) == (1, 0)

        c2 = _CountingCtrl()
        async with InferenceClient(ClientConfig(base_url=base_url, stream=False, transport_max_retries=1, retry_base_delay_s=0.0), registry=_make_registry(), transport=httpx.MockTransport(_always_429), sleep_fn=lambda _: asyncio.sleep(0), jitter_fn=lambda _: 0.0) as client:
            with pytest.raises(WorkerExecutionError):
                await run_worker(base_url, tmp_path, "test-tier", "hi", client=client, controller=c2)
        assert c2.rl_calls == 2

        c3 = _CountingCtrl()
        async with InferenceClient(ClientConfig(base_url=base_url, stream=False, transport_max_retries=0), registry=_make_registry(), transport=httpx.MockTransport(_always_429)) as client:
            async def _mock_chat(*_a: Any, **_kw: Any) -> Any:
                raise ClientHTTPStatusError(429, "Too Many Requests")

            client.chat = _mock_chat  # type: ignore[method-assign]
            with pytest.raises(WorkerExecutionError):
                await run_worker(base_url, tmp_path, "test-tier", "hi", client=client, controller=c3)
        assert c3.rl_calls == 1

    run_async(_run())


def test_worker_lifecycle_guards_and_compaction_events(tmp_path: Path) -> None:
    async def _run_guards() -> None:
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

        def _base_handler(req: httpx.Request) -> httpx.Response:
            return _models_response() if req.url.path == "/v1/models" else httpx.Response(404)

        writer = TrajectoryWriter(tmp_path / "w4_flush.jsonl", flush_each_turn=False)
        ctrl = AdaptiveConcurrencyController(base_url, transport=httpx.MockTransport(_base_handler))
        try:
            async with InferenceClient(ClientConfig(base_url=base_url, stream=False, transport_max_retries=0), registry=_make_registry(), transport=httpx.MockTransport(_base_handler)) as client:
                async def _raw_timeout(*_a: Any, **_kw: Any) -> Any:
                    raise TimeoutError("unrelated inner timeout")

                client.chat = _raw_timeout  # type: ignore[method-assign]
                with pytest.raises(WorkerExecutionError) as exc_info:
                    await run_worker(base_url, tmp_path, "test-tier", "go", policy=WorkerPolicy(worker_timeout_s=10.0, trajectory_flush_each_turn=True), client=client, controller=ctrl, trajectory_writer=writer)
                assert exc_info.value.error_kind == "client_error" and isinstance(exc_info.value.__cause__, TimeoutError)
                assert writer.flush_each_turn is False
        finally:
            writer.close()

        got_summaries: list[WorkerSummary] = []

        def _kbi_handler(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/v1/models":
                return _models_response()
            if req.url.path == "/metrics":
                return httpx.Response(404)
            raise KeyboardInterrupt("stop")

        orig_aclose = InferenceClient.aclose
        tok = _ACTIVE_PROCESS_TRACKER.set(_SpyTracker())
        try:
            client = InferenceClient(ClientConfig(base_url=base_url, stream=False, transport_max_retries=0), registry=_make_registry(), transport=httpx.MockTransport(_kbi_handler))
            try:
                with pytest.raises(KeyboardInterrupt):
                    await run_worker(base_url, tmp_path, "test-tier", "go", client=client, controller=ctrl, hooks=RuntimeHooks(on_summary=lambda s: (got_summaries.append(s), order.append("on_summary"))[0]))
            finally:
                order.append("aclose")
                await orig_aclose(client)
        finally:
            _ACTIVE_PROCESS_TRACKER.reset(tok)
        assert killed and len(got_summaries) == 1 and order.index("on_summary") < order.index("aclose")

        # Compaction event & separate compaction_*_tokens tracking.
        cmp_url = "http://127.0.0.1:8196/v1"
        turn_n = {"n": 0}
        events_seen: list[dict[str, Any]] = []
        target_file = tmp_path / "big_w4.txt"
        target_file.write_text("X" * 2400, encoding="utf-8")

        def _cmp_handler(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/v1/models":
                return _models_response(max_model_len=16000, model_id="m1")
            if req.url.path == "/metrics":
                return httpx.Response(404)
            if "tools" not in json.loads(req.content.decode("utf-8")):
                return _json_chat_response("## Goal\nshort summary", prompt_tokens=300, completion_tokens=50, reasoning_tokens=11)
            turn_n["n"] += 1
            return _json_chat_response(tool_calls=[_tool_call(f"c{turn_n['n']}", "read_file", {"path": str(target_file)})], prompt_tokens=100, completion_tokens=20) if turn_n["n"] <= 3 else _json_chat_response("done", prompt_tokens=80, completion_tokens=10)

        ctx_pol = ContextPolicy(stage1_eff_ratio=0.05, stage1_relief_ratio=0.04, stage2_eff_ratio=0.06, keep_recent_turns=1, stage2_keep_recent_turns=1, initial_bytes_per_token=1.0)
        ctrl_cmp = AdaptiveConcurrencyController(cmp_url, transport=httpx.MockTransport(_cmp_handler))
        with TrajectoryWriter(tmp_path / "cmp_w4.jsonl") as w_cmp:
            async with InferenceClient(ClientConfig(base_url=cmp_url, stream=False), registry=_make_registry(), transport=httpx.MockTransport(_cmp_handler)) as cli_cmp:
                res = await run_worker(cmp_url, tmp_path, "test-tier", "Read big_w4.txt three times.", policy=WorkerPolicy(context_policy=ctx_pol), client=cli_cmp, controller=ctrl_cmp, trajectory_writer=w_cmp, hooks=RuntimeHooks(on_event=events_seen.append))
        assert len(res.summary.turns) == 4 and res.summary.compaction_prompt_tokens >= 300 and res.summary.compaction_completion_tokens >= 50 and res.summary.compaction_reasoning_tokens >= 11
        cmp_events = [e for e in events_seen if e.get("event") == "compaction"]
        assert cmp_events and all("messages" not in e for e in cmp_events)

    run_async(_run_guards())


def test_canonical_call_key_finish_collision_and_strict_finish_json(tmp_path: Path) -> None:
    schema = {"type": "object", "properties": {"StartLine": {"type": "integer"}, "path": {"type": "string"}}}
    assert _canonical_call_key("read_file", '{"start_line": "2", "path": "a.py"}', schema) == _canonical_call_key("read_file", {"Path": "a.py", "StartLine": 2}, schema)
    assert _canonical_call_key("weird", "[1, 2]", schema) == ("weird", "[1,2]")

    ok, _, errs = _extract_finish_candidate('{"result": {"score": Infinity}}')
    assert not ok and errs and "invalid JSON" in errs[0]

    reg = ToolRegistry(permission_mode="read_only")
    reg.register(ToolSpec(name="finish", description="custom", parameters={"type": "object", "properties": {}}, handler=lambda: "ok", allowed_modes=frozenset({"read_only"})))
    before_tracker = _ACTIVE_PROCESS_TRACKER.get()
    with pytest.raises(ValueError, match="finish"):
        run_async(run_worker("http://127.0.0.1:8199/v1", tmp_path, "test-tier", "hi", json_schema={"type": "object", "properties": {}}, registry=reg))
    assert _ACTIVE_PROCESS_TRACKER.get() is before_tracker


def test_non_mutating_shared_writer_and_non_masking_teardown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _run() -> None:
        base_url = "http://127.0.0.1:8196/v1"
        seen_attr: list[bool] = []
        flush_flags: list[bool | None] = []
        writer = TrajectoryWriter(tmp_path / "shared_nonmut.jsonl", flush_each_turn=False)
        orig_record = writer.record

        def _spy_record(event: dict[str, Any], *, flush: bool | None = None) -> None:
            seen_attr.append(writer.flush_each_turn)
            flush_flags.append(flush)
            orig_record(event, flush=flush)

        writer.record = _spy_record  # type: ignore[method-assign]

        def _handler(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/v1/models":
                return _models_response()
            return httpx.Response(404) if req.url.path == "/metrics" else _json_chat_response("ok-done")

        ctrl = AdaptiveConcurrencyController(base_url, transport=httpx.MockTransport(_handler))
        try:
            async with InferenceClient(ClientConfig(base_url=base_url, stream=False, transport_max_retries=0), registry=_make_registry(), transport=httpx.MockTransport(_handler)) as client:
                r1, r2 = await asyncio.gather(
                    run_worker(base_url, tmp_path, "test-tier", "p1", policy=WorkerPolicy(trajectory_flush_each_turn=True), client=client, controller=ctrl, trajectory_writer=writer),
                    run_worker(base_url, tmp_path, "test-tier", "p2", policy=WorkerPolicy(trajectory_flush_each_turn=False), client=client, controller=ctrl, trajectory_writer=writer),
                )
            assert r1.text == "ok-done" and r2.text == "ok-done" and writer.flush_each_turn is False
            assert seen_attr and all(v is False for v in seen_attr) and True in flush_flags and False in flush_flags
        finally:
            writer.close()

        # Non-masking terminal record & owned-client aclose().
        hook_events: list[str] = []

        class _BoomWriter(TrajectoryWriter):
            def record(self, event: dict[str, Any], *, flush: bool | None = None) -> None:
                if event.get("event") == "worker_end":
                    raise OSError(28, "disk full")
                super().record(event, flush=flush)

        class _FakeOwnedClient(InferenceClient):
            async def aclose(self) -> None:
                raise RuntimeError("aclose boom")

        def _h2(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/v1/models":
                return _models_response()
            return httpx.Response(404) if req.url.path == "/metrics" else _json_chat_response("still-ok")

        bw = _BoomWriter(tmp_path / "boom_end.jsonl", flush_each_turn=False)
        monkeypatch.setattr(worker_mod, "InferenceClient", lambda cfg, **kw: _FakeOwnedClient(cfg, transport=httpx.MockTransport(_h2), **kw))
        try:
            res = await run_worker("http://127.0.0.1:8195/v1", tmp_path, "test-tier", "go", profile_registry=_make_registry(), controller=AdaptiveConcurrencyController("http://127.0.0.1:8195/v1", transport=httpx.MockTransport(_h2)), trajectory_writer=bw, hooks=RuntimeHooks(on_event=lambda e: hook_events.append(str(e.get("event")))))
        finally:
            bw.close()
        assert res.text == "still-ok" and "worker_end" in hook_events

    run_async(_run())


def test_controller_generation_clock_transient_and_ttl_reprobe() -> None:
    async def _run() -> None:
        now = [-100.0]
        responses = [httpx.Response(408, text="to"), httpx.Response(425, text="early"), httpx.Response(404, text="nf"), httpx.Response(200, text="<html></html>"), httpx.Response(200, text=_prom_text(0.3, 0))]
        ctrl = AdaptiveConcurrencyController("http://127.0.0.1:8190/v1", ConcurrencyPolicy(min_concurrency=0, refresh_interval_s=1.0), api_key="k1", transport=httpx.MockTransport(lambda _r: responses.pop(0)), clock_fn=lambda: now[0])
        assert ctrl._next_fetch_at == float("-inf")
        await ctrl._maybe_refresh_metrics()
        assert ctrl.metrics_available is None and ctrl._next_fetch_at == pytest.approx(-95.0)
        now[0] = -95.0
        await ctrl._maybe_refresh_metrics()
        assert ctrl.metrics_available is None and ctrl._next_fetch_at == pytest.approx(-90.0)
        now[0] = -90.0
        ctrl._paused = True
        await ctrl._maybe_refresh_metrics()
        assert ctrl.metrics_available is False and not ctrl.paused and ctrl.last_snapshot is None and ctrl._next_fetch_at == pytest.approx(-30.0)
        now[0] = -31.0
        await ctrl._maybe_refresh_metrics()
        assert len(responses) == 2
        now[0] = -30.0
        await ctrl._maybe_refresh_metrics()
        assert ctrl.metrics_available is False and ctrl._next_fetch_at == pytest.approx(30.0)
        now[0] = 30.0
        await ctrl._maybe_refresh_metrics()
        assert ctrl.metrics_available is True and ctrl.last_snapshot is not None and ctrl.last_snapshot.kv_cache_usage == pytest.approx(0.3)
        await ctrl.aclose()

        first_started, release_first = asyncio.Event(), asyncio.Event()
        auths: list[str | None] = []

        async def race_handler(req: httpx.Request) -> httpx.Response:
            auth = req.headers.get("authorization")
            auths.append(auth)
            if auth == "Bearer old-key":
                first_started.set()
                await release_first.wait()
                return httpx.Response(404, text="stale 404")
            return httpx.Response(200, text=_prom_text(0.15, 0))

        ctrl_r = AdaptiveConcurrencyController("http://127.0.0.1:8191/v1", ConcurrencyPolicy(min_concurrency=0, refresh_interval_s=1.0), api_key="old-key", transport=httpx.MockTransport(race_handler), clock_fn=lambda: 0.0)
        task = asyncio.create_task(ctrl_r._maybe_refresh_metrics())
        await first_started.wait()
        ctrl_r.set_api_key("new-key")
        assert ctrl_r._next_fetch_at == float("-inf") and ctrl_r.metrics_available is None and ctrl_r.last_snapshot is None
        release_first.set()
        await task
        assert auths == ["Bearer old-key", "Bearer new-key"] and ctrl_r.metrics_available is True
        await ctrl_r.aclose()

    run_async(_run())


def test_reserved_extra_body_mutation_and_model_cache_503_resilience() -> None:
    for key in ("model", "messages", "max_tokens", "stream", "stream_options", "tools", "thinking_token_budget", "echo_reasoning", "temperature", "top_p", "top_k", "presence_penalty", "reasoning_effort"):
        with pytest.raises(ValueError, match=key):
            PresetSpec(name="bad", extra_body={key: "x"})
        with pytest.raises(ValueError, match=key):
            PresetSpec.from_dict("bad", {"extra_body": {key: "x"}})

    async def _run() -> None:
        seen_payloads: list[dict[str, Any]] = []
        reg = ProfileRegistry(auto_discover=False)
        spec = PresetSpec(name="safe", reasoning_effort="low", thinking_token_budget=2048, max_tokens=4096, extra_body={"vendor_opt": 42})
        spec.extra_body.update({"stream": False, "echo_reasoning": True, "thinking_token_budget": 1, "tools": [{"type": "function"}], "stream_options": {"include_usage": False}})
        reg.register_preset(spec)

        def wire_handler(req: httpx.Request) -> httpx.Response:
            if req.url.path == "/v1/models":
                return _models_response(max_model_len=65536, model_id="m-primary")
            seen_payloads.append(json.loads(req.content.decode("utf-8")))
            return _json_chat_response("ok")

        async with InferenceClient(ClientConfig(stream=False), registry=reg, transport=httpx.MockTransport(wire_handler)) as client:
            await client.chat([{"role": "user", "content": "hi"}], preset="safe")
        wire = seen_payloads[0]
        assert wire["vendor_opt"] == 42 and wire["stream"] is False and wire["thinking_token_budget"] == 2048
        assert "echo_reasoning" not in wire and "tools" not in wire and "stream_options" not in wire

        # Preserved 503 self-heal & alias anti-storm invariant (S1:DEF-06 / S1:DEF-16 retracted).
        model_calls, fail_models = 0, True

        def cache_handler(req: httpx.Request) -> httpx.Response:
            nonlocal model_calls
            if req.url.path == "/v1/models":
                model_calls += 1
                return httpx.Response(503, text="starting") if fail_models else httpx.Response(200, json={"data": [{"id": "first", "max_model_len": 131072}, {"id": "no-len"}]})
            return _json_chat_response("ok")

        async with InferenceClient(ClientConfig(stream=False), registry=reg, transport=httpx.MockTransport(cache_handler)) as client:
            await client.chat([{"role": "user", "content": "hi"}], preset="safe", model="unlisted-alias", estimated_prompt_tokens=100)
            assert model_calls == 1 and client._default_model_id is None and client._model_info_cache == {}
            fail_models = False
            await client.chat([{"role": "user", "content": "hi"}], preset="safe", model="unlisted-alias", estimated_prompt_tokens=100)
            assert model_calls == 2 and client._default_model_id == "first" and "unlisted-alias" not in client._model_info_cache
            assert "first" in client._model_info_cache and "no-len" in client._model_info_cache
            await client.chat([{"role": "user", "content": "hi"}], preset="safe", model="unlisted-alias", estimated_prompt_tokens=100)
            await client.chat([{"role": "user", "content": "hi"}], preset="safe", model="no-len", estimated_prompt_tokens=100)
            assert model_calls == 2

    run_async(_run())


def test_worker_tools_est_zero_token_skip_and_post_commit_sat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pol_with_key = WorkerPolicy(client_config=ClientConfig(api_key="pol-secret"))
    c_with_key = InferenceClient(ClientConfig(api_key="client-secret"), registry=ProfileRegistry(auto_discover=False))
    c_empty = InferenceClient(ClientConfig(api_key="EMPTY"), registry=ProfileRegistry(auto_discover=False))
    try:
        assert _resolve_effective_api_key(api_key="arg-key", client=c_with_key, policy=pol_with_key) == "arg-key"
        assert _resolve_effective_api_key(api_key="EMPTY", client=c_with_key, policy=pol_with_key) == "client-secret"
        assert _resolve_effective_api_key(api_key=None, client=c_empty, policy=pol_with_key) == "pol-secret"
        assert _resolve_effective_api_key(api_key="EMPTY", client=c_empty, policy=WorkerPolicy()) is None
    finally:
        run_async(c_with_key.aclose())
        run_async(c_empty.aclose())

    # S1:W-08 / LR-13: measure_bytes(..., tools=...) called; redundant estimate_messages & 0-token calibrate skipped.
    reset_concurrency_controllers()
    seen_est: list[Any] = []
    seen_measure: list[Any] = []
    calibrate_calls: list[tuple[int, int]] = []
    orig_est, orig_measure, orig_cal = worker_mod.TokenEstimator.estimate_messages, worker_mod.TokenEstimator.measure_bytes, worker_mod.TokenEstimator.calibrate
    monkeypatch.setattr(worker_mod.TokenEstimator, "estimate_messages", lambda self, msgs, *, tools=None: (seen_est.append(tools), orig_est(self, msgs, tools=tools))[1])
    monkeypatch.setattr(worker_mod.TokenEstimator, "measure_bytes", lambda self, msgs, *, tools=None: (seen_measure.append(tools), orig_measure(self, msgs, tools=tools))[1])
    monkeypatch.setattr(worker_mod.TokenEstimator, "calibrate", lambda self, b, t: (calibrate_calls.append((b, t)), orig_cal(self, b, t))[1])

    reg = _make_profile_registry("tier-a", max_tokens=2048, thinking_token_budget=1024)

    def _no_len(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [{"id": "m-nolen"}]}) if req.url.path.endswith("/models") else _json_chat_response("ok", prompt_tokens=0, completion_tokens=5, reasoning_tokens=0)

    async def _run() -> None:
        base_url = "http://mock-w3-tools.local/v1"
        c_existing = get_concurrency_controller(base_url, api_key="existing-secret")
        async with InferenceClient(ClientConfig(base_url=base_url, api_key="EMPTY", stream=False), registry=reg, transport=httpx.MockTransport(_no_len)) as client:
            res = await run_worker(base_url, tmp_path, "tier-a", "hi", client=client, policy=WorkerPolicy(client_config=ClientConfig(base_url=base_url, api_key="EMPTY")))
            assert res.status == "ok" and c_existing._api_key == "existing-secret"

    run_async(_run())
    assert seen_est == [] and seen_measure and seen_measure[0] and calibrate_calls == []

    # Cancel during tool execution after budget_saturated turn does NOT increment count.
    reset_concurrency_controllers()
    treg = ToolRegistry(permission_mode="read_only")

    async def _hang() -> str:
        await asyncio.sleep(10.0)
        return "never"

    treg.register(ToolSpec(name="hang_tool", description="h", parameters={"type": "object", "properties": {}, "additionalProperties": False}, handler=_hang, allowed_modes=frozenset({"read_only"})))

    def _sat_handler(req: httpx.Request) -> httpx.Response:
        return _models_response(16384, model_id="m") if req.url.path.endswith("/models") else _json_chat_response("", tool_calls=[_tool_call("call_1", "hang_tool", {})], prompt_tokens=50, completion_tokens=1100, reasoning_tokens=1024)

    async def _run_sat() -> None:
        base_url = "http://mock-w3-sat.local/v1"
        async with InferenceClient(ClientConfig(base_url=base_url, api_key="secret-xyz", stream=False), registry=reg, transport=httpx.MockTransport(_sat_handler)) as client:
            with pytest.raises(WorkerExecutionError) as exc:
                await run_worker(base_url, tmp_path, "tier-a", "go", registry=treg, client=client, policy=WorkerPolicy(worker_timeout_s=0.15))
            assert exc.value.summary.budget_saturation_count == 0 and get_concurrency_controller(base_url)._api_key == "secret-xyz"

    run_async(_run_sat())


def test_concurrency_policy_serialization_and_validation() -> None:
    assert ConcurrencyPolicy().to_overrides_dict() == {}
    custom = ConcurrencyPolicy(refresh_interval_s=2.5, kv_pause_threshold=0.90, kv_resume_threshold=0.70, waiting_kv_gate=0.60, max_admit_per_window=4, min_concurrency=0, max_concurrency=16, aimd_wins_per_increment=5, aimd_backoff_base_s=1.5, aimd_backoff_max_s=12.0, metrics_timeout_s=3.0)
    diff = custom.to_overrides_dict()
    assert len(diff) == 11 and ConcurrencyPolicy.from_dict(diff) == custom

    # Unknown keys ignored for forward compatibility (2119-2124 invariant).
    partial = ConcurrencyPolicy(kv_pause_threshold=0.85, min_concurrency=0)
    roundtrip = ConcurrencyPolicy.from_dict({**partial.to_overrides_dict(), "future_unknown_key": "ignored", "metrics_timeout_s": 4})
    assert roundtrip.kv_pause_threshold == 0.85 and roundtrip.min_concurrency == 0 and roundtrip.metrics_timeout_s == 4.0 and isinstance(roundtrip.metrics_timeout_s, float)

    for non_map in ([], None, "x", 123):
        with pytest.raises(ValueError, match="mapping"):
            ConcurrencyPolicy.from_dict(non_map)  # type: ignore[arg-type]
    for int_f in ("min_concurrency", "max_admit_per_window", "max_concurrency", "aimd_wins_per_increment"):
        for bad in (True, False, 1.5, "2", -1):
            with pytest.raises(ValueError, match=int_f):
                ConcurrencyPolicy.from_dict({int_f: bad})
        if int_f != "min_concurrency":
            with pytest.raises(ValueError, match=int_f):
                ConcurrencyPolicy.from_dict({int_f: 0})
    for flt_f in ("refresh_interval_s", "aimd_backoff_base_s", "aimd_backoff_max_s", "metrics_timeout_s"):
        for bad in (True, False, 0, 0.0, -0.1, math.nan, math.inf, -math.inf, "1.0"):
            with pytest.raises(ValueError, match=flt_f):
                ConcurrencyPolicy.from_dict({flt_f: bad})
    for unit_f in ("kv_pause_threshold", "kv_resume_threshold", "waiting_kv_gate"):
        for bad in (True, False, -0.01, 1.01, math.nan, math.inf, -math.inf, "0.5"):
            with pytest.raises(ValueError, match=unit_f):
                ConcurrencyPolicy.from_dict({unit_f: bad})
    with pytest.raises(ValueError, match="kv_resume_threshold"):
        ConcurrencyPolicy.from_dict({"kv_pause_threshold": 0.6, "kv_resume_threshold": 0.7})
    with pytest.raises(ValueError, match="min_concurrency"):
        ConcurrencyPolicy.from_dict({"min_concurrency": 5, "max_concurrency": 4})
    with pytest.raises(ValueError, match="aimd_backoff_base_s"):
        ConcurrencyPolicy.from_dict({"aimd_backoff_base_s": 40.0, "aimd_backoff_max_s": 30.0})


def test_w1_worker_policy_metrics_and_finish_unwrapped(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="Unexpected keyword"):
        ConcurrencyPolicy.from_env({}, unknown_kwarg=1)
    with pytest.raises(ValueError, match="kv_pause_threshold"):
        ConcurrencyPolicy.from_env({"KV_PAUSE_THRESHOLD": "1.5"})
    with pytest.raises(ValueError, match="kv_resume_threshold"):
        ConcurrencyPolicy.from_env({}, kv_pause_threshold=0.5, kv_resume_threshold=0.8)

    snap = parse_vllm_metrics('vllm:kv_cache_usage_perc{engine="0",note="a\\\"b}c"} 0.42\nvllm:num_requests_waiting{e="0"} 3\n')
    assert snap is not None and snap.kv_cache_usage == pytest.approx(0.42) and snap.requests_waiting == 3
    for bad_prom in (f"{METRIC_KV_USAGE} -0.1\n{METRIC_WAITING} 0\n", f"{METRIC_KV_USAGE} 0.5\n{METRIC_KV_USAGE} NaN\n", f"{METRIC_KV_USAGE} 0.5\n{METRIC_WAITING} -1\n"):
        assert parse_vllm_metrics(bad_prom) is None

    async def _run_metrics() -> None:
        resp_queue = [
            httpx.Response(200, headers={"content-type": "text/plain"}, text=_prom_text(0.95, 1)),
            httpx.Response(200, headers={"content-type": "text/html"}, text="<html>err</html>"),
            httpx.Response(200, headers={"content-type": "text/plain"}, text=f"{METRIC_KV_USAGE} NaN\n"),
            httpx.Response(200, headers={"content-type": "text/plain"}, text="x" * (2 * 1024 * 1024 + 10)),
        ]
        now = 0.0
        ctrl = AdaptiveConcurrencyController("http://127.0.0.1:8123/v1", ConcurrencyPolicy(refresh_interval_s=1.0, min_concurrency=0), transport=httpx.MockTransport(lambda _r: resp_queue.pop(0)), clock_fn=lambda: now)
        await ctrl._maybe_refresh_metrics()
        assert ctrl.metrics_available is True and ctrl.paused is True
        for _ in range(3):
            now += 10.0
            await ctrl._maybe_refresh_metrics()
            assert ctrl.metrics_available is True and ctrl.paused is True
        await ctrl.aclose()

    run_async(_run_metrics())

    reg = _make_profile_registry("p", max_tokens=128)
    turn_idx = {"n": 0}

    def _finish_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/models"):
            return _models_response(16384, model_id="m")
        turn_idx["n"] += 1
        return _json_chat_response('```json\n{"wrong": 1}\n```') if turn_idx["n"] == 1 else _json_chat_response("", tool_calls=[_tool_call("f1", "finish", {"result": {"ok": True}})])

    async def _run_finish() -> WorkerResult:
        async with InferenceClient(ClientConfig(stream=False), registry=reg, transport=httpx.MockTransport(_finish_handler)) as cli:
            return await run_worker("http://mock-w1-fu.local/v1", tmp_path, "p", "go", json_schema={"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}, client=cli)

    res = run_async(_run_finish())
    assert res.status == "ok" and res.finish_unwrapped is False


def test_w3_worker_policy_codec_and_small_context_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # F3-01: WorkerPolicy.to_remote_dict / from_remote_dict codec.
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
    assert isinstance(all_floats.worker_timeout_s, float) and all_floats.worker_timeout_s == 30.0
    assert all_floats.client_config is not None
    assert all(isinstance(getattr(all_floats.client_config, f), float) for f in ("connect_timeout_s", "first_token_timeout_s", "stream_idle_timeout_s", "request_timeout_s", "retry_base_delay_s"))
    assert all(isinstance(getattr(all_floats.context_policy, f), float) for f in ("stage1_eff_ratio", "stage1_relief_ratio", "stage2_eff_ratio", "initial_bytes_per_token"))

    none_opts = WorkerPolicy.from_remote_dict({"worker_timeout_s": None, "compaction_preset": None, "client_config": None})
    assert none_opts.worker_timeout_s is None and none_opts.compaction_preset is None and none_opts.client_config is None
    for bad in ("not-a-dict", {"unknown_key": 1}, {"client_config": {"base_url": "http://x"}}, {"client_config": {"api_key": "sk-bad"}}, {"max_turns": True}, {"worker_timeout_s": True}, {"worker_timeout_s": math.nan}, {"worker_timeout_s": math.inf}, {"trajectory_flush_each_turn": 1}, {"context_policy": None}):
        with pytest.raises(ValueError):
            WorkerPolicy.from_remote_dict(bad)  # type: ignore[arg-type]

    # F3-06 T-v5-57: continuous monotonic cap.
    assert compute_watermarks(45055, 32768) == (8703, 9419)
    captured_caps: list[tuple[int, int, int]] = []
    captured_summary_overrides: list[dict[str, Any]] = []
    orig_compact = worker_mod.compact_messages_async

    async def _spy_compact(messages: Any, max_model_len: int, max_tokens: int, estimator: Any, policy: Any = None, **kwargs: Any) -> Any:
        captured_caps.append((max_model_len, max_tokens, kwargs["summary_output_reserve"]))
        return await orig_compact(messages, max_model_len, max_tokens, estimator, policy, **kwargs)

    monkeypatch.setattr(worker_mod, "compact_messages_async", _spy_compact)

    def _run_case(mml: int, preset_max: int, thinking: int | None = None) -> WorkerResult:
        reg = _make_profile_registry("p", max_tokens=preset_max, thinking_token_budget=thinking)

        def _handler(req: httpx.Request) -> httpx.Response:
            if req.url.path.endswith("/models"):
                return _models_response(mml, model_id="m")
            payload = json.loads(req.content.decode("utf-8"))
            if "tools" not in payload:
                captured_summary_overrides.append({"max_tokens": payload.get("max_tokens"), "thinking_token_budget": payload.get("thinking_token_budget")})
                return _json_chat_response("handoff")
            return _json_chat_response("done")

        async def _go() -> WorkerResult:
            async with InferenceClient(ClientConfig(stream=False), registry=reg, transport=httpx.MockTransport(_handler)) as cli:
                return await run_worker("http://mock-w3-cap.local/v1", tmp_path, "p", "hi", client=cli)

        return run_async(_go())

    with pytest.raises(WorkerExecutionError, match="reserve_safety_margin") as mml_exc:
        _run_case(2048, 8192)
    assert isinstance(mml_exc.value.__cause__, ValueError)

    for mml, pmax, th in ((131072, 65536, None), (16384, 8192, None), (16384, 10240, None), (45055, 32768, None), (45056, 32768, None), (8192, 8192, 4096)):
        _run_case(mml, pmax, th)
    assert captured_caps[0][:2] == (131072, 65536) and captured_caps[1][:2] == (16384, 8192) and captured_caps[2][:2] == (16384, 10240)
    assert compute_watermarks(*captured_caps[3][:2]) == (9138, 9890)
    assert compute_watermarks(*captured_caps[4][:2]) == (9139, 9891)
    assert captured_caps[5] == (8192, 4096, 4096)

    async def _force_summary(messages: Any, _mml: int, _mt: int, _est: Any, _pol: Any = None, **kwargs: Any) -> Any:
        await kwargs["summarizer"]([{"role": "user", "content": "summarize"}], kwargs["summary_output_reserve"])
        return CompactionResult(messages=messages, edited=False, stage=2, est_tokens_before=100, est_tokens_after=50, bytes_after=100)

    monkeypatch.setattr(worker_mod, "compact_messages_async", _force_summary)
    _run_case(8192, 8192, thinking=4096)
    assert captured_summary_overrides[-1] == {"max_tokens": 4096, "thinking_token_budget": 3584}


def test_concurrency_controller_bearer_transient_retry_and_singleton_update() -> None:
    reset_concurrency_controllers()
    assert ConcurrencyPolicy().metrics_timeout_s == pytest.approx(5.0)
    seen_auth: list[str | None] = []
    mode = {"state": "transient_err"}
    now = 0.0

    def handler(req: httpx.Request) -> httpx.Response:
        seen_auth.append(req.headers.get("authorization"))
        if mode["state"] == "transient_err":
            return httpx.Response(502, text="bad gateway")
        return httpx.Response(200, text=_prom_text(0.25, 0)) if mode["state"] == "ok" else httpx.Response(404)

    async def _run() -> None:
        nonlocal now
        ctrl = AdaptiveConcurrencyController("http://127.0.0.1:8777/v1", ConcurrencyPolicy(refresh_interval_s=1.0, min_concurrency=0), api_key="tok-secret", transport=httpx.MockTransport(handler), clock_fn=lambda: now)
        await ctrl._maybe_refresh_metrics()
        assert ctrl.metrics_available is None and seen_auth == ["Bearer tok-secret"]
        mode["state"], now = "ok", now + 6.0
        await ctrl._maybe_refresh_metrics()
        assert ctrl.metrics_available is True and ctrl.last_snapshot is not None and ctrl.last_snapshot.kv_cache_usage == pytest.approx(0.25)
        mode["state"], now = "404", now + 2.0
        await ctrl._maybe_refresh_metrics()
        assert ctrl.metrics_available is False
        await ctrl.aclose()

    run_async(_run())

    reset_concurrency_controllers()
    c1 = get_concurrency_controller("http://127.0.0.1:8778/v1")
    c2 = get_concurrency_controller("http://127.0.0.1:8778/v1", policy=ConcurrencyPolicy(kv_pause_threshold=0.88, kv_resume_threshold=0.82, waiting_kv_gate=0.75, max_admit_per_window=4), api_key="k2")
    assert c2 is c1 and c2.policy.kv_pause_threshold == pytest.approx(0.88) and c2.policy.max_admit_per_window == 4 and c2._api_key == "k2"
    reset_concurrency_controllers()


def test_instructions_sanitize_finish_closure_and_frozen_resume_prefix(tmp_path: Path) -> None:
    ws = tmp_path / "repo"
    ws.mkdir()
    (ws / "AGENTS.md").write_text("RULE_A " + ("x" * 40000), encoding="utf-8", newline="\n")
    (ws / "CLAUDE.md").write_text("RULE_CLAUDE", encoding="utf-8", newline="\n")
    (ws / "GEMINI.md").write_text("RULE_GEMINI", encoding="utf-8", newline="\n")

    loaded = load_workspace_instructions(ws)
    assert loaded.index("AGENTS.md") < loaded.index("CLAUDE.md") < loaded.index("GEMINI.md") and "truncated at 32768 bytes" in loaded

    dirty = [{"role": "system", "content": "sys"}, {"role": "assistant", "content": "", "tool_calls": [_tool_call("id1", "read_file", {}), _tool_call("id2", "grep", {}), _tool_call("id3", "glob", {})]}, {"role": "tool", "tool_call_id": "id1", "content": "ok1"}, {"role": "user", "content": "continue"}]
    assert [m["tool_call_id"] for m in sanitize_messages_for_resume(dirty) if m.get("role") == "tool"] == ["id1", "id2", "id3"]

    reg = _make_profile_registry("p-test", reasoning_effort=None, thinking_token_budget=1024, max_tokens=2048)
    seen_reqs: list[dict[str, Any]] = []
    traj_path = tmp_path / "t.jsonl"
    hook_events: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/models"):
            return _models_response(131072, model_id="mock")
        if req.url.path.endswith("/metrics"):
            return httpx.Response(404)
        seen_reqs.append(json.loads(req.content.decode("utf-8")))
        return _json_chat_response("", tool_calls=[_tool_call("f1", "finish", {"result": {"ok": True}}), _tool_call("t_after", "read_file", {"path": "AGENTS.md"})]) if len(seen_reqs) == 1 else _json_chat_response("follow-up-ok")

    async def _run() -> None:
        ctrl = AdaptiveConcurrencyController("http://127.0.0.1:8781/v1", transport=httpx.MockTransport(handler))
        async with InferenceClient(ClientConfig(base_url="http://127.0.0.1:8781/v1", stream=False), registry=reg, transport=httpx.MockTransport(handler)) as client:
            with TrajectoryWriter(traj_path) as writer:
                r1 = await run_worker("http://127.0.0.1:8781/v1", ws, "p-test", "initial", json_schema={"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}, client=client, controller=ctrl, trajectory_writer=writer, hooks=RuntimeHooks(on_event=hook_events.append, load_project_instructions=True))
            assert "RULE_A" in seen_reqs[0]["messages"][0]["content"]
            assert [m.get("tool_call_id") for m in r1.messages if m.get("role") == "tool"] == ["f1", "t_after"]
            (ws / "AGENTS.md").write_text("MUTATED_RULE", encoding="utf-8", newline="\n")
            r2 = await run_worker("http://127.0.0.1:8781/v1", ws, "p-test", "follow-up", client=client, controller=ctrl, hooks=RuntimeHooks(load_project_instructions=True), initial_messages=r1.messages)
            assert r2.text == "follow-up-ok" and seen_reqs[1]["messages"][0]["content"] == seen_reqs[0]["messages"][0]["content"] and "MUTATED_RULE" not in seen_reqs[1]["messages"][0]["content"]

    run_async(_run())
    assert all("messages" not in e for e in _read_jsonl(traj_path))
    assert any("messages" in ev for ev in hook_events)


def test_metrics_policy_overflow_and_streaming_reader(monkeypatch: pytest.MonkeyPatch) -> None:
    assert "fetched_at" not in MetricsSnapshot.__dataclass_fields__

    # SEAM-04: huge ints that overflow float() raise ValueError, not OverflowError.
    with pytest.raises(ValueError, match="refresh_interval_s"):
        ConcurrencyPolicy.from_dict({"refresh_interval_s": 10**400})
    with pytest.raises(ValueError, match="kv_pause_threshold"):
        ConcurrencyPolicy.from_dict({"kv_pause_threshold": 10**400})

    # S1:DEF-12: overflowing multi-series sums return None instead of OverflowError.
    overflow_waiting = (
        'vllm:num_requests_waiting{e="0"} 1e308\n'
        'vllm:num_requests_waiting{e="1"} 1e308\n'
    )
    assert parse_vllm_metrics(overflow_waiting) is None
    overflow_running = (
        'vllm:kv_cache_usage_perc{e="0"} 0.2\n'
        'vllm:num_requests_running{e="0"} 1e308\n'
        'vllm:num_requests_running{e="1"} 1e308\n'
    )
    assert parse_vllm_metrics(overflow_running) is None

    async def _run() -> None:
        # Streaming past >2 MiB of non-target metrics and >64 KiB non-target line,
        # plus trailing target metric line WITHOUT trailing newline (L3-SEAM-05).
        noise_block = ("other_metric{label=\"v\"} 1\n" * 64)
        huge_line = "ignored_big_line " + ("z" * (70 * 1024)) + "\n"
        payload_ok = (
            huge_line
            + (noise_block * 1800)  # >2.5 MiB
            + 'vllm:kv_cache_usage_perc{engine="0"} 0.65\n'
            + 'vllm:num_requests_waiting{engine="0"} 2'
        ).encode("utf-8")
        assert len(payload_ok) > 2 * 1024 * 1024

        now = 0.0
        ctrl = AdaptiveConcurrencyController(
            "http://127.0.0.1:8899/v1",
            ConcurrencyPolicy(refresh_interval_s=1.0, min_concurrency=0),
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(200, headers={"content-type": "text/plain"}, content=payload_ok)
            ),
            clock_fn=lambda: now,
        )
        status, snap = await ctrl._fetch_metrics()
        assert status == "ok" and snap is not None
        assert snap.kv_cache_usage == pytest.approx(0.65)
        assert snap.requests_waiting == 2
        await ctrl.aclose()

        # Oversized target line (>64 KiB) returns transient even before metrics_available=True.
        oversized_target = (f'{METRIC_KV_USAGE}{{"pad":"' + ("a" * (65 * 1024)) + '"} 0.5\n').encode("utf-8")
        ctrl2 = AdaptiveConcurrencyController(
            "http://127.0.0.1:8898/v1",
            ConcurrencyPolicy(refresh_interval_s=1.0, min_concurrency=0),
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(200, headers={"content-type": "text/plain"}, content=oversized_target)
            ),
        )
        status2, snap2 = await ctrl2._fetch_metrics()
        assert status2 == "transient" and snap2 is None
        await ctrl2.aclose()

        # Stream exceeding _MAX_METRICS_STREAM_BYTES returns transient when metrics_available=True.
        monkeypatch.setattr(worker_mod, "_MAX_METRICS_STREAM_BYTES", 1024)
        ctrl3 = AdaptiveConcurrencyController(
            "http://127.0.0.1:8897/v1",
            ConcurrencyPolicy(refresh_interval_s=1.0, min_concurrency=0),
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(200, headers={"content-type": "text/plain"}, content=b"x" * 2048)
            ),
        )
        ctrl3._metrics_available = True
        status3, snap3 = await ctrl3._fetch_metrics()
        assert status3 == "transient" and snap3 is None
        await ctrl3.aclose()

    run_async(_run())
