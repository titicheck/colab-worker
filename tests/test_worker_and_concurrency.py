"""Offline tests for colab_worker.core.worker and AdaptiveConcurrencyController."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from colab_worker.core import (
    METRIC_KV_USAGE,
    METRIC_RUNNING,
    METRIC_WAITING,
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
from colab_worker.core.tools import ToolRegistry, register_builtin_tools


def _make_registry(preset_name: str = "test-tier", *, echo_reasoning: bool = False) -> ProfileRegistry:
    reg = ProfileRegistry(auto_discover=False)
    extra = {"echo_reasoning": True} if echo_reasoning else {}
    reg.register_preset(
        PresetSpec(
            name=preset_name,
            reasoning_effort="low",
            thinking_token_budget=2048,
            max_tokens=4096,
            extra_body=extra,
        )
    )
    return reg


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
    body = {
        "id": "cmpl-test",
        "object": "chat.completion",
        "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if tool_calls else "stop"}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
        },
    }
    return httpx.Response(200, json=body, headers={"content-type": "application/json"})


def _models_response(max_model_len: int = 262144) -> httpx.Response:
    return httpx.Response(
        200,
        json={"object": "list", "data": [{"id": "mock-model", "max_model_len": max_model_len}]},
        headers={"content-type": "application/json"},
    )


def _tool_call(call_id: str, name: str, args: dict[str, Any] | str) -> dict[str, Any]:
    arg_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arg_str},
    }


def _prom_text(kv: float, waiting: int, running: int = 1) -> str:
    return (
        "# HELP vllm:kv_cache_usage_perc KV-cache usage.\n"
        "# TYPE vllm:kv_cache_usage_perc gauge\n"
        f'{METRIC_KV_USAGE}{{engine="0",model_name="mock"}} {kv}\n'
        f'{METRIC_WAITING}{{engine="0",model_name="mock"}} {waiting}\n'
        f'{METRIC_RUNNING}{{engine="0",model_name="mock"}} {running}\n'
    )


# ---------------------------------------------------------------------------
# Multi-turn worker loop, finish unwrapping, echo_reasoning, Trajectory JSONL
# ---------------------------------------------------------------------------


def test_run_worker_multiturn_read_file_and_finish_unwrap(tmp_path: Path) -> None:
    reset_concurrency_controllers()
    sample = tmp_path / "notes.txt"
    sample.write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
    traj_path = tmp_path / "traj.jsonl"

    seen_requests: list[dict[str, Any]] = []
    step = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal step
        if request.url.path == "/v1/models":
            return _models_response()
        if request.url.path == "/metrics":
            return httpx.Response(404)
        payload = json.loads(request.content.decode("utf-8"))
        seen_requests.append(payload)
        step += 1
        if step == 1:
            return _json_chat_response(
                reasoning="Checking notes.txt first.",
                tool_calls=[_tool_call("c1", "read_file", {"Path": "notes.txt", "StartLine": "2", "EndLine": "2"})],
            )
        # Verify stringified JSON inside finish(result=...) is unwrapped & coerced.
        return _json_chat_response(
            tool_calls=[
                _tool_call(
                    "c2",
                    "finish",
                    {"result": json.dumps({"line": "beta", "count": "1"})},
                )
            ],
        )

    schema = {
        "type": "object",
        "properties": {
            "line": {"type": "string"},
            "count": {"type": "integer"},
        },
        "required": ["line", "count"],
        "additionalProperties": False,
    }

    async def _run() -> Any:
        reg = _make_registry(echo_reasoning=True)
        tool_reg = ToolRegistry(permission_mode="read_only")
        register_builtin_tools(tool_reg, [tmp_path])
        ctrl = AdaptiveConcurrencyController(
            "http://127.0.0.1:8000/v1",
            transport=httpx.MockTransport(handler),
        )
        async with InferenceClient(
            ClientConfig(base_url="http://127.0.0.1:8000/v1", stream=False),
            registry=reg,
            transport=httpx.MockTransport(handler),
        ) as client:
            with TrajectoryWriter(traj_path) as writer:
                res = await run_worker(
                    "http://127.0.0.1:8000/v1",
                    tmp_path,
                    "test-tier",
                    "Read line 2 of notes.txt and finish.",
                    json_schema=schema,
                    registry=tool_reg,
                    role="reader",
                    operator="op-read",
                    client=client,
                    controller=ctrl,
                    trajectory_writer=writer,
                )
        # Virtual finish tool must never mutate the caller's ToolRegistry.
        assert "finish" not in tool_reg.active_tool_names()
        return res

    result = asyncio.run(_run())
    assert result.status == "ok"
    assert result.result == {"line": "beta", "count": 1}
    assert result.finish_unwrapped is True
    assert result.loop_detected is False
    # read_file coerced Path/StartLine/EndLine (3) + finish unwrapped & coerced count (2)
    assert result.summary.arg_norm_count >= 5
    assert len(result.turns) == 2

    # Turn 2 must have received the real file content and preserved reasoning.
    second_msgs = seen_requests[1]["messages"]
    assert any(m.get("role") == "tool" and "2: beta" in m.get("content", "") for m in second_msgs)
    assert any(
        m.get("role") == "assistant" and m.get("reasoning") == "Checking notes.txt first."
        for m in second_msgs
    )

    # Verify virtual finish tool was included in outgoing request tools.
    sent_tool_names = [t["function"]["name"] for t in seen_requests[0]["tools"]]
    assert "finish" in sent_tool_names

    # Verify Trajectory JSONL recorded on disk with strict LF.
    raw_bytes = traj_path.read_bytes()
    assert b"\r" not in raw_bytes
    events = [json.loads(line) for line in raw_bytes.decode("utf-8").splitlines() if line.strip()]
    assert [e["event"] for e in events] == ["turn", "turn", "worker_end"]
    assert events[-1]["status"] == "ok"
    assert events[-1]["finish_unwrapped"] is True


def test_run_worker_schema_retry_succeeds_then_exhaustion_aborts(tmp_path: Path) -> None:
    reset_concurrency_controllers()
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "integer"}},
        "required": ["answer"],
        "additionalProperties": False,
    }

    # Case A: fails 2 times, succeeds on attempt 3.
    attempt = 0

    def handler_recover(request: httpx.Request) -> httpx.Response:
        nonlocal attempt
        if request.url.path == "/v1/models":
            return _models_response()
        if request.url.path == "/metrics":
            return httpx.Response(404)
        attempt += 1
        if attempt < 3:
            return _json_chat_response(tool_calls=[_tool_call(f"f{attempt}", "finish", {"result": {"answer": "oops"}})])
        return _json_chat_response(tool_calls=[_tool_call("f3", "finish", {"result": {"answer": 42}})])

    async def _run_recover() -> Any:
        ctrl = AdaptiveConcurrencyController("http://127.0.0.1:8001/v1", transport=httpx.MockTransport(handler_recover))
        async with InferenceClient(
            ClientConfig(base_url="http://127.0.0.1:8001/v1", stream=False),
            registry=_make_registry(),
            transport=httpx.MockTransport(handler_recover),
        ) as client:
            return await run_worker(
                "http://127.0.0.1:8001/v1",
                tmp_path,
                "test-tier",
                "Give integer answer.",
                json_schema=schema,
                policy=WorkerPolicy(schema_max_retries=5),
                client=client,
                controller=ctrl,
            )

    res = asyncio.run(_run_recover())
    assert res.result == {"answer": 42}
    assert res.summary.schema_retries == 2

    # Case B: always invalid -> aborts when schema_retries > schema_max_retries.
    traj_path = tmp_path / "retry_fail.jsonl"

    def handler_fail(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return _models_response()
        if request.url.path == "/metrics":
            return httpx.Response(404)
        return _json_chat_response(tool_calls=[_tool_call("bad", "finish", {"result": {"wrong": True}})])

    async def _run_fail() -> None:
        ctrl = AdaptiveConcurrencyController("http://127.0.0.1:8002/v1", transport=httpx.MockTransport(handler_fail))
        async with InferenceClient(
            ClientConfig(base_url="http://127.0.0.1:8002/v1", stream=False),
            registry=_make_registry(),
            transport=httpx.MockTransport(handler_fail),
        ) as client:
            with TrajectoryWriter(traj_path) as writer:
                await run_worker(
                    "http://127.0.0.1:8002/v1",
                    tmp_path,
                    "test-tier",
                    "Always fail schema.",
                    json_schema=schema,
                    policy=WorkerPolicy(schema_max_retries=2),
                    client=client,
                    controller=ctrl,
                    trajectory_writer=writer,
                )

    with pytest.raises(WorkerExecutionError) as exc_info:
        asyncio.run(_run_fail())
    assert exc_info.value.error_kind == "schema_retries_exceeded"
    assert exc_info.value.summary.schema_retries == 3

    events = [json.loads(line) for line in traj_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert events[-1]["event"] == "worker_end"
    assert events[-1]["status"] == "error"
    assert events[-1]["error_kind"] == "schema_retries_exceeded"


# ---------------------------------------------------------------------------
# Turn budget notice & sliding-window loop guard (2-step oscillation)
# ---------------------------------------------------------------------------


def test_turn_budget_notice_injected_in_window(tmp_path: Path) -> None:
    reset_concurrency_controllers()
    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")

    # Verify default policy values match Ticket 04.
    default_pol = WorkerPolicy()
    assert default_pol.max_turns == 120
    assert default_pol.turn_budget_notice_window == 10
    assert default_pol.request_timeout_s == 1800.0
    assert default_pol.worker_timeout_s is None
    assert default_pol.schema_max_retries == 5
    assert default_pol.loop_window == 8
    assert default_pol.loop_warn_count == 3
    assert default_pol.loop_abort_count == 4

    seen_messages: list[list[dict[str, Any]]] = []
    turn = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal turn
        if request.url.path == "/v1/models":
            return _models_response()
        if request.url.path == "/metrics":
            return httpx.Response(404)
        payload = json.loads(request.content.decode("utf-8"))
        seen_messages.append(payload["messages"])
        turn += 1
        if turn < 4:
            return _json_chat_response(
                tool_calls=[_tool_call(f"t{turn}", "read_file", {"path": "a.txt", "start_line": turn, "end_line": turn})]
            )
        return _json_chat_response(content="done")

    async def _run() -> Any:
        ctrl = AdaptiveConcurrencyController("http://127.0.0.1:8003/v1", transport=httpx.MockTransport(handler))
        async with InferenceClient(
            ClientConfig(base_url="http://127.0.0.1:8003/v1", stream=False),
            registry=_make_registry(),
            transport=httpx.MockTransport(handler),
        ) as client:
            return await run_worker(
                "http://127.0.0.1:8003/v1",
                tmp_path,
                "test-tier",
                "Keep reading.",
                policy=WorkerPolicy(max_turns=4, turn_budget_notice_window=2),
                client=client,
                controller=ctrl,
            )

    res = asyncio.run(_run())
    assert res.status == "ok"
    assert res.result == "done"

    # After turn 1 (remaining=3 > 2): no notice yet in turn 2 request.
    assert not any("[TURN_BUDGET_NOTICE]" in m.get("content", "") for m in seen_messages[1])
    # After turn 2 (remaining=2 <= 2): notice present in turn 3 request.
    assert any("[TURN_BUDGET_NOTICE] 2 turn(s) remaining" in m.get("content", "") for m in seen_messages[2])
    # After turn 3 (remaining=1 <= 2): notice present in turn 4 request.
    assert any("[TURN_BUDGET_NOTICE] 1 turn(s) remaining" in m.get("content", "") for m in seen_messages[3])


def test_sliding_window_loop_guard_catches_two_step_oscillation(tmp_path: Path) -> None:
    reset_concurrency_controllers()
    (tmp_path / "a.txt").write_text("file A", encoding="utf-8")
    (tmp_path / "b.txt").write_text("file B", encoding="utf-8")
    traj_path = tmp_path / "loop.jsonl"

    seen_messages: list[list[dict[str, Any]]] = []
    sequence = ["a.txt", "b.txt", "a.txt", "b.txt", "a.txt", "b.txt", "a.txt"]
    idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        if request.url.path == "/v1/models":
            return _models_response()
        if request.url.path == "/metrics":
            return httpx.Response(404)
        payload = json.loads(request.content.decode("utf-8"))
        seen_messages.append(payload["messages"])
        target = sequence[idx]
        idx += 1
        return _json_chat_response(tool_calls=[_tool_call(f"tc{idx}", "read_file", {"path": target})])

    async def _run() -> None:
        ctrl = AdaptiveConcurrencyController("http://127.0.0.1:8004/v1", transport=httpx.MockTransport(handler))
        async with InferenceClient(
            ClientConfig(base_url="http://127.0.0.1:8004/v1", stream=False),
            registry=_make_registry(),
            transport=httpx.MockTransport(handler),
        ) as client:
            with TrajectoryWriter(traj_path) as writer:
                await run_worker(
                    "http://127.0.0.1:8004/v1",
                    tmp_path,
                    "test-tier",
                    "Oscillate.",
                    policy=WorkerPolicy(loop_window=8, loop_warn_count=3, loop_abort_count=4),
                    client=client,
                    controller=ctrl,
                    trajectory_writer=writer,
                )

    with pytest.raises(WorkerLoopError) as exc_info:
        asyncio.run(_run())
    assert exc_info.value.error_kind == "loop_abort"
    assert exc_info.value.loop_detected is True
    assert idx == 7  # A, B, A, B, A(warn), B(warn), A(abort)

    # Before call 6 (idx=5 done): tool output from 3rd A must include [LOOP_WARNING].
    assert any("[LOOP_WARNING]" in m.get("content", "") for m in seen_messages[5])

    events = [json.loads(line) for line in traj_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert events[-1]["event"] == "worker_end"
    assert events[-1]["loop_detected"] is True
    assert events[-1]["error_kind"] == "loop_abort"


# ---------------------------------------------------------------------------
# Split timeouts
# ---------------------------------------------------------------------------


def test_split_timeouts_request_propagation_and_worker_timeout(tmp_path: Path) -> None:
    reset_concurrency_controllers()
    pol = WorkerPolicy(request_timeout_s=600.0, worker_timeout_s=None)
    cfg = pol.resolved_client_config("http://127.0.0.1:8005/v1")
    assert cfg.request_timeout_s == 600.0
    assert pol.worker_timeout_s is None

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return _models_response()
        if request.url.path == "/metrics":
            return httpx.Response(404)
        await asyncio.sleep(0.2)
        return _json_chat_response(content="too late")

    async def _run_timeout() -> None:
        ctrl = AdaptiveConcurrencyController("http://127.0.0.1:8005/v1", transport=httpx.MockTransport(handler))
        async with InferenceClient(
            ClientConfig(base_url="http://127.0.0.1:8005/v1", stream=False),
            registry=_make_registry(),
            transport=httpx.MockTransport(handler),
        ) as client:
            await run_worker(
                "http://127.0.0.1:8005/v1",
                tmp_path,
                "test-tier",
                "Slow request.",
                policy=WorkerPolicy(worker_timeout_s=0.05),
                client=client,
                controller=ctrl,
            )

    with pytest.raises(WorkerExecutionError) as exc_info:
        asyncio.run(_run_timeout())
    assert exc_info.value.error_kind == "worker_timeout"


# ---------------------------------------------------------------------------
# AdaptiveConcurrencyController: parsing, hysteresis, waiting gate,
# staggered admission, singleton sharing, and 429 AIMD fallback
# ---------------------------------------------------------------------------


def test_parse_vllm_metrics_and_origin_normalization() -> None:
    snap = parse_vllm_metrics(_prom_text(0.73, 2, running=4))
    assert snap is not None
    assert snap.kv_cache_usage == pytest.approx(0.73)
    assert snap.requests_waiting == 2
    assert snap.requests_running == 4

    assert parse_vllm_metrics("# HELP foo bar\nother_metric 1.0\n") is None
    assert parse_vllm_metrics(f"{METRIC_KV_USAGE} NaN\n") is None

    assert normalize_backend_origin("http://127.0.0.1:8000/v1") == "http://127.0.0.1:8000"
    assert normalize_backend_origin("http://127.0.0.1:8000/v1/") == "http://127.0.0.1:8000"
    assert normalize_backend_origin("HTTP://LOCALHOST:8000/") == "http://localhost:8000"
    assert normalize_backend_origin("http://host/proxy/v1") == "http://host/proxy"

    reset_concurrency_controllers()
    c1 = get_concurrency_controller("http://127.0.0.1:8000/v1")
    c2 = get_concurrency_controller("http://127.0.0.1:8000")
    c3 = get_concurrency_controller("http://127.0.0.1:9000/v1")
    assert c1 is c2
    assert c1 is not c3
    assert c1.metrics_url == "http://127.0.0.1:8000/metrics"
    reset_concurrency_controllers()


def test_concurrency_hysteresis_and_waiting_gate() -> None:
    now = 0.0
    state = {"kv": 0.82, "waiting": 0}
    sleeps: list[float] = []

    def clock() -> float:
        return now

    async def fake_sleep(dt: float) -> None:
        nonlocal now
        sleeps.append(dt)
        now += dt
        await asyncio.sleep(0)

    def metrics_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/metrics"
        return httpx.Response(200, text=_prom_text(state["kv"], state["waiting"]))

    async def _run() -> None:
        nonlocal now
        ctrl = AdaptiveConcurrencyController(
            "http://127.0.0.1:8100/v1",
            ConcurrencyPolicy(
                refresh_interval_s=1.0,
                kv_pause_threshold=0.80,
                kv_resume_threshold=0.75,
                waiting_kv_gate=0.65,
                max_admit_per_window=2,
                min_concurrency=1,
            ),
            transport=httpx.MockTransport(metrics_handler),
            sleep_fn=fake_sleep,
            clock_fn=clock,
        )

        # min_concurrency=1 lets the 1st request run even at kv=0.82.
        await ctrl.acquire()
        assert ctrl.in_flight == 1

        # 2nd request polls kv=0.82 -> pauses; sleep 1 -> kv=0.77 -> STILL paused (hysteresis);
        # sleep 2 -> kv=0.74 -> resumes!
        async def _transition() -> None:
            while len(sleeps) < 1:
                await asyncio.sleep(0)
            state["kv"] = 0.77
            while len(sleeps) < 2:
                await asyncio.sleep(0)
            assert ctrl.paused is True
            state["kv"] = 0.74

        task = asyncio.create_task(_transition())
        await ctrl.acquire()
        await task
        assert ctrl.paused is False
        assert ctrl.in_flight == 2
        assert len(sleeps) >= 2

        # Low-KV waiting gate: waiting=2 at kv=0.45 must NOT pause.
        state["kv"] = 0.45
        state["waiting"] = 2
        now += 2.0
        await ctrl.acquire()
        assert ctrl.paused is False
        assert ctrl.in_flight == 3

        # High-KV waiting gate: waiting=1 at kv=0.70 MUST pause until waiting drops to 0.
        state["kv"] = 0.70
        state["waiting"] = 1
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
        assert ctrl.paused is False
        assert ctrl.in_flight == 4

        for _ in range(4):
            await ctrl.release()
        assert ctrl.in_flight == 0

    asyncio.run(_run())


def test_concurrency_staggered_admission_caps_per_window() -> None:
    now = 0.0
    sleeps: list[float] = []

    def clock() -> float:
        return now

    async def fake_sleep(dt: float) -> None:
        nonlocal now
        sleeps.append(dt)
        now += dt
        await asyncio.sleep(0)

    def metrics_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=_prom_text(0.10, 0))

    async def _run() -> None:
        ctrl = AdaptiveConcurrencyController(
            "http://127.0.0.1:8101/v1",
            ConcurrencyPolicy(
                refresh_interval_s=1.0,
                max_admit_per_window=2,
                min_concurrency=1,
                max_concurrency=16,
            ),
            transport=httpx.MockTransport(metrics_handler),
            sleep_fn=fake_sleep,
            clock_fn=clock,
        )
        # First 2 admitted immediately within t=0 window.
        await ctrl.acquire()
        await ctrl.acquire()
        assert sleeps == []
        assert ctrl.in_flight == 2

        # 3rd must wait until the 1.0s window expires.
        await ctrl.acquire()
        assert len(sleeps) == 1
        assert sleeps[0] == pytest.approx(1.0)
        assert ctrl.in_flight == 3

        # Clean up slots including exception safety via slot().
        with pytest.raises(RuntimeError):
            async with ctrl.slot():
                assert ctrl.in_flight == 4
                raise RuntimeError("boom")
        assert ctrl.in_flight == 3

    asyncio.run(_run())


def test_concurrency_missing_metrics_fallback_and_429_aimd(tmp_path: Path) -> None:
    now = 0.0

    def metrics_404(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404)

    async def _run_aimd() -> None:
        ctrl = AdaptiveConcurrencyController(
            "http://127.0.0.1:8102/v1",
            ConcurrencyPolicy(
                max_concurrency=8,
                min_concurrency=1,
                aimd_wins_per_increment=8,
                aimd_backoff_base_s=2.0,
                aimd_backoff_max_s=30.0,
            ),
            transport=httpx.MockTransport(metrics_404),
            clock_fn=lambda: now,
        )
        # Trigger probe -> falls back cleanly to AIMD mode.
        await ctrl.acquire()
        await ctrl.acquire()
        assert ctrl.metrics_available is False
        assert ctrl.aimd_limit == 8

        # Multiplicative decrease: 8 -> 4 -> 2 -> 1 -> 1 with capped exponential backoff.
        assert ctrl.report_rate_limit() == pytest.approx(2.0)
        assert ctrl.aimd_limit == 4
        assert ctrl.report_rate_limit() == pytest.approx(4.0)
        assert ctrl.aimd_limit == 2
        assert ctrl.report_rate_limit() == pytest.approx(8.0)
        assert ctrl.aimd_limit == 1
        assert ctrl.report_rate_limit() == pytest.approx(16.0)
        assert ctrl.aimd_limit == 1
        assert ctrl.report_rate_limit() == pytest.approx(30.0)
        assert ctrl.aimd_limit == 1

        # 8 consecutive successes increment limit by +1.
        for i in range(7):
            assert ctrl.report_success() == 1, f"premature increment at win {i + 1}"
        assert ctrl.report_success() == 2

        await ctrl.release()
        await ctrl.release()

    asyncio.run(_run_aimd())

    # Verify run_worker reports HTTP 429 to controller when InferenceClient raises 429.
    def handler_429(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return _models_response()
        if request.url.path == "/metrics":
            return httpx.Response(404)
        return httpx.Response(429, text="rate limited")

    async def _run_worker_429() -> AdaptiveConcurrencyController:
        ctrl = AdaptiveConcurrencyController(
            "http://127.0.0.1:8103/v1",
            ConcurrencyPolicy(max_concurrency=8, min_concurrency=1),
            transport=httpx.MockTransport(handler_429),
        )
        async with InferenceClient(
            ClientConfig(base_url="http://127.0.0.1:8103/v1", stream=False, transport_max_retries=0),
            registry=_make_registry(),
            transport=httpx.MockTransport(handler_429),
        ) as client:
            with pytest.raises(WorkerExecutionError) as exc_info:
                await run_worker(
                    "http://127.0.0.1:8103/v1",
                    tmp_path,
                    "test-tier",
                    "Trigger 429.",
                    client=client,
                    controller=ctrl,
                )
            assert exc_info.value.error_kind == "client_error"
        return ctrl

    ctrl_after = asyncio.run(_run_worker_429())
    assert ctrl_after.aimd_limit == 4


def test_worker_policy_unified_defaults_and_concurrency_env_loader(tmp_path: Path) -> None:
    import ast

    pol = WorkerPolicy()
    cfg = pol.resolved_client_config("http://127.0.0.1:8199/v1")
    assert cfg.connect_timeout_s == 15.0
    assert cfg.first_token_timeout_s == 600.0
    assert cfg.stream_idle_timeout_s == 600.0
    assert cfg.request_timeout_s == 1800.0

    c_pol = ConcurrencyPolicy()
    assert c_pol.max_concurrency == 64
    assert c_pol.kv_pause_threshold == pytest.approx(0.80)
    assert c_pol.kv_resume_threshold == pytest.approx(0.75)
    assert c_pol.waiting_kv_gate == pytest.approx(0.65)
    assert c_pol.max_admit_per_window == 2

    loaded = ConcurrencyPolicy.from_env(
        {
            "KV_PAUSE_THRESHOLD": "0.88",
            "KV_RESUME_THRESHOLD": "0.82",
            "WAITING_KV_GATE": "0.75",
            "MAX_ADMIT_PER_WINDOW": "4",
        }
    )
    assert loaded.kv_pause_threshold == pytest.approx(0.88)
    assert loaded.kv_resume_threshold == pytest.approx(0.82)
    assert loaded.waiting_kv_gate == pytest.approx(0.75)
    assert loaded.max_admit_per_window == 4
    assert loaded.max_concurrency == 64

    partial = ConcurrencyPolicy.from_env({"KV_PAUSE_THRESHOLD": "0.86", "MAX_ADMIT_PER_WINDOW": "  "})
    assert partial.kv_pause_threshold == pytest.approx(0.86)
    assert partial.kv_resume_threshold == pytest.approx(0.75)
    assert partial.waiting_kv_gate == pytest.approx(0.65)
    assert partial.max_admit_per_window == 2

    with pytest.raises(ValueError, match="KV_PAUSE_THRESHOLD"):
        ConcurrencyPolicy.from_env({"KV_PAUSE_THRESHOLD": "not-a-float"})
    with pytest.raises(ValueError, match="MAX_ADMIT_PER_WINDOW"):
        ConcurrencyPolicy.from_env({"MAX_ADMIT_PER_WINDOW": "3.5"})

    env_file = tmp_path / "gpu.env"
    env_file.write_text(
        "# test gpu profile\n"
        "KV_PAUSE_THRESHOLD=0.88  # pause\n"
        "KV_RESUME_THRESHOLD='0.82'\n"
        'WAITING_KV_GATE="0.75"\n'
        "MAX_ADMIT_PER_WINDOW=4\n",
        encoding="utf-8",
    )
    from_file = ConcurrencyPolicy.from_env_file(env_file)
    assert from_file.kv_pause_threshold == pytest.approx(0.88)
    assert from_file.kv_resume_threshold == pytest.approx(0.82)
    assert from_file.waiting_kv_gate == pytest.approx(0.75)
    assert from_file.max_admit_per_window == 4

    # Enforce ADR-0001 unidirectional layering: core/worker.py must not import interfaces/.
    worker_src = Path(__file__).resolve().parents[1] / "src" / "colab_worker" / "core" / "worker.py"
    text = worker_src.read_text(encoding="utf-8")
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("colab_worker.interfaces")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("colab_worker.interfaces")


def test_run_worker_stage2_llm_compaction_override_and_trajectory(tmp_path: Path) -> None:
    from colab_worker.core.context import ContextPolicy

    # Layer-2 model-agnostic check: zero hardcoded Qwen4 private fields in core/worker.py.
    worker_src = (Path(__file__).resolve().parents[1] / "src" / "colab_worker" / "core" / "worker.py").read_text(
        encoding="utf-8"
    )
    assert "reasoning_effort" not in worker_src
    assert "preserve_thinking" not in worker_src

    big_file = tmp_path / "big.txt"
    big_file.write_text("Z" * 18000, encoding="utf-8", newline="\n")

    handoff_text = (
        "## Goal & Constraints\nRead big.txt.\n"
        "## Verified Facts & Evidence (file:line)\nbig.txt read.\n"
        "## Eliminated Branches / Checked & Clean\nNone.\n"
        "## Open Clues & Anomalies\nNone.\n"
        "## Immediate Next Steps\nConclude."
    )

    def _run_case(
        case_name: str,
        reg: ProfileRegistry,
        policy_compaction_preset: str | None,
        port: int,
    ) -> tuple[Any, list[dict[str, Any]], list[dict[str, Any]]]:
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
                return _json_chat_response(
                    content=handoff_text,
                    prompt_tokens=2000,
                    completion_tokens=60,
                    reasoning_tokens=0,
                )

            step += 1
            if step <= 3:
                return _json_chat_response(
                    tool_calls=[_tool_call(f"c{step}", "read_file", {"path": "big.txt"})],
                    prompt_tokens=1000 * step,
                    completion_tokens=20,
                    reasoning_tokens=5,
                )
            return _json_chat_response(
                content="compaction_ok",
                prompt_tokens=2500,
                completion_tokens=15,
                reasoning_tokens=5,
            )

        async def _go() -> Any:
            base_url = f"http://127.0.0.1:{port}/v1"
            ctrl = AdaptiveConcurrencyController(base_url, transport=httpx.MockTransport(handler))
            ctx_pol = ContextPolicy(
                stage1_eff_ratio=0.30,
                stage2_eff_ratio=0.35,
                keep_recent_turns=1,
                stage2_keep_recent_turns=1,
                initial_bytes_per_token=1.0,
            )
            async with InferenceClient(
                ClientConfig(base_url=base_url, stream=False),
                registry=reg,
                transport=httpx.MockTransport(handler),
            ) as client:
                with TrajectoryWriter(traj_path) as writer:
                    return await run_worker(
                        base_url,
                        tmp_path,
                        "sample-main",
                        "Read big.txt three times then finish.",
                        policy=WorkerPolicy(
                            context_policy=ctx_pol,
                            compaction_preset=policy_compaction_preset,
                        ),
                        client=client,
                        controller=ctrl,
                        trajectory_writer=writer,
                    )

        res = asyncio.run(_go())
        events = [json.loads(line) for line in traj_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        return res, chat_requests, events

    # Case 1: Default path dispatches via L1A declared compaction_preset (non-Qwen4 custom fields).
    reg_declared = ProfileRegistry(auto_discover=False)
    reg_declared.register_preset(
        PresetSpec(
            name="sample-fast",
            thinking_token_budget=None,
            max_tokens=4096,
            temperature=0.25,
            extra_body={"vendor_mode": "compact-fast"},
        )
    )
    reg_declared.register_preset(
        PresetSpec(
            name="sample-low",
            thinking_token_budget=2048,
            max_tokens=4096,
            temperature=0.6,
            extra_body={"vendor_mode": "compact-low"},
        )
    )
    reg_declared.register_preset(
        PresetSpec(
            name="sample-main",
            thinking_token_budget=4096,
            max_tokens=8192,
            temperature=1.0,
            extra_body={"vendor_mode": "main"},
        ),
        compaction_preset="sample-fast",
    )

    res1, reqs1, events1 = _run_case("declared", reg_declared, None, 8120)
    assert res1.status == "ok" and res1.result == "compaction_ok"
    sreq1 = [r for r in reqs1 if "tools" not in r][0]
    assert sreq1["vendor_mode"] == "compact-fast"
    assert sreq1["temperature"] == pytest.approx(0.25)
    assert "thinking_token_budget" not in sreq1
    assert sreq1["max_tokens"] >= 8192
    assert any(
        e["event"] == "turn"
        and e["context_compaction_stage"] == 2
        and e["context_summarized"] is True
        and e["context_summary_fallback"] is False
        and e["context_summary_preset"] == "sample-fast"
        for e in events1
    )

    # Case 2: Explicit WorkerPolicy(compaction_preset="sample-low") overrides and preserves thinking budget.
    res2, reqs2, events2 = _run_case("override_low", reg_declared, "sample-low", 8121)
    assert res2.status == "ok"
    sreq2 = [r for r in reqs2 if "tools" not in r][0]
    assert sreq2["vendor_mode"] == "compact-low"
    assert sreq2["temperature"] == pytest.approx(0.6)
    assert sreq2["thinking_token_budget"] == 2048
    # Clamped by max_model_len=16000 minus prompt tokens, or >= 2048 + 8192 when unclamped.
    assert sreq2["max_tokens"] >= sreq2["thinking_token_budget"] + 512
    assert any(
        e["event"] == "turn"
        and e["context_compaction_stage"] == 2
        and e["context_summary_preset"] == "sample-low"
        for e in events2
    )

    # Case 3: Bare registry with no compaction_preset falls back to current preset + max_tokens=8192.
    reg_bare = ProfileRegistry(auto_discover=False)
    reg_bare.register_preset(
        PresetSpec(
            name="sample-main",
            thinking_token_budget=2048,
            max_tokens=16384,
            temperature=0.9,
            extra_body={"vendor_mode": "bare-main"},
        )
    )
    res3, reqs3, events3 = _run_case("bare_fallback", reg_bare, None, 8122)
    assert res3.status == "ok"
    sreq3 = [r for r in reqs3 if "tools" not in r][0]
    assert sreq3["vendor_mode"] == "bare-main"
    assert sreq3["max_tokens"] <= 8192
    assert any(
        e["event"] == "turn"
        and e["context_compaction_stage"] == 2
        and e["context_summary_preset"] == "sample-main"
        for e in events3
    )


def test_run_worker_compaction_preset_fail_fast_and_thinking_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import colab_worker.core.worker as worker_mod
    from colab_worker.core.context import ContextPolicy

    # 1. Fail-fast KeyError on unknown explicit WorkerPolicy.compaction_preset (Turn 0, zero chat calls).
    reset_concurrency_controllers()
    reg_ff = _make_registry("sample-main")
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
        async with InferenceClient(
            ClientConfig(base_url=base_url, stream=False),
            registry=reg_ff,
            transport=httpx.MockTransport(ff_handler),
        ) as client:
            await run_worker(
                base_url,
                tmp_path,
                "sample-main",
                "hi",
                policy=WorkerPolicy(compaction_preset="nonexistent-tier"),
                client=client,
                controller=ctrl,
            )

    with pytest.raises(WorkerExecutionError, match="nonexistent-tier") as exc_info:
        asyncio.run(_run_ff())
    assert isinstance(exc_info.value.__cause__, KeyError)
    assert chat_called is False

    # 2. stage2_summary_thinking_cap=4096 caps qwen4-low's 24576 thinking budget to 4096 + max_tokens=12288
    #    and passes exact summary_output_reserve=12288 into compact_messages_async.
    reset_concurrency_controllers()
    captured_reserves: list[int | None] = []
    real_compact = worker_mod.compact_messages_async

    async def spy_compact(*args: Any, **kwargs: Any) -> Any:
        captured_reserves.append(kwargs.get("summary_output_reserve"))
        return await real_compact(*args, **kwargs)

    monkeypatch.setattr(worker_mod, "compact_messages_async", spy_compact)

    big_file = tmp_path / "huge.txt"
    big_file.write_text("M" * 18000, encoding="utf-8", newline="\n")

    reg_cap = ProfileRegistry(auto_discover=False)
    reg_cap.register_preset(
        PresetSpec(
            name="cap-low",
            thinking_token_budget=24576,
            max_tokens=40960,
            temperature=1.0,
        )
    )
    reg_cap.register_preset(
        PresetSpec(
            name="cap-main",
            thinking_token_budget=32768,
            max_tokens=49152,
            temperature=1.0,
        ),
        compaction_preset="cap-low",
    )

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
        if step <= 3:
            return _json_chat_response(
                tool_calls=[_tool_call(f"h{step}", "read_file", {"path": "huge.txt"})],
                prompt_tokens=1000 * step,
            )
        return _json_chat_response(content="done_capped", prompt_tokens=2000)

    async def _run_cap() -> Any:
        base_url = "http://127.0.0.1:8131/v1"
        ctrl = AdaptiveConcurrencyController(base_url, transport=httpx.MockTransport(cap_handler))
        ctx_pol = ContextPolicy(
            stage1_eff_ratio=0.05,
            stage1_relief_ratio=0.04,
            stage2_eff_ratio=0.06,
            keep_recent_turns=1,
            stage2_keep_recent_turns=1,
            initial_bytes_per_token=1.0,
        )
        async with InferenceClient(
            ClientConfig(base_url=base_url, stream=False),
            registry=reg_cap,
            transport=httpx.MockTransport(cap_handler),
        ) as client:
            return await run_worker(
                base_url,
                tmp_path,
                "cap-main",
                "Read huge.txt three times.",
                policy=WorkerPolicy(context_policy=ctx_pol),
                client=client,
                controller=ctrl,
            )

    res_cap = asyncio.run(_run_cap())
    assert res_cap.status == "ok" and res_cap.result == "done_capped"
    assert captured_reserves and all(r == 12288 for r in captured_reserves)
    summary_reqs = [r for r in chat_reqs if "tools" not in r]
    assert summary_reqs
    assert summary_reqs[0]["thinking_token_budget"] == 4096
    assert summary_reqs[0]["max_tokens"] == 12288
