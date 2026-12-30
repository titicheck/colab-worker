"""Offline tests for AdaptiveConcurrencyController and ConcurrencyPolicy."""

from __future__ import annotations

import asyncio
import math
from pathlib import Path
from typing import Any

import httpx
import pytest
from conftest import chat_resp, models_resp, prom_text, scripted_transport

from colab_worker.core import (
    METRIC_KV_USAGE, AdaptiveConcurrencyController, ClientConfig, ConcurrencyPolicy,
    InferenceClient, PresetSpec, ProfileRegistry, WorkerExecutionError, WorkerPolicy,
    get_concurrency_controller, normalize_backend_origin, parse_vllm_metrics,
    reset_concurrency_controllers, run_worker,
)
from colab_worker.core import worker as worker_mod
from colab_worker.core.client import ClientHTTPStatusError
from colab_worker.core.worker import METRIC_WAITING, MetricsSnapshot


def _make_registry(preset_name: str = "test-tier") -> ProfileRegistry:
    reg = ProfileRegistry(auto_discover=False)
    reg.register_preset(PresetSpec(name=preset_name, reasoning_effort="low", thinking_token_budget=2048, max_tokens=4096))
    return reg


# ---------------------------------------------------------------------------
# Metrics parsing, origin normalization, hysteresis & admission control
# ---------------------------------------------------------------------------


def test_parse_vllm_metrics_and_origin_normalization() -> None:
    snap = parse_vllm_metrics(prom_text(0.73, 2, running=4))
    assert snap is not None and snap.kv_cache_usage == pytest.approx(0.73) and (snap.requests_waiting, snap.requests_running) == (2, 4)
    assert parse_vllm_metrics("# HELP foo bar\nother_metric 1.0\n") is None
    assert parse_vllm_metrics(f"{METRIC_KV_USAGE} NaN\n") is None
    escaped = parse_vllm_metrics('vllm:kv_cache_usage_perc{engine="0",note="a\\\"b}c"} 0.42\nvllm:num_requests_waiting{e="0"} 3\n')
    assert escaped is not None and escaped.kv_cache_usage == pytest.approx(0.42) and escaped.requests_waiting == 3
    for bad_prom in (
        f"{METRIC_KV_USAGE} -0.1\n{METRIC_WAITING} 0\n",
        f"{METRIC_KV_USAGE} 0.5\n{METRIC_KV_USAGE} NaN\n",
        f"{METRIC_KV_USAGE} 0.5\n{METRIC_WAITING} -1\n",
    ):
        assert parse_vllm_metrics(bad_prom) is None

    assert normalize_backend_origin("http://127.0.0.1:8000/v1") == "http://127.0.0.1:8000"
    assert normalize_backend_origin("http://127.0.0.1:8000/v1/") == "http://127.0.0.1:8000"
    assert normalize_backend_origin("HTTP://LOCALHOST:8000/") == "http://localhost:8000"
    assert normalize_backend_origin("http://host/proxy/v1") == "http://host/proxy"

    reset_concurrency_controllers()
    c1 = get_concurrency_controller("http://127.0.0.1:8000/v1")
    c2 = get_concurrency_controller("http://127.0.0.1:8000")
    c3 = get_concurrency_controller("http://127.0.0.1:9000/v1")
    assert c1 is c2 and c1 is not c3 and c1.metrics_url == "http://127.0.0.1:8000/metrics"
    reset_concurrency_controllers()


async def test_concurrency_hysteresis_waiting_gate_and_staggered_admission() -> None:
    now = 0.0
    state = {"kv": 0.82, "waiting": 0}
    sleeps: list[float] = []

    async def fake_sleep(dt: float) -> None:
        nonlocal now
        sleeps.append(dt)
        now += dt
        await asyncio.sleep(0)

    ctrl = AdaptiveConcurrencyController(
        "http://127.0.0.1:8100/v1",
        ConcurrencyPolicy(refresh_interval_s=1.0, kv_pause_threshold=0.80, kv_resume_threshold=0.75, waiting_kv_gate=0.65, max_admit_per_window=2, min_concurrency=1),
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, text=prom_text(state["kv"], state["waiting"]))),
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
    await ctrl.aclose()

    now, sleeps = 0.0, []
    ctrl2 = AdaptiveConcurrencyController(
        "http://127.0.0.1:8101/v1",
        ConcurrencyPolicy(refresh_interval_s=1.0, max_admit_per_window=2, min_concurrency=1, max_concurrency=16),
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, text=prom_text(0.10, 0))),
        sleep_fn=fake_sleep, clock_fn=lambda: now,
    )
    await ctrl2.acquire()
    await ctrl2.acquire()
    assert sleeps == [] and ctrl2.in_flight == 2
    await ctrl2.acquire()
    assert len(sleeps) == 1 and sleeps[0] == pytest.approx(1.0) and ctrl2.in_flight == 3
    with pytest.raises(RuntimeError):
        async with ctrl2.slot():
            assert ctrl2.in_flight == 4
            raise RuntimeError("boom")
    assert ctrl2.in_flight == 3
    await ctrl2.aclose()


async def test_concurrency_missing_metrics_fallback_and_429_aimd(tmp_path: Path) -> None:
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
    await ctrl.aclose()

    tr_429 = scripted_transport(chat=httpx.Response(429, text="rate limited"), models=models_resp(262144), metrics=httpx.Response(404))
    url = "http://127.0.0.1:8103/v1"
    ctrl_w = AdaptiveConcurrencyController(url, ConcurrencyPolicy(max_concurrency=8, min_concurrency=1), transport=tr_429)
    async with InferenceClient(ClientConfig(base_url=url, stream=False, transport_max_retries=0), registry=_make_registry(), transport=tr_429) as client:
        with pytest.raises(WorkerExecutionError) as exc_info:
            await run_worker(url, tmp_path, "test-tier", "Trigger 429.", client=client, controller=ctrl_w)
        assert exc_info.value.error_kind == "client_error"
    assert ctrl_w.aimd_limit == 4
    await ctrl_w.aclose()


# ---------------------------------------------------------------------------
# Policy defaults, env loader, serialization & validation
# ---------------------------------------------------------------------------


def test_concurrency_policy_defaults_and_env_loader(tmp_path: Path) -> None:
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
    with pytest.raises(TypeError, match="Unexpected keyword"):
        ConcurrencyPolicy.from_env({}, unknown_kwarg=1)
    with pytest.raises(ValueError, match="kv_pause_threshold"):
        ConcurrencyPolicy.from_env({"KV_PAUSE_THRESHOLD": "1.5"})
    with pytest.raises(ValueError, match="kv_resume_threshold"):
        ConcurrencyPolicy.from_env({}, kv_pause_threshold=0.5, kv_resume_threshold=0.8)

    env_file = tmp_path / "gpu.env"
    env_file.write_text("# test\nKV_PAUSE_THRESHOLD=0.88  # pause\nKV_RESUME_THRESHOLD='0.82'\nWAITING_KV_GATE=\"0.75\"\nMAX_ADMIT_PER_WINDOW=4\n", encoding="utf-8")
    from_file = ConcurrencyPolicy.from_env_file(env_file)
    assert from_file.kv_pause_threshold == pytest.approx(0.88) and from_file.max_admit_per_window == 4


def test_concurrency_policy_serialization_and_validation() -> None:
    assert ConcurrencyPolicy().to_overrides_dict() == {}
    custom = ConcurrencyPolicy(refresh_interval_s=2.5, kv_pause_threshold=0.90, kv_resume_threshold=0.70, waiting_kv_gate=0.60, max_admit_per_window=4, min_concurrency=0, max_concurrency=16, aimd_wins_per_increment=5, aimd_backoff_base_s=1.5, aimd_backoff_max_s=12.0, metrics_timeout_s=3.0)
    diff = custom.to_overrides_dict()
    assert len(diff) == 11 and ConcurrencyPolicy.from_dict(diff) == custom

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


# ---------------------------------------------------------------------------
# Lockless backoff, auth refresh, AIMD accounting, streaming metrics reader
# ---------------------------------------------------------------------------


async def test_controller_lockless_backoff_and_auth_refresh() -> None:
    now, status_seq, seen_auth, sleeps = [0.0], [401, 200], [], []

    def metrics_handler(req: httpx.Request) -> httpx.Response:
        seen_auth.append(req.headers.get("authorization"))
        code = status_seq.pop(0) if status_seq else 200
        return httpx.Response(200, text=prom_text(0.1, 0)) if code == 200 else httpx.Response(code, text="auth error")

    async def fake_sleep(dt: float) -> None:
        sleeps.append(dt)
        now[0] += dt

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


async def test_aimd_overflow_and_429_single_count_accounting(tmp_path: Path) -> None:
    ctrl_ovf = AdaptiveConcurrencyController("http://127.0.0.1:8199/v1")
    ctrl_ovf._rate_limit_streak = 2000
    assert ctrl_ovf.report_rate_limit() == ctrl_ovf.policy.aimd_backoff_max_s and callable(ctrl_ovf.release)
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

    def _retry_429_then_ok(_req: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        return httpx.Response(429, json={"error": {"message": "rate limit"}}) if attempts["n"] == 1 else chat_resp("ok")

    c1 = _CountingCtrl()
    tr1 = scripted_transport(chat=_retry_429_then_ok, models=models_resp(262144))
    async with InferenceClient(ClientConfig(base_url=base_url, stream=False, transport_max_retries=2, retry_base_delay_s=0.0), registry=_make_registry(), transport=tr1, sleep_fn=lambda _: asyncio.sleep(0), jitter_fn=lambda _: 0.0) as client:
        assert (await run_worker(base_url, tmp_path, "test-tier", "hi", client=client, controller=c1)).text == "ok"
    assert (c1.rl_calls, c1.ok_calls) == (1, 0)

    c2 = _CountingCtrl()
    tr2 = scripted_transport(chat=httpx.Response(429, json={"error": {"message": "rate limit"}}), models=models_resp(262144))
    async with InferenceClient(ClientConfig(base_url=base_url, stream=False, transport_max_retries=1, retry_base_delay_s=0.0), registry=_make_registry(), transport=tr2, sleep_fn=lambda _: asyncio.sleep(0), jitter_fn=lambda _: 0.0) as client:
        with pytest.raises(WorkerExecutionError):
            await run_worker(base_url, tmp_path, "test-tier", "hi", client=client, controller=c2)
    assert c2.rl_calls == 2

    c3 = _CountingCtrl()
    async with InferenceClient(ClientConfig(base_url=base_url, stream=False, transport_max_retries=0), registry=_make_registry(), transport=tr2) as client:
        async def _mock_chat(*_a: Any, **_kw: Any) -> Any:
            raise ClientHTTPStatusError(429, "Too Many Requests")

        client.chat = _mock_chat  # type: ignore[method-assign]
        with pytest.raises(WorkerExecutionError):
            await run_worker(base_url, tmp_path, "test-tier", "hi", client=client, controller=c3)
    assert c3.rl_calls == 1


async def test_controller_generation_clock_transient_and_ttl_reprobe() -> None:
    now = [-100.0]
    responses = [httpx.Response(408, text="to"), httpx.Response(425, text="early"), httpx.Response(404, text="nf"), httpx.Response(200, text="<html></html>"), httpx.Response(200, text=prom_text(0.3, 0))]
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
        return httpx.Response(200, text=prom_text(0.15, 0))

    ctrl_r = AdaptiveConcurrencyController("http://127.0.0.1:8191/v1", ConcurrencyPolicy(min_concurrency=0, refresh_interval_s=1.0), api_key="old-key", transport=httpx.MockTransport(race_handler), clock_fn=lambda: 0.0)
    task = asyncio.create_task(ctrl_r._maybe_refresh_metrics())
    await first_started.wait()
    ctrl_r.set_api_key("new-key")
    assert ctrl_r._next_fetch_at == float("-inf") and ctrl_r.metrics_available is None and ctrl_r.last_snapshot is None
    release_first.set()
    await task
    assert auths == ["Bearer old-key", "Bearer new-key"] and ctrl_r.metrics_available is True
    await ctrl_r.aclose()


async def test_controller_bearer_transient_retry_and_singleton_update() -> None:
    reset_concurrency_controllers()
    assert ConcurrencyPolicy().metrics_timeout_s == pytest.approx(5.0)
    seen_auth: list[str | None] = []
    mode = {"state": "transient_err"}
    now = 0.0

    def handler(req: httpx.Request) -> httpx.Response:
        seen_auth.append(req.headers.get("authorization"))
        if mode["state"] == "transient_err":
            return httpx.Response(502, text="bad gateway")
        return httpx.Response(200, text=prom_text(0.25, 0)) if mode["state"] == "ok" else httpx.Response(404)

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

    reset_concurrency_controllers()
    c1 = get_concurrency_controller("http://127.0.0.1:8778/v1")
    c2 = get_concurrency_controller("http://127.0.0.1:8778/v1", policy=ConcurrencyPolicy(kv_pause_threshold=0.88, kv_resume_threshold=0.82, waiting_kv_gate=0.75, max_admit_per_window=4), api_key="k2")
    assert c2 is c1 and c2.policy.kv_pause_threshold == pytest.approx(0.88) and c2.policy.max_admit_per_window == 4 and c2._api_key == "k2"
    reset_concurrency_controllers()


async def test_metrics_policy_overflow_and_streaming_reader(monkeypatch: pytest.MonkeyPatch) -> None:
    assert "fetched_at" not in MetricsSnapshot.__dataclass_fields__
    with pytest.raises(ValueError, match="refresh_interval_s"):
        ConcurrencyPolicy.from_dict({"refresh_interval_s": 10**400})
    with pytest.raises(ValueError, match="kv_pause_threshold"):
        ConcurrencyPolicy.from_dict({"kv_pause_threshold": 10**400})

    # Overflowing multi-series sums return None instead of OverflowError.
    assert parse_vllm_metrics('vllm:num_requests_waiting{e="0"} 1e308\nvllm:num_requests_waiting{e="1"} 1e308\n') is None
    assert parse_vllm_metrics('vllm:kv_cache_usage_perc{e="0"} 0.2\nvllm:num_requests_running{e="0"} 1e308\nvllm:num_requests_running{e="1"} 1e308\n') is None

    # Transient bad content-type / NaN / oversized body keep paused sticky state.
    resp_queue = [
        httpx.Response(200, headers={"content-type": "text/plain"}, text=prom_text(0.95, 1)),
        httpx.Response(200, headers={"content-type": "text/html"}, text="<html>err</html>"),
        httpx.Response(200, headers={"content-type": "text/plain"}, text=f"{METRIC_KV_USAGE} NaN\n"),
        httpx.Response(200, headers={"content-type": "text/plain"}, text="x" * (2 * 1024 * 1024 + 10)),
    ]
    now = 0.0
    ctrl_sticky = AdaptiveConcurrencyController("http://127.0.0.1:8123/v1", ConcurrencyPolicy(refresh_interval_s=1.0, min_concurrency=0), transport=httpx.MockTransport(lambda _r: resp_queue.pop(0)), clock_fn=lambda: now)
    await ctrl_sticky._maybe_refresh_metrics()
    assert ctrl_sticky.metrics_available is True and ctrl_sticky.paused is True
    for _ in range(3):
        now += 10.0
        await ctrl_sticky._maybe_refresh_metrics()
        assert ctrl_sticky.metrics_available is True and ctrl_sticky.paused is True
    await ctrl_sticky.aclose()

    # Stream past >2 MiB non-target noise + >64 KiB non-target line + trailing metric without newline.
    payload_ok = (
        ("ignored_big_line " + ("z" * (70 * 1024)) + "\n")
        + (('other_metric{label="v"} 1\n' * 64) * 1800)
        + 'vllm:kv_cache_usage_perc{engine="0"} 0.65\n'
        + 'vllm:num_requests_waiting{engine="0"} 2'
    ).encode("utf-8")
    assert len(payload_ok) > 2 * 1024 * 1024
    ctrl = AdaptiveConcurrencyController("http://127.0.0.1:8899/v1", ConcurrencyPolicy(refresh_interval_s=1.0, min_concurrency=0), transport=httpx.MockTransport(lambda _r: httpx.Response(200, headers={"content-type": "text/plain"}, content=payload_ok)), clock_fn=lambda: 0.0)
    status, snap = await ctrl._fetch_metrics()
    assert status == "ok" and snap is not None and snap.kv_cache_usage == pytest.approx(0.65) and snap.requests_waiting == 2
    await ctrl.aclose()

    oversized_target = (f'{METRIC_KV_USAGE}{{"pad":"' + ("a" * (65 * 1024)) + '"} 0.5\n').encode("utf-8")
    ctrl2 = AdaptiveConcurrencyController("http://127.0.0.1:8898/v1", ConcurrencyPolicy(refresh_interval_s=1.0, min_concurrency=0), transport=httpx.MockTransport(lambda _r: httpx.Response(200, headers={"content-type": "text/plain"}, content=oversized_target)))
    assert await ctrl2._fetch_metrics() == ("transient", None)
    await ctrl2.aclose()

    monkeypatch.setattr(worker_mod, "_MAX_METRICS_STREAM_BYTES", 1024)
    ctrl3 = AdaptiveConcurrencyController("http://127.0.0.1:8897/v1", ConcurrencyPolicy(refresh_interval_s=1.0, min_concurrency=0), transport=httpx.MockTransport(lambda _r: httpx.Response(200, headers={"content-type": "text/plain"}, content=b"x" * 2048)))
    ctrl3._metrics_available = True
    assert await ctrl3._fetch_metrics() == ("transient", None)
    await ctrl3.aclose()
