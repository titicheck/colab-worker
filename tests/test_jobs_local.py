"""Offline unit and integration tests for local colab_worker.mechanisms.jobs execution."""

from __future__ import annotations

import asyncio
import ctypes
import inspect
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import httpx
import pytest
from conftest import chat_resp, init_git_repo, models_resp, read_jsonl, run_async, run_git, tool_call, write_json

from colab_worker.core.client import ClientConfig, InferenceClient, PresetSpec, ProfileRegistry
from colab_worker.core.tools import ProcessTracker
from colab_worker.core.trajectory import TrajectoryWriter, TurnMetrics, WorkerSummary
from colab_worker.core.worker import AdaptiveConcurrencyController, WorkerPolicy, WorkerResult
from colab_worker.mechanisms import JobContext, JobRuntime, MechanismOutcome, MechanismSpec, is_pid_alive
from colab_worker.mechanisms import jobs as jobs_mod
from colab_worker.mechanisms.jobs import (
    _atomic_write_json as _real_atomic_write_json,
    _filter_main_repo_from_allowed_roots,
)


def _make_reg() -> ProfileRegistry:
    reg = ProfileRegistry(auto_discover=False)
    reg.register_preset(PresetSpec(name="p-test", reasoning_effort=None, thinking_token_budget=1024, max_tokens=2048))
    return reg


def _meta(job_id: str, **over: Any) -> dict[str, Any]:
    return {"job_id": job_id, "mechanism": "subagent", "plane": "local", "workspace": "inherit", "state": "running", **over}


def _rjson(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def test_job_runtime_surface_is_pid_alive_and_config_helpers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert list(inspect.signature(JobRuntime.submit).parameters) == [
        "self", "prompt", "preset", "target_root", "permission_mode",
        "workspace", "run_root", "plane", "role", "allowed_roots",
    ]
    assert "concurrency_policy" not in inspect.signature(JobRuntime.__init__).parameters
    assert is_pid_alive(os.getpid()) is True
    for bad_pid in (-1, 0, 99999999, True, False, None, 0xFFFFFFFF + 1):
        assert is_pid_alive(bad_pid) is False
    if os.name == "nt":
        k32 = jobs_mod._KERNEL32
        assert k32 is not None and k32 is not ctypes.windll.kernel32
        p259 = subprocess.Popen([sys.executable, "-c", "raise SystemExit(259)"])
        p259.wait(timeout=5)
        assert is_pid_alive(p259.pid) is False

    repo, wt, other = tmp_path / "parent" / "repo", tmp_path / "wt", tmp_path / "other"
    for d in (repo / "sub", wt, other):
        d.mkdir(parents=True)
    assert _filter_main_repo_from_allowed_roots(wt, repo, repo, [repo / "sub", tmp_path / "parent", tmp_path, other]) == [str(wt), str(other)]

    with pytest.raises(FileNotFoundError):
        JobRuntime(profile_env=tmp_path / "missing.env", default_run_root_path=tmp_path / "runs")._build_controller()
    with monkeypatch.context() as mp:
        mp.delenv("COLAB_WORKER_PROFILE_ENV", raising=False)
        assert JobRuntime(base_url="http://127.0.0.1:8190/v1", profile_env="   ").profile_env is None
        env_file = tmp_path / "fallback.env"
        mp.setenv("COLAB_WORKER_PROFILE_ENV", str(env_file))
        assert JobRuntime(base_url="http://127.0.0.1:8190/v1", profile_env="   ").profile_env == env_file
        mp.setenv("COLAB_WORKER_BATCH_SEARCH_ALIAS", "true")
        rt_alias = JobRuntime(default_run_root_path=tmp_path / "runs")
        assert rt_alias._resolve_batch_search_alias() is True
        assert rt_alias._resolve_batch_search_alias({"include_batch_search_alias": False}) is False
        assert JobRuntime(include_batch_search_alias=False, default_run_root_path=tmp_path / "runs")._resolve_batch_search_alias() is False
        mp.delenv("COLAB_WORKER_BATCH_SEARCH_ALIAS", raising=False)
        assert rt_alias._resolve_batch_search_alias() is False

    url = "http://mock-jr.local/v1"
    pol = WorkerPolicy(client_config=ClientConfig(base_url=url, api_key="tok-jr"))
    assert JobRuntime(default_run_root_path=tmp_path / "jobs_cfg", base_url=url, api_key="EMPTY", worker_policy=pol)._build_controller()._api_key == "tok-jr"


async def test_local_worktree_self_commit_resume_and_dead_pid(tmp_path: Path) -> None:
    repo, run_root, step = tmp_path / "repo", tmp_path / "runs", {"n": 0}
    base_sha = init_git_repo(repo)

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/models"):
            return models_resp(model_id="mock")
        if req.url.path.endswith("/metrics"):
            return httpx.Response(404)
        step["n"] += 1
        if step["n"] == 1:
            return chat_resp("first done", prompt_tokens=100, completion_tokens=20, reasoning_tokens=5)
        if step["n"] == 2:
            return chat_resp("second done", prompt_tokens=150, completion_tokens=25, reasoning_tokens=7)
        if step["n"] == 3:
            return chat_resp(
                "",
                tool_calls=[
                    tool_call("w1", "write_file", {"path": "added.txt", "content": "new file\n"}),
                    tool_call("b1", "bash", {"command": 'git add added.txt && git commit -q -m "subagent commit"'}),
                ],
                prompt_tokens=200, completion_tokens=30, reasoning_tokens=10,
            )
        return chat_resp("committed", prompt_tokens=50, completion_tokens=5, reasoning_tokens=2)

    ctrl = AdaptiveConcurrencyController("http://127.0.0.1:8782/v1", transport=httpx.MockTransport(handler))
    async with InferenceClient(ClientConfig(base_url="http://127.0.0.1:8782/v1", stream=False), registry=_make_reg(), transport=httpx.MockTransport(handler)) as client:
        rt = JobRuntime(base_url="http://127.0.0.1:8782/v1", client=client, controller=ctrl, default_run_root_path=run_root, shell_mode="bash" if os.name == "nt" else "auto")

        async def dummy_runner(ctx: JobContext) -> MechanismOutcome:
            return MechanismOutcome(status="ok", result={"echo": ctx.payload["x"]}, text="dummy")

        rt.register_mechanism(MechanismSpec(name="dummy", resumable=False, runner=dummy_runner))
        dh = await rt.start("dummy", payload={"x": 7}, preset="p-test", target_root=repo)
        assert (await rt.wait(dh.job_id))["result"] == {"echo": 7}
        with pytest.raises(ValueError, match="not resumable"):
            await rt.resume(dh.job_id, "nope")

        h_clean = await rt.submit("q1", "p-test", repo, "read_only", "worktree", run_root)
        assert (await rt.wait(h_clean.job_id, run_root=run_root))["status"] == "ok"
        assert not (h_clean.run_dir / "worktree").exists()
        assert {p.name for p in h_clean.run_dir.iterdir()} == {"meta.json", "trajectory.jsonl", "messages.json", "result.json"}
        m1 = rt.status(h_clean.job_id, run_root=run_root)
        assert m1["current_turn"] == 1 and m1["resume_count"] == 0 and m1["tokens"]["prompt_tokens"] == 100

        await rt.resume(h_clean.job_id, "q2", run_root=run_root)
        await rt.wait(h_clean.job_id, run_root=run_root)
        m2 = rt.status(h_clean.job_id, run_root=run_root)
        assert m2["current_turn"] == 2 and m2["resume_count"] == 1 and m2["tokens"]["prompt_tokens"] == 250
        assert not (h_clean.run_dir / "worktree").exists()

        h_wt = await rt.submit("commit a file", "p-test", repo, "coding", "worktree", run_root)
        r_wt = await rt.wait(h_wt.job_id, run_root=run_root)
        assert r_wt["status"] == "ok" and (h_wt.run_dir / "worktree").exists()
        assert r_wt["patch_path"] == "artifacts/worktree.patch" and "added.txt" in r_wt["changed_files"]
        assert "new file" in (h_wt.run_dir / "artifacts" / "worktree.patch").read_text(encoding="utf-8")
        assert run_git(repo, "rev-parse", "HEAD").stdout.strip() == base_sha and not (repo / "added.txt").exists()
        rt.cleanup(h_wt.job_id, run_root=run_root)
        assert not (h_wt.run_dir / "worktree").exists()

        write_json(run_root / "deadjob" / "meta.json", _meta("deadjob", pid=99999999))
        assert rt.status("deadjob", run_root=run_root)["state"] == "interrupted"

    assert not (Path(os.environ["COLAB_WORKER_HOME"]) / "index.jsonl").exists()


async def test_local_commit_barrier_timeout_and_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_order: list[str] = []

    def spy_atomic(path: Path, data: Any) -> None:
        if path.name == "result.json" or (path.name == "meta.json" and isinstance(data, dict) and data.get("state") in {"ok", "error", "cancelled", "interrupted"}):
            write_order.append(path.name)
        _real_atomic_write_json(path, data)

    monkeypatch.setattr(jobs_mod, "_atomic_write_json", spy_atomic)
    run_root, repo, gate = tmp_path / "runs", tmp_path / "repo", asyncio.Event()
    repo.mkdir()

    async def slow_dummy(_ctx: JobContext) -> MechanismOutcome:
        await gate.wait()
        return MechanismOutcome(status="ok", result="slow-done", text="slow-done")

    rt = JobRuntime(default_run_root_path=run_root)
    rt.register_mechanism(MechanismSpec(name="slow", resumable=False, runner=slow_dummy))
    h = await rt.start("slow", payload={}, preset="p-test", target_root=repo, run_root=run_root)
    with pytest.raises(RuntimeError, match="still running"):
        rt.cleanup(h.job_id, run_root=run_root)
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.05):
            await rt.wait(h.job_id, run_root=run_root)
    assert rt.status(h.job_id, run_root=run_root)["state"] == "running"

    gate.set()
    res = await rt.wait(h.job_id, run_root=run_root)
    assert res["status"] == "ok" and res["plane"] == "local" and write_order[-2:] == ["result.json", "meta.json"]
    assert (await rt.cancel(h.job_id, run_root=run_root))["state"] == "ok"

    gate.clear()
    h2 = await rt.start("slow", payload={}, preset="p-test", target_root=repo, run_root=run_root)
    await asyncio.sleep(0.02)
    assert (await rt.cancel(h2.job_id, run_root=run_root))["state"] == "cancelled"
    assert rt.result(h2.job_id, run_root=run_root)["status"] == "cancelled"


async def test_local_cross_process_wait_cancel_and_resume_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name, val in (("_CROSS_PROC_CANCEL_GRACE_S", 0.05), ("_CROSS_PROC_CANCEL_KILL_GRACE_S", 0.05), ("_CROSS_PROC_CANCEL_POLL_S", 0.01), ("_LOCAL_POLL_INTERVAL_S", 0.05)):
        monkeypatch.setattr(jobs_mod, name, val)
    run_root, repo = tmp_path / "runs", tmp_path / "repo"
    repo.mkdir()
    rt = JobRuntime(default_run_root_path=run_root)

    for jid, bad_pid in (("bad_none", None), ("bad_bool", True)):
        write_json(run_root / jid / "meta.json", _meta(jid, pid=bad_pid))
        assert rt.status(jid, run_root=run_root)["state"] == "interrupted"

    write_json(run_root / "dead_wait" / "meta.json", _meta("dead_wait", pid=99999999))
    with pytest.raises(RuntimeError, match="without result.json"):
        await rt.wait("dead_wait", run_root=run_root)

    live_d = run_root / "live_host"
    write_json(live_d / "meta.json", _meta("live_host", pid=os.getpid()))

    async def _finish_host() -> None:
        await asyncio.sleep(0.1)
        write_json(live_d / "result.json", {"job_id": "live_host", "status": "ok", "result": "host-done"})
        write_json(live_d / "meta.json", _meta("live_host", state="ok", pid=os.getpid()))

    t_host = asyncio.create_task(_finish_host())
    assert (await rt.wait("live_host", run_root=run_root))["result"] == "host-done"
    await t_host

    killed_calls: list[Any] = []
    with monkeypatch.context() as mp:
        mp.setattr(os, "kill", lambda p, sig: killed_calls.append((p, sig)))
        for jid, bad_pid in (("c_self", os.getpid()), ("c_zero", 0), ("c_neg", -1), ("c_bool", True)):
            write_json(run_root / jid / "meta.json", _meta(jid, pid=bad_pid))
            assert (await rt.cancel(jid, run_root=run_root))["state"] in {"cancelled", "interrupted"}
    assert killed_calls == []

    write_json(run_root / "xp_stuck" / "meta.json", _meta("xp_stuck", attempt_id="x1", pid=os.getpid() + 100000))
    with monkeypatch.context() as mp:
        mp.setattr(jobs_mod, "is_pid_alive", lambda _p: True)
        mp.setattr(os, "kill", lambda *_a: None)
        mp.setattr(subprocess, "run", lambda *_a, **_kw: subprocess.CompletedProcess([], 0))
        with pytest.raises(RuntimeError, match="could not be confirmed terminated"):
            await rt.cancel("xp_stuck", run_root=run_root)
        assert rt.status("xp_stuck", run_root=run_root)["state"] == "running"

    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        write_json(run_root / "real_child" / "meta.json", _meta("real_child", pid=child.pid))
        assert (await rt.cancel("real_child", run_root=run_root))["state"] == "cancelled"
        assert child.wait(timeout=5) is not None
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)

    patch_d = run_root / "wt_lost"
    write_json(patch_d / "meta.json", _meta("wt_lost", workspace="worktree", permission_mode="coding", state="ok", preset="p-test", role="worker", target_root=str(repo), workspace_root=str(patch_d / "worktree"), allowed_roots=[str(patch_d / "worktree")], payload={"prompt": "old"}))
    write_json(patch_d / "messages.json", [])
    (patch_d / "artifacts").mkdir(parents=True, exist_ok=True)
    (patch_d / "artifacts" / "worktree.patch").write_text("diff\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="dirty patch"):
        await rt.resume("wt_lost", "next", run_root=run_root)

    captured_initial: list[Any] = []

    async def capture_runner(ctx: JobContext) -> MechanismOutcome:
        captured_initial.append(ctx.initial_messages)
        return MechanismOutcome(status="ok", result="ok", text="ok")

    rt.register_mechanism(MechanismSpec(name="cap_sub", resumable=True, runner=capture_runner))
    empty_d = run_root / "empty_resume"
    write_json(empty_d / "meta.json", _meta("empty_resume", mechanism="cap_sub", permission_mode="read_only", state="ok", preset="p-test", role="worker", target_root=str(repo), workspace_root=str(repo), allowed_roots=[str(repo)], payload={"prompt": "old"}))
    write_json(empty_d / "messages.json", [])
    he = await rt.resume("empty_resume", "fresh", run_root=run_root)
    await rt.wait(he.job_id, run_root=run_root)
    assert captured_initial == [None]

    async def fake_multi(ctx: JobContext) -> MechanismOutcome:
        ctx.hooks.on_event({"event": "turn", "turn": 5, "prompt_tokens": 10, "completion_tokens": 5, "reasoning_tokens": 1, "messages": [{"role": "user", "content": "subworker"}]})
        return MechanismOutcome(status="ok", result="multi-ok", text="multi-ok")

    rt.register_mechanism(MechanismSpec(name="workflow", resumable=False, runner=fake_multi), replace=True)
    hm = await rt.start("workflow", payload={}, preset="p-test", target_root=repo, run_root=run_root)
    await rt.wait(hm.job_id, run_root=run_root)
    mm = rt.status(hm.job_id, run_root=run_root)
    assert mm["current_turn"] == 0 and mm["tokens"]["prompt_tokens"] == 10 and _rjson(hm.run_dir / "messages.json") == []


async def test_local_guards_cleanup_status_race_and_active_hold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, run_root = tmp_path / "repo", tmp_path / "runs"
    init_git_repo(repo)
    run_root.mkdir()
    rt = JobRuntime(default_run_root_path=run_root)

    for bad_id in ("", ".", "..", "a/b", "a\\b", "a\x00b"):
        with pytest.raises(ValueError, match="Invalid job_id"):
            rt._resolve_job_dir(bad_id, run_root)

    for spec, exc_match in (
        ({"job_id": "CON", "target_root": str(tmp_path), "preset": "p"}, None),
        ({"job_id": "badpm", "mechanism": "subagent", "preset": "p", "permission_mode": "bogus_mode", "target_root": str(repo)}, "Invalid permission_mode"),
        ({"job_id": "escape_msg", "mechanism": "subagent", "preset": "t", "target_root": str(repo), "initial_messages_file": "../outside.json"}, "escapes job directory"),
    ):
        with pytest.raises(ValueError, match=exc_match):
            await rt.run_existing_spec(spec, run_root=run_root)

    write_json(run_root / "clean_fail" / "meta.json", _meta("clean_fail", state="ok", pid=1))
    with monkeypatch.context() as mp:
        mp.setattr(jobs_mod.shutil, "rmtree", lambda *_a, **_kw: None)
        res_clean = rt.cleanup("clean_fail", run_root=run_root, remove_job_dir=True)
    assert res_clean["removed_job_dir"] is False and res_clean["cleaned"] is False

    meta_path = write_json(run_root / "jclean" / "meta.json", {"job_id": "jclean", "state": "ok", "updated_at": "2020-01-01T00:00:00+00:00"})
    before_bytes = meta_path.read_bytes()
    assert rt.cleanup("jclean", run_root=run_root, remove_job_dir=False) == {"job_id": "jclean", "cleaned": True, "removed_job_dir": False}
    assert meta_path.read_bytes() == before_bytes

    race_d = run_root / "status_race"
    write_json(race_d / "meta.json", _meta("status_race", pid=99999998))
    orig_is_alive = jobs_mod.is_pid_alive
    with monkeypatch.context() as mp:
        mp.setattr(jobs_mod, "is_pid_alive", lambda pid: (write_json(race_d / "meta.json", _meta("status_race", state="ok", pid=pid)), False)[1] if pid == 99999998 else orig_is_alive(pid))
        assert rt.status("status_race", run_root=run_root)["state"] == "ok"

    with monkeypatch.context() as mp:
        mp.setattr(rt, "_build_meta", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("meta boom")))
        with pytest.raises(RuntimeError, match="meta boom"):
            await rt.start("subagent", payload={"prompt": "x"}, preset="p", target_root=repo, workspace="worktree", run_root=run_root)
    wt_list = run_git(repo, "worktree", "list").stdout
    assert "worktree" not in wt_list or wt_list.count("\n") == 1

    started_evt, hold_evt = asyncio.Event(), asyncio.Event()

    async def _hold_runner(ctx: JobContext) -> MechanismOutcome:
        ctx.hooks.on_event({"event": "compaction", "turn": 2, "prompt_tokens": 50, "completion_tokens": 10, "reasoning_tokens": 5})
        started_evt.set()
        await hold_evt.wait()
        return MechanismOutcome(status="ok", result="done")

    rt2 = JobRuntime(default_run_root_path=run_root)
    rt.register_mechanism(MechanismSpec(name="hold", resumable=False, runner=_hold_runner))
    hh = await rt.start("hold", payload={}, preset="p", target_root=repo, run_root=run_root)
    await started_evt.wait()
    assert rt.has_active_task(hh.job_id, run_root=run_root) is True and rt2.has_active_task(hh.job_id, run_root=run_root) is True
    m_mid = rt2.status(hh.job_id, run_root=run_root)
    assert m_mid["current_turn"] == 0 and m_mid["tokens"] == {"prompt_tokens": 50, "completion_tokens": 10, "reasoning_tokens": 5}
    assert (await rt2.cancel(hh.job_id, run_root=run_root))["state"] == "cancelled"
    assert rt.has_active_task(hh.job_id, run_root=run_root) is False and rt2.result(hh.job_id, run_root=run_root)["status"] == "cancelled"

    seen_init: list[Any] = []

    async def _cap_existing(ctx: JobContext) -> MechanismOutcome:
        seen_init.append(ctx.initial_messages)
        return MechanismOutcome(status="ok", result="ok")

    rt.register_mechanism(MechanismSpec(name="cap_ex", resumable=True, runner=_cap_existing))
    write_json(run_root / "ex_empty" / "messages.json", [])
    res_ex = await rt.run_existing_spec({"job_id": "ex_empty", "attempt_id": "ex_att1", "mechanism": "cap_ex", "preset": "p", "target_root": str(repo), "initial_messages_file": "messages.json"}, run_root=run_root)
    assert seen_init == [None] and res_ex["attempt_id"] == "ex_att1"


async def test_local_pre_entry_cancel_messages_guards_and_caller_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_root, ws = tmp_path / "runs", tmp_path / "ws"
    ws.mkdir()
    rt = JobRuntime(base_url="http://127.0.0.1:8190/v1", default_run_root_path=run_root)
    entered_pre = {"flag": False}

    async def _never_seen(_ctx: JobContext) -> MechanismOutcome:
        entered_pre["flag"] = True
        return MechanismOutcome(status="ok")

    async def _ok_with_msgs(ctx: JobContext) -> MechanismOutcome:
        ctx.hooks.on_event({"event": "turn", "turn": 1, "messages": [{"role": "user", "content": "hi"}]})
        ctx.hooks.on_event({"event": "turn", "turn": 2, "messages": []})
        return MechanismOutcome(status="ok", result="done", messages=[])

    async def _enospc_runner(_ctx: JobContext) -> MechanismOutcome:
        return MechanismOutcome(status="ok", result="saved", messages=[{"role": "assistant", "content": "x"}])

    entered, cancelling_started = asyncio.Event(), asyncio.Event()

    async def _stubborn(_ctx: JobContext) -> MechanismOutcome:
        entered.set()
        try:
            await asyncio.sleep(10.0)
        except asyncio.CancelledError:
            cancelling_started.set()
            await asyncio.sleep(10.0)
        return MechanismOutcome(status="ok")

    for name, res, fn in (("m_pre", True, _never_seen), ("m_empty", True, _ok_with_msgs), ("m_enospc", True, _enospc_runner), ("m_stubborn", False, _stubborn)):
        rt.register_mechanism(MechanismSpec(name=name, resumable=res, runner=fn))

    h_pre = await rt.start("m_pre", payload={}, preset="t", target_root=ws)
    assert (await rt.cancel(h_pre.job_id, run_root=run_root))["state"] == "cancelled"
    assert entered_pre["flag"] is False and rt.has_active_task(h_pre.job_id, run_root=run_root) is False
    assert rt.result(h_pre.job_id, run_root=run_root)["status"] == "cancelled"

    h1 = await rt.start("m_empty", payload={}, preset="t", target_root=ws)
    assert (await rt.wait(h1.job_id, run_root=run_root))["status"] == "ok"
    assert _rjson(h1.run_dir / "messages.json") == [{"role": "user", "content": "hi"}]

    def _fail_messages(path: Path, data: Any) -> None:
        if Path(path).name == "messages.json":
            raise OSError(28, "No space left on device")
        _real_atomic_write_json(path, data)

    with monkeypatch.context() as mp:
        mp.setattr(jobs_mod, "_atomic_write_json", _fail_messages)
        h2 = await rt.start("m_enospc", payload={}, preset="t", target_root=ws)
        assert (await rt.wait(h2.job_id, run_root=run_root))["status"] == "ok"
    assert rt.status(h2.job_id, run_root=run_root)["state"] == "ok"

    hs = await rt.start("m_stubborn", payload={}, preset="t", target_root=ws)
    await asyncio.wait_for(entered.wait(), timeout=2.0)
    cancel_task = asyncio.create_task(rt.cancel(hs.job_id, run_root=run_root))
    await asyncio.wait_for(cancelling_started.wait(), timeout=2.0)
    cancel_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancel_task
    active, key = jobs_mod._ACTIVE_LOCAL_JOBS, jobs_mod._job_key(hs.run_dir)
    entry = active.get(key)
    if entry is not None:
        entry.task.cancel()
        await asyncio.sleep(0)
        active.pop(key, None)


def test_local_base_exception_teardown_commits_interrupted(tmp_path: Path) -> None:
    run_root, ws = tmp_path / "runs", tmp_path / "ws"
    ws.mkdir()
    captured_writer: list[Any] = []
    holder: dict[str, Any] = {}
    rt_kbi = JobRuntime(base_url="http://127.0.0.1:8190/v1", default_run_root_path=run_root)

    async def _kbi_runner(ctx: JobContext) -> MechanismOutcome:
        captured_writer.append(ctx.trajectory_writer._writer)
        raise KeyboardInterrupt("boom")

    rt_kbi.register_mechanism(MechanismSpec(name="m_kbi", resumable=False, runner=_kbi_runner))

    async def _run() -> None:
        handle = await rt_kbi.start("m_kbi", payload={}, preset="t", target_root=ws)
        holder["handle"] = handle
        await jobs_mod._ACTIVE_LOCAL_JOBS[jobs_mod._job_key(handle.run_dir)].task

    with pytest.raises(KeyboardInterrupt):
        run_async(_run())
    kh = holder["handle"]
    assert rt_kbi.status(kh.job_id, run_root=run_root)["state"] == "interrupted"
    assert rt_kbi.result(kh.job_id, run_root=run_root)["status"] == "interrupted"
    assert rt_kbi.has_active_task(kh.job_id, run_root=run_root) is False and captured_writer[0]._fh.closed is True


def test_local_cross_loop_fail_fast_and_closed_loop_zombie_eviction(tmp_path: Path) -> None:
    run_root, ws = tmp_path / "runs", tmp_path / "ws"
    ws.mkdir()
    started_evt, handle_ready, stop_evt = threading.Event(), threading.Event(), threading.Event()
    holder: dict[str, Any] = {}
    kill_calls: list[str] = []
    active = jobs_mod._ACTIVE_LOCAL_JOBS

    async def _sleep_runner(_ctx: JobContext) -> MechanismOutcome:
        started_evt.set()
        while not stop_evt.is_set():
            await asyncio.sleep(0.05)
        return MechanismOutcome(status="ok")

    rt_xl = JobRuntime(base_url="http://127.0.0.1:8190/v1", default_run_root_path=run_root)
    rt_xl.register_mechanism(MechanismSpec(name="m_xloop", resumable=False, runner=_sleep_runner))

    def _owner_thread() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            h = loop.run_until_complete(rt_xl.start("m_xloop", payload={}, preset="t", target_root=ws))
            holder["handle"] = h
            entry = active[jobs_mod._job_key(h.run_dir)]
            orig_kill = entry.tracker.kill_all
            entry.tracker.kill_all = lambda: (kill_calls.append("kill"), orig_kill())[1]  # type: ignore[method-assign]
            handle_ready.set()
            loop.run_until_complete(entry.task)
        finally:
            loop.close()

    th = threading.Thread(target=_owner_thread, daemon=True)
    th.start()
    assert started_evt.wait(timeout=5.0) and handle_ready.wait(timeout=5.0)
    with pytest.raises(RuntimeError, match="another event loop"):
        run_async(rt_xl.wait(holder["handle"].job_id, run_root=run_root))
    with pytest.raises(RuntimeError, match="another event loop"):
        run_async(rt_xl.cancel(holder["handle"].job_id, run_root=run_root))
    assert kill_calls == []
    stop_evt.set()
    th.join(timeout=5.0)
    assert rt_xl.status(holder["handle"].job_id, run_root=run_root)["state"] == "ok"

    dead_loop = asyncio.new_event_loop()
    dead_loop.close()
    zombie_dir = run_root / "zombie_closed_loop"
    write_json(zombie_dir / "meta.json", _meta("zombie_closed_loop", attempt_id="z1", pid=os.getpid()))

    class _FakeTask:
        def done(self) -> bool:
            return False

    zkey = jobs_mod._job_key(zombie_dir)
    active[zkey] = jobs_mod._LocalJobEntry(task=_FakeTask(), tracker=ProcessTracker(), loop=dead_loop, attempt_id="z1")  # type: ignore[arg-type]
    assert rt_xl.has_active_task("zombie_closed_loop", run_root=run_root) is False
    assert rt_xl.status("zombie_closed_loop", run_root=run_root)["state"] == "interrupted" and zkey not in active


async def test_local_cancel_pre_kill_attempt_id_guard(tmp_path: Path) -> None:
    run_root, d6, killed = tmp_path / "runs", tmp_path / "runs" / "cas_kill_guard", False
    write_json(d6 / "meta.json", _meta("cas_kill_guard", attempt_id="want_a"))

    class _SpyTracker:
        def kill_all(self) -> None:
            nonlocal killed
            killed = True

    class _AliveTask:
        def done(self) -> bool:
            return False

    active, key = jobs_mod._ACTIVE_LOCAL_JOBS, jobs_mod._job_key(d6)
    active[key] = jobs_mod._LocalJobEntry(task=_AliveTask(), tracker=_SpyTracker(), loop=asyncio.get_running_loop(), attempt_id="other_b")  # type: ignore[arg-type]
    try:
        await JobRuntime(default_run_root_path=run_root).cancel("cas_kill_guard", run_root=run_root)
        assert killed is False
    finally:
        active.pop(key, None)


async def test_local_worktree_err_create_guards_and_cancel_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "wt_repo"
    head_sha = init_git_repo(repo, initial_file="pkg/a.txt", content="hello\n")
    (repo / "untracked_dir").mkdir()
    wt_bad = tmp_path / "wt_runs" / "bad" / "worktree"
    with pytest.raises(ValueError, match="does not exist at commit"):
        jobs_mod._create_worktree(repo, repo / "untracked_dir", wt_bad, head_sha)
    assert not wt_bad.parent.exists() and "wt_runs" not in run_git(repo, "worktree", "list").stdout
    for name, target_sub, expected_rel in (("ok_root", repo, Path()), ("ok_sub", repo / "pkg", Path("pkg"))):
        wt_dir = tmp_path / "wt_runs" / name / "worktree"
        assert jobs_mod._create_worktree(repo, target_sub, wt_dir, head_sha) == wt_dir / expected_rel
        jobs_mod._remove_worktree_force(repo, wt_dir)

    run_root = tmp_path / "runs"
    rt = JobRuntime(base_url="http://127.0.0.1:8190/v1", default_run_root_path=run_root)

    async def _fail_runner(_ctx: JobContext) -> MechanismOutcome:
        return MechanismOutcome(status="error", error_kind="boom", error_message="primary error")

    wt_job_dir = run_root / "wt_err_job"
    wt_job_dir.mkdir(parents=True, exist_ok=True)
    spec_wt = MechanismSpec(name="m_wt", resumable=False, runner=_fail_runner)
    meta = rt._build_meta(
        job_id="wt_err_job", spec=spec_wt, plane="local", workspace="worktree", permission_mode="coding",
        preset="t", role="worker", target_root=repo, workspace_root=repo, allowed_roots=[str(repo)],
        payload={}, repo_top=repo, base_commit="abc", pid=os.getpid(),
    )
    write_json(wt_job_dir / "meta.json", meta)
    rt.register_mechanism(spec_wt)
    with monkeypatch.context() as mp:
        mp.setattr(jobs_mod, "_finalize_worktree", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("wt boom")))
        prepared = rt._prepare_local_runtime(
            spec=rt._get_mechanism("m_wt"), job_id="wt_err_job", job_dir=wt_job_dir, meta=meta,
            initial_messages=None, base_turn_offset=0, base_tokens_offset={"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0},
        )
        rt._spawn_local_task(prepared)
        res = await rt.wait("wt_err_job", run_root=run_root)
    st = rt.status("wt_err_job", run_root=run_root)
    assert st["state"] == "error" and st["error"] == "primary error" and "wt boom" in st["worktree_error"] and "wt boom" in res["worktree_error"]

    rt.register_mechanism(MechanismSpec(name="slow", resumable=False, runner=lambda _ctx: asyncio.sleep(5, result=MechanismOutcome(status="ok"))))
    wt_h = await rt.start("slow", payload={}, preset="p", target_root=repo, workspace="worktree")
    assert (wt_h.run_dir / "worktree").is_dir() and (await rt.cancel(wt_h.job_id))["state"] == "cancelled"
    assert not (wt_h.run_dir / "worktree").exists()


async def test_local_reconcile_spawn_errors_and_spec_cancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_root = tmp_path / "runs"
    rt = JobRuntime(default_run_root_path=run_root)
    meta1 = _meta("jobreconcile", attempt_id="att001", pid=999999999, current_turn=1, active_tool="read_file", tokens={"prompt_tokens": 1, "completion_tokens": 1, "reasoning_tokens": 0}, patch_path=None, changed_files=[], base_commit=None)
    res1 = {"job_id": "jobreconcile", "attempt_id": "att001", "status": "ok", "error_message": None, "current_turn": 7, "tokens": {"prompt_tokens": 100, "completion_tokens": 20, "reasoning_tokens": 5}, "patch_path": "artifacts/p.patch", "changed_files": ["a.py"], "base_commit": "abc123"}
    job1_dir, job2_dir = run_root / "jobreconcile", run_root / "jobcancelpres"
    write_json(job1_dir / "meta.json", meta1)
    raw_res1 = json.dumps(res1, indent=2) + "\n"
    (job1_dir / "result.json").write_text(raw_res1, encoding="utf-8", newline="\n")
    with monkeypatch.context() as mp:
        mp.setattr(jobs_mod, "is_pid_alive", lambda _pid: False)
        rec = rt.status("jobreconcile")
    assert rec["state"] == "ok" and rec["current_turn"] == 7 and rec["active_tool"] is None
    assert rec["tokens"] == {"prompt_tokens": 100, "completion_tokens": 20, "reasoning_tokens": 5}
    assert rec["patch_path"] == "artifacts/p.patch" and rec["changed_files"] == ["a.py"] and rec["base_commit"] == "abc123"
    assert (job1_dir / "result.json").read_text(encoding="utf-8") == raw_res1

    write_json(job2_dir / "meta.json", {**meta1, "job_id": "jobcancelpres", "attempt_id": "att002"})
    raw_res2 = json.dumps({**res1, "job_id": "jobcancelpres", "attempt_id": "att002"})
    (job2_dir / "result.json").write_text(raw_res2, encoding="utf-8", newline="\n")
    out2 = rt._commit_terminal_if_current(job2_dir, expected_attempt_id="att002", terminal_state="cancelled", error_kind="cancelled", error_message="Job cancelled.")
    assert out2 is not None and out2["state"] == "ok" and (job2_dir / "result.json").read_text(encoding="utf-8") == raw_res2

    repo = tmp_path / "repo"
    init_git_repo(repo)
    rt_spawn = JobRuntime(default_run_root_path=tmp_path / "spawn_runs")
    rt_spawn.register_mechanism(MechanismSpec(name="noop", resumable=True, runner=lambda _ctx: asyncio.sleep(0, result=MechanismOutcome(status="ok", messages=[{"role": "assistant", "content": "ok"}]))))
    orig_spawn = rt_spawn._spawn_local_task
    rt_spawn._spawn_local_task = lambda _p: (_ for _ in ()).throw(RuntimeError("spawn exploded"))  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="spawn exploded"):
        await rt_spawn.start("noop", payload={}, preset="p", target_root=repo)
    start_dir = list((tmp_path / "spawn_runs").iterdir())[0]
    assert _rjson(start_dir / "meta.json")["state"] == "error" and _rjson(start_dir / "result.json")["error_kind"] == "spawn_error"

    with pytest.raises(RuntimeError, match="spawn exploded"):
        await rt_spawn.run_existing_spec({"job_id": "specspawn1", "mechanism": "noop", "preset": "p", "target_root": str(repo), "payload": {}}, run_root=tmp_path / "spawn_spec_runs")
    assert _rjson(tmp_path / "spawn_spec_runs" / "specspawn1" / "result.json")["error_kind"] == "spawn_error"

    write_json(start_dir / "messages.json", [{"role": "user", "content": "hi"}])
    orig_unlink = Path.unlink
    with monkeypatch.context() as mp:
        mp.setattr(Path, "unlink", lambda self, missing_ok=False: (_ for _ in ()).throw(OSError("locked on windows")) if self.name == "result.json" else orig_unlink(self, missing_ok=missing_ok))
        with pytest.raises(RuntimeError, match="spawn exploded"):
            await rt_spawn.resume(start_dir.name, "again")
        assert _rjson(start_dir / "result.json")["attempt_id"] == _rjson(start_dir / "meta.json")["attempt_id"]
        assert _rjson(start_dir / "result.json")["error_kind"] == "spawn_error"

        rt_spawn._spawn_local_task = orig_spawn  # type: ignore[method-assign]
        write_json(start_dir / "result.json", {"job_id": start_dir.name, "attempt_id": "old_att", "status": "ok"})
        hold = asyncio.Event()

        async def _hold_runner(_ctx: Any) -> MechanismOutcome:
            await hold.wait()
            return MechanismOutcome(status="ok", messages=[{"role": "assistant", "content": "done"}])

        rt_spawn.register_mechanism(MechanismSpec(name="noop", resumable=True, runner=_hold_runner), replace=True)
        handle = await rt_spawn.resume(start_dir.name, "hold")
        with pytest.raises(RuntimeError, match="Stale result.json"):
            rt_spawn.result(handle.job_id)
        hold.set()
    assert (await rt_spawn.wait(handle.job_id))["status"] == "ok"

    leg_dir = tmp_path / "legacy_runs" / "legjob"
    write_json(leg_dir / "meta.json", {"job_id": "legjob", "state": "ok"})
    write_json(leg_dir / "result.json", {"job_id": "legjob", "status": "ok"})
    assert rt_spawn.result("legjob", run_root=tmp_path / "legacy_runs")["status"] == "ok"
    write_json(leg_dir / "meta.json", {"job_id": "legjob", "attempt_id": "tagged", "state": "ok"})
    with pytest.raises(RuntimeError, match="Stale result.json"):
        rt_spawn.result("legjob", run_root=tmp_path / "legacy_runs")

    entered = asyncio.Event()

    async def _hang(_ctx: JobContext) -> MechanismOutcome:
        entered.set()
        await asyncio.sleep(30)
        return MechanismOutcome(status="ok")

    rt.register_mechanism(MechanismSpec(name="hang", resumable=False, runner=_hang))
    spec_task = asyncio.create_task(rt.run_existing_spec({"job_id": "spec_cancel", "mechanism": "hang", "preset": "p", "target_root": str(repo)}, run_root=run_root))
    await entered.wait()
    spec_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await spec_task
    assert rt.status("spec_cancel", run_root=run_root)["state"] == "cancelled"


async def test_local_cancelled_summary_and_trajectory_proxy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered = asyncio.Event()
    partial_ws = WorkerSummary(operator="subagent", turns=[TurnMetrics(prompt_tokens=11, completion_tokens=7)], compaction_prompt_tokens=13)

    async def _fake_job_worker(*_args: Any, **kwargs: Any) -> WorkerResult:
        entered.set()
        try:
            await asyncio.sleep(5.0)
        except asyncio.CancelledError:
            if kwargs["hooks"].on_summary is not None:
                kwargs["hooks"].on_summary(partial_ws)
            raise
        raise AssertionError("unreachable")

    monkeypatch.setattr(jobs_mod, "dispatch_one", _fake_job_worker)
    run_root = tmp_path / "runs"
    rt = JobRuntime(base_url="http://mock-job.local/v1", default_run_root_path=run_root)
    handle = await rt.start("subagent", target_root=tmp_path, preset="tier-a", payload={"prompt": "wait"}, plane="local", workspace="inherit")
    await asyncio.wait_for(entered.wait(), timeout=5.0)
    await rt.cancel(handle.job_id, run_root=run_root)
    res_data = _rjson(handle.run_dir / "result.json")
    assert res_data["status"] == "cancelled" and res_data["summary"]["compaction_prompt_tokens"] == 13 and len(res_data["summary"]["turns"]) == 1

    seen_flush, traj_path = [], tmp_path / "proxy.jsonl"
    base = TrajectoryWriter(traj_path, flush_each_turn=False)
    orig = base.record
    base.record = lambda event, *, flush=None: (seen_flush.append(flush), orig(event, flush=flush))[1]  # type: ignore[method-assign]
    proxy = jobs_mod._CumulativeTrajectoryProxy(base, turn_offset=5, resume_count=2)
    try:
        proxy.record({"event": "turn", "turn": 1, "messages": [{"role": "user", "content": "hi"}]}, flush=True)
        proxy.record({"event": "compaction", "turn": 2, "messages": [{"role": "user", "content": "hi"}]}, flush=False)
        assert base.flush_each_turn is False and seen_flush == [True, False]
    finally:
        proxy.close()
    lines = read_jsonl(traj_path)
    assert [ln["turn"] for ln in lines] == [6, 7] and all("messages" not in ln and ln["resume_count"] == 2 for ln in lines)


def test_local_strict_json_tokens_and_commit_serialization_guards(tmp_path: Path) -> None:
    for idx, raw in enumerate((
        '{"attempt_id": "a1", "status": "ok", "x": NaN}',
        '{"attempt_id": "a1", "status": ["ok"]}',
        '{"attempt_id": "a1", "status": "ok", "tokens": {"prompt_tokens": true}}',
        '{"attempt_id": "a1", "status": "ok", "value": 1e400}',
    )):
        bad_file = tmp_path / f"bad_{idx}.json"
        bad_file.write_text(raw, encoding="utf-8")
        assert jobs_mod._read_valid_result(bad_file, "a1") == ("corrupt", None)

    norm = jobs_mod._normalize_tokens
    for bad in (True, "12", 1.5, object()):
        with pytest.raises(TypeError):
            norm({"prompt_tokens": bad})
    with pytest.raises(ValueError):
        norm({"completion_tokens": -1})
    assert norm({"prompt_tokens": 5, "completion_tokens": 0}) == {"prompt_tokens": 5, "completion_tokens": 0, "reasoning_tokens": 0}

    rt = JobRuntime(base_url="http://127.0.0.1:8190/v1", default_run_root_path=tmp_path)
    cyc: list[Any] = []
    cyc.append(cyc)
    deep: Any = "leaf"
    for _ in range(1200):
        deep = [deep]
    for label, bad_val in (("nan", float("nan")), ("type_error", {("bad", "key"): "v"}), ("cyclic", cyc), ("recursion_error", deep)):
        jdir = tmp_path / f"job_{label}"
        write_json(jdir / "meta.json", _meta(f"job_{label}", attempt_id="a1"))
        fresh = rt._commit_terminal_if_current(jdir, expected_attempt_id="a1", terminal_state="ok", result_payload={"job_id": f"job_{label}", "attempt_id": "a1", "status": "ok", "result": bad_val})
        assert fresh is not None and fresh["state"] == "error", label
        assert rt.result(f"job_{label}", run_root=tmp_path)["error_kind"] == "result_serialization_error", label
