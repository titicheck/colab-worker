"""Offline unit and integration tests for colab_worker.mechanisms.jobs."""

from __future__ import annotations

import asyncio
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
from conftest import init_git_repo, run_async

from colab_worker.core.client import ClientConfig, InferenceClient, PresetSpec, ProfileRegistry
from colab_worker.core.tools import ProcessTracker
from colab_worker.core.trajectory import TrajectoryWriter, TurnMetrics, WorkerSummary
from colab_worker.core.worker import AdaptiveConcurrencyController, ConcurrencyPolicy, WorkerPolicy, WorkerResult
from colab_worker.mechanisms import dispatch as dispatch_mod
from colab_worker.mechanisms import jobs as jobs_mod
from colab_worker.mechanisms import (
    JobContext,
    JobRuntime,
    MechanismOutcome,
    MechanismSpec,
    is_pid_alive,
)


def _make_reg() -> ProfileRegistry:
    reg = ProfileRegistry(auto_discover=False)
    reg.register_preset(
        PresetSpec(
            name="p-test",
            reasoning_effort=None,
            thinking_token_budget=1024,
            max_tokens=2048,
        )
    )
    return reg


def _models_resp() -> httpx.Response:
    return httpx.Response(
        200,
        json={"object": "list", "data": [{"id": "mock", "max_model_len": 131072}]},
    )


def _chat_resp(
    content: str = "ok",
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
    reasoning_tokens: int = 1,
) -> httpx.Response:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    return httpx.Response(
        200,
        json={
            "id": "c",
            "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if tool_calls else "stop"}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
            },
        },
        headers={"content-type": "application/json"},
    )


def _tc(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


class FakeRemoteRunner:
    """Domain-local remote runner fake with optional _remote_path_state capability (S3:W-01)."""

    def __init__(self, *, include_path_state: bool = True) -> None:
        self.include_path_state = include_path_state
        self.fail_launch = False
        self.fail_resume = False
        self.fail_pull = False
        self.missing_result = False
        self.remote_liveness = "UNKNOWN"
        self.archive_state = "UNKNOWN"
        self.last_spec: dict[str, Any] = {}

    def __getattribute__(self, name: str) -> Any:
        if name == "_remote_path_state" and not object.__getattribute__(self, "include_path_state"):
            raise AttributeError(name)
        return object.__getattribute__(self, name)

    def remote_job_dir(self, job_id: str) -> str:
        return f"/remote/{job_id}"

    async def liveness(self, job_id: str) -> str:
        return self.remote_liveness

    async def _remote_path_state(self, remote_path: str, test_flag: str = "-f") -> str:
        return self.archive_state

    async def launch_job(
        self,
        *,
        job_id: str,
        job_spec: dict[str, Any],
        target_root: Any,
        upload_snapshot: bool = True,
    ) -> str:
        self.last_spec = dict(job_spec)
        if self.fail_launch:
            raise RuntimeError("launch boom")
        return f"/remote/{job_id}"

    async def prepare_resume(
        self,
        *,
        job_id: str,
        job_spec: dict[str, Any],
        target_root: str,
        local_job_dir: Path,
        permission_mode: str,
    ) -> str:
        rstate = await self.liveness(job_id)
        if rstate != "DEAD":
            raise RuntimeError(f"Cannot resume remote job {job_id!r}: remote liveness is {rstate!r} (expected 'DEAD').")
        self.last_spec = dict(job_spec)
        if self.fail_resume:
            raise RuntimeError("resume boom")
        return f"/remote/{job_id}"

    async def wait_and_pull(self, job_id: str, local_job_dir: Path) -> None:
        if self.fail_pull:
            raise RuntimeError("pull boom")
        if self.missing_result:
            return
        jobs_mod._atomic_write_json(
            local_job_dir / "result.json",
            {
                "job_id": job_id,
                "attempt_id": self.last_spec.get("attempt_id"),
                "mechanism": "subagent",
                "plane": "remote",
                "workspace": "inherit",
                "status": "ok",
                "result": "remote-ok",
                "text": "remote-ok",
                "current_turn": 4,
                "tokens": {"prompt_tokens": 111, "completion_tokens": 22, "reasoning_tokens": 3},
                "patch_path": "artifacts/remote.patch",
                "changed_files": ["app.txt"],
                "base_commit": "abc123",
                "error_message": None,
            },
        )

    async def cancel_job(self, job_id: str) -> bool:
        return True


# ---------------------------------------------------------------------------
# Public surface, local worktree self-commit, cumulative resume, dead PID
# ---------------------------------------------------------------------------


def test_job_runtime_surface_worktree_self_commit_resume_and_dead_pid(tmp_path: Path) -> None:
    sig = inspect.signature(JobRuntime.submit)
    assert list(sig.parameters) == [
        "self",
        "prompt",
        "preset",
        "target_root",
        "permission_mode",
        "workspace",
        "run_root",
        "plane",
        "role",
        "allowed_roots",
    ]

    assert is_pid_alive(os.getpid()) is True
    assert is_pid_alive(-1) is False
    assert is_pid_alive(99999999) is False

    repo = tmp_path / "repo"
    base_sha = init_git_repo(repo)
    run_root = tmp_path / "runs"
    step = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/models"):
            return _models_resp()
        if req.url.path.endswith("/metrics"):
            return httpx.Response(404)
        step["n"] += 1
        if step["n"] == 1:
            return _chat_resp("first done", prompt_tokens=100, completion_tokens=20, reasoning_tokens=5)
        if step["n"] == 2:
            return _chat_resp("second done", prompt_tokens=150, completion_tokens=25, reasoning_tokens=7)
        if step["n"] == 3:
            return _chat_resp(
                "",
                tool_calls=[
                    _tc("w1", "write_file", {"path": "added.txt", "content": "new file\n"}),
                    _tc("b1", "bash", {"command": 'git add added.txt && git commit -q -m "subagent commit"'}),
                ],
                prompt_tokens=200,
                completion_tokens=30,
                reasoning_tokens=10,
            )
        return _chat_resp("committed", prompt_tokens=50, completion_tokens=5, reasoning_tokens=2)

    async def _run() -> None:
        ctrl = AdaptiveConcurrencyController("http://127.0.0.1:8782/v1", transport=httpx.MockTransport(handler))
        async with InferenceClient(
            ClientConfig(base_url="http://127.0.0.1:8782/v1", stream=False),
            registry=_make_reg(),
            transport=httpx.MockTransport(handler),
        ) as client:
            rt = JobRuntime(
                base_url="http://127.0.0.1:8782/v1",
                client=client,
                controller=ctrl,
                default_run_root_path=run_root,
                shell_mode="bash" if os.name == "nt" else "auto",
            )

            async def dummy_runner(ctx: JobContext) -> MechanismOutcome:
                return MechanismOutcome(status="ok", result={"echo": ctx.payload["x"]}, text="dummy")

            rt.register_mechanism(MechanismSpec(name="dummy", resumable=False, runner=dummy_runner))
            dh = await rt.start("dummy", payload={"x": 7}, preset="p-test", target_root=repo)
            dres = await rt.wait(dh.job_id)
            assert dres["result"] == {"echo": 7}
            with pytest.raises(ValueError, match="not resumable"):
                await rt.resume(dh.job_id, "nope")

            h_clean = await rt.submit("q1", "p-test", repo, "read_only", "worktree", run_root)
            r_clean = await rt.wait(h_clean.job_id, run_root=run_root)
            assert r_clean["status"] == "ok"
            assert not (h_clean.run_dir / "worktree").exists()
            assert {p.name for p in h_clean.run_dir.iterdir()} == {
                "meta.json",
                "trajectory.jsonl",
                "messages.json",
                "result.json",
            }
            m1 = rt.status(h_clean.job_id, run_root=run_root)
            assert m1["current_turn"] == 1 and m1["resume_count"] == 0 and m1["tokens"]["prompt_tokens"] == 100

            await rt.resume(h_clean.job_id, "q2", run_root=run_root)
            await rt.wait(h_clean.job_id, run_root=run_root)
            m2 = rt.status(h_clean.job_id, run_root=run_root)
            assert m2["current_turn"] == 2
            assert m2["resume_count"] == 1
            assert m2["tokens"]["prompt_tokens"] == 250
            assert not (h_clean.run_dir / "worktree").exists()

            h_wt = await rt.submit("commit a file", "p-test", repo, "coding", "worktree", run_root)
            r_wt = await rt.wait(h_wt.job_id, run_root=run_root)
            assert r_wt["status"] == "ok"
            assert (h_wt.run_dir / "worktree").exists()
            assert r_wt["patch_path"] == "artifacts/worktree.patch"
            assert "added.txt" in r_wt["changed_files"]
            assert "new file" in (h_wt.run_dir / "artifacts" / "worktree.patch").read_text(encoding="utf-8")
            cur_repo_sha = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
            ).stdout.strip()
            assert cur_repo_sha == base_sha
            assert not (repo / "added.txt").exists()

            rt.cleanup(h_wt.job_id, run_root=run_root)
            assert not (h_wt.run_dir / "worktree").exists()

            dead_dir = run_root / "deadjob"
            dead_dir.mkdir(parents=True)
            (dead_dir / "meta.json").write_text(
                json.dumps({"job_id": "deadjob", "mechanism": "subagent", "plane": "local", "state": "running", "pid": 99999999}),
                encoding="utf-8",
            )
            assert rt.status("deadjob", run_root=run_root)["state"] == "interrupted"

    run_async(_run())
    assert not (Path(os.environ["COLAB_WORKER_HOME"]) / "index.jsonl").exists()


# ---------------------------------------------------------------------------
# Commit barrier, remote sync (including S3:W-01 path_state toggle), cross-process
# ---------------------------------------------------------------------------


def test_job_runtime_barrier_remote_sync_shield_cross_process_and_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from colab_worker.mechanisms.jobs import _filter_main_repo_from_allowed_roots

    assert is_pid_alive(True) is False
    assert is_pid_alive(False) is False
    assert is_pid_alive(None) is False
    assert is_pid_alive(0) is False
    assert is_pid_alive(-1) is False
    assert is_pid_alive(0xFFFFFFFF + 1) is False
    if os.name == "nt":
        assert jobs_mod._KERNEL32 is not None
        assert jobs_mod._KERNEL32 is not __import__("ctypes").windll.kernel32

    repo = tmp_path / "parent" / "repo"
    repo_sub = repo / "sub"
    repo_sub.mkdir(parents=True)
    wt = tmp_path / "wt"
    wt.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    filtered = _filter_main_repo_from_allowed_roots(wt, repo, repo, [repo_sub, tmp_path / "parent", tmp_path, other])
    assert filtered == [str(wt), str(other)]

    write_order: list[str] = []
    real_atomic = jobs_mod._atomic_write_json

    def spy_atomic(path: Path, data: Any) -> None:
        if path.name in ("result.json", "meta.json"):
            if path.name == "result.json" or (
                isinstance(data, dict) and data.get("state") in {"ok", "error", "cancelled", "interrupted"}
            ):
                write_order.append(path.name)
        real_atomic(path, data)

    monkeypatch.setattr(jobs_mod, "_atomic_write_json", spy_atomic)

    run_root = tmp_path / "runs"
    init_git_repo(repo)
    gate = asyncio.Event()

    async def slow_dummy(ctx: JobContext) -> MechanismOutcome:
        await gate.wait()
        return MechanismOutcome(status="ok", result="slow-done", text="slow-done")

    async def _run_inproc() -> None:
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
        assert res["status"] == "ok" and res["plane"] == "local"
        assert write_order[-2:] == ["result.json", "meta.json"]

        assert (await rt.cancel(h.job_id, run_root=run_root))["state"] == "ok"

        gate.clear()
        h2 = await rt.start("slow", payload={}, preset="p-test", target_root=repo, run_root=run_root)
        await asyncio.sleep(0.02)
        assert (await rt.cancel(h2.job_id, run_root=run_root))["state"] == "cancelled"
        assert rt.result(h2.job_id, run_root=run_root)["status"] == "cancelled"

    run_async(_run_inproc())

    async def _run_remote_commit() -> None:
        fake = FakeRemoteRunner(include_path_state=True)
        rt_r = JobRuntime(
            remote_runner=fake,  # type: ignore[arg-type]
            default_run_root_path=run_root,
            include_batch_search_alias=True,
            compress_requests=True,
        )
        fake.fail_launch = True
        before_dirs = set(run_root.iterdir())
        with pytest.raises(RuntimeError, match="launch boom"):
            await rt_r.submit("hi", "p-test", repo, plane="remote", run_root=run_root)
        assert set(run_root.iterdir()) == before_dirs

        fake.fail_launch = False
        hr = await rt_r.submit("hi", "p-test", repo, plane="remote", run_root=run_root)
        assert fake.last_spec["compress_requests"] is True
        assert fake.last_spec["include_batch_search_alias"] is True
        assert rt_r.status(hr.job_id, run_root=run_root)["remote_job_dir"] == f"/remote/{hr.job_id}"

        rr = await rt_r.wait(hr.job_id, run_root=run_root)
        assert rr["plane"] == "remote"
        mr = rt_r.status(hr.job_id, run_root=run_root)
        assert mr["state"] == "ok"
        assert mr["current_turn"] == 4
        assert mr["tokens"]["prompt_tokens"] == 111
        assert mr["patch_path"] == "artifacts/remote.patch"
        assert mr["target_root"] == str(repo.resolve())

        (hr.run_dir / "messages.json").write_text("[]", encoding="utf-8")
        fake.remote_liveness = "DEAD"
        fake.fail_resume = True
        with pytest.raises(RuntimeError, match="resume boom"):
            await rt_r.resume(hr.job_id, "follow-up", run_root=run_root)
        mr_after = rt_r.status(hr.job_id, run_root=run_root)
        assert mr_after["state"] == "ok" and mr_after["resume_count"] == 0

        hr2 = await rt_r.submit("hi2", "p-test", repo, plane="remote", run_root=run_root)
        fake.fail_pull = True
        fake.remote_liveness = "UNKNOWN"
        fake.archive_state = "UNKNOWN"
        with pytest.raises(RuntimeError, match="pull boom"):
            await rt_r.wait(hr2.job_id, run_root=run_root)
        assert rt_r.status(hr2.job_id, run_root=run_root)["state"] == "running"

        fake.remote_liveness = "DEAD"
        fake.archive_state = "PRESENT"
        with pytest.raises(RuntimeError, match="pull boom"):
            await rt_r.wait(hr2.job_id, run_root=run_root)
        assert rt_r.status(hr2.job_id, run_root=run_root)["state"] == "running"

        fake.archive_state = "MISSING"
        with pytest.raises(RuntimeError, match="pull boom"):
            await rt_r.wait(hr2.job_id, run_root=run_root)
        assert rt_r.status(hr2.job_id, run_root=run_root)["state"] == "error"
        assert rt_r.result(hr2.job_id, run_root=run_root)["status"] == "error"

        hr3 = await rt_r.submit("hi3", "p-test", repo, plane="remote", run_root=run_root)
        fake.fail_pull = False
        fake.missing_result = True
        with pytest.raises(RuntimeError, match="without result.json"):
            await rt_r.wait(hr3.job_id, run_root=run_root)
        assert rt_r.status(hr3.job_id, run_root=run_root)["state"] == "error"

    run_async(_run_remote_commit())

    # S3:W-01: include_path_state=False exercises _probe_remote's UNKNOWN fallback (keeps state="running").
    async def _run_no_path_state() -> None:
        fake_no_ps = FakeRemoteRunner(include_path_state=False)
        assert not hasattr(fake_no_ps, "_remote_path_state")
        rt_np = JobRuntime(remote_runner=fake_no_ps, default_run_root_path=run_root)  # type: ignore[arg-type]
        hn = await rt_np.submit("hi-np", "p-test", repo, plane="remote", run_root=run_root)
        fake_no_ps.fail_pull = True
        fake_no_ps.remote_liveness = "DEAD"
        with pytest.raises(RuntimeError, match="pull boom"):
            await rt_np.wait(hn.job_id, run_root=run_root)
        assert rt_np.status(hn.job_id, run_root=run_root)["state"] == "running"

    run_async(_run_no_path_state())

    async def _run_cross_proc() -> None:
        rt = JobRuntime(default_run_root_path=run_root)
        for jid, bad_pid in (("bad_none", None), ("bad_bool", True)):
            d = run_root / jid
            d.mkdir(parents=True, exist_ok=True)
            real_atomic(d / "meta.json", {"job_id": jid, "mechanism": "subagent", "plane": "local", "state": "running", "pid": bad_pid})
            assert rt.status(jid, run_root=run_root)["state"] == "interrupted"

        dead_d = run_root / "dead_wait"
        dead_d.mkdir(parents=True, exist_ok=True)
        real_atomic(dead_d / "meta.json", {"job_id": "dead_wait", "mechanism": "subagent", "plane": "local", "state": "running", "pid": 99999999})
        with pytest.raises(RuntimeError, match="without result.json"):
            await rt.wait("dead_wait", run_root=run_root)

        live_d = run_root / "live_host"
        live_d.mkdir(parents=True, exist_ok=True)
        real_atomic(live_d / "meta.json", {"job_id": "live_host", "mechanism": "subagent", "plane": "local", "state": "running", "pid": os.getpid()})

        async def _finish_host() -> None:
            await asyncio.sleep(0.1)
            real_atomic(live_d / "result.json", {"job_id": "live_host", "status": "ok", "result": "host-done"})
            real_atomic(live_d / "meta.json", {"job_id": "live_host", "mechanism": "subagent", "plane": "local", "state": "ok", "pid": os.getpid()})

        t_host = asyncio.create_task(_finish_host())
        monkeypatch.setattr(jobs_mod, "_LOCAL_POLL_INTERVAL_S", 0.05)
        res_live = await rt.wait("live_host", run_root=run_root)
        await t_host
        assert res_live["result"] == "host-done"

        killed_calls: list[Any] = []
        orig_kill = os.kill
        monkeypatch.setattr(os, "kill", lambda p, sig: killed_calls.append((p, sig)))
        for jid, bad_pid in (("c_self", os.getpid()), ("c_zero", 0), ("c_neg", -1), ("c_bool", True)):
            d = run_root / jid
            d.mkdir(parents=True, exist_ok=True)
            real_atomic(d / "meta.json", {"job_id": jid, "mechanism": "subagent", "plane": "local", "state": "running", "pid": bad_pid})
            assert (await rt.cancel(jid, run_root=run_root))["state"] in {"cancelled", "interrupted"}
        assert killed_calls == []
        monkeypatch.setattr(os, "kill", orig_kill)

        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            real_d = run_root / "real_child"
            real_d.mkdir(parents=True, exist_ok=True)
            real_atomic(real_d / "meta.json", {"job_id": "real_child", "mechanism": "subagent", "plane": "local", "state": "running", "pid": child.pid})
            assert (await rt.cancel("real_child", run_root=run_root))["state"] == "cancelled"
            assert child.wait(timeout=5) is not None
        finally:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)

        patch_d = run_root / "wt_lost"
        (patch_d / "artifacts").mkdir(parents=True, exist_ok=True)
        real_atomic(
            patch_d / "meta.json",
            {
                "job_id": "wt_lost",
                "mechanism": "subagent",
                "plane": "local",
                "workspace": "worktree",
                "permission_mode": "coding",
                "state": "ok",
                "preset": "p-test",
                "role": "worker",
                "target_root": str(repo),
                "workspace_root": str(patch_d / "worktree"),
                "allowed_roots": [str(patch_d / "worktree")],
                "payload": {"prompt": "old"},
            },
        )
        (patch_d / "messages.json").write_text("[]", encoding="utf-8")
        (patch_d / "artifacts" / "worktree.patch").write_text("diff\n", encoding="utf-8")
        with pytest.raises(RuntimeError, match="dirty patch"):
            await rt.resume("wt_lost", "next", run_root=run_root)

        captured_initial: list[Any] = []

        async def capture_runner(ctx: JobContext) -> MechanismOutcome:
            captured_initial.append(ctx.initial_messages)
            return MechanismOutcome(status="ok", result="ok", text="ok")

        rt.register_mechanism(MechanismSpec(name="cap_sub", resumable=True, runner=capture_runner))
        empty_d = run_root / "empty_resume"
        empty_d.mkdir(parents=True, exist_ok=True)
        real_atomic(
            empty_d / "meta.json",
            {
                "job_id": "empty_resume",
                "mechanism": "cap_sub",
                "plane": "local",
                "workspace": "inherit",
                "permission_mode": "read_only",
                "state": "ok",
                "preset": "p-test",
                "role": "worker",
                "target_root": str(repo),
                "workspace_root": str(repo),
                "allowed_roots": [str(repo)],
                "payload": {"prompt": "old"},
            },
        )
        (empty_d / "messages.json").write_text("[]", encoding="utf-8")
        he = await rt.resume("empty_resume", "fresh", run_root=run_root)
        await rt.wait(he.job_id, run_root=run_root)
        assert captured_initial == [None]

        async def fake_multi(ctx: JobContext) -> MechanismOutcome:
            ctx.hooks.on_event(
                {"event": "turn", "turn": 5, "prompt_tokens": 10, "completion_tokens": 5, "reasoning_tokens": 1, "messages": [{"role": "user", "content": "subworker"}]}
            )
            return MechanismOutcome(status="ok", result="multi-ok", text="multi-ok")

        rt.register_mechanism(MechanismSpec(name="workflow", resumable=False, runner=fake_multi), replace=True)
        hm = await rt.start("workflow", payload={}, preset="p-test", target_root=repo, run_root=run_root)
        await rt.wait(hm.job_id, run_root=run_root)
        mm = rt.status(hm.job_id, run_root=run_root)
        assert mm["current_turn"] == 0 and mm["tokens"]["prompt_tokens"] == 10
        assert json.loads((hm.run_dir / "messages.json").read_text(encoding="utf-8")) == []

    run_async(_run_cross_proc())


# ---------------------------------------------------------------------------
# Attempt-id cancel barriers, status race, cleanup truthfulness, trajectory proxy
# ---------------------------------------------------------------------------


def test_attempt_id_cancel_barriers_cleanup_and_trajectory_proxy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(jobs_mod, "_REMOTE_CANCEL_GRACE_S", 0.05)
    monkeypatch.setattr(jobs_mod, "_REMOTE_CANCEL_POLL_S", 0.01)
    monkeypatch.setattr(jobs_mod, "_CROSS_PROC_CANCEL_GRACE_S", 0.05)
    monkeypatch.setattr(jobs_mod, "_CROSS_PROC_CANCEL_KILL_GRACE_S", 0.05)
    monkeypatch.setattr(jobs_mod, "_CROSS_PROC_CANCEL_POLL_S", 0.01)

    repo = tmp_path / "repo"
    init_git_repo(repo)
    run_root = tmp_path / "runs"
    run_root.mkdir()
    rt_guard = JobRuntime(default_run_root_path=run_root)

    for bad_id in ("", ".", "..", "a/b", "a\\b", "a\x00b"):
        with pytest.raises(ValueError, match="Invalid job_id"):
            rt_guard._resolve_job_dir(bad_id, run_root)

    with pytest.raises(ValueError):
        run_async(rt_guard.run_existing_spec({"job_id": "CON", "target_root": str(tmp_path), "preset": "p"}, run_root=run_root))

    if os.name == "nt":
        proc_259 = subprocess.Popen([sys.executable, "-c", "raise SystemExit(259)"])
        proc_259.wait(timeout=5)
        assert is_pid_alive(proc_259.pid) is False

    # cleanup(remove_job_dir=True) truthful when rmtree leaves dir; remove_job_dir=False doesn't rewrite meta.json.
    clean_d = run_root / "clean_fail"
    clean_d.mkdir()
    jobs_mod._atomic_write_json(
        clean_d / "meta.json",
        {"job_id": "clean_fail", "mechanism": "subagent", "plane": "local", "state": "ok", "pid": 1},
    )
    with monkeypatch.context() as mp:
        mp.setattr(jobs_mod.shutil, "rmtree", lambda *_a, **_kw: None)
        res_clean = rt_guard.cleanup("clean_fail", run_root=run_root, remove_job_dir=True)
    assert res_clean["removed_job_dir"] is False and res_clean["cleaned"] is False

    jclean = run_root / "jclean"
    jclean.mkdir()
    meta_path = jclean / "meta.json"
    meta_path.write_text(json.dumps({"job_id": "jclean", "state": "ok", "updated_at": "2020-01-01T00:00:00+00:00"}), encoding="utf-8", newline="\n")
    before_bytes = meta_path.read_bytes()
    assert rt_guard.cleanup("jclean", run_root=run_root, remove_job_dir=False) == {
        "job_id": "jclean",
        "cleaned": True,
        "removed_job_dir": False,
    }
    assert meta_path.read_bytes() == before_bytes

    # status() re-read race preserves concurrent terminal "ok".
    race_d = run_root / "status_race"
    race_d.mkdir()
    jobs_mod._atomic_write_json(race_d / "meta.json", {"job_id": "status_race", "mechanism": "subagent", "plane": "local", "state": "running", "pid": 99999998})
    orig_is_alive = jobs_mod.is_pid_alive

    def _race_alive(pid: Any) -> bool:
        if pid == 99999998:
            jobs_mod._atomic_write_json(race_d / "meta.json", {"job_id": "status_race", "mechanism": "subagent", "plane": "local", "state": "ok", "pid": 99999998})
            return False
        return orig_is_alive(pid)

    with monkeypatch.context() as mp:
        mp.setattr(jobs_mod, "is_pid_alive", _race_alive)
        assert rt_guard.status("status_race", run_root=run_root)["state"] == "ok"

    # start() rolls back newly created worktree on setup failure.
    with monkeypatch.context() as mp:
        mp.setattr(rt_guard, "_build_meta", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("meta boom")))
        with pytest.raises(RuntimeError, match="meta boom"):
            run_async(rt_guard.start("subagent", payload={"prompt": "x"}, preset="p", target_root=repo, workspace="worktree", run_root=run_root))
    wt_list = subprocess.check_output(["git", "worktree", "list"], cwd=str(repo), text=True)
    assert "worktree" not in wt_list or wt_list.count("\n") == 1

    async def _run_barriers() -> None:
        class _W3Remote:
            def __init__(self) -> None:
                self.state = "DEAD"
                self.pull_result: dict[str, Any] | None = None

            def remote_job_dir(self, job_id: str) -> str:
                return f"/r/{job_id}"

            async def liveness(self, _job_id: str) -> str:
                return self.state

            async def _remote_path_state(self, _p: str, _f: str = "-f") -> str:
                return "MISSING"

            async def cancel_job(self, _job_id: str) -> bool:
                return False

            async def pull_artifacts(self, _job_id: str, local_dir: Path) -> list[str]:
                if self.pull_result is not None:
                    jobs_mod._atomic_write_json(local_dir / "result.json", self.pull_result)
                return []

        w3_rem = _W3Remote()
        rt_rem = JobRuntime(remote_runner=w3_rem, default_run_root_path=run_root)  # type: ignore[arg-type]

        no_rem_d = run_root / "no_rem"
        no_rem_d.mkdir()
        jobs_mod._atomic_write_json(no_rem_d / "meta.json", {"job_id": "no_rem", "attempt_id": "a0", "mechanism": "subagent", "plane": "remote", "state": "running"})
        with pytest.raises(RuntimeError, match="remote_runner is not configured"):
            await JobRuntime(default_run_root_path=run_root).cancel("no_rem", run_root=run_root)

        rc_alive_d = run_root / "rc_alive"
        rc_alive_d.mkdir()
        jobs_mod._atomic_write_json(rc_alive_d / "meta.json", {"job_id": "rc_alive", "attempt_id": "a1", "mechanism": "subagent", "plane": "remote", "state": "running"})
        for stuck in ("ALIVE", "UNKNOWN"):
            w3_rem.state = stuck
            with pytest.raises(RuntimeError, match="could not be confirmed terminated"):
                await rt_rem.cancel("rc_alive", run_root=run_root)
            assert rt_rem.status("rc_alive", run_root=run_root)["state"] == "running"

        w3_rem.state = "DEAD"
        (rc_alive_d / "artifacts").mkdir()
        stale_patch = rc_alive_d / "artifacts" / "remote.patch"
        stale_patch.write_bytes(b"old patch")
        w3_rem.pull_result = {"job_id": "rc_alive", "attempt_id": "a1", "status": "ok", "result": "real-finish", "patch_path": None}
        assert (await rt_rem.cancel("rc_alive", run_root=run_root))["state"] == "ok"
        assert not stale_patch.exists()

        rc_syn_d = run_root / "rc_syn"
        rc_syn_d.mkdir()
        jobs_mod._atomic_write_json(rc_syn_d / "meta.json", {"job_id": "rc_syn", "attempt_id": "a2", "mechanism": "subagent", "plane": "remote", "state": "running"})
        w3_rem.pull_result = {"job_id": "rc_syn", "attempt_id": "WRONG_OLD", "status": "ok"}
        assert (await rt_rem.cancel("rc_syn", run_root=run_root))["state"] == "cancelled"
        assert rt_rem.result("rc_syn", run_root=run_root)["status"] == "cancelled"
        assert rt_rem.result("rc_syn", run_root=run_root)["attempt_id"] == "a2"

        with pytest.raises(RuntimeError, match="Stale result.json"):
            rt_rem._sync_remote_meta_from_result(
                rc_syn_d,
                {"job_id": "rc_syn", "attempt_id": "DIFFERENT", "state": "running"},
                result_data={"job_id": "rc_syn", "attempt_id": "WRONG_OLD", "status": "ok"},
            )

        xp_d = run_root / "xp_stuck"
        xp_d.mkdir()
        jobs_mod._atomic_write_json(xp_d / "meta.json", {"job_id": "xp_stuck", "attempt_id": "x1", "mechanism": "subagent", "plane": "local", "state": "running", "pid": os.getpid() + 100000})
        with monkeypatch.context() as mp:
            mp.setattr(jobs_mod, "is_pid_alive", lambda _p: True)
            mp.setattr(os, "kill", lambda *_a: None)
            mp.setattr(subprocess, "run", lambda *_a, **_kw: subprocess.CompletedProcess([], 0))
            with pytest.raises(RuntimeError, match="could not be confirmed terminated"):
                await rt_guard.cancel("xp_stuck", run_root=run_root)
            assert rt_guard.status("xp_stuck", run_root=run_root)["state"] == "running"

        started_evt = asyncio.Event()
        hold_evt = asyncio.Event()

        async def _hold_runner(ctx: JobContext) -> MechanismOutcome:
            ctx.hooks.on_event({"event": "compaction", "turn": 2, "prompt_tokens": 50, "completion_tokens": 10, "reasoning_tokens": 5})
            started_evt.set()
            await hold_evt.wait()
            return MechanismOutcome(status="ok", result="done")

        rt1 = JobRuntime(default_run_root_path=run_root)
        rt2 = JobRuntime(default_run_root_path=run_root)
        rt1.register_mechanism(MechanismSpec(name="hold", resumable=False, runner=_hold_runner))
        hh = await rt1.start("hold", payload={}, preset="p", target_root=repo, run_root=run_root)
        await started_evt.wait()
        assert rt1.has_active_task(hh.job_id, run_root=run_root) is True
        assert rt2.has_active_task(hh.job_id, run_root=run_root) is True
        m_mid = rt2.status(hh.job_id, run_root=run_root)
        assert m_mid["current_turn"] == 0
        assert m_mid["tokens"] == {"prompt_tokens": 50, "completion_tokens": 10, "reasoning_tokens": 5}
        assert (await rt2.cancel(hh.job_id, run_root=run_root))["state"] == "cancelled"
        assert rt1.has_active_task(hh.job_id, run_root=run_root) is False
        assert rt2.result(hh.job_id, run_root=run_root)["status"] == "cancelled"

        seen_init: list[Any] = []

        async def _cap_existing(ctx: JobContext) -> MechanismOutcome:
            seen_init.append(ctx.initial_messages)
            return MechanismOutcome(status="ok", result="ok")

        rt_ex = JobRuntime(default_run_root_path=run_root)
        rt_ex.register_mechanism(MechanismSpec(name="cap_ex", resumable=True, runner=_cap_existing))
        ex_d = run_root / "ex_empty"
        ex_d.mkdir()
        (ex_d / "messages.json").write_text("[]", encoding="utf-8")
        res_ex = await rt_ex.run_existing_spec(
            {"job_id": "ex_empty", "attempt_id": "ex_att1", "mechanism": "cap_ex", "preset": "p", "target_root": str(repo), "initial_messages_file": "messages.json"},
            run_root=run_root,
        )
        assert seen_init == [None] and res_ex["attempt_id"] == "ex_att1"

    run_async(_run_barriers())

    # _CumulativeTrajectoryProxy offsets both "turn" and "compaction" events.
    traj_path = tmp_path / "traj.jsonl"
    proxy = jobs_mod._CumulativeTrajectoryProxy(TrajectoryWriter(traj_path), turn_offset=5, resume_count=2)
    proxy.record({"event": "turn", "turn": 1, "messages": [{"role": "user", "content": "hi"}]})
    proxy.record({"event": "compaction", "turn": 2, "messages": [{"role": "user", "content": "hi"}]})
    proxy.close()
    lines = [json.loads(ln) for ln in traj_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [ln["turn"] for ln in lines] == [6, 7]
    assert all("messages" not in ln and ln["resume_count"] == 2 for ln in lines)


# ---------------------------------------------------------------------------
# Local lifecycle teardown, cross-loop cancel, closed-loop zombie, remote rollback
# ---------------------------------------------------------------------------


def test_lifecycle_teardown_cross_loop_remote_rollback_and_worktree_err(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_root = tmp_path / "runs"
    run_root.mkdir()
    ws = tmp_path / "ws"
    ws.mkdir()

    # Pre-entry cancel immediately after start().
    async def _test_pre_entry_cancel() -> None:
        entered = {"flag": False}

        async def _never_seen(_ctx: JobContext) -> MechanismOutcome:
            entered["flag"] = True
            return MechanismOutcome(status="ok")

        rt = JobRuntime(base_url="http://127.0.0.1:8190/v1", default_run_root_path=run_root)
        rt.register_mechanism(MechanismSpec(name="m_pre", resumable=True, runner=_never_seen))
        handle = await rt.start("m_pre", payload={}, preset="t", target_root=ws)
        assert (await rt.cancel(handle.job_id, run_root=run_root))["state"] == "cancelled"
        assert entered["flag"] is False
        assert rt.has_active_task(handle.job_id, run_root=run_root) is False
        assert jobs_mod._job_key(handle.run_dir) not in jobs_mod._ACTIVE_LOCAL_JOBS
        assert rt.result(handle.job_id, run_root=run_root)["status"] == "cancelled"

    run_async(_test_pre_entry_cancel())

    # KeyboardInterrupt inside _runner() commits interrupted & closes writer.
    captured_writer: list[Any] = []
    kbi_holder: dict[str, Any] = {}
    rt_kbi = JobRuntime(base_url="http://127.0.0.1:8190/v1", default_run_root_path=run_root)

    async def _kbi_runner(ctx: JobContext) -> MechanismOutcome:
        captured_writer.append(ctx.trajectory_writer._writer)
        raise KeyboardInterrupt("boom")

    rt_kbi.register_mechanism(MechanismSpec(name="m_kbi", resumable=False, runner=_kbi_runner))

    async def _test_base_exception_teardown() -> None:
        handle = await rt_kbi.start("m_kbi", payload={}, preset="t", target_root=ws)
        kbi_holder["handle"] = handle
        await jobs_mod._ACTIVE_LOCAL_JOBS[jobs_mod._job_key(handle.run_dir)].task

    with pytest.raises(KeyboardInterrupt):
        run_async(_test_base_exception_teardown())
    kh = kbi_holder["handle"]
    assert rt_kbi.status(kh.job_id, run_root=run_root)["state"] == "interrupted"
    assert rt_kbi.result(kh.job_id, run_root=run_root)["status"] == "interrupted"
    assert jobs_mod._job_key(kh.run_dir) not in jobs_mod._ACTIVE_LOCAL_JOBS
    assert captured_writer[0]._fh.closed is True

    # Empty messages never overwrite non-empty; OSError writing messages.json doesn't mask terminal commit.
    async def _test_messages_guards() -> None:
        orig_atomic = jobs_mod._atomic_write_json

        async def _ok_with_msgs(ctx: JobContext) -> MechanismOutcome:
            ctx.hooks.on_event({"event": "turn", "turn": 1, "messages": [{"role": "user", "content": "hi"}]})
            ctx.hooks.on_event({"event": "turn", "turn": 2, "messages": []})
            return MechanismOutcome(status="ok", result="done", messages=[])

        rt = JobRuntime(base_url="http://127.0.0.1:8190/v1", default_run_root_path=run_root)
        rt.register_mechanism(MechanismSpec(name="m_empty", resumable=True, runner=_ok_with_msgs))
        h1 = await rt.start("m_empty", payload={}, preset="t", target_root=ws)
        assert (await rt.wait(h1.job_id, run_root=run_root))["status"] == "ok"
        assert json.loads((h1.run_dir / "messages.json").read_text(encoding="utf-8")) == [{"role": "user", "content": "hi"}]

        async def _enospc_runner(_ctx: JobContext) -> MechanismOutcome:
            return MechanismOutcome(status="ok", result="saved", messages=[{"role": "assistant", "content": "x"}])

        def _fail_messages(path: Path, data: Any) -> None:
            if Path(path).name == "messages.json":
                raise OSError(28, "No space left on device")
            orig_atomic(path, data)

        rt2 = JobRuntime(base_url="http://127.0.0.1:8190/v1", default_run_root_path=run_root)
        rt2.register_mechanism(MechanismSpec(name="m_enospc", resumable=True, runner=_enospc_runner))
        with monkeypatch.context() as mp:
            mp.setattr(jobs_mod, "_atomic_write_json", _fail_messages)
            h2 = await rt2.start("m_enospc", payload={}, preset="t", target_root=ws)
            assert (await rt2.wait(h2.job_id, run_root=run_root))["status"] == "ok"
        assert rt2.status(h2.job_id, run_root=run_root)["state"] == "ok"

    run_async(_test_messages_guards())

    # Cross-loop wait/cancel fail fast strictly BEFORE kill_all; closed-loop zombie reaped.
    started_evt = threading.Event()
    handle_ready = threading.Event()
    stop_evt = threading.Event()
    holder: dict[str, Any] = {}
    kill_calls: list[str] = []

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
            entry = jobs_mod._ACTIVE_LOCAL_JOBS[jobs_mod._job_key(h.run_dir)]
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
    zombie_dir.mkdir(parents=True, exist_ok=True)
    jobs_mod._atomic_write_json(
        zombie_dir / "meta.json",
        {"job_id": "zombie_closed_loop", "attempt_id": "z1", "mechanism": "subagent", "plane": "local", "workspace": "inherit", "state": "running", "pid": os.getpid()},
    )

    class _FakeTask:
        def done(self) -> bool:
            return False

    jobs_mod._ACTIVE_LOCAL_JOBS[jobs_mod._job_key(zombie_dir)] = jobs_mod._LocalJobEntry(
        task=_FakeTask(),  # type: ignore[arg-type]
        tracker=ProcessTracker(),
        loop=dead_loop,
        attempt_id="z1",
    )
    assert rt_xl.has_active_task("zombie_closed_loop", run_root=run_root) is False
    assert rt_xl.status("zombie_closed_loop", run_root=run_root)["state"] == "interrupted"
    assert jobs_mod._job_key(zombie_dir) not in jobs_mod._ACTIVE_LOCAL_JOBS

    # Local cancel() re-raises caller cancellation.
    async def _test_cancel_caller_cancellation_reraise() -> None:
        entered = asyncio.Event()
        cancelling_started = asyncio.Event()

        async def _stubborn(_ctx: JobContext) -> MechanismOutcome:
            entered.set()
            try:
                await asyncio.sleep(10.0)
            except asyncio.CancelledError:
                cancelling_started.set()
                await asyncio.sleep(10.0)
            return MechanismOutcome(status="ok")

        rt = JobRuntime(base_url="http://127.0.0.1:8190/v1", default_run_root_path=run_root)
        rt.register_mechanism(MechanismSpec(name="m_stubborn", resumable=False, runner=_stubborn))
        h = await rt.start("m_stubborn", payload={}, preset="t", target_root=ws)
        await asyncio.wait_for(entered.wait(), timeout=2.0)
        cancel_task = asyncio.create_task(rt.cancel(h.job_id, run_root=run_root))
        await asyncio.wait_for(cancelling_started.wait(), timeout=2.0)
        cancel_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancel_task
        entry = jobs_mod._ACTIVE_LOCAL_JOBS.get(jobs_mod._job_key(h.run_dir))
        if entry is not None:
            entry.task.cancel()
            await asyncio.sleep(0)
            jobs_mod._ACTIVE_LOCAL_JOBS.pop(jobs_mod._job_key(h.run_dir), None)

    run_async(_test_cancel_caller_cancellation_reraise())

    # Remote _commit_remote_launch rollback on OSError + unlink order + corrupt result.json fail-closed.
    async def _test_remote_launch_rollback_and_corrupt_result() -> None:
        cancelled_ids: list[str] = []
        write_order: list[str] = []

        class _RR:
            async def launch_job(self, **_kw: Any) -> str:
                assert (run_root / _kw["job_id"]).is_dir()
                return f"/remote/{_kw['job_id']}"

            async def prepare_resume(self, **_kw: Any) -> str:
                return f"/remote/{_kw['job_id']}"

            async def liveness(self, _job_id: str) -> str:
                return "DEAD"

            async def cancel_job(self, job_id: str) -> None:
                cancelled_ids.append(job_id)

            async def wait_and_pull(self, job_id: str, job_dir: Path) -> None:
                (job_dir / "result.json").write_text("{corrupt", encoding="utf-8")

            def remote_job_dir(self, job_id: str) -> str:
                return f"/remote/{job_id}"

        rt_r = JobRuntime(base_url="http://127.0.0.1:8190/v1", default_run_root_path=run_root, remote_runner=_RR())  # type: ignore[arg-type]
        orig_atomic = jobs_mod._atomic_write_json

        def _fail_meta(path: Path, data: Any) -> None:
            if Path(path).name == "meta.json":
                raise OSError(28, "disk full")
            orig_atomic(path, data)

        with monkeypatch.context() as mp:
            mp.setattr(jobs_mod, "_atomic_write_json", _fail_meta)
            with pytest.raises(OSError):
                await rt_r.start("subagent", payload={"prompt": "hi"}, preset="t", target_root=ws, plane="remote")
        assert len(cancelled_ids) == 1

        rem_dir = run_root / "rem_res_rb"
        rem_dir.mkdir(parents=True, exist_ok=True)
        jobs_mod._atomic_write_json(
            rem_dir / "meta.json",
            {
                "job_id": "rem_res_rb",
                "attempt_id": "a1",
                "mechanism": "subagent",
                "plane": "remote",
                "workspace": "inherit",
                "permission_mode": "read_only",
                "preset": "t",
                "role": "worker",
                "target_root": str(ws),
                "workspace_root": str(ws),
                "allowed_roots": [str(ws)],
                "state": "ok",
                "payload": {"prompt": "p"},
            },
        )
        (rem_dir / "messages.json").write_text("[]", encoding="utf-8")
        (rem_dir / "result.json").write_text('{"status":"ok","attempt_id":"a1"}', encoding="utf-8")
        with monkeypatch.context() as mp:
            mp.setattr(jobs_mod, "_atomic_write_json", _fail_meta)
            with pytest.raises(OSError):
                await rt_r.resume("rem_res_rb", "again", run_root=run_root)
        assert "rem_res_rb" in cancelled_ids and (rem_dir / "result.json").is_file()

        def _record_meta(path: Path, data: Any) -> None:
            if Path(path).name == "meta.json":
                assert (rem_dir / "result.json").is_file()
                write_order.append("meta_before_unlink")
            orig_atomic(path, data)

        with monkeypatch.context() as mp:
            mp.setattr(jobs_mod, "_atomic_write_json", _record_meta)
            await rt_r.resume("rem_res_rb", "again2", run_root=run_root)
        assert write_order == ["meta_before_unlink"] and not (rem_dir / "result.json").exists()

        with pytest.raises(RuntimeError, match="Corrupt result.json"):
            await rt_r.wait("rem_res_rb", run_root=run_root)
        assert rt_r.status("rem_res_rb", run_root=run_root)["state"] == "error"

    run_async(_test_remote_launch_rollback_and_corrupt_result())

    # worktree_error preserved on non-ok job & escaping initial_messages_file rejected.
    async def _test_worktree_err_and_msg_escape() -> None:
        rt = JobRuntime(base_url="http://127.0.0.1:8190/v1", default_run_root_path=run_root)
        with pytest.raises(ValueError, match="escapes job directory"):
            await rt.run_existing_spec(
                {"job_id": "escape_msg", "mechanism": "subagent", "preset": "t", "target_root": str(ws), "initial_messages_file": "../outside.json"},
                run_root=run_root,
            )

        async def _fail_runner(_ctx: JobContext) -> MechanismOutcome:
            return MechanismOutcome(status="error", error_kind="boom", error_message="primary error")

        wt_job_dir = run_root / "wt_err_job"
        wt_job_dir.mkdir(parents=True, exist_ok=True)
        meta = rt._build_meta(
            job_id="wt_err_job",
            spec=MechanismSpec(name="m_wt", resumable=False, runner=_fail_runner),
            plane="local",
            workspace="worktree",
            permission_mode="coding",
            preset="t",
            role="worker",
            target_root=ws,
            workspace_root=ws,
            allowed_roots=[str(ws)],
            payload={},
            repo_top=ws,
            base_commit="abc",
            pid=os.getpid(),
        )
        jobs_mod._atomic_write_json(wt_job_dir / "meta.json", meta)
        rt.register_mechanism(MechanismSpec(name="m_wt", resumable=False, runner=_fail_runner))
        with monkeypatch.context() as mp:
            mp.setattr(jobs_mod, "_finalize_worktree", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("wt boom")))
            prepared = rt._prepare_local_runtime(
                spec=rt._get_mechanism("m_wt"),
                job_id="wt_err_job",
                job_dir=wt_job_dir,
                meta=meta,
                initial_messages=None,
                base_turn_offset=0,
                base_tokens_offset=jobs_mod._normalize_tokens(None),
            )
            rt._spawn_local_task(prepared)
            res = await rt.wait("wt_err_job", run_root=run_root)
        st = rt.status("wt_err_job", run_root=run_root)
        assert st["state"] == "error" and st["error"] == "primary error"
        assert "wt boom" in st["worktree_error"] and "wt boom" in res["worktree_error"]

    run_async(_test_worktree_err_and_msg_escape())


# ---------------------------------------------------------------------------
# Wave 4 F3 job runtime contracts: profile_env, alias, remote worktree, liveness count
# ---------------------------------------------------------------------------


def test_job_runtime_profile_env_remote_worktree_and_single_liveness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing_env = tmp_path / "does_not_exist.env"
    with pytest.raises(FileNotFoundError):
        JobRuntime(profile_env=missing_env, default_run_root_path=tmp_path / "runs")._build_controller()

    with monkeypatch.context() as mp:
        mp.setenv("COLAB_WORKER_BATCH_SEARCH_ALIAS", "true")
        rt_alias_env = JobRuntime(default_run_root_path=tmp_path / "runs")
        assert rt_alias_env._resolve_batch_search_alias() is True
        assert rt_alias_env._resolve_batch_search_alias({"include_batch_search_alias": False}) is False
        assert JobRuntime(include_batch_search_alias=False, default_run_root_path=tmp_path / "runs")._resolve_batch_search_alias() is False
        mp.delenv("COLAB_WORKER_BATCH_SEARCH_ALIAS", raising=False)
        assert rt_alias_env._resolve_batch_search_alias() is False

    async def _run_runtime_w4() -> None:
        launch_calls = 0
        liveness_calls = 0
        run_root = tmp_path / "w4_runs"
        repo = tmp_path / "w4_repo"
        repo.mkdir()

        class _CountingRemoteRunner:
            def __init__(self) -> None:
                self.state = "DEAD"

            def remote_job_dir(self, job_id: str) -> str:
                return f"/remote/{job_id}"

            async def liveness(self, job_id: str) -> str:
                nonlocal liveness_calls
                liveness_calls += 1
                return self.state

            async def launch_job(self, **_kw: Any) -> str:
                nonlocal launch_calls
                launch_calls += 1
                return f"/remote/{_kw['job_id']}"

            async def prepare_resume(self, **kw: Any) -> str:
                rstate = await self.liveness(kw["job_id"])
                if rstate != "DEAD":
                    raise RuntimeError(f"not dead: {rstate}")
                return f"/remote/{kw['job_id']}"

        runner = _CountingRemoteRunner()
        rt = JobRuntime(default_run_root_path=run_root, remote_runner=runner)  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="worktree"):
            await rt.start("subagent", payload={"prompt": "hi"}, preset="p-test", target_root=repo, plane="remote", workspace="worktree", run_root=run_root)
        assert launch_calls == 0

        with pytest.raises(ValueError, match="Unknown mechanism"):
            await rt.start("dispatch_many", payload={"tasks": []}, preset="p-test", target_root=repo, run_root=run_root)
        assert callable(dispatch_mod.dispatch_many)

        h = await rt.start("subagent", payload={"prompt": "first"}, preset="p-test", target_root=repo, plane="remote", run_root=run_root)
        (h.run_dir / "messages.json").write_text("[]", encoding="utf-8")
        meta_path = h.run_dir / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["state"] = "error"
        meta_path.write_text(json.dumps(meta), encoding="utf-8")

        runner.state = "ALIVE"
        liveness_calls = 0
        with pytest.raises(RuntimeError, match="not dead"):
            await rt.resume(h.job_id, "retry", run_root=run_root)
        assert liveness_calls == 1

        runner.state = "DEAD"
        liveness_calls = 0
        await rt.resume(h.job_id, "retry2", run_root=run_root)
        assert liveness_calls == 1

    run_async(_run_runtime_w4())


# ---------------------------------------------------------------------------
# Reconcile, spawn errors, transitions, worktree checks & policy forwarding
# ---------------------------------------------------------------------------


def test_reconcile_spawn_transition_worktree_wait_and_policy_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert "concurrency_policy" not in inspect.signature(JobRuntime.__init__).parameters

    run_root = tmp_path / "runs"
    rt = JobRuntime(default_run_root_path=run_root)
    job1_dir = run_root / "jobreconcile"
    job1_dir.mkdir(parents=True)
    meta1 = {
        "job_id": "jobreconcile",
        "attempt_id": "att001",
        "mechanism": "subagent",
        "plane": "local",
        "workspace": "inherit",
        "pid": 999999999,
        "state": "running",
        "current_turn": 1,
        "active_tool": "read_file",
        "tokens": {"prompt_tokens": 1, "completion_tokens": 1, "reasoning_tokens": 0},
        "patch_path": None,
        "changed_files": [],
        "base_commit": None,
    }
    result1 = {
        "job_id": "jobreconcile",
        "attempt_id": "att001",
        "status": "ok",
        "error_message": None,
        "current_turn": 7,
        "tokens": {"prompt_tokens": 100, "completion_tokens": 20, "reasoning_tokens": 5},
        "patch_path": "artifacts/p.patch",
        "changed_files": ["a.py"],
        "base_commit": "abc123",
    }
    (job1_dir / "meta.json").write_text(json.dumps(meta1), encoding="utf-8", newline="\n")
    raw_result1 = json.dumps(result1, indent=2) + "\n"
    (job1_dir / "result.json").write_text(raw_result1, encoding="utf-8", newline="\n")
    monkeypatch.setattr(jobs_mod, "is_pid_alive", lambda _pid: False)
    reconciled = rt.status("jobreconcile")
    assert reconciled["state"] == "ok" and reconciled["current_turn"] == 7 and reconciled["active_tool"] is None
    assert reconciled["tokens"] == {"prompt_tokens": 100, "completion_tokens": 20, "reasoning_tokens": 5}
    assert reconciled["patch_path"] == "artifacts/p.patch" and reconciled["changed_files"] == ["a.py"]
    assert reconciled["base_commit"] == "abc123"
    assert (job1_dir / "result.json").read_text(encoding="utf-8") == raw_result1

    job2_dir = run_root / "jobcancelpres"
    job2_dir.mkdir(parents=True)
    meta2 = {**meta1, "job_id": "jobcancelpres", "attempt_id": "att002", "state": "running"}
    res2 = {**result1, "job_id": "jobcancelpres", "attempt_id": "att002", "status": "ok"}
    (job2_dir / "meta.json").write_text(json.dumps(meta2), encoding="utf-8", newline="\n")
    raw_res2 = json.dumps(res2)
    (job2_dir / "result.json").write_text(raw_res2, encoding="utf-8", newline="\n")
    out2 = rt._commit_terminal_if_current(
        job2_dir,
        expected_attempt_id="att002",
        terminal_state="cancelled",
        error_kind="cancelled",
        error_message="Job cancelled.",
    )
    assert out2 is not None and out2["state"] == "ok"
    assert (job2_dir / "result.json").read_text(encoding="utf-8") == raw_res2

    repo = tmp_path / "wt_repo"
    head_sha = init_git_repo(repo, initial_file="pkg/a.txt", content="hello\n")
    untracked_sub = repo / "untracked_dir"
    untracked_sub.mkdir()
    wt_bad = tmp_path / "wt_runs" / "bad" / "worktree"
    with pytest.raises(ValueError, match="does not exist at commit"):
        jobs_mod._create_worktree(repo, untracked_sub, wt_bad, head_sha)
    assert not wt_bad.parent.exists()
    assert "wt_runs" not in subprocess.run(["git", "worktree", "list"], cwd=str(repo), capture_output=True, text=True, check=True).stdout
    wt_root = tmp_path / "wt_runs" / "ok_root" / "worktree"
    assert jobs_mod._create_worktree(repo, repo, wt_root, head_sha) == wt_root
    jobs_mod._remove_worktree_force(repo, wt_root)
    wt_sub = tmp_path / "wt_runs" / "ok_sub" / "worktree"
    assert jobs_mod._create_worktree(repo, repo / "pkg", wt_sub, head_sha) == wt_sub / "pkg"
    jobs_mod._remove_worktree_force(repo, wt_sub)

    async def _run_async_checks() -> None:
        rt_spawn = JobRuntime(default_run_root_path=tmp_path / "spawn_runs")
        rt_spawn.register_mechanism(
            MechanismSpec(
                name="noop",
                resumable=True,
                runner=lambda _ctx: asyncio.sleep(0, result=MechanismOutcome(status="ok", messages=[{"role": "assistant", "content": "ok"}])),
            )
        )
        orig_spawn = rt_spawn._spawn_local_task
        rt_spawn._spawn_local_task = lambda _p: (_ for _ in ()).throw(RuntimeError("spawn exploded"))  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="spawn exploded"):
            await rt_spawn.start("noop", payload={}, preset="p", target_root=repo)
        start_dirs = list((tmp_path / "spawn_runs").iterdir())
        assert len(start_dirs) == 1
        assert json.loads((start_dirs[0] / "meta.json").read_text(encoding="utf-8"))["state"] == "error"
        assert json.loads((start_dirs[0] / "result.json").read_text(encoding="utf-8"))["error_kind"] == "spawn_error"

        with pytest.raises(RuntimeError, match="spawn exploded"):
            await rt_spawn.run_existing_spec(
                {"job_id": "specspawn1", "mechanism": "noop", "preset": "p", "target_root": str(repo), "payload": {}},
                run_root=tmp_path / "spawn_spec_runs",
            )
        assert json.loads((tmp_path / "spawn_spec_runs" / "specspawn1" / "result.json").read_text(encoding="utf-8"))["error_kind"] == "spawn_error"

        (start_dirs[0] / "messages.json").write_text('[{"role":"user","content":"hi"}]', encoding="utf-8", newline="\n")
        orig_unlink = Path.unlink
        monkeypatch.setattr(Path, "unlink", lambda self, missing_ok=False: (_ for _ in ()).throw(OSError("locked on windows")) if self.name == "result.json" else orig_unlink(self, missing_ok=missing_ok))
        with pytest.raises(RuntimeError, match="spawn exploded"):
            await rt_spawn.resume(start_dirs[0].name, "again")
        res_after = json.loads((start_dirs[0] / "result.json").read_text(encoding="utf-8"))
        meta_after = json.loads((start_dirs[0] / "meta.json").read_text(encoding="utf-8"))
        assert res_after["attempt_id"] == meta_after["attempt_id"] and res_after["error_kind"] == "spawn_error"

        rt_spawn._spawn_local_task = orig_spawn  # type: ignore[method-assign]
        (start_dirs[0] / "result.json").write_text(json.dumps({"job_id": start_dirs[0].name, "attempt_id": "old_att", "status": "ok"}), encoding="utf-8", newline="\n")
        hold = asyncio.Event()

        async def _hold_runner(_ctx: Any) -> MechanismOutcome:
            await hold.wait()
            return MechanismOutcome(status="ok", messages=[{"role": "assistant", "content": "done"}])

        rt_spawn.register_mechanism(MechanismSpec(name="noop", resumable=True, runner=_hold_runner), replace=True)
        handle = await rt_spawn.resume(start_dirs[0].name, "hold")
        with pytest.raises(RuntimeError, match="Stale result.json"):
            rt_spawn.result(handle.job_id)
        hold.set()
        monkeypatch.setattr(Path, "unlink", orig_unlink)
        assert (await rt_spawn.wait(handle.job_id))["status"] == "ok"

        leg_dir = tmp_path / "legacy_runs" / "legjob"
        leg_dir.mkdir(parents=True)
        (leg_dir / "meta.json").write_text(json.dumps({"job_id": "legjob", "state": "ok"}), encoding="utf-8")
        (leg_dir / "result.json").write_text(json.dumps({"job_id": "legjob", "status": "ok"}), encoding="utf-8")
        assert rt_spawn.result("legjob", run_root=tmp_path / "legacy_runs")["status"] == "ok"
        (leg_dir / "meta.json").write_text(json.dumps({"job_id": "legjob", "attempt_id": "tagged", "state": "ok"}), encoding="utf-8")
        with pytest.raises(RuntimeError, match="Stale result.json"):
            rt_spawn.result("legjob", run_root=tmp_path / "legacy_runs")

        gate = asyncio.Event()
        entered = asyncio.Event()

        class _SlowRunner:
            async def prepare_resume(self, **_kwargs: Any) -> str:
                entered.set()
                await gate.wait()
                return "/remote/j"

            async def cancel_job(self, _jid: str) -> None:
                pass

        tr_root = tmp_path / "trans_runs"
        tr_dir = tr_root / "trjob1"
        tr_dir.mkdir(parents=True)
        (tr_dir / "meta.json").write_text(
            json.dumps(
                {
                    "job_id": "trjob1",
                    "attempt_id": "a1",
                    "mechanism": "subagent",
                    "plane": "remote",
                    "workspace": "inherit",
                    "permission_mode": "read_only",
                    "preset": "p",
                    "role": "worker",
                    "target_root": str(repo),
                    "state": "ok",
                    "payload": {"prompt": "hi"},
                }
            ),
            encoding="utf-8",
        )
        (tr_dir / "messages.json").write_text('[{"role":"user","content":"hi"}]', encoding="utf-8")
        rt_a = JobRuntime(default_run_root_path=tr_root, remote_runner=_SlowRunner())  # type: ignore[arg-type]
        rt_b = JobRuntime(default_run_root_path=tr_root, remote_runner=_SlowRunner())  # type: ignore[arg-type]
        resume_task = asyncio.create_task(rt_a.resume("trjob1", "go"))
        await entered.wait()
        try:
            with pytest.raises(RuntimeError, match="transitioning"):
                await rt_b.resume("trjob1", "dup")
            with pytest.raises(RuntimeError, match="transitioning"):
                rt_b.cleanup("trjob1")
            with pytest.raises(RuntimeError, match="transitioning"):
                await rt_b.cancel("trjob1")
        finally:
            gate.set()
        await resume_task
        assert jobs_mod._job_key(tr_dir) not in jobs_mod._TRANSITIONING_JOBS

        wt_cancel_root = tmp_path / "wt_cancel_runs"
        rt_wt = JobRuntime(default_run_root_path=wt_cancel_root)
        rt_wt.register_mechanism(MechanismSpec(name="slow", resumable=False, runner=lambda _ctx: asyncio.sleep(5, result=MechanismOutcome(status="ok"))))
        wt_h = await rt_wt.start("slow", payload={}, preset="p", target_root=repo, workspace="worktree")
        assert (wt_h.run_dir / "worktree").is_dir()
        assert (await rt_wt.cancel(wt_h.job_id))["state"] == "cancelled"
        assert not (wt_h.run_dir / "worktree").exists()

        rem_root = tmp_path / "rem_wait_runs"
        rt_no_rem = JobRuntime(default_run_root_path=rem_root)
        rj_run = rem_root / "remrun"
        rj_run.mkdir(parents=True)
        (rj_run / "meta.json").write_text(json.dumps({"job_id": "remrun", "attempt_id": "r1", "plane": "remote", "state": "running"}), encoding="utf-8")
        with pytest.raises(RuntimeError, match="remote_runner is not configured"):
            await rt_no_rem.wait("remrun")
        (rj_run / "meta.json").write_text(json.dumps({"job_id": "remrun", "attempt_id": "r1", "plane": "remote", "state": "ok"}), encoding="utf-8")
        (rj_run / "result.json").write_text(json.dumps({"job_id": "remrun", "attempt_id": "r1", "status": "ok"}), encoding="utf-8")
        assert (await rt_no_rem.wait("remrun"))["status"] == "ok"

    run_async(_run_async_checks())

    prof_env = tmp_path / "prof.env"
    prof_env.write_text("KV_PAUSE_THRESHOLD=0.86\nMAX_ADMIT_PER_WINDOW=3\n", encoding="utf-8", newline="\n")
    base_meta = {"job_id": "rempol1", "attempt_id": "p1", "mechanism": "subagent", "preset": "p", "permission_mode": "read_only", "role": "worker", "payload": {}}
    assert JobRuntime(profile_env=prof_env)._build_remote_spec(base_meta)["concurrency_policy"] == {
        "kv_pause_threshold": 0.86,
        "max_admit_per_window": 3,
    }
    inj_ctrl = AdaptiveConcurrencyController("http://127.0.0.1:9999/v1", policy=ConcurrencyPolicy(max_concurrency=7))
    assert JobRuntime(profile_env=prof_env, controller=inj_ctrl)._build_remote_spec(base_meta)["concurrency_policy"] == {"max_concurrency": 7}
    assert "concurrency_policy" not in JobRuntime()._build_remote_spec(base_meta)


# ---------------------------------------------------------------------------
# Wave 2 CAS pull & result guards + Wave 3 single-SSOT meta / workflow / roots
# ---------------------------------------------------------------------------


def test_cas_pull_result_guards_and_attempt_reset(tmp_path: Path) -> None:
    run_root = tmp_path / "runs"
    run_root.mkdir()
    target = tmp_path / "ws"
    target.mkdir()

    bad_nan = tmp_path / "nan.json"
    bad_nan.write_text('{"attempt_id": "a1", "status": "ok", "x": NaN}', encoding="utf-8")
    assert jobs_mod._read_valid_result(bad_nan, "a1") == ("corrupt", None)
    bad_status = tmp_path / "status.json"
    bad_status.write_text('{"attempt_id": "a1", "status": ["ok"]}', encoding="utf-8")
    assert jobs_mod._read_valid_result(bad_status, "a1") == ("corrupt", None)
    bad_tok = tmp_path / "tok.json"
    bad_tok.write_text('{"attempt_id": "a1", "status": "ok", "tokens": {"prompt_tokens": true}}', encoding="utf-8")
    assert jobs_mod._read_valid_result(bad_tok, "a1") == ("corrupt", None)

    rt_local = JobRuntime(default_run_root_path=run_root)
    nan_dir = run_root / "nanjob"
    nan_dir.mkdir()
    jobs_mod._atomic_write_json(nan_dir / "meta.json", {"job_id": "nanjob", "attempt_id": "n1", "mechanism": "subagent", "plane": "local", "state": "running"})
    out_nan = rt_local._commit_terminal_if_current(
        nan_dir,
        expected_attempt_id="n1",
        terminal_state="ok",
        result_payload={"job_id": "nanjob", "attempt_id": "n1", "status": "ok", "result": float("nan")},
    )
    assert out_nan is not None and out_nan["state"] == "error"
    res_nan = rt_local.result("nanjob", run_root=run_root)
    assert res_nan["error_kind"] == "result_serialization_error" and res_nan["status"] == "error"

    pol_key = WorkerPolicy(client_config=ClientConfig(base_url="http://x/v1", api_key="pol-secret"))
    rt_key = JobRuntime(default_run_root_path=run_root, worker_policy=pol_key)
    assert rt_key._build_remote_spec(
        {"job_id": "rk", "attempt_id": "a1", "mechanism": "subagent", "preset": "p", "permission_mode": "read_only", "role": "worker", "payload": {}}
    )["api_key"] == "pol-secret"

    with pytest.raises(ValueError, match="Invalid permission_mode"):
        run_async(
            rt_local.run_existing_spec(
                {"job_id": "badpm", "mechanism": "subagent", "preset": "p", "permission_mode": "bogus_mode", "target_root": str(target)},
                run_root=run_root,
            )
        )

    class _StageFakeRunner:
        def __init__(self) -> None:
            self.wait_hook: Any = None
            self.pull_payload: dict[str, Any] | None = None
            self.pull_extra: dict[str, str] = {}

        def remote_job_dir(self, jid: str) -> str:
            return f"/remote/{jid}"

        async def liveness(self, _jid: str) -> str:
            return "DEAD"

        async def cancel_job(self, _jid: str) -> bool:
            return True

        async def wait_and_pull(self, _jid: str, stage_dir: Path) -> None:
            assert stage_dir.parent == run_root and stage_dir.name.startswith(".cw_pull_")
            if self.pull_payload is not None:
                jobs_mod._atomic_write_json(stage_dir / "result.json", self.pull_payload)
            for name, content in self.pull_extra.items():
                p = stage_dir / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")
            if self.wait_hook is not None:
                self.wait_hook()

        async def pull_artifacts(self, _jid: str, stage_dir: Path) -> list[str]:
            if self.pull_payload is not None:
                jobs_mod._atomic_write_json(stage_dir / "result.json", self.pull_payload)
            for name, content in self.pull_extra.items():
                p = stage_dir / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")
            return list(self.pull_extra)

    async def _run_cas() -> None:
        runner = _StageFakeRunner()
        rt_r = JobRuntime(default_run_root_path=run_root, remote_runner=runner)  # type: ignore[arg-type]

        d1 = run_root / "cas_flip"
        d1.mkdir()
        jobs_mod._atomic_write_json(d1 / "meta.json", {"job_id": "cas_flip", "attempt_id": "old1", "mechanism": "subagent", "plane": "remote", "state": "running"})
        runner.pull_payload = {"job_id": "cas_flip", "attempt_id": "old1", "status": "ok"}
        runner.pull_extra = {"messages.json": '[{"role":"user","content":"stale"}]'}
        runner.wait_hook = lambda: jobs_mod._atomic_write_json(d1 / "meta.json", {"job_id": "cas_flip", "attempt_id": "new2", "mechanism": "subagent", "plane": "remote", "state": "running"})
        with pytest.raises(RuntimeError, match="Stale result.json"):
            await rt_r.wait("cas_flip", run_root=run_root)
        assert not (d1 / "result.json").exists() and not (d1 / "messages.json").exists()

        runner.wait_hook = None
        d2 = run_root / "cas_stale_res"
        d2.mkdir()
        jobs_mod._atomic_write_json(d2 / "meta.json", {"job_id": "cas_stale_res", "attempt_id": "cur1", "mechanism": "subagent", "plane": "remote", "state": "running"})
        runner.pull_payload = {"job_id": "cas_stale_res", "attempt_id": "other0", "status": "ok"}
        with pytest.raises(RuntimeError, match="Stale result.json"):
            await rt_r.wait("cas_stale_res", run_root=run_root)
        assert rt_r.result("cas_stale_res", run_root=run_root)["error_kind"] == "stale_result"

        d3 = run_root / "cas_nonterm"
        d3.mkdir()
        jobs_mod._atomic_write_json(d3 / "meta.json", {"job_id": "cas_nonterm", "attempt_id": "nt1", "mechanism": "subagent", "plane": "remote", "state": "running"})
        runner.pull_payload = {"job_id": "cas_nonterm", "attempt_id": "nt1", "status": "running"}
        with pytest.raises(RuntimeError, match="non-terminal"):
            await rt_r.wait("cas_nonterm", run_root=run_root)
        assert rt_r.result("cas_nonterm", run_root=run_root)["error_kind"] == "non_terminal_result"

        d4 = run_root / "cas_rescue_ok"
        d4.mkdir()
        jobs_mod._atomic_write_json(d4 / "meta.json", {"job_id": "cas_rescue_ok", "attempt_id": "rk1", "mechanism": "subagent", "plane": "remote", "state": "running"})
        runner.pull_payload = None
        runner.pull_extra = {"messages.json": '[{"role":"assistant","content":"rescued"}]'}
        assert (await rt_r.cancel("cas_rescue_ok", run_root=run_root))["state"] == "cancelled"
        assert "rescued" in (d4 / "messages.json").read_text(encoding="utf-8")

        d5 = run_root / "cas_rescue_stale"
        d5.mkdir()
        jobs_mod._atomic_write_json(d5 / "meta.json", {"job_id": "cas_rescue_stale", "attempt_id": "rk2", "mechanism": "subagent", "plane": "remote", "state": "running"})
        runner.pull_payload = {"job_id": "cas_rescue_stale", "attempt_id": "WRONG", "status": "ok"}
        runner.pull_extra = {"messages.json": '[{"role":"assistant","content":"DO_NOT_RESCUE"}]'}
        assert (await rt_r.cancel("cas_rescue_stale", run_root=run_root))["state"] == "cancelled"
        assert not (d5 / "messages.json").exists()

        # Pre-kill_all attempt_id guard.
        d6 = run_root / "cas_kill_guard"
        d6.mkdir()
        jobs_mod._atomic_write_json(d6 / "meta.json", {"job_id": "cas_kill_guard", "attempt_id": "want_a", "mechanism": "subagent", "plane": "local", "state": "running"})
        killed = False

        class _SpyTracker:
            def kill_all(self) -> None:
                nonlocal killed
                killed = True

        class _AliveTask:
            def done(self) -> bool:
                return False

        key6 = jobs_mod._job_key(d6)
        jobs_mod._ACTIVE_LOCAL_JOBS[key6] = jobs_mod._LocalJobEntry(
            task=_AliveTask(),  # type: ignore[arg-type]
            tracker=_SpyTracker(),  # type: ignore[arg-type]
            loop=asyncio.get_running_loop(),
            attempt_id="other_b",
        )
        try:
            await rt_local.cancel("cas_kill_guard", run_root=run_root)
            assert killed is False
        finally:
            jobs_mod._ACTIVE_LOCAL_JOBS.pop(key6, None)

        d7 = run_root / "cas_resume_reset"
        d7.mkdir()
        jobs_mod._atomic_write_json(
            d7 / "meta.json",
            {
                "job_id": "cas_resume_reset",
                "attempt_id": "r0",
                "mechanism": "subagent",
                "plane": "remote",
                "workspace": "inherit",
                "permission_mode": "read_only",
                "preset": "p",
                "role": "worker",
                "target_root": str(target),
                "state": "error",
                "worktree_error": "stale wt err",
                "patch_path": "artifacts/old.patch",
                "changed_files": ["a.py"],
                "error": "old err",
                "active_tool": "read_file",
                "payload": {"prompt": "old"},
            },
        )
        (d7 / "messages.json").write_text('[{"role":"user","content":"hi"}]', encoding="utf-8")

        class _ResumeSpyRunner:
            async def prepare_resume(self, **_kw: Any) -> str:
                return "/remote/cas_resume_reset"

        rt_res = JobRuntime(default_run_root_path=run_root, remote_runner=_ResumeSpyRunner())  # type: ignore[arg-type]
        await rt_res.resume("cas_resume_reset", "next", run_root=run_root)
        m7 = rt_res.status("cas_resume_reset", run_root=run_root)
        assert "worktree_error" not in m7 and m7["patch_path"] is None and m7["changed_files"] == []
        assert m7["error"] is None and m7["active_tool"] is None and m7["state"] == "running"

        entered = asyncio.Event()

        async def _hang(_ctx: JobContext) -> MechanismOutcome:
            entered.set()
            await asyncio.sleep(30)
            return MechanismOutcome(status="ok")

        rt_spec = JobRuntime(default_run_root_path=run_root)
        rt_spec.register_mechanism(MechanismSpec(name="hang", resumable=False, runner=_hang))
        spec_task = asyncio.create_task(
            rt_spec.run_existing_spec({"job_id": "spec_cancel", "mechanism": "hang", "preset": "p", "target_root": str(target)}, run_root=run_root)
        )
        await entered.wait()
        spec_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await spec_task
        assert rt_spec.status("spec_cancel", run_root=run_root)["state"] == "cancelled"

    run_async(_run_cas())


def test_single_ssot_meta_remote_workflow_inlining_and_allowed_roots(tmp_path: Path) -> None:
    target = tmp_path / "proj"
    inner = target / "sub"
    outside = tmp_path / "outside"
    inner.mkdir(parents=True)
    outside.mkdir(parents=True)
    run_root = tmp_path / "runs"

    launched_specs: list[dict[str, Any]] = []

    class _RecordingRunner:
        def remote_job_dir(self, job_id: str) -> str:
            return f"/remote/{job_id}"

        async def launch_job(self, *, job_id: str, job_spec: dict[str, Any], target_root: Any, upload_snapshot: bool = True) -> str:
            launched_specs.append(dict(job_spec))
            return f"/remote/{job_id}"

        async def prepare_resume(self, **kwargs: Any) -> str:
            launched_specs.append(dict(kwargs["job_spec"]))
            return f"/remote/{kwargs['job_id']}"

        async def cancel_job(self, job_id: str) -> None:
            return None

    pol = WorkerPolicy(
        max_turns=17,
        client_config=ClientConfig(base_url="http://secret.local/v1", api_key="sk-local-secret", compress_requests=True),
    )
    rt = JobRuntime(
        base_url="http://mock-w3-ssot.local/v1",
        default_run_root_path=run_root,
        remote_runner=_RecordingRunner(),  # type: ignore[arg-type]
        worker_policy=pol,
        load_project_instructions=False,
        include_batch_search_alias=True,
    )

    with pytest.raises(ValueError, match="outside target_root"):
        run_async(rt.start("subagent", payload={"prompt": "hi"}, preset="p", target_root=target, plane="remote", allowed_roots=[outside]))
    assert not run_root.exists() and not launched_specs

    handle = run_async(rt.start("subagent", payload={"prompt": "hi"}, preset="p", target_root=target, plane="remote", allowed_roots=[inner]))
    meta = json.loads((handle.run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["load_project_instructions"] is False
    assert meta["compress_requests"] is True
    assert meta["include_batch_search_alias"] is True
    assert meta["worker_policy"] == {"max_turns": 17, "client_config": {"compress_requests": True}}
    assert "api_key" not in meta["worker_policy"].get("client_config", {})
    assert launched_specs[0]["worker_policy"] == meta["worker_policy"]
    assert launched_specs[0]["load_project_instructions"] is False
    assert launched_specs[0]["compress_requests"] is True
    assert launched_specs[0]["include_batch_search_alias"] is True

    meta["worker_policy"] = {"max_turns": 23}
    meta["load_project_instructions"] = True
    meta["compress_requests"] = False
    prep = rt._prepare_local_runtime(
        spec=rt._get_mechanism("subagent"),
        job_id=handle.job_id,
        job_dir=handle.run_dir,
        meta=meta,
        initial_messages=None,
        base_turn_offset=0,
        base_tokens_offset={"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0},
    )
    assert prep.worker_policy.max_turns == 23
    assert prep.ctx.hooks.load_project_instructions is True
    assert prep.worker_policy.client_config is not None
    assert prep.worker_policy.client_config.compress_requests is False
    assert prep.ctx.api_key == "sk-local-secret"

    wf_file = target / "wf.py"
    wf_file.write_text("result = 123\n", encoding="utf-8")
    with pytest.raises(ValueError, match="exactly one"):
        run_async(rt.start("workflow", payload={"script": "result = 1", "script_path": str(wf_file)}, preset="p", target_root=target, plane="remote"))
    with pytest.raises(FileNotFoundError):
        run_async(rt.start("workflow", payload={"script_path": str(target / "missing_wf.py")}, preset="p", target_root=target, plane="remote"))
    wf_handle = run_async(rt.start("workflow", payload={"script_path": str(wf_file)}, preset="p", target_root=target, plane="remote"))
    wf_meta = json.loads((wf_handle.run_dir / "meta.json").read_text(encoding="utf-8"))
    assert wf_meta["payload"]["script"] == "result = 123\n" and wf_meta["payload"]["script_path"] is None

    with pytest.raises(ValueError, match="load_project_instructions"):
        run_async(rt.run_existing_spec({"job_id": "badlpi01", "preset": "p", "target_root": str(target), "load_project_instructions": "false"}, run_root=run_root))
    with pytest.raises(ValueError, match="api_key"):
        run_async(rt.run_existing_spec({"job_id": "badwp001", "preset": "p", "target_root": str(target), "worker_policy": {"client_config": {"api_key": "leak"}}}, run_root=run_root))

    captured_meta: list[dict[str, Any]] = []
    orig_spawn = rt._commit_and_spawn_local

    def _capture_spawn(jdir: Path, m: dict[str, Any], prep: Any, *, unlink_stale_result: bool) -> None:
        captured_meta.append(dict(m))
        captured_meta.append({"hooks_lpi": prep.ctx.hooks.load_project_instructions, "max_turns": prep.worker_policy.max_turns, "api_key": prep.ctx.api_key})
        m["state"] = "ok"
        (jdir / "meta.json").write_text(json.dumps(m), encoding="utf-8")
        (jdir / "result.json").write_text(
            json.dumps({"job_id": m["job_id"], "attempt_id": m["attempt_id"], "status": "ok", "tokens": {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}}),
            encoding="utf-8",
        )

    rt._commit_and_spawn_local = _capture_spawn  # type: ignore[method-assign]
    try:
        res_ok = run_async(
            rt.run_existing_spec(
                {
                    "job_id": "specwin1",
                    "preset": "p",
                    "target_root": str(target),
                    "load_project_instructions": True,
                    "compress_requests": False,
                    "worker_policy": {"max_turns": 7},
                },
                run_root=run_root,
            )
        )
    finally:
        rt._commit_and_spawn_local = orig_spawn  # type: ignore[method-assign]
    assert res_ok["status"] == "ok"
    assert captured_meta[0]["load_project_instructions"] is True
    assert captured_meta[0]["compress_requests"] is False
    assert captured_meta[0]["worker_policy"] == {"max_turns": 7}
    assert captured_meta[1] == {"hooks_lpi": True, "max_turns": 7, "api_key": "sk-local-secret"}

    res_dir = run_root / "resjob01"
    res_dir.mkdir(parents=True, exist_ok=True)
    res_meta = {
        "job_id": "resjob01",
        "attempt_id": "att1",
        "mechanism": "subagent",
        "resumable": True,
        "plane": "remote",
        "workspace": "inherit",
        "permission_mode": "read_only",
        "preset": "p",
        "role": "worker",
        "target_root": str(target),
        "workspace_root": str(target),
        "allowed_roots": [str(inner)],
        "state": "ok",
        "current_turn": 1,
        "tokens": {"prompt_tokens": 1, "completion_tokens": 1, "reasoning_tokens": 0},
        "resume_count": 0,
        "compress_requests": True,
        "include_batch_search_alias": True,
        "load_project_instructions": False,
        "worker_policy": {"max_turns": 19},
        "payload": {"prompt": "p1"},
    }
    (res_dir / "meta.json").write_text(json.dumps(res_meta), encoding="utf-8")
    (res_dir / "messages.json").write_text(json.dumps([{"role": "user", "content": "hi"}]), encoding="utf-8")
    fresh_rt = JobRuntime(base_url="http://mock-w3-ssot.local/v1", default_run_root_path=run_root, remote_runner=_RecordingRunner())  # type: ignore[arg-type]
    launched_specs.clear()
    run_async(fresh_rt.resume("resjob01", "p2", run_root=run_root))
    assert launched_specs[0]["worker_policy"] == {"max_turns": 19}
    assert launched_specs[0]["compress_requests"] is True
    assert launched_specs[0]["include_batch_search_alias"] is True
    assert launched_specs[0]["load_project_instructions"] is False

    (res_dir / "meta.json").write_text(json.dumps({**res_meta, "state": "ok", "allowed_roots": [str(outside)]}), encoding="utf-8")
    with pytest.raises(ValueError, match="outside target_root"):
        run_async(fresh_rt.resume("resjob01", "p3", run_root=run_root))


def test_cancelled_local_job_summary_proxy_flush_and_controller_api_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Relocated from test_mechanisms.py so mechanisms tests keep zero jobs.py imports.
    # 1. T-32: jobs.py captures on_summary for cancelled local job into result.json.
    async def _test_jobs_cancelled_summary() -> None:
        entered = asyncio.Event()
        partial_ws = WorkerSummary(
            operator="subagent",
            turns=[TurnMetrics(prompt_tokens=11, completion_tokens=7)],
            compaction_prompt_tokens=13,
        )

        async def _fake_job_worker(*args: Any, **kwargs: Any) -> WorkerResult:
            hooks = kwargs["hooks"]
            entered.set()
            try:
                await asyncio.sleep(5.0)
            except asyncio.CancelledError:
                if hooks.on_summary is not None:
                    hooks.on_summary(partial_ws)
                raise
            raise AssertionError("unreachable")

        monkeypatch.setattr(jobs_mod, "dispatch_one", _fake_job_worker)
        run_root = tmp_path / "runs"
        runtime = JobRuntime(base_url="http://mock-w4-job.local/v1", default_run_root_path=run_root)
        handle = await runtime.start(
            "subagent",
            target_root=tmp_path,
            preset="tier-a",
            payload={"prompt": "wait"},
            plane="local",
            workspace="inherit",
        )
        await asyncio.wait_for(entered.wait(), timeout=5.0)
        await runtime.cancel(handle.job_id, run_root=run_root)
        res_data = json.loads((handle.run_dir / "result.json").read_text(encoding="utf-8"))
        assert res_data["status"] == "cancelled"
        assert res_data["summary"]["compaction_prompt_tokens"] == 13
        assert len(res_data["summary"]["turns"]) == 1

    run_async(_test_jobs_cancelled_summary())

    # 2. _CumulativeTrajectoryProxy.record forwards flush kwarg without mutating writer.
    seen: list[bool | None] = []
    base = TrajectoryWriter(tmp_path / "proxy_flush.jsonl", flush_each_turn=False)
    orig = base.record

    def _spy(event: dict[str, Any], *, flush: bool | None = None) -> None:
        seen.append(flush)
        orig(event, flush=flush)

    base.record = _spy  # type: ignore[method-assign]
    proxy = jobs_mod._CumulativeTrajectoryProxy(base, turn_offset=5, resume_count=1)
    try:
        proxy.record({"event": "turn", "turn": 2}, flush=True)
        proxy.record({"event": "turn", "turn": 3}, flush=False)
        assert base.flush_each_turn is False
        assert seen == [True, False]
    finally:
        proxy.close()

    # 3. JobRuntime._build_controller propagates policy.client_config.api_key over EMPTY.
    u4 = "http://mock-w3-jr.local/v1"
    jr = JobRuntime(
        default_run_root_path=tmp_path / "jobs_w3",
        base_url=u4,
        api_key="EMPTY",
        worker_policy=WorkerPolicy(client_config=ClientConfig(base_url=u4, api_key="tok-jr")),
    )
    assert jr._build_controller()._api_key == "tok-jr"


def test_jobs_strict_json_tokens_serialization_and_blank_profile_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # M6: _read_valid_result rejects overflow float 1e400 via parse_json_strict.
    res_file = tmp_path / "result.json"
    res_file.write_text('{"attempt_id": "a1", "status": "ok", "value": 1e400}', encoding="utf-8")
    rstate, data = jobs_mod._read_valid_result(res_file, "a1")
    assert rstate == "corrupt" and data is None

    # M6: _normalize_tokens rejects bool, str, float, negative int.
    for bad in (True, "12", 1.5, object()):
        with pytest.raises(TypeError):
            jobs_mod._normalize_tokens({"prompt_tokens": bad})
    with pytest.raises(ValueError):
        jobs_mod._normalize_tokens({"completion_tokens": -1})
    assert jobs_mod._normalize_tokens({"prompt_tokens": 5, "completion_tokens": 0}) == {
        "prompt_tokens": 5,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
    }

    # M6: _commit_terminal_if_current catches TypeError (non-str key), ValueError (cyclic),
    # and RecursionError cleanly without crashing.
    rt = JobRuntime(base_url="http://127.0.0.1:8190/v1", default_run_root_path=tmp_path)
    cyc: list[Any] = []
    cyc.append(cyc)
    deep: Any = "leaf"
    for _ in range(1200):
        deep = [deep]
    for label, bad_val in (
        ("type_error", {("bad", "key"): "v"}),
        ("cyclic", cyc),
        ("recursion_error", deep),
    ):
        jdir = tmp_path / f"job_{label}"
        jdir.mkdir()
        jobs_mod._atomic_write_json(
            jdir / "meta.json",
            {"job_id": f"job_{label}", "attempt_id": "a1", "mechanism": "subagent", "plane": "local", "state": "running"},
        )
        fresh = rt._commit_terminal_if_current(
            jdir,
            expected_attempt_id="a1",
            terminal_state="ok",
            result_payload={"job_id": f"job_{label}", "attempt_id": "a1", "status": "ok", "result": bad_val},
        )
        assert fresh is not None and fresh["state"] == "error", label
        res_out = json.loads((jdir / "result.json").read_text(encoding="utf-8"))
        assert res_out["error_kind"] == "result_serialization_error", label

    # LF-08: blank/whitespace profile_env becomes None (or env fallback), never Path("").
    monkeypatch.delenv("COLAB_WORKER_PROFILE_ENV", raising=False)
    assert JobRuntime(base_url="http://127.0.0.1:8190/v1", profile_env="   ").profile_env is None
    env_file = tmp_path / "fallback.env"
    monkeypatch.setenv("COLAB_WORKER_PROFILE_ENV", str(env_file))
    assert JobRuntime(base_url="http://127.0.0.1:8190/v1", profile_env="   ").profile_env == env_file
