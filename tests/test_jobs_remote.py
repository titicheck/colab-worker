"""Offline unit and integration tests for remote colab_worker.mechanisms.jobs orchestration."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from conftest import write_json

from colab_worker.core.client import ClientConfig
from colab_worker.core.worker import AdaptiveConcurrencyController, ConcurrencyPolicy, WorkerPolicy
from colab_worker.mechanisms import JobRuntime
from colab_worker.mechanisms import dispatch as dispatch_mod
from colab_worker.mechanisms import jobs as jobs_mod
from colab_worker.mechanisms.jobs import _atomic_write_json as _real_atomic_write_json


def _remote_meta(job_id: str, target: Path | None = None, **over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "job_id": job_id,
        "attempt_id": "a1",
        "mechanism": "subagent",
        "plane": "remote",
        "workspace": "inherit",
        "state": "running",
    }
    if target is not None:
        base.update(
            permission_mode="read_only",
            preset="p",
            role="worker",
            target_root=str(target),
            workspace_root=str(target),
            allowed_roots=[str(target)],
            payload={"prompt": "old"},
        )
    base.update(over)
    return base


class FakeRemoteRunner:
    """Domain-local remote runner fake with optional _remote_path_state capability."""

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

    async def liveness(self, _job_id: str) -> str:
        return self.remote_liveness

    async def _remote_path_state(self, _remote_path: str, _test_flag: str = "-f") -> str:
        return self.archive_state

    async def launch_job(self, *, job_id: str, job_spec: dict[str, Any], target_root: Any, upload_snapshot: bool = True) -> str:
        self.last_spec = dict(job_spec)
        if self.fail_launch:
            raise RuntimeError("launch boom")
        return f"/remote/{job_id}"

    async def prepare_resume(self, *, job_id: str, job_spec: dict[str, Any], target_root: str, local_job_dir: Path, permission_mode: str) -> str:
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
        write_json(local_job_dir / "result.json", {
            "job_id": job_id, "attempt_id": self.last_spec.get("attempt_id"), "mechanism": "subagent",
            "plane": "remote", "workspace": "inherit", "status": "ok", "result": "remote-ok",
            "text": "remote-ok", "current_turn": 4,
            "tokens": {"prompt_tokens": 111, "completion_tokens": 22, "reasoning_tokens": 3},
            "patch_path": "artifacts/remote.patch", "changed_files": ["app.txt"], "base_commit": "abc123",
            "error_message": None,
        })

    async def cancel_job(self, _job_id: str) -> bool:
        return True


class _StageFakeRunner:
    def __init__(self, run_root: Path) -> None:
        self.run_root = run_root
        self.wait_hook: Any = None
        self.pull_payload: dict[str, Any] | None = None
        self.pull_extra: dict[str, str] = {}

    def remote_job_dir(self, jid: str) -> str:
        return f"/remote/{jid}"

    async def liveness(self, _jid: str) -> str:
        return "DEAD"

    async def cancel_job(self, _jid: str) -> bool:
        return True

    def _populate(self, stage_dir: Path) -> None:
        if self.pull_payload is not None:
            write_json(stage_dir / "result.json", self.pull_payload)
        for name, content in self.pull_extra.items():
            p = stage_dir / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")

    async def wait_and_pull(self, _jid: str, stage_dir: Path) -> None:
        assert stage_dir.parent == self.run_root and stage_dir.name.startswith(".cw_pull_")
        self._populate(stage_dir)
        if self.wait_hook is not None:
            self.wait_hook()

    async def pull_artifacts(self, _jid: str, stage_dir: Path) -> list[str]:
        self._populate(stage_dir)
        return list(self.pull_extra)


class _RecordingRunner:
    def __init__(self) -> None:
        self.launched_specs: list[dict[str, Any]] = []

    def remote_job_dir(self, job_id: str) -> str:
        return f"/remote/{job_id}"

    async def launch_job(
        self, *, job_id: str, job_spec: dict[str, Any], target_root: Any, upload_snapshot: bool = True,
    ) -> str:
        self.launched_specs.append(dict(job_spec))
        return f"/remote/{job_id}"

    async def prepare_resume(self, **kwargs: Any) -> str:
        self.launched_specs.append(dict(kwargs["job_spec"]))
        return f"/remote/{kwargs['job_id']}"

    async def cancel_job(self, _job_id: str) -> None:
        return None


async def test_remote_launch_sync_resume_rollback_and_pull_guards(tmp_path: Path) -> None:
    run_root = tmp_path / "runs"
    run_root.mkdir()
    repo = tmp_path / "repo"
    repo.mkdir()
    fake = FakeRemoteRunner(include_path_state=True)
    rt = JobRuntime(
        remote_runner=fake,  # type: ignore[arg-type]
        default_run_root_path=run_root,
        include_batch_search_alias=True,
        compress_requests=True,
    )

    fake.fail_launch = True
    before_dirs = set(run_root.iterdir())
    with pytest.raises(RuntimeError, match="launch boom"):
        await rt.submit("hi", "p-test", repo, plane="remote", run_root=run_root)
    assert set(run_root.iterdir()) == before_dirs

    fake.fail_launch = False
    hr = await rt.submit("hi", "p-test", repo, plane="remote", run_root=run_root)
    assert fake.last_spec["compress_requests"] is True and fake.last_spec["include_batch_search_alias"] is True
    assert rt.status(hr.job_id, run_root=run_root)["remote_job_dir"] == f"/remote/{hr.job_id}"

    assert (await rt.wait(hr.job_id, run_root=run_root))["plane"] == "remote"
    mr = rt.status(hr.job_id, run_root=run_root)
    assert mr["state"] == "ok" and mr["current_turn"] == 4 and mr["tokens"]["prompt_tokens"] == 111
    assert mr["patch_path"] == "artifacts/remote.patch" and mr["target_root"] == str(repo.resolve())

    write_json(hr.run_dir / "messages.json", [])
    fake.remote_liveness = "DEAD"
    fake.fail_resume = True
    with pytest.raises(RuntimeError, match="resume boom"):
        await rt.resume(hr.job_id, "follow-up", run_root=run_root)
    mr_after = rt.status(hr.job_id, run_root=run_root)
    assert mr_after["state"] == "ok" and mr_after["resume_count"] == 0

    hr2 = await rt.submit("hi2", "p-test", repo, plane="remote", run_root=run_root)
    fake.fail_pull = True
    for r_live, a_state, expected in (("UNKNOWN", "UNKNOWN", "running"), ("DEAD", "PRESENT", "running"), ("DEAD", "MISSING", "error")):
        fake.remote_liveness, fake.archive_state = r_live, a_state
        with pytest.raises(RuntimeError, match="pull boom"):
            await rt.wait(hr2.job_id, run_root=run_root)
        assert rt.status(hr2.job_id, run_root=run_root)["state"] == expected
    assert rt.result(hr2.job_id, run_root=run_root)["status"] == "error"

    hr3 = await rt.submit("hi3", "p-test", repo, plane="remote", run_root=run_root)
    fake.fail_pull = False
    fake.missing_result = True
    with pytest.raises(RuntimeError, match="without result.json"):
        await rt.wait(hr3.job_id, run_root=run_root)
    assert rt.status(hr3.job_id, run_root=run_root)["state"] == "error"


async def test_remote_probe_without_path_state_fallback(tmp_path: Path) -> None:
    run_root = tmp_path / "runs"
    repo = tmp_path / "repo"
    repo.mkdir()
    fake = FakeRemoteRunner(include_path_state=False)
    assert not hasattr(fake, "_remote_path_state")
    rt = JobRuntime(remote_runner=fake, default_run_root_path=run_root)  # type: ignore[arg-type]
    hn = await rt.submit("hi-np", "p-test", repo, plane="remote", run_root=run_root)
    fake.fail_pull = True
    fake.remote_liveness = "DEAD"
    with pytest.raises(RuntimeError, match="pull boom"):
        await rt.wait(hn.job_id, run_root=run_root)
    assert rt.status(hn.job_id, run_root=run_root)["state"] == "running"


async def test_remote_cancel_barriers_and_stale_result_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(jobs_mod, "_REMOTE_CANCEL_GRACE_S", 0.05)
    monkeypatch.setattr(jobs_mod, "_REMOTE_CANCEL_POLL_S", 0.01)
    run_root = tmp_path / "runs"

    class _CancelRemote:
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
                write_json(local_dir / "result.json", self.pull_result)
            return []

    rem = _CancelRemote()
    rt = JobRuntime(remote_runner=rem, default_run_root_path=run_root)  # type: ignore[arg-type]

    write_json(run_root / "no_rem" / "meta.json", _remote_meta("no_rem", attempt_id="a0"))
    with pytest.raises(RuntimeError, match="remote_runner is not configured"):
        await JobRuntime(default_run_root_path=run_root).cancel("no_rem", run_root=run_root)

    rc_alive_d = run_root / "rc_alive"
    write_json(rc_alive_d / "meta.json", _remote_meta("rc_alive", attempt_id="a1"))
    for stuck in ("ALIVE", "UNKNOWN"):
        rem.state = stuck
        with pytest.raises(RuntimeError, match="could not be confirmed terminated"):
            await rt.cancel("rc_alive", run_root=run_root)
        assert rt.status("rc_alive", run_root=run_root)["state"] == "running"

    rem.state = "DEAD"
    (rc_alive_d / "artifacts").mkdir(parents=True)
    stale_patch = rc_alive_d / "artifacts" / "remote.patch"
    stale_patch.write_bytes(b"old patch")
    rem.pull_result = {"job_id": "rc_alive", "attempt_id": "a1", "status": "ok", "result": "real-finish", "patch_path": None}
    assert (await rt.cancel("rc_alive", run_root=run_root))["state"] == "ok" and not stale_patch.exists()

    rc_syn_d = run_root / "rc_syn"
    write_json(rc_syn_d / "meta.json", _remote_meta("rc_syn", attempt_id="a2"))
    rem.pull_result = {"job_id": "rc_syn", "attempt_id": "WRONG_OLD", "status": "ok"}
    assert (await rt.cancel("rc_syn", run_root=run_root))["state"] == "cancelled"
    assert rt.result("rc_syn", run_root=run_root)["status"] == "cancelled"
    assert rt.result("rc_syn", run_root=run_root)["attempt_id"] == "a2"

    with pytest.raises(RuntimeError, match="Stale result.json"):
        rt._sync_remote_meta_from_result(
            rc_syn_d,
            {"job_id": "rc_syn", "attempt_id": "DIFFERENT", "state": "running"},
            result_data={"job_id": "rc_syn", "attempt_id": "WRONG_OLD", "status": "ok"},
        )


async def test_remote_wait_requires_runner_unless_terminal(tmp_path: Path) -> None:
    rem_root = tmp_path / "rem_wait_runs"
    rt = JobRuntime(default_run_root_path=rem_root)
    rj_dir = rem_root / "remrun"
    write_json(rj_dir / "meta.json", _remote_meta("remrun", attempt_id="r1"))
    with pytest.raises(RuntimeError, match="remote_runner is not configured"):
        await rt.wait("remrun")
    write_json(rj_dir / "meta.json", _remote_meta("remrun", attempt_id="r1", state="ok"))
    write_json(rj_dir / "result.json", {"job_id": "remrun", "attempt_id": "r1", "status": "ok"})
    assert (await rt.wait("remrun"))["status"] == "ok"


async def test_remote_launch_rollback_unlink_order_and_corrupt_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_root = tmp_path / "runs"
    ws = tmp_path / "ws"
    ws.mkdir()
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

        async def wait_and_pull(self, _job_id: str, job_dir: Path) -> None:
            (job_dir / "result.json").write_text("{corrupt", encoding="utf-8")

        def remote_job_dir(self, job_id: str) -> str:
            return f"/remote/{job_id}"

    rt = JobRuntime(base_url="http://127.0.0.1:8190/v1", default_run_root_path=run_root, remote_runner=_RR())  # type: ignore[arg-type]

    def _fail_meta(path: Path, data: Any) -> None:
        if Path(path).name == "meta.json":
            raise OSError(28, "disk full")
        _real_atomic_write_json(path, data)

    with monkeypatch.context() as mp:
        mp.setattr(jobs_mod, "_atomic_write_json", _fail_meta)
        with pytest.raises(OSError):
            await rt.start("subagent", payload={"prompt": "hi"}, preset="t", target_root=ws, plane="remote")
    assert len(cancelled_ids) == 1

    rem_dir = run_root / "rem_res_rb"
    write_json(rem_dir / "meta.json", _remote_meta("rem_res_rb", ws, preset="t", state="ok", payload={"prompt": "p"}))
    write_json(rem_dir / "messages.json", [])
    write_json(rem_dir / "result.json", {"status": "ok", "attempt_id": "a1"})
    with monkeypatch.context() as mp:
        mp.setattr(jobs_mod, "_atomic_write_json", _fail_meta)
        with pytest.raises(OSError):
            await rt.resume("rem_res_rb", "again", run_root=run_root)
    assert "rem_res_rb" in cancelled_ids and (rem_dir / "result.json").is_file()

    def _record_meta(path: Path, data: Any) -> None:
        if Path(path).name == "meta.json":
            assert (rem_dir / "result.json").is_file()
            write_order.append("meta_before_unlink")
        _real_atomic_write_json(path, data)

    with monkeypatch.context() as mp:
        mp.setattr(jobs_mod, "_atomic_write_json", _record_meta)
        await rt.resume("rem_res_rb", "again2", run_root=run_root)
    assert write_order == ["meta_before_unlink"] and not (rem_dir / "result.json").exists()

    with pytest.raises(RuntimeError, match="Corrupt result.json"):
        await rt.wait("rem_res_rb", run_root=run_root)
    assert rt.status("rem_res_rb", run_root=run_root)["state"] == "error"


async def test_remote_worktree_rejected_and_single_liveness_probe(tmp_path: Path) -> None:
    launch_calls = 0
    liveness_calls = 0
    run_root = tmp_path / "runs"
    repo = tmp_path / "repo"
    repo.mkdir()

    class _CountingRemoteRunner:
        def __init__(self) -> None:
            self.state = "DEAD"

        def remote_job_dir(self, job_id: str) -> str:
            return f"/remote/{job_id}"

        async def liveness(self, _job_id: str) -> str:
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
    write_json(h.run_dir / "messages.json", [])
    meta_path = h.run_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["state"] = "error"
    write_json(meta_path, meta)

    runner.state, liveness_calls = "ALIVE", 0
    with pytest.raises(RuntimeError, match="not dead"):
        await rt.resume(h.job_id, "retry", run_root=run_root)
    assert liveness_calls == 1

    runner.state, liveness_calls = "DEAD", 0
    await rt.resume(h.job_id, "retry2", run_root=run_root)
    assert liveness_calls == 1


async def test_remote_resume_transition_lock_blocks_concurrent_ops(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    tr_root = tmp_path / "trans_runs"
    tr_dir = tr_root / "trjob1"
    write_json(tr_dir / "meta.json", _remote_meta("trjob1", repo, state="ok", payload={"prompt": "hi"}))
    write_json(tr_dir / "messages.json", [{"role": "user", "content": "hi"}])

    gate, entered = asyncio.Event(), asyncio.Event()

    class _SlowRunner:
        async def prepare_resume(self, **_kwargs: Any) -> str:
            entered.set()
            await gate.wait()
            return "/remote/j"

        async def cancel_job(self, _jid: str) -> None:
            pass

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


async def test_remote_cas_pull_and_rescue_guards(tmp_path: Path) -> None:
    run_root = tmp_path / "runs"
    run_root.mkdir()
    target = tmp_path / "ws"
    target.mkdir()
    runner = _StageFakeRunner(run_root)
    rt = JobRuntime(default_run_root_path=run_root, remote_runner=runner)  # type: ignore[arg-type]

    d1 = run_root / "cas_flip"
    write_json(d1 / "meta.json", _remote_meta("cas_flip", attempt_id="old1"))
    runner.pull_payload = {"job_id": "cas_flip", "attempt_id": "old1", "status": "ok"}
    runner.pull_extra = {"messages.json": '[{"role":"user","content":"stale"}]'}
    runner.wait_hook = lambda: write_json(d1 / "meta.json", _remote_meta("cas_flip", attempt_id="new2"))
    with pytest.raises(RuntimeError, match="Stale result.json"):
        await rt.wait("cas_flip", run_root=run_root)
    assert not (d1 / "result.json").exists() and not (d1 / "messages.json").exists()

    runner.wait_hook = None
    for jid, att_id, payload, match_re, err_kind in (
        ("cas_stale_res", "cur1", {"job_id": "cas_stale_res", "attempt_id": "other0", "status": "ok"}, "Stale result.json", "stale_result"),
        ("cas_nonterm", "nt1", {"job_id": "cas_nonterm", "attempt_id": "nt1", "status": "running"}, "non-terminal", "non_terminal_result"),
    ):
        write_json(run_root / jid / "meta.json", _remote_meta(jid, attempt_id=att_id))
        runner.pull_payload = payload
        with pytest.raises(RuntimeError, match=match_re):
            await rt.wait(jid, run_root=run_root)
        assert rt.result(jid, run_root=run_root)["error_kind"] == err_kind

    d4 = run_root / "cas_rescue_ok"
    write_json(d4 / "meta.json", _remote_meta("cas_rescue_ok", attempt_id="rk1"))
    runner.pull_payload = None
    runner.pull_extra = {"messages.json": '[{"role":"assistant","content":"rescued"}]'}
    assert (await rt.cancel("cas_rescue_ok", run_root=run_root))["state"] == "cancelled"
    assert "rescued" in (d4 / "messages.json").read_text(encoding="utf-8")

    d5 = run_root / "cas_rescue_stale"
    write_json(d5 / "meta.json", _remote_meta("cas_rescue_stale", attempt_id="rk2"))
    runner.pull_payload = {"job_id": "cas_rescue_stale", "attempt_id": "WRONG", "status": "ok"}
    runner.pull_extra = {"messages.json": '[{"role":"assistant","content":"DO_NOT_RESCUE"}]'}
    assert (await rt.cancel("cas_rescue_stale", run_root=run_root))["state"] == "cancelled"
    assert not (d5 / "messages.json").exists()

    d7 = run_root / "cas_resume_reset"
    write_json(d7 / "meta.json", _remote_meta(
        "cas_resume_reset", target, attempt_id="r0", state="error",
        worktree_error="stale wt err", patch_path="artifacts/old.patch",
        changed_files=["a.py"], error="old err", active_tool="read_file",
    ))
    write_json(d7 / "messages.json", [{"role": "user", "content": "hi"}])

    class _ResumeSpyRunner:
        async def prepare_resume(self, **_kw: Any) -> str:
            return "/remote/cas_resume_reset"

    rt_res = JobRuntime(default_run_root_path=run_root, remote_runner=_ResumeSpyRunner())  # type: ignore[arg-type]
    await rt_res.resume("cas_resume_reset", "next", run_root=run_root)
    m7 = rt_res.status("cas_resume_reset", run_root=run_root)
    assert "worktree_error" not in m7 and m7["patch_path"] is None and m7["changed_files"] == []
    assert m7["error"] is None and m7["active_tool"] is None and m7["state"] == "running"


def test_remote_spec_policy_and_api_key_forwarding(tmp_path: Path) -> None:
    prof_env = tmp_path / "prof.env"
    prof_env.write_text("KV_PAUSE_THRESHOLD=0.86\nMAX_ADMIT_PER_WINDOW=3\n", encoding="utf-8", newline="\n")
    base_meta = {"job_id": "rempol1", "attempt_id": "p1", "mechanism": "subagent", "preset": "p", "permission_mode": "read_only", "role": "worker", "payload": {}}
    assert JobRuntime(profile_env=prof_env)._build_remote_spec(base_meta)["concurrency_policy"] == {
        "kv_pause_threshold": 0.86, "max_admit_per_window": 3,
    }
    inj_ctrl = AdaptiveConcurrencyController("http://127.0.0.1:9999/v1", policy=ConcurrencyPolicy(max_concurrency=7))
    assert JobRuntime(profile_env=prof_env, controller=inj_ctrl)._build_remote_spec(base_meta)["concurrency_policy"] == {"max_concurrency": 7}
    assert "concurrency_policy" not in JobRuntime()._build_remote_spec(base_meta)

    pol_key = WorkerPolicy(client_config=ClientConfig(base_url="http://x/v1", api_key="pol-secret"))
    assert JobRuntime(default_run_root_path=tmp_path / "runs", worker_policy=pol_key)._build_remote_spec(base_meta)["api_key"] == "pol-secret"


async def test_remote_ssot_meta_and_local_prepare_overrides(tmp_path: Path) -> None:
    target = tmp_path / "proj"
    inner = target / "sub"
    outside = tmp_path / "outside"
    inner.mkdir(parents=True)
    outside.mkdir(parents=True)
    run_root = tmp_path / "runs"
    runner = _RecordingRunner()
    pol = WorkerPolicy(max_turns=17, client_config=ClientConfig(base_url="http://secret.local/v1", api_key="sk-local-secret", compress_requests=True))
    rt = JobRuntime(
        base_url="http://mock-ssot.local/v1", default_run_root_path=run_root,
        remote_runner=runner, worker_policy=pol, load_project_instructions=False, include_batch_search_alias=True,  # type: ignore[arg-type]
    )

    with pytest.raises(ValueError, match="outside target_root"):
        await rt.start("subagent", payload={"prompt": "hi"}, preset="p", target_root=target, plane="remote", allowed_roots=[outside])
    assert not run_root.exists() and not runner.launched_specs

    handle = await rt.start("subagent", payload={"prompt": "hi"}, preset="p", target_root=target, plane="remote", allowed_roots=[inner])
    meta = json.loads((handle.run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["load_project_instructions"] is False and meta["compress_requests"] is True and meta["include_batch_search_alias"] is True
    assert meta["worker_policy"] == {"max_turns": 17, "client_config": {"compress_requests": True}}
    assert "api_key" not in meta["worker_policy"].get("client_config", {})
    assert runner.launched_specs[0]["worker_policy"] == meta["worker_policy"]
    assert runner.launched_specs[0]["load_project_instructions"] is False
    assert runner.launched_specs[0]["compress_requests"] is True
    assert runner.launched_specs[0]["include_batch_search_alias"] is True

    meta.update(worker_policy={"max_turns": 23}, load_project_instructions=True, compress_requests=False)
    prep = rt._prepare_local_runtime(
        spec=rt._get_mechanism("subagent"), job_id=handle.job_id, job_dir=handle.run_dir, meta=meta,
        initial_messages=None, base_turn_offset=0,
        base_tokens_offset={"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0},
    )
    assert prep.worker_policy.max_turns == 23 and prep.ctx.hooks.load_project_instructions is True
    assert prep.worker_policy.client_config is not None and prep.worker_policy.client_config.compress_requests is False
    assert prep.ctx.api_key == "sk-local-secret"


async def test_remote_workflow_inlining_and_spec_overrides(tmp_path: Path) -> None:
    target = tmp_path / "proj"
    target.mkdir()
    run_root = tmp_path / "runs"
    runner = _RecordingRunner()
    pol = WorkerPolicy(max_turns=17, client_config=ClientConfig(base_url="http://secret.local/v1", api_key="sk-local-secret", compress_requests=True))
    rt = JobRuntime(
        base_url="http://mock-ssot.local/v1", default_run_root_path=run_root,
        remote_runner=runner, worker_policy=pol, load_project_instructions=False, include_batch_search_alias=True,  # type: ignore[arg-type]
    )

    wf_file = target / "wf.py"
    wf_file.write_text("result = 123\n", encoding="utf-8")
    with pytest.raises(ValueError, match="exactly one"):
        await rt.start("workflow", payload={"script": "result = 1", "script_path": str(wf_file)}, preset="p", target_root=target, plane="remote")
    with pytest.raises(FileNotFoundError):
        await rt.start("workflow", payload={"script_path": str(target / "missing_wf.py")}, preset="p", target_root=target, plane="remote")
    wf_handle = await rt.start("workflow", payload={"script_path": str(wf_file)}, preset="p", target_root=target, plane="remote")
    wf_meta = json.loads((wf_handle.run_dir / "meta.json").read_text(encoding="utf-8"))
    assert wf_meta["payload"]["script"] == "result = 123\n" and wf_meta["payload"]["script_path"] is None

    with pytest.raises(ValueError, match="load_project_instructions"):
        await rt.run_existing_spec({"job_id": "badlpi01", "preset": "p", "target_root": str(target), "load_project_instructions": "false"}, run_root=run_root)
    with pytest.raises(ValueError, match="api_key"):
        await rt.run_existing_spec({"job_id": "badwp001", "preset": "p", "target_root": str(target), "worker_policy": {"client_config": {"api_key": "leak"}}}, run_root=run_root)

    captured_meta: list[dict[str, Any]] = []
    orig_spawn = rt._commit_and_spawn_local

    def _capture_spawn(jdir: Path, m: dict[str, Any], prep: Any, *, unlink_stale_result: bool) -> None:
        captured_meta.extend([dict(m), {"hooks_lpi": prep.ctx.hooks.load_project_instructions, "max_turns": prep.worker_policy.max_turns, "api_key": prep.ctx.api_key}])
        m["state"] = "ok"
        write_json(jdir / "meta.json", m)
        write_json(jdir / "result.json", {"job_id": m["job_id"], "attempt_id": m["attempt_id"], "status": "ok", "tokens": {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}})

    rt._commit_and_spawn_local = _capture_spawn  # type: ignore[method-assign]
    try:
        res_ok = await rt.run_existing_spec(
            {"job_id": "specwin1", "preset": "p", "target_root": str(target), "load_project_instructions": True, "compress_requests": False, "worker_policy": {"max_turns": 7}},
            run_root=run_root,
        )
    finally:
        rt._commit_and_spawn_local = orig_spawn  # type: ignore[method-assign]
    assert res_ok["status"] == "ok"
    assert captured_meta[0]["load_project_instructions"] is True and captured_meta[0]["compress_requests"] is False
    assert captured_meta[0]["worker_policy"] == {"max_turns": 7}
    assert captured_meta[1] == {"hooks_lpi": True, "max_turns": 7, "api_key": "sk-local-secret"}


async def test_remote_resume_preserves_ssot_meta_and_allowed_roots(tmp_path: Path) -> None:
    target = tmp_path / "proj"
    inner = target / "sub"
    outside = tmp_path / "outside"
    inner.mkdir(parents=True)
    outside.mkdir(parents=True)
    run_root = tmp_path / "runs"
    res_dir = run_root / "resjob01"
    res_meta = _remote_meta(
        "resjob01", target, attempt_id="att1", resumable=True, allowed_roots=[str(inner)], state="ok",
        current_turn=1, tokens={"prompt_tokens": 1, "completion_tokens": 1, "reasoning_tokens": 0}, resume_count=0,
        compress_requests=True, include_batch_search_alias=True, load_project_instructions=False,
        worker_policy={"max_turns": 19}, payload={"prompt": "p1"},
    )
    write_json(res_dir / "meta.json", res_meta)
    write_json(res_dir / "messages.json", [{"role": "user", "content": "hi"}])
    runner = _RecordingRunner()
    fresh_rt = JobRuntime(base_url="http://mock-ssot.local/v1", default_run_root_path=run_root, remote_runner=runner)  # type: ignore[arg-type]
    await fresh_rt.resume("resjob01", "p2", run_root=run_root)
    assert runner.launched_specs[0]["worker_policy"] == {"max_turns": 19}
    assert runner.launched_specs[0]["compress_requests"] is True
    assert runner.launched_specs[0]["include_batch_search_alias"] is True
    assert runner.launched_specs[0]["load_project_instructions"] is False

    write_json(res_dir / "meta.json", {**res_meta, "state": "ok", "allowed_roots": [str(outside)]})
    with pytest.raises(ValueError, match="outside target_root"):
        await fresh_rt.resume("resjob01", "p3", run_root=run_root)
