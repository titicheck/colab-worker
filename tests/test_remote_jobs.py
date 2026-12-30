"""Offline unit and integration tests for colab_worker.ops.remote_jobs."""

from __future__ import annotations

import asyncio
import io
import json
import os
import shutil
import subprocess
import tarfile
import time
from pathlib import Path
from typing import Any

import pytest
from conftest import _create_win_junction, _remove_win_junction, init_git_repo, run_async

from colab_worker.ops import remote_jobs as rj_mod
from colab_worker.ops.remote_jobs import (
    CallbackRemoteTransport,
    RemoteJobRunner,
    extract_archive_safely,
    pack_workspace_snapshot,
)


def _make_tar(path: Path, entries: list[tuple[tarfile.TarInfo, bytes | None]]) -> Path:
    with tarfile.open(path, "w:gz") as tf:
        for ti, data in entries:
            if data is None:
                tf.addfile(ti)
            else:
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
    return path


# ---------------------------------------------------------------------------
# Public surface, snapshot packing, exclusions & archive extraction safety
# ---------------------------------------------------------------------------


def test_remote_jobs_public_surface_and_basic_snapshot(tmp_path: Path) -> None:
    assert "export_git_patch" not in rj_mod.__all__
    assert "_is_within_root" not in rj_mod.__all__
    assert not hasattr(rj_mod, "export_git_patch")
    snap_src = tmp_path / "snap_src"
    snap_src.mkdir()
    (snap_src / "hello.txt").write_text("hi\n", encoding="utf-8")
    snap_meta = pack_workspace_snapshot(snap_src, tmp_path / "snap.tar.gz")
    assert snap_meta["file_count"] == 1


def test_snapshot_exclusions_git_fail_closed_and_tar_slip(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    init_git_repo(ws)
    for d, fname in ((".venv", "junk.py"), (".scratch", "note.md"), ("node_modules", "pkg.js")):
        (ws / d).mkdir()
        (ws / d / fname).write_text("x", encoding="utf-8")

    snap = tmp_path / "snap.tar.gz"
    manifest = pack_workspace_snapshot(ws, snap, max_snapshot_bytes=None)
    assert manifest["file_count"] == 1
    with tarfile.open(snap, "r:gz") as tf:
        assert tf.getnames() == ["app.txt"]

    with pytest.raises(ValueError, match="max_snapshot_bytes"):
        pack_workspace_snapshot(ws, tmp_path / "too_big.tar.gz", max_snapshot_bytes=1)

    # Tar-slip rejected.
    evil = _make_tar(tmp_path / "evil.tar.gz", [(tarfile.TarInfo(name="../escape.txt"), b"pwn")])
    with pytest.raises(ValueError, match="traversal|Unsafe"):
        extract_archive_safely(evil, tmp_path / "out")

    # pack_workspace_snapshot fails closed inside a .git repo when git ls-files fails.
    bad_git_dir = tmp_path / "bad_git"
    (bad_git_dir / ".git").mkdir(parents=True)
    (bad_git_dir / "a.txt").write_text("hello", encoding="utf-8")
    with pytest.raises(RuntimeError, match="git ls-files failed"):
        pack_workspace_snapshot(bad_git_dir, tmp_path / "bad.tar.gz")


def test_archive_safety_caps_collisions_overwrite_rollback_and_symlink_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "extract_out"
    for i, name in enumerate(("./C:foo", "a.txt:stream", "CON.txt", "nul", "trail.", "trail ", "bad\x01c", "../esc")):
        arch = _make_tar(tmp_path / f"bad_name_{i}.tar.gz", [(tarfile.TarInfo(name=name), b"x")])
        with pytest.raises(ValueError):
            extract_archive_safely(arch, out_dir)

    for bad_type, label in (
        (tarfile.SYMTYPE, "sym"),
        (tarfile.LNKTYPE, "lnk"),
        (tarfile.FIFOTYPE, "fifo"),
        (tarfile.CONTTYPE, "cont"),
        (tarfile.GNUTYPE_SPARSE, "sparse"),
    ):
        ti = tarfile.TarInfo(name=f"entry_{label}")
        ti.type = bad_type
        ti.linkname = "target"
        arch = _make_tar(tmp_path / f"bad_type_{label}.tar.gz", [(ti, None)])
        with pytest.raises(ValueError, match="Unsafe archive entry type"):
            extract_archive_safely(arch, out_dir)

    arch_two = _make_tar(
        tmp_path / "two.tar.gz",
        [(tarfile.TarInfo(name="a.txt"), b"12345"), (tarfile.TarInfo(name="b.txt"), b"67890")],
    )
    with pytest.raises(ValueError, match="max_members"):
        extract_archive_safely(arch_two, out_dir, max_members=1)
    with pytest.raises(ValueError, match="max_file_bytes"):
        extract_archive_safely(arch_two, out_dir, max_file_bytes=4)
    with pytest.raises(ValueError, match="max_total_bytes"):
        extract_archive_safely(arch_two, out_dir, max_total_bytes=8)

    arch_clash = _make_tar(
        tmp_path / "clash.tar.gz",
        [(tarfile.TarInfo(name="clash"), b"f"), (tarfile.TarInfo(name="clash/child.txt"), b"c")],
    )
    with pytest.raises(ValueError, match="collision"):
        extract_archive_safely(arch_clash, out_dir)

    # Same-FS file-by-file overwrite on 2nd pull.
    pull_dest = tmp_path / "pull_dest"
    td = tarfile.TarInfo(name="sub")
    td.type = tarfile.DIRTYPE
    arch_v1 = _make_tar(tmp_path / "v1.tar.gz", [(td, None), (tarfile.TarInfo(name="sub/data.txt"), b"v1")])
    assert extract_archive_safely(arch_v1, pull_dest) == ["sub/data.txt"]
    assert (pull_dest / "sub" / "data.txt").read_bytes() == b"v1"
    td2 = tarfile.TarInfo(name="sub")
    td2.type = tarfile.DIRTYPE
    arch_v2 = _make_tar(tmp_path / "v2.tar.gz", [(td2, None), (tarfile.TarInfo(name="sub/data.txt"), b"v2-updated")])
    assert extract_archive_safely(arch_v2, pull_dest) == ["sub/data.txt"]
    assert (pull_dest / "sub" / "data.txt").read_bytes() == b"v2-updated"

    # Mid-archive failure leaves destination unchanged & cleans up .cw_stage_*.
    bad_ti = tarfile.TarInfo(name="bad_sym")
    bad_ti.type = tarfile.SYMTYPE
    bad_ti.linkname = "/etc/passwd"
    arch_rb = _make_tar(tmp_path / "rb.tar.gz", [(tarfile.TarInfo(name="should_rollback.txt"), b"nope"), (bad_ti, None)])
    with pytest.raises(ValueError):
        extract_archive_safely(arch_rb, pull_dest)
    assert not (pull_dest / "should_rollback.txt").exists()
    assert not any(p.name.startswith(".cw_stage_") for p in pull_dest.iterdir())

    # Pre-existing symlink ancestor directory rejected before any write.
    orig_islink = os.path.islink
    with monkeypatch.context() as mp:
        mp.setattr(os.path, "islink", lambda p: True if os.path.basename(os.fspath(p)) == "sub" else orig_islink(p))
        with pytest.raises(ValueError, match="symlink"):
            extract_archive_safely(arch_v2, pull_dest)


def test_snapshot_subdir_containment_case_insensitive_excludes_and_junctions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert rj_mod._has_excluded_segment("NODE_MODULES/x.js", rj_mod.DEFAULT_FORCE_EXCLUDES) is True
    assert rj_mod._has_excluded_segment(".GIT/config", rj_mod.DEFAULT_FORCE_EXCLUDES) is True
    assert rj_mod._has_excluded_segment("src/node_modules_ok.py", rj_mod.DEFAULT_FORCE_EXCLUDES) is False

    repo = tmp_path / "mono"
    init_git_repo(repo)
    (repo / ".gitignore").write_text("ignored.secret\n", encoding="utf-8", newline="\n")
    sub = repo / "pkg"
    (sub / "a" / "b").mkdir(parents=True)
    for rel, txt in (
        ("keep.py", "ok\n"),
        ("ignored.secret", "secret\n"),
        (".env", "TOKEN=1\n"),
        (".env.local", "TOKEN=2\n"),
        ("cert.pem", "pem\n"),
        ("priv.key", "key\n"),
        ("a/b/drop.py", "drop\n"),
        ("alias_env", "placeholder\n"),
    ):
        (sub / rel).write_text(txt, encoding="utf-8", newline="\n")
    snap_sub = tmp_path / "sub.tar.gz"
    orig_realpath = os.path.realpath
    orig_islink = os.path.islink

    with monkeypatch.context() as mp:
        mp.setattr(
            os.path,
            "realpath",
            lambda p: orig_realpath(str(sub / ".env")) if os.path.basename(os.fspath(p)) == "alias_env" else orig_realpath(p),
        )
        mp.setattr(
            os.path,
            "islink",
            lambda p: True if os.path.basename(os.fspath(p)) == "alias_env" else orig_islink(p),
        )
        pack_workspace_snapshot(sub, snap_sub, extra_excludes=("a/b",))
    with tarfile.open(snap_sub, "r:gz") as tf:
        assert tf.getnames() == ["keep.py"]

    if os.name == "nt":
        ext_repo = tmp_path / "ext_repo"
        init_git_repo(ext_repo, initial_file="secret.txt", content="do-not-delete\n")

        nongit = tmp_path / "nongit_ws"
        nongit.mkdir()
        (nongit / "ok.txt").write_text("ok\n", encoding="utf-8", newline="\n")
        ng_junc = nongit / "jdir"
        _create_win_junction(ng_junc, ext_repo)
        try:
            snap_ng = tmp_path / "ng.tar.gz"
            pack_workspace_snapshot(nongit, snap_ng)
            with tarfile.open(snap_ng, "r:gz") as tf:
                assert tf.getnames() == ["ok.txt"]
        finally:
            _remove_win_junction(ng_junc)

        git_ws = tmp_path / "git_junc_ws"
        git_ws.mkdir()
        subprocess.run(["git", "init", "-q"], cwd=str(git_ws), check=True)
        (git_ws / "real.txt").write_text("real\n", encoding="utf-8", newline="\n")
        g_junc = git_ws / "jdir"
        _create_win_junction(g_junc, ext_repo)
        try:
            snap_g = tmp_path / "g.tar.gz"
            pack_workspace_snapshot(git_ws, snap_g)
            with tarfile.open(snap_g, "r:gz") as tf:
                assert tf.getnames() == ["real.txt"]
        finally:
            _remove_win_junction(g_junc)


# ---------------------------------------------------------------------------
# RemoteJobRunner launch, credentials, rollback, Plan A resume, PID parity & liveness
# ---------------------------------------------------------------------------


def test_remote_job_runner_dir_guard_credentials_and_plan_a_resume(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    init_git_repo(ws)
    snap = tmp_path / "snap.tar.gz"
    pack_workspace_snapshot(ws, snap)

    # Single-segment guard & root '/' preservation.
    dummy_t = CallbackRemoteTransport(lambda _c: (0, "", ""), lambda _l, _r: None, lambda _r, _l: None)
    runner_root = RemoteJobRunner(dummy_t, remote_run_root="/")
    assert runner_root.remote_job_dir("job1") == "/job1"
    for bad_id in ("", ".", "..", "a/b", "a\\b", "a\x00b"):
        with pytest.raises(ValueError, match="Invalid job_id"):
            runner_root.remote_job_dir(bad_id)

    commands: list[str] = []
    uploads: list[str] = []
    remote_alive = {"dir": False}
    refreshed = {"count": 0}
    now = [0.0]

    def exec_fn(cmd: str) -> tuple[int, str, str]:
        commands.append(cmd)
        if "--git-dir=" in cmd and "rev-parse" in cmd:
            return 0, ("PRESENT\n" if remote_alive["dir"] else "MISSING\n"), ""
        if "kill -0" in cmd:
            return 0, "DEAD\n", ""
        if cmd.startswith("cat ") and cmd.endswith("job.pid"):
            return 0, "4242\n", ""
        return 0, "", ""

    async def _run_remote() -> None:
        transport = CallbackRemoteTransport(
            exec_fn=exec_fn,
            upload_fn=lambda _l, r: uploads.append(r),
            download_fn=lambda _r, local_p: local_p.write_bytes(snap.read_bytes()),
        )
        runner = RemoteJobRunner(
            transport,
            remote_run_root="/tmp/cw_remote",
            token_refresh_interval_s=2400.0,
            refresh_token_fn=lambda: refreshed.__setitem__("count", refreshed["count"] + 1),
            clock_fn=lambda: now[0],
        )
        assert await runner.maybe_refresh_token() is False
        now[0] = 2401.0
        assert await runner.maybe_refresh_token() is True and refreshed["count"] == 1

        jdir = await runner.launch_job(
            job_id="rj1",
            job_spec={"job_id": "rj1", "prompt": "with 'quotes' & 中文"},
            target_root=ws,
            upload_snapshot=True,
        )
        assert jdir == "/tmp/cw_remote/rj1"
        assert any(u.endswith("/job_spec.json") for u in uploads)
        assert any(u.endswith("/remote_entry.py") for u in uploads)
        assert any(u.endswith("/snapshot.tar.gz") for u in uploads)
        launch_cmd = [c for c in commands if "--detach" in c][0]
        assert "中文" not in launch_cmd and "quotes" not in launch_cmd and "nohup" not in launch_cmd

        assert await runner.cancel_job("rj1") is True
        assert any("kill -TERM -4242" in c for c in commands)
        assert not any("pkill" in c for c in commands)

        local_job = tmp_path / "local_rj1"
        (local_job / "artifacts").mkdir(parents=True)
        (local_job / "messages.json").write_text("[]", encoding="utf-8")
        (local_job / "artifacts" / "remote.patch").write_text("diff", encoding="utf-8")
        with pytest.raises(RuntimeError, match="dirty patch"):
            await runner.prepare_resume(
                job_id="rj1",
                job_spec={"job_id": "rj1"},
                target_root=ws,
                local_job_dir=local_job,
                permission_mode="coding",
            )

        uploads.clear()
        await runner.prepare_resume(
            job_id="rj1",
            job_spec={"job_id": "rj1"},
            target_root=ws,
            local_job_dir=local_job,
            permission_mode="read_only",
        )
        assert any(u.endswith("/snapshot.tar.gz") for u in uploads)

        remote_alive["dir"] = True
        uploads.clear()
        await runner.prepare_resume(
            job_id="rj1",
            job_spec={"job_id": "rj1"},
            target_root=ws,
            local_job_dir=local_job,
            permission_mode="coding",
        )
        assert not any(u.endswith("/snapshot.tar.gz") for u in uploads)
        assert any(u.endswith("/messages.json") for u in uploads)

    run_async(_run_remote())


def test_remote_job_runner_api_key_isolation_and_unknown_liveness() -> None:
    commands: list[str] = []
    uploaded_specs: list[dict[str, Any]] = []
    uploaded_paths: list[str] = []

    def exec_fn(cmd: str) -> tuple[int, str, str]:
        commands.append(cmd)
        if "kill -0" in cmd:
            raise ConnectionError("transient ssh blip")
        return 0, "", ""

    def upload_fn(local_p: Path, remote_p: str) -> None:
        uploaded_paths.append(remote_p)
        if remote_p.endswith("/job_spec.json"):
            uploaded_specs.append(json.loads(local_p.read_text(encoding="utf-8")))

    async def _run() -> None:
        runner = RemoteJobRunner(
            CallbackRemoteTransport(exec_fn=exec_fn, upload_fn=upload_fn, download_fn=lambda _r, _l: None),
            remote_run_root="/tmp/cw_r",
        )
        await runner.launch_job(job_id="k1", job_spec={"job_id": "k1", "api_key": "tok-xyz"}, upload_snapshot=False)
        assert "api_key" not in uploaded_specs[-1]
        assert any(p.endswith("/.api_key") for p in uploaded_paths)
        assert any("mkdir -p -m 700" in c and "chmod 700" in c for c in commands)

        uploaded_paths.clear()
        await runner.launch_job(job_id="k1", job_spec={"job_id": "k1"}, upload_snapshot=False)
        assert not any(p.endswith("/.api_key") for p in uploaded_paths)
        assert any("rm -f" in c and ".api_key" in c for c in commands)

        assert await runner.liveness("k1") == "UNKNOWN"

    run_async(_run())

    # Legacy EXISTS token is no longer accepted by _remote_path_state.
    r_exists = RemoteJobRunner(
        CallbackRemoteTransport(lambda _c: (0, "EXISTS\n", ""), lambda _l, _r: None, lambda _r, _l: None)
    )
    assert run_async(r_exists._remote_path_state("/tmp/x")) == "UNKNOWN"

    # Upload failure on .api_key triggers best-effort rm -f rollback.
    rm_cmds: list[str] = []

    def _upload_boom(_local: Path, remote_path: str) -> None:
        if remote_path.endswith(".api_key"):
            raise RuntimeError("upload timeout after write")

    r_key = RemoteJobRunner(
        CallbackRemoteTransport(
            lambda cmd: (rm_cmds.append(cmd) if "rm -f" in cmd else None, (0, "", ""))[1],
            _upload_boom,
            lambda _r, _l: None,
        )
    )
    with pytest.raises(RuntimeError, match="upload timeout"):
        run_async(r_key.launch_job(job_id="k1", job_spec={"api_key": "secret-tok"}, upload_snapshot=False))
    assert any(".api_key" in c for c in rm_cmds)


def test_remote_job_runner_single_flight_refresh_launch_order_and_liveness_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    init_git_repo(repo)
    ops_order: list[str] = []
    launched_cmds: list[str] = []
    fail_launch_cmd = {"yes": False}
    refresh_calls = {"n": 0}
    clock = [0.0]

    async def _slow_refresh() -> None:
        refresh_calls["n"] += 1
        await asyncio.sleep(0.03)

    def _t_exec(cmd: str) -> tuple[int, str, str]:
        ops_order.append(f"exec:{cmd[:20]}")
        launched_cmds.append(cmd)
        if "--detach" in cmd and fail_launch_cmd["yes"]:
            return 1, "", "spawn failed"
        if "--git-dir=" in cmd and "rev-parse" in cmd:
            return 0, "WEIRD_OUTPUT\n", ""
        return 0, "", ""

    async def _run_async() -> None:
        runner = RemoteJobRunner(
            CallbackRemoteTransport(_t_exec, lambda _l, r: ops_order.append(f"up:{r.rsplit('/', 1)[-1]}"), lambda _r, _l: None),
            remote_run_root="/tmp/cw_w3",
            token_refresh_interval_s=100.0,
            refresh_token_fn=_slow_refresh,
            clock_fn=lambda: clock[0],
        )
        clock[0] = 150.0
        r1, r2, r3 = await asyncio.gather(
            runner.maybe_refresh_token(),
            runner.maybe_refresh_token(),
            runner.maybe_refresh_token(),
        )
        assert refresh_calls["n"] == 1
        assert [r1, r2, r3].count(True) == 1

        with pytest.raises(RuntimeError, match="Unable to determine"):
            await runner.remote_dir_exists("j1")

        # Pack-before-mutate: nonexistent target_root fails BEFORE any remote exec/upload.
        ops_order.clear()
        with pytest.raises(FileNotFoundError):
            await runner.launch_job(
                job_id="j_bad",
                job_spec={"job_id": "j_bad", "api_key": "secret"},
                target_root=tmp_path / "does_not_exist",
                upload_snapshot=True,
            )
        assert ops_order == []

        # .api_key uploaded strictly LAST, stale artifacts unlinked, no CLI setsid/nohup.
        ops_order.clear()
        launched_cmds.clear()
        await runner.launch_job(
            job_id="j_ok",
            job_spec={"job_id": "j_ok", "api_key": "secret"},
            target_root=repo,
            upload_snapshot=True,
        )
        assert [o for o in ops_order if o.startswith("up:")][-1] == "up:.api_key"
        assert any("rm -f" in c and "result.json" in c and "artifacts_pull.tar.gz" in c for c in launched_cmds)
        launch_cmd = [c for c in launched_cmds if "--detach" in c][0]
        assert "setsid" not in launch_cmd and "nohup" not in launch_cmd
        assert "job.pid.launch." not in launch_cmd and "rm -f" in launch_cmd and "job.pid" in launch_cmd

        launched_cmds.clear()
        fail_launch_cmd["yes"] = True
        with pytest.raises(RuntimeError, match="spawn failed"):
            await runner.launch_job(
                job_id="j_fail",
                job_spec={"job_id": "j_fail", "api_key": "secret"},
                target_root=repo,
                upload_snapshot=False,
            )
        assert any("rm -f" in c and ".api_key" in c for c in launched_cmds)

    run_async(_run_async())

    # POSIX liveness probe syntax & comm-with-parens parsing.
    bash_bin = shutil.which("bash") or (
        r"C:\Program Files\Git\bin\bash.exe" if Path(r"C:\Program Files\Git\bin\bash.exe").is_file() else None
    )
    if bash_bin:
        captured_probe: list[str] = []
        r_probe = RemoteJobRunner(
            CallbackRemoteTransport(lambda c: (captured_probe.append(c), (0, "DEAD\n", ""))[1], lambda _l, _r: None, lambda _r, _l: None)
        )
        assert run_async(r_probe.liveness("p1")) == "DEAD"
        syn = subprocess.run([bash_bin, "-n", "-c", captured_probe[0]], capture_output=True, text=True, check=False)
        assert syn.returncode == 0, syn.stderr
        start_idx = captured_probe[0].index('case "$stat_line" in ')
        end_idx = captured_probe[0].index("esac;", start_idx) + len("esac;")
        stat_case = captured_probe[0][start_idx:end_idx]
        for stat_sample, expected in (
            ("4242 (my ) weird (comm)) Z 1 2 3", "DEAD"),
            ("4242 (my ) weird (comm)) X 1 2 3", "DEAD"),
            ("4242 (my ) weird (comm)) S 1 2 3", "ALIVE"),
        ):
            out_s = subprocess.run(
                [bash_bin, "-c", f'pid=999999; stat_line="{stat_sample}"; {stat_case}'],
                capture_output=True,
                text=True,
                check=True,
            )
            assert out_s.stdout.strip() == expected
        bad_pid_file = tmp_path / "bad.pid"
        p_probe = captured_probe[0].replace("/tmp/colab_worker_jobs/p1/job.pid", f"'{bad_pid_file.as_posix()}'")
        for bad_pid in ("12 34\n", "00\n", "01\n", "007\n"):
            bad_pid_file.write_text(bad_pid, encoding="utf-8")
            out_u = subprocess.run([bash_bin, "-c", p_probe], capture_output=True, text=True, check=False)
            assert out_u.returncode == 0 and out_u.stdout.strip() == "UNKNOWN", (bad_pid, out_u.stdout)

    # cancel_job rejects leading-zero PID (S3:S3-D10).
    cmds: list[str] = []

    async def _exec_leading_zero(cmd: str) -> tuple[int, str, str]:
        cmds.append(cmd)
        if cmd.startswith("cat "):
            return 0, "00123\n", ""
        return 0, "", ""

    runner_lz = RemoteJobRunner(CallbackRemoteTransport(_exec_leading_zero, lambda _l, _r: None, lambda _r, _l: None))
    assert run_async(runner_lz.cancel_job("lz1")) is False
    assert not any("kill -TERM" in c for c in cmds)

    # launch_job rolls back via cancel_job on CancelledError after launch_started (S2:D-S2-02).
    cancel_called = 0

    async def _exec_cancel_mid_launch(cmd: str) -> tuple[int, str, str]:
        if "--detach" in cmd:
            raise asyncio.CancelledError()
        return 0, "", ""

    runner_rb = RemoteJobRunner(CallbackRemoteTransport(_exec_cancel_mid_launch, lambda _l, _r: None, lambda _r, _l: None))

    async def _fake_cancel(_jid: str) -> bool:
        nonlocal cancel_called
        cancel_called += 1
        return True

    monkeypatch.setattr(runner_rb, "cancel_job", _fake_cancel)
    with pytest.raises(asyncio.CancelledError):
        run_async(runner_rb.launch_job(job_id="rb1", job_spec={"job_id": "rb1", "preset": "p"}, target_root=None, upload_snapshot=False))
    assert cancel_called == 1

    # Single-loop cooperative single-flight maybe_refresh_token (F3-01 / F3-02).
    now_box = [1000.0]
    rf_calls = 0
    mode_box = ["fail"]

    async def _test_single_flight() -> None:
        nonlocal rf_calls
        entered = asyncio.Event()
        release = asyncio.Event()

        async def _refresh_fn() -> None:
            nonlocal rf_calls
            rf_calls += 1
            entered.set()
            await release.wait()
            if mode_box[0] == "fail":
                raise RuntimeError("refresh boom")

        runner_rf = RemoteJobRunner(
            CallbackRemoteTransport(lambda _c: (0, "", ""), lambda _l, _r: None, lambda _r, _l: None),
            token_refresh_interval_s=10.0,
            refresh_token_fn=_refresh_fn,
            clock_fn=lambda: now_box[0],
        )
        now_box[0] = 2000.0

        # (a) Leader RuntimeError propagates to BOTH leader and single-loop waiter.
        t_leader = asyncio.create_task(runner_rf.maybe_refresh_token())
        await entered.wait()
        t_waiter = asyncio.create_task(runner_rf.maybe_refresh_token())
        await asyncio.sleep(0)
        release.set()
        res_pair = await asyncio.gather(t_leader, t_waiter, return_exceptions=True)
        assert isinstance(res_pair[0], RuntimeError) and "refresh boom" in str(res_pair[0])
        assert isinstance(res_pair[1], RuntimeError) and "refresh boom" in str(res_pair[1])
        assert rf_calls == 1
        assert runner_rf._refresh_inflight is None

        # (a2) Zero-waiter failure clears inflight without unretrieved future exception.
        entered = asyncio.Event()
        release = asyncio.Event()
        t_solo = asyncio.create_task(runner_rf.maybe_refresh_token())
        await entered.wait()
        release.set()
        with pytest.raises(RuntimeError, match="refresh boom"):
            await t_solo
        assert rf_calls == 2
        assert runner_rf._refresh_inflight is None

        # (b) Leader cancellation cancels waiter cleanly and clears inflight.
        entered = asyncio.Event()
        release = asyncio.Event()
        mode_box[0] = "ok"
        t_leader2 = asyncio.create_task(runner_rf.maybe_refresh_token())
        await entered.wait()
        t_waiter2 = asyncio.create_task(runner_rf.maybe_refresh_token())
        await asyncio.sleep(0)
        t_leader2.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t_leader2
        with pytest.raises(asyncio.CancelledError):
            await t_waiter2
        assert runner_rf._refresh_inflight is None

        # (c) Waiter cancellation via asyncio.shield does NOT abort leader.
        entered = asyncio.Event()
        release = asyncio.Event()
        t_leader3 = asyncio.create_task(runner_rf.maybe_refresh_token())
        await entered.wait()
        t_waiter3 = asyncio.create_task(runner_rf.maybe_refresh_token())
        await asyncio.sleep(0)
        t_waiter3.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t_waiter3
        assert not t_leader3.done()
        release.set()
        assert await t_leader3 is True
        assert runner_rf._refresh_inflight is None

    run_async(_test_single_flight())


def test_snapshot_clean_git_env_and_remote_dir_exists_tristate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "snap_repo"
    init_git_repo(repo, initial_file="ok.txt", content="hello\n")
    poison_idx = tmp_path / "bad.idx"
    poison_idx.write_bytes(b"corrupt")
    with monkeypatch.context() as mp:
        mp.setenv("GIT_DIR", str(tmp_path / "nonexistent_git_dir"))
        mp.setenv("GIT_INDEX_FILE", str(poison_idx))
        info = pack_workspace_snapshot(repo, tmp_path / "snap.tar.gz")
    assert info["file_count"] == 1

    # LF-09: remote_dir_exists distinguishes MISSING (False) vs corrupt .git UNKNOWN (RuntimeError).
    responses: list[tuple[int, str, str]] = [(0, "MISSING\n", ""), (0, "UNKNOWN\n", ""), (0, "PRESENT\n", "")]
    seen_cmds: list[str] = []

    def _exec(cmd: str) -> tuple[int, str, str]:
        seen_cmds.append(cmd)
        return responses.pop(0)

    runner = RemoteJobRunner(
        CallbackRemoteTransport(_exec, lambda _l, _r: None, lambda _r, _l: None),
        remote_run_root="/tmp/cw",
    )
    assert run_async(runner.remote_dir_exists("job_a")) is False
    assert "test ! -e" in seen_cmds[0]
    with pytest.raises(RuntimeError, match="Unable to determine"):
        run_async(runner.remote_dir_exists("job_a"))
    assert run_async(runner.remote_dir_exists("job_a")) is True
