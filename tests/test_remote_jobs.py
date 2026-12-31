"""Offline unit and integration tests for colab_worker.ops.remote_jobs."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from conftest import (
    _create_win_junction, _remove_win_junction, bash_env, init_git_repo,
    require_bash, run_bash, write_json, write_tar_gz,
)

from colab_worker.ops import remote_jobs as rj_mod
from colab_worker.ops.remote_jobs import RemoteJobRunner, extract_archive_safely, pack_workspace_snapshot


@dataclass(frozen=True)
class _StubTransport:
    """Minimal local test stub matching SshRemoteTransport's 3-method contract."""

    exec_fn: Any
    upload_fn: Any
    download_fn: Any

    async def exec_remote(self, cmd: str) -> tuple[int, str, str]:
        res = self.exec_fn(cmd)
        if asyncio.iscoroutine(res):
            return await res
        return res

    async def upload_file(self, local_path: Path, remote_path: str) -> None:
        res = self.upload_fn(local_path, remote_path)
        if asyncio.iscoroutine(res):
            await res

    async def download_file(self, remote_path: str, local_path: Path) -> None:
        res = self.download_fn(remote_path, local_path)
        if asyncio.iscoroutine(res):
            await res


def test_remote_jobs_public_surface_and_basic_snapshot(tmp_path: Path) -> None:
    assert "export_git_patch" not in rj_mod.__all__
    assert "_is_within_root" not in rj_mod.__all__
    assert not hasattr(rj_mod, "export_git_patch")
    assert not hasattr(rj_mod, "RemoteTransport")
    assert not hasattr(rj_mod, "CallbackRemoteTransport")
    assert not hasattr(RemoteJobRunner, "wait_and_pull")
    assert "RemoteCancelResult" in rj_mod.__all__
    snap_src = tmp_path / "snap_src"
    snap_src.mkdir()
    (snap_src / "hello.txt").write_text("hi\n", encoding="utf-8")
    assert pack_workspace_snapshot(snap_src, tmp_path / "snap.tar.gz")["file_count"] == 1


def test_snapshot_exclusions_git_fail_closed_and_tar_slip(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    init_git_repo(ws)
    for d, fname in ((".venv", "junk.py"), (".scratch", "note.md"), ("node_modules", "pkg.js")):
        (ws / d).mkdir()
        (ws / d / fname).write_text("x", encoding="utf-8")

    snap = tmp_path / "snap.tar.gz"
    assert pack_workspace_snapshot(ws, snap, max_snapshot_bytes=None)["file_count"] == 1
    with tarfile.open(snap, "r:gz") as tf:
        assert tf.getnames() == ["app.txt"]

    with pytest.raises(ValueError, match="max_snapshot_bytes"):
        pack_workspace_snapshot(ws, tmp_path / "too_big.tar.gz", max_snapshot_bytes=1)

    evil = write_tar_gz(tmp_path / "evil.tar.gz", [("../escape.txt", b"pwn")])
    with pytest.raises(ValueError, match="traversal|Unsafe"):
        extract_archive_safely(evil, tmp_path / "out")

    bad_git_dir = tmp_path / "bad_git"
    (bad_git_dir / ".git").mkdir(parents=True)
    (bad_git_dir / "a.txt").write_text("hello", encoding="utf-8")
    with pytest.raises(RuntimeError, match="git ls-files failed"):
        pack_workspace_snapshot(bad_git_dir, tmp_path / "bad.tar.gz")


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
        ("keep.py", "ok\n"), ("ignored.secret", "secret\n"), (".env", "TOKEN=1\n"), (".env.local", "TOKEN=2\n"),
        ("cert.pem", "pem\n"), ("priv.key", "key\n"), ("a/b/drop.py", "drop\n"), ("alias_env", "placeholder\n"),
    ):
        (sub / rel).write_text(txt, encoding="utf-8", newline="\n")
    snap_sub = tmp_path / "sub.tar.gz"
    orig_realpath, orig_islink = os.path.realpath, os.path.islink

    with monkeypatch.context() as mp:
        mp.setattr(os.path, "realpath", lambda p: orig_realpath(str(sub / ".env")) if os.path.basename(os.fspath(p)) == "alias_env" else orig_realpath(p))
        mp.setattr(os.path, "islink", lambda p: True if os.path.basename(os.fspath(p)) == "alias_env" else orig_islink(p))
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


async def test_remote_job_runner_dir_guard_bundle_launch_and_plan_a_resume(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    init_git_repo(ws)
    snap = tmp_path / "snap.tar.gz"
    pack_workspace_snapshot(ws, snap)

    dummy_t = _StubTransport(lambda _c: (0, "", ""), lambda _l, _r: None, lambda _r, _l: None)
    runner_root = RemoteJobRunner(dummy_t, remote_run_root="/")
    assert runner_root.remote_job_dir("job1") == "/job1"
    for bad_id in ("", ".", "..", "a/b", "a\\b", "a\x00b"):
        with pytest.raises(ValueError, match="Invalid job_id"):
            runner_root.remote_job_dir(bad_id)

    commands: list[str] = []
    uploads: list[str] = []
    bundle_members: list[str] = []
    remote_alive = {"dir": False}

    def exec_fn(cmd: str) -> tuple[int, str, str]:
        commands.append(cmd)
        if "--git-dir=" in cmd and "rev-parse" in cmd:
            return 0, ("PRESENT\n" if remote_alive["dir"] else "MISSING\n"), ""
        if "kill -0" in cmd and "kill -TERM" in cmd:
            return 0, "SIGNALED\n", ""
        if "kill -0" in cmd:
            return 0, "DEAD\n", ""
        return 0, "", ""

    def upload_fn(local_p: Path, remote_p: str) -> None:
        uploads.append(remote_p)
        if remote_p.endswith("/.bundle.tar"):
            # Verify raw POSIX USTAR magic (tarfile.open in read mode does not populate format).
            header = local_p.read_bytes()[:512]
            assert header[257:263] == b"ustar\x00"
            with tarfile.open(local_p, "r:") as tf:
                bundle_members[:] = tf.getnames()

    transport = _StubTransport(
        exec_fn=exec_fn,
        upload_fn=upload_fn,
        download_fn=lambda _r, local_p: local_p.write_bytes(snap.read_bytes()),
    )
    runner = RemoteJobRunner(
        transport,
        remote_run_root="/tmp/cw_remote",
        remote_python="/opt/venv/bin/python",
    )

    jdir = await runner.launch_job(
        job_id="rj1", job_spec={"job_id": "rj1", "prompt": "with 'quotes' & 中文"},
        target_root=ws, upload_snapshot=True,
    )
    assert jdir == "/tmp/cw_remote/rj1"
    # Keyless 2-RPC launch: 1 bundle upload + 1 fused exec_remote
    assert uploads == ["/tmp/cw_remote/rj1/.bundle.tar"]
    assert set(bundle_members) == {"job_spec.json", "remote_entry.py", "snapshot.tar.gz"}
    assert ".api_key" not in bundle_members
    assert len(commands) == 1
    launch_cmd = commands[0]
    assert "chmod 700" in launch_cmd
    assert "rm -f" in launch_cmd and ".api_key" in launch_cmd
    assert "tar -xf" in launch_cmd and "-C" in launch_cmd and ".bundle.tar" in launch_cmd
    assert "/opt/venv/bin/python" in launch_cmd and "--detach" in launch_cmd
    assert "中文" not in launch_cmd and "quotes" not in launch_cmd and "nohup" not in launch_cmd

    # 1-RPC tri-state cancel
    commands.clear()
    assert await runner.cancel_job("rj1") == "SIGNALED"
    assert len(commands) == 1
    assert "kill -TERM -" in commands[0] and "pkill" not in commands[0]

    local_job = tmp_path / "local_rj1"
    write_json(local_job / "messages.json", [])
    (local_job / "artifacts").mkdir(parents=True)
    (local_job / "artifacts" / "remote.patch").write_text("diff", encoding="utf-8")
    with pytest.raises(RuntimeError, match="dirty patch"):
        await runner.prepare_resume(job_id="rj1", job_spec={"job_id": "rj1"}, target_root=ws, local_job_dir=local_job, permission_mode="coding")

    uploads.clear()
    bundle_members.clear()
    await runner.prepare_resume(job_id="rj1", job_spec={"job_id": "rj1"}, target_root=ws, local_job_dir=local_job, permission_mode="read_only")
    assert "snapshot.tar.gz" in bundle_members and "messages.json" in bundle_members

    remote_alive["dir"] = True
    uploads.clear()
    bundle_members.clear()
    await runner.prepare_resume(job_id="rj1", job_spec={"job_id": "rj1"}, target_root=ws, local_job_dir=local_job, permission_mode="coding")
    assert "snapshot.tar.gz" not in bundle_members and "messages.json" in bundle_members


async def test_remote_job_runner_api_key_isolation_and_unknown_liveness() -> None:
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
        if remote_p.endswith("/.bundle.tar"):
            with tarfile.open(local_p, "r:") as tf:
                assert ".api_key" not in tf.getnames()
                spec_f = tf.extractfile("job_spec.json")
                assert spec_f is not None
                uploaded_specs.append(json.loads(spec_f.read().decode("utf-8")))

    runner = RemoteJobRunner(
        _StubTransport(exec_fn=exec_fn, upload_fn=upload_fn, download_fn=lambda _r, _l: None),
        remote_run_root="/tmp/cw_r",
    )
    await runner.launch_job(job_id="k1", job_spec={"job_id": "k1", "api_key": "tok-xyz"}, upload_snapshot=False)
    assert "api_key" not in uploaded_specs[-1]
    assert uploaded_paths == ["/tmp/cw_r/k1/.bundle.tar", "/tmp/cw_r/k1/.api_key"]
    assert any("chmod 700" in c for c in commands)

    uploaded_paths.clear()
    commands.clear()
    await runner.launch_job(job_id="k1", job_spec={"job_id": "k1"}, upload_snapshot=False)
    assert uploaded_paths == ["/tmp/cw_r/k1/.bundle.tar"]
    assert any("rm -f" in c and ".api_key" in c for c in commands)

    assert await runner.liveness("k1") == "UNKNOWN"
    assert await runner.cancel_job("k1") == "UNKNOWN"

    r_exists = RemoteJobRunner(
        _StubTransport(lambda _c: (0, "EXISTS\n", ""), lambda _l, _r: None, lambda _r, _l: None)
    )
    assert await r_exists._remote_path_state("/tmp/x") == "UNKNOWN"

    rm_cmds: list[str] = []

    def _upload_boom(_local: Path, remote_path: str) -> None:
        if remote_path.endswith(".api_key"):
            raise RuntimeError("upload timeout after write")

    r_key = RemoteJobRunner(
        _StubTransport(
            lambda cmd: (rm_cmds.append(cmd) if "rm -f" in cmd else None, (0, "", ""))[1],
            _upload_boom,
            lambda _r, _l: None,
        )
    )
    with pytest.raises(RuntimeError, match="upload timeout"):
        await r_key.launch_job(job_id="k1", job_spec={"api_key": "secret-tok"}, upload_snapshot=False)
    assert any(".api_key" in c and ".bundle.tar" in c for c in rm_cmds)


async def test_remote_job_runner_launch_order_rollback_and_cancel_tristate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    init_git_repo(repo)
    ops_order: list[str] = []
    launched_cmds: list[str] = []
    fail_launch_cmd = {"yes": False}

    def _t_exec(cmd: str) -> tuple[int, str, str]:
        ops_order.append(f"exec:{cmd[:20]}")
        launched_cmds.append(cmd)
        if "--detach" in cmd and fail_launch_cmd["yes"]:
            return 1, "", "spawn failed"
        if "--git-dir=" in cmd and "rev-parse" in cmd:
            return 0, "WEIRD_OUTPUT\n", ""
        return 0, "", ""

    runner = RemoteJobRunner(
        _StubTransport(_t_exec, lambda _l, r: ops_order.append(f"up:{r.rsplit('/', 1)[-1]}"), lambda _r, _l: None),
        remote_run_root="/tmp/cw_w3",
    )
    with pytest.raises(RuntimeError, match="Unable to determine"):
        await runner.remote_dir_exists("j1")

    ops_order.clear()
    with pytest.raises(FileNotFoundError):
        await runner.launch_job(
            job_id="j_bad", job_spec={"job_id": "j_bad", "api_key": "secret"},
            target_root=tmp_path / "does_not_exist", upload_snapshot=True,
        )
    assert ops_order == []

    ops_order.clear()
    launched_cmds.clear()
    await runner.launch_job(
        job_id="j_ok", job_spec={"job_id": "j_ok", "api_key": "secret"},
        target_root=repo, upload_snapshot=True,
    )
    assert [o for o in ops_order if o.startswith("up:")] == ["up:.bundle.tar", "up:.api_key"]
    assert any("rm -f" in c and "result.json" in c and "artifacts_pull.tar.gz" in c for c in launched_cmds)
    launch_cmd = [c for c in launched_cmds if "--detach" in c][0]
    assert "setsid" not in launch_cmd and "nohup" not in launch_cmd
    assert "job.pid.launch." not in launch_cmd and "rm -f" in launch_cmd and "job.pid" in launch_cmd

    launched_cmds.clear()
    fail_launch_cmd["yes"] = True
    with pytest.raises(RuntimeError, match="spawn failed"):
        await runner.launch_job(
            job_id="j_fail", job_spec={"job_id": "j_fail", "api_key": "secret"},
            target_root=repo, upload_snapshot=False,
        )
    assert any("rm -f" in c and ".api_key" in c for c in launched_cmds)

    # Tri-state cancel parsing
    for out_tok, expected in (("SIGNALED\n", "SIGNALED"), ("ALREADY_DEAD\n", "ALREADY_DEAD"), ("UNKNOWN\n", "UNKNOWN"), ("WEIRD\n", "UNKNOWN")):
        r_tok = RemoteJobRunner(_StubTransport(lambda _c, tok=out_tok: (0, tok, ""), lambda _l, _r: None, lambda _r, _l: None))
        assert await r_tok.cancel_job("c1") == expected

    cancel_called = 0

    async def _exec_cancel_mid_launch(cmd: str) -> tuple[int, str, str]:
        if "--detach" in cmd:
            raise asyncio.CancelledError()
        return 0, "", ""

    async def _fake_cancel(_jid: str) -> str:
        nonlocal cancel_called
        cancel_called += 1
        return "SIGNALED"

    runner_rb = RemoteJobRunner(_StubTransport(_exec_cancel_mid_launch, lambda _l, _r: None, lambda _r, _l: None))
    monkeypatch.setattr(runner_rb, "cancel_job", _fake_cancel)
    with pytest.raises(asyncio.CancelledError):
        await runner_rb.launch_job(job_id="rb1", job_spec={"job_id": "rb1", "preset": "p"}, target_root=None, upload_snapshot=False)
    assert cancel_called == 1


async def test_remote_job_runner_posix_liveness_and_cancel_scripts(tmp_path: Path) -> None:
    bash_bin = require_bash()
    env = bash_env()
    captured_probe: list[str] = []
    captured_cancel: list[str] = []

    def _capture(cmd: str) -> tuple[int, str, str]:
        if "SIGNALED" in cmd:
            captured_cancel.append(cmd)
            return 0, "ALREADY_DEAD\n", ""
        captured_probe.append(cmd)
        return 0, "DEAD\n", ""

    r_probe = RemoteJobRunner(_StubTransport(_capture, lambda _l, _r: None, lambda _r, _l: None))
    assert await r_probe.liveness("p1") == "DEAD"
    assert await r_probe.cancel_job("p1") == "ALREADY_DEAD"

    for script in (captured_probe[0], captured_cancel[0]):
        syn = subprocess.run([bash_bin, "-n", "-c", script], env=env, capture_output=True, text=True, check=False)
        assert syn.returncode == 0, syn.stderr

    start_idx = captured_probe[0].index('case "$stat_line" in ')
    end_idx = captured_probe[0].index("esac;", start_idx) + len("esac;")
    stat_case = captured_probe[0][start_idx:end_idx]
    stat_res = run_bash(
        bash_bin,
        f'pid=999999; for stat_line in "$@"; do {stat_case} done',
        "4242 (my ) weird (comm)) Z 1 2 3",
        "4242 (my ) weird (comm)) X 1 2 3",
        "4242 (my ) weird (comm)) S 1 2 3",
        env=env,
    )
    assert stat_res.returncode == 0, stat_res.stderr
    assert stat_res.stdout.splitlines() == ["DEAD", "DEAD", "ALIVE"]

    bad_pid_files = []
    for idx, content in enumerate(("12 34\n", "00\n", "01\n", "007\n")):
        pf = tmp_path / f"bad_{idx}.pid"
        pf.write_text(content, encoding="utf-8", newline="\n")
        bad_pid_files.append(pf.as_posix())
    probe_body = captured_probe[0].replace("/tmp/colab_worker_jobs/p1/job.pid", '"$pf"')
    pid_res = run_bash(
        bash_bin,
        f'for pf in "$@"; do ({probe_body}); echo "RC=$?"; done',
        *bad_pid_files,
        env=env,
    )
    assert pid_res.returncode == 0, pid_res.stderr
    assert pid_res.stdout.splitlines() == ["UNKNOWN", "RC=0"] * 4


async def test_snapshot_clean_git_env_and_remote_dir_exists_tristate(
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

    responses: list[tuple[int, str, str]] = [(0, "MISSING\n", ""), (0, "UNKNOWN\n", ""), (0, "PRESENT\n", "")]
    seen_cmds: list[str] = []

    def _exec(cmd: str) -> tuple[int, str, str]:
        seen_cmds.append(cmd)
        return responses.pop(0)

    runner = RemoteJobRunner(
        _StubTransport(_exec, lambda _l, _r: None, lambda _r, _l: None),
        remote_run_root="/tmp/cw",
    )
    assert await runner.remote_dir_exists("job_a") is False
    assert "test ! -e" in seen_cmds[0]
    with pytest.raises(RuntimeError, match="Unable to determine"):
        await runner.remote_dir_exists("job_a")
    assert await runner.remote_dir_exists("job_a") is True
