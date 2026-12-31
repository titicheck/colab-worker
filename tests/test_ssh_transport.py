"""Offline unit tests for colab_worker.ops.ssh_transport."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import pytest

from colab_worker.ops import ssh_transport as ssh_mod
from colab_worker.ops.ssh_transport import SshRemoteTransport, _is_tailscale_ssh_target


def _make_ssh_shim(tmp_path: Path, body: str) -> Path:
    """Create a cross-platform executable ssh shim invoking Python."""
    shim_py = tmp_path / "ssh_shim.py"
    shim_py.write_text(textwrap.dedent(body), encoding="utf-8", newline="\n")
    if os.name == "nt":
        wrapper = tmp_path / "ssh_shim.cmd"
        wrapper.write_text(
            f'@echo off\r\n"{sys.executable}" -B "{shim_py}" %*\r\n',
            encoding="ascii",
            newline="\r\n",
        )
        return wrapper
    wrapper = tmp_path / "ssh_shim.sh"
    wrapper.write_text(
        f'#!/bin/sh\nexec "{sys.executable}" -B "{shim_py}" "$@"\n',
        encoding="utf-8",
        newline="\n",
    )
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IEXEC)
    return wrapper


def test_ssh_target_validation_and_dual_stack_tailscale_hostkey(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shim = _make_ssh_shim(tmp_path, "import sys; sys.exit(0)\n")

    for bad in ("", "   ", "-oProxyCommand=bad", "ssh://root@100.64.0.1", "SSH://host", "root@host bad", "root@host\n"):
        with pytest.raises(ValueError):
            SshRemoteTransport(bad, ssh_bin=str(shim))

    for bad_timeout in (0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            SshRemoteTransport("root@100.64.0.1", ssh_bin=str(shim), command_timeout_s=bad_timeout)  # type: ignore[arg-type]

    for bad_cp in (-1, True, 1.5):
        with pytest.raises(ValueError):
            SshRemoteTransport("root@100.64.0.1", ssh_bin=str(shim), control_persist_s=bad_cp)  # type: ignore[arg-type]

    # Dual-stack Tailscale matching
    assert _is_tailscale_ssh_target("root@100.64.0.1") is True
    assert _is_tailscale_ssh_target("100.127.255.254") is True
    assert _is_tailscale_ssh_target("root@fd7a:115c:a1e0::1") is True
    assert _is_tailscale_ssh_target("root@[fd7a:115c:a1e0::abcd]") is True
    assert _is_tailscale_ssh_target("root@::ffff:100.64.0.5") is True
    assert _is_tailscale_ssh_target("root@10.0.0.1") is False
    assert _is_tailscale_ssh_target("root@192.168.1.10") is False
    assert _is_tailscale_ssh_target("root@example.com") is False

    # Tailscale target gets os.devnull HostKey overrides; non-Tailscale gets none.
    ts_t = SshRemoteTransport("root@fd7a:115c:a1e0::1", ssh_bin=str(shim))
    assert "StrictHostKeyChecking=no" in ts_t._base_args
    assert f"UserKnownHostsFile={os.devnull}" in ts_t._base_args
    assert f"GlobalKnownHostsFile={os.devnull}" in ts_t._base_args
    assert "BatchMode=yes" in ts_t._base_args
    assert "-T" in ts_t._base_args
    assert "-e" in ts_t._base_args and "none" in ts_t._base_args
    assert ts_t._base_args[-2:] == ("--", "root@fd7a:115c:a1e0::1")

    non_ts = SshRemoteTransport("root@192.168.1.20", ssh_bin=str(shim))
    assert "StrictHostKeyChecking=no" not in non_ts._base_args
    assert f"UserKnownHostsFile={os.devnull}" not in non_ts._base_args
    assert f"GlobalKnownHostsFile={os.devnull}" not in non_ts._base_args
    assert "BatchMode=yes" in non_ts._base_args

    # Windows disables ControlPath automatically.
    if os.name == "nt":
        assert ts_t._control_path is None

    # Verify POSIX ControlPath allocation via monkeypatching os.getuid/tempfile/os.name
    # without breaking pathlib.Path() instantiation on Windows.
    fake_tmp = tmp_path / "ptmp"
    fake_tmp.mkdir()
    real_path = type(tmp_path)
    with monkeypatch.context() as mp:
        mp.setattr(ssh_mod.os, "getuid", lambda: 1000, raising=False)
        mp.setattr(ssh_mod.tempfile, "gettempdir", lambda: str(fake_tmp))
        mp.setattr(ssh_mod, "Path", real_path)
        mp.setattr(ssh_mod.os, "name", "posix")
        posix_a = SshRemoteTransport("root@100.64.0.1", ssh_bin=str(shim), control_persist_s=60)
        posix_b = SshRemoteTransport("root@100.64.0.1", ssh_bin=str(shim), control_persist_s=60)
        assert posix_a._control_path is not None and posix_b._control_path is not None
        assert posix_a._control_path != posix_b._control_path
        assert posix_a._control_path.parent.name == "cw-ssh-1000"
        assert "ControlMaster=auto" in posix_a._base_args
        assert f"ControlPath={posix_a._control_path}" in posix_a._base_args
        assert "ControlPersist=60" in posix_a._base_args


async def test_ssh_exec_upload_download_and_aclose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record_file = tmp_path / "calls.jsonl"
    remote_root = tmp_path / "remote_fs"
    remote_root.mkdir()

    shim = _make_ssh_shim(
        tmp_path,
        f"""
        import json, os, sys
        from pathlib import Path

        args = sys.argv[1:]
        with open({str(record_file)!r}, "a", encoding="utf-8") as log:
            log.write(json.dumps(args) + "\\n")

        if "-O" in args and "exit" in args:
            sys.exit(0)

        cmd = args[-1]
        if cmd == "echo-ok":
            sys.stdout.write("hello\\n")
            sys.stderr.write("warn\\n")
            sys.exit(0)
        if cmd == "broken-pipe-upload" or "wc -c" in cmd:
            mode = os.environ.get("SHIM_UPLOAD_MODE", "ok")
            if mode == "broken_pipe":
                sys.stderr.write("real ssh auth denied\\n")
                sys.stderr.flush()
                sys.exit(255)
            data = sys.stdin.buffer.read()
            if mode == "truncate_rc1":
                sys.stderr.write("byte count mismatch\\n")
                sys.exit(1)
            if mode == "noisy_stderr":
                # Emit > 32 KB stderr while reading stdin to test concurrent drain.
                sys.stderr.write("E" * 40000 + "\\n")
                sys.stderr.flush()
            Path({str(remote_root / "uploaded.bin")!r}).write_bytes(data)
            sys.exit(0)
        if cmd.startswith("cat -- "):
            mode = os.environ.get("SHIM_DL_MODE", "ok")
            if mode == "fail":
                sys.stderr.write("missing remote file\\n")
                sys.exit(1)
            sys.stdout.buffer.write(b"X" * (128 * 1024 + 17))
            sys.stdout.buffer.flush()
            sys.exit(0)
        if cmd == "sleep-hang":
            import time
            time.sleep(1.5)
            sys.exit(0)
        sys.exit(0)
        """,
    )

    t = SshRemoteTransport("root@100.64.0.9", ssh_bin=str(shim), command_timeout_s=5.0)
    rc, out, err = await t.exec_remote("echo-ok")
    assert (rc, out.strip(), err.strip()) == (0, "hello", "warn")

    # Upload 128 KB + .api_key umask 077 + wc -c guard check
    big_local = tmp_path / "payload.bin"
    big_bytes = b"A" * (128 * 1024 + 13)
    big_local.write_bytes(big_bytes)
    await t.upload_file(big_local, "/tmp/cw_job/payload.bin")
    assert (remote_root / "uploaded.bin").read_bytes() == big_bytes

    key_local = tmp_path / ".api_key"
    key_local.write_text("sk-secret\n", encoding="utf-8")
    await t.upload_file(key_local, "/tmp/cw_job/.api_key")

    calls = [json.loads(line) for line in record_file.read_text(encoding="utf-8").splitlines()]
    payload_cmd = [c[-1] for c in calls if "payload.bin" in c[-1]][0]
    assert "mkdir -p -m 700" in payload_cmd
    assert "wc -c" in payload_cmd and str(len(big_bytes)) in payload_cmd
    assert "umask 077" not in payload_cmd

    key_cmd = [c[-1] for c in calls if ".api_key" in c[-1]][0]
    assert key_cmd.startswith("umask 077 && ")

    # Concurrent stderr drain (> 32 KB) succeeds without deadlock
    with monkeypatch.context() as mp:
        mp.setenv("SHIM_UPLOAD_MODE", "noisy_stderr")
        await t.upload_file(big_local, "/tmp/cw_job/noisy.bin")

    # BrokenPipeError / early remote exit surfaces real SSH stderr
    with monkeypatch.context() as mp:
        mp.setenv("SHIM_UPLOAD_MODE", "broken_pipe")
        with pytest.raises(RuntimeError, match="real ssh auth denied"):
            await t.upload_file(big_local, "/tmp/cw_job/fail.bin")

    # Truncated upload guard failure
    with monkeypatch.context() as mp:
        mp.setenv("SHIM_UPLOAD_MODE", "truncate_rc1")
        with pytest.raises(RuntimeError, match="byte count mismatch"):
            await t.upload_file(big_local, "/tmp/cw_job/trunc.bin")

    # Download atomic replace & failure cleanup
    dl_dst = tmp_path / "dl" / "out.bin"
    await t.download_file("/tmp/cw_job/out.bin", dl_dst)
    assert dl_dst.read_bytes() == b"X" * (128 * 1024 + 17)
    assert not [p for p in dl_dst.parent.iterdir() if p.suffix == ".cwtmp"]

    dl_fail = tmp_path / "dl" / "fail.bin"
    with monkeypatch.context() as mp:
        mp.setenv("SHIM_DL_MODE", "fail")
        with pytest.raises(RuntimeError, match="missing remote file"):
            await t.download_file("/tmp/cw_job/missing.bin", dl_fail)
    assert not dl_fail.exists()
    assert not [p for p in dl_fail.parent.iterdir() if p.suffix == ".cwtmp"]

    # Timeout reap cleanly
    with pytest.raises(TimeoutError):
        await t.exec_remote("sleep-hang", timeout_s=0.15)

    # Cancel reap cleanly
    cancel_task = asyncio.create_task(t.exec_remote("sleep-hang", timeout_s=10.0))
    await asyncio.sleep(0.1)
    cancel_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await cancel_task

    # aclose() on simulated POSIX ControlPath runs `ssh -O exit` and unlinks socket
    sock = tmp_path / "s-deadbeef.sock"
    sock.write_text("", encoding="utf-8")
    t._control_path = sock
    t._control_used = True
    await t.aclose()
    assert not sock.exists()
    calls_after = [json.loads(line) for line in record_file.read_text(encoding="utf-8").splitlines()]
    assert any("-O" in c and "exit" in c and str(sock) in " ".join(c) for c in calls_after)


def test_ssh_upload_wc_guard_posix_shell(tmp_path: Path) -> None:
    """Verify the actual POSIX wc -c upload command rejects truncated stdin and commits exact match."""
    import shlex

    from conftest import bash_env, require_bash, run_bash

    bash_bin = require_bash()
    env = bash_env()
    dst = (tmp_path / "committed.bin").as_posix()
    tmp = (tmp_path / "committed.bin.cwtmp.123456").as_posix()
    parent = tmp_path.as_posix()

    ok_cmd = (
        f"mkdir -p -m 700 {shlex.quote(parent)} && "
        f'((cat > {shlex.quote(tmp)} && actual=$(wc -c < {shlex.quote(tmp)} | tr -d \'[:space:]\') '
        f'&& [ "$actual" = "5" ] && mv -f {shlex.quote(tmp)} {shlex.quote(dst)}) '
        f'|| (rc=$?; rm -f {shlex.quote(tmp)}; exit "$rc"))'
    )
    bad = run_bash(bash_bin, f"printf 'hi' | sh -c {shlex.quote(ok_cmd)}", env=env)
    assert bad.returncode != 0
    assert not (tmp_path / "committed.bin").exists()
    assert not (tmp_path / "committed.bin.cwtmp.123456").exists()

    good = run_bash(bash_bin, f"printf 'hello' | sh -c {shlex.quote(ok_cmd)}", env=env)
    assert good.returncode == 0, good.stderr
    assert (tmp_path / "committed.bin").read_bytes() == b"hello"
