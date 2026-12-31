"""Pure-stdlib OpenSSH remote transport for detached execution.

Strictly Layer 1 (zero imports from ``core/``, ``mechanisms/``, or ``interfaces/``).
"""

from __future__ import annotations

import asyncio
import ipaddress
import math
import os
import posixpath
import secrets
import shlex
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path

_TAILSCALE_IPV4_NET = ipaddress.IPv4Network("100.64.0.0/10")
_TAILSCALE_IPV6_NET = ipaddress.IPv6Network("fd7a:115c:a1e0::/48")
_STREAM_CHUNK_BYTES = 64 * 1024
_MAX_STDERR_BYTES = 64 * 1024
_MAX_STDOUT_UPLOAD_BYTES = 64 * 1024
_CONTROL_EXIT_TIMEOUT_S = 5.0  # [UNVERIFIED]
_TERMINATE_GRACE_S = 2.0  # [UNVERIFIED]

__all__ = ["SshRemoteTransport"]


def _validate_positive_finite(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive finite number, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}.")
    return fval


def _validate_ssh_target(raw_target: str) -> str:
    if not isinstance(raw_target, str):
        raise ValueError(f"ssh_target must be a string, got {type(raw_target).__name__}.")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw_target):
        raise ValueError(f"ssh_target must not contain control chars: {raw_target!r}")
    target = raw_target.strip()
    if not target:
        raise ValueError("ssh_target must be non-empty.")
    if target.startswith("-"):
        raise ValueError(f"ssh_target must not start with '-': {target!r}")
    if target.lower().startswith("ssh://"):
        raise ValueError(f"ssh_target must not use ssh:// URI scheme: {target!r}")
    if any(ch.isspace() for ch in target):
        raise ValueError(f"ssh_target must not contain whitespace: {target!r}")
    return target


def _is_tailscale_ssh_target(ssh_target: str) -> bool:
    """Return True when the host part of ``ssh_target`` is inside Tailscale IPv4/IPv6 ranges."""
    host = ssh_target.rsplit("@", 1)[-1].strip()
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    if isinstance(addr, ipaddress.IPv4Address):
        return addr in _TAILSCALE_IPV4_NET
    return addr in _TAILSCALE_IPV6_NET


def _allocate_posix_control_path() -> Path:
    """Create a user-private ``0700`` dir and return a unique short per-instance socket path."""
    base_dir = Path(tempfile.gettempdir()) / f"cw-ssh-{os.getuid()}"
    if os.path.islink(base_dir):
        raise RuntimeError(f"Refusing symlink SSH control directory: {base_dir}")
    base_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if os.path.islink(base_dir):
        raise RuntimeError(f"Refusing symlink SSH control directory: {base_dir}")
    os.chmod(base_dir, 0o700)
    return base_dir / f"s-{secrets.token_hex(4)}.sock"


async def _terminate_and_reap(proc: asyncio.subprocess.Process) -> None:
    try:
        if proc.returncode is None:
            try:
                proc.terminate()
            except (ProcessLookupError, OSError):
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=_TERMINATE_GRACE_S)
            except (TimeoutError, asyncio.TimeoutError):
                if proc.returncode is None:
                    try:
                        proc.kill()
                    except (ProcessLookupError, OSError):
                        pass
                    await proc.wait()
            except BaseException:
                if proc.returncode is None:
                    try:
                        proc.kill()
                    except (ProcessLookupError, OSError):
                        pass
                    await proc.wait()
                raise
    finally:
        transport = getattr(proc, "_transport", None)
        if transport is not None:
            try:
                transport.close()
            except Exception:
                pass
        # Allow ProactorEventLoop pipe-close callbacks to complete cleanly under -W error.
        await asyncio.sleep(0)


async def _drain_stream_capped(
    stream: asyncio.StreamReader | None,
    *,
    limit_bytes: int = _MAX_STDERR_BYTES,
) -> bytes:
    if stream is None:
        return b""
    buf = bytearray()
    while True:
        chunk = await stream.read(_STREAM_CHUNK_BYTES)
        if not chunk:
            break
        remaining = limit_bytes - len(buf)
        if remaining > 0:
            buf.extend(chunk[:remaining])
    return bytes(buf)


def _decode_err(stderr_bytes: bytes) -> str:
    return stderr_bytes.decode("utf-8", errors="replace").strip()


class SshRemoteTransport:
    """Async OpenSSH transport supporting chunked uploads/downloads and dual-stack Tailscale."""

    def __init__(
        self,
        ssh_target: str,
        *,
        ssh_bin: str | None = None,
        connect_timeout_s: float = 15.0,  # [UNVERIFIED]
        command_timeout_s: float = 120.0,  # [UNVERIFIED]
        transfer_timeout_s: float = 300.0,  # [UNVERIFIED]
        control_persist_s: int | None = 60,  # [UNVERIFIED]
        extra_ssh_args: Sequence[str] = (),
    ) -> None:
        self.ssh_target = _validate_ssh_target(ssh_target)
        resolved_bin = ssh_bin if ssh_bin is not None else shutil.which("ssh")
        if not resolved_bin:
            raise FileNotFoundError("ssh binary not found on PATH.")
        self.ssh_bin = str(resolved_bin)
        self.connect_timeout_s = _validate_positive_finite("connect_timeout_s", connect_timeout_s)
        self.command_timeout_s = _validate_positive_finite("command_timeout_s", command_timeout_s)
        self.transfer_timeout_s = _validate_positive_finite("transfer_timeout_s", transfer_timeout_s)
        if control_persist_s is not None and (
            isinstance(control_persist_s, bool)
            or not isinstance(control_persist_s, int)
            or control_persist_s < 0
        ):
            raise ValueError(
                f"control_persist_s must be None or a non-negative int, got {control_persist_s!r}."
            )
        self.control_persist_s = control_persist_s

        opts: list[str] = [
            "-o",
            "BatchMode=yes",
            "-o",
            f"ConnectTimeout={max(1, int(round(self.connect_timeout_s)))}",
            "-o",
            "ServerAliveInterval=20",
            "-o",
            "ServerAliveCountMax=3",
            "-T",
            "-e",
            "none",
        ]
        # Stateless dual-stack Tailscale HostKey policy (D6: os.devnull works on Windows OpenSSH 9.5p2 and POSIX).
        if _is_tailscale_ssh_target(self.ssh_target):
            opts.extend(
                [
                    "-o",
                    "StrictHostKeyChecking=no",
                    "-o",
                    f"UserKnownHostsFile={os.devnull}",
                    "-o",
                    f"GlobalKnownHostsFile={os.devnull}",
                ]
            )

        self._control_path: Path | None = None
        self._control_used = False
        if os.name != "nt" and self.control_persist_s is not None and self.control_persist_s > 0:
            self._control_path = _allocate_posix_control_path()
            opts.extend(
                [
                    "-o",
                    "ControlMaster=auto",
                    "-o",
                    f"ControlPath={self._control_path}",
                    "-o",
                    f"ControlPersist={self.control_persist_s}",
                ]
            )

        self._base_args: tuple[str, ...] = (
            self.ssh_bin,
            *opts,
            *extra_ssh_args,
            "--",
            self.ssh_target,
        )

    async def exec_remote(
        self,
        cmd: str,
        *,
        timeout_s: float | None = None,
    ) -> tuple[int, str, str]:
        effective_timeout = (
            self.command_timeout_s
            if timeout_s is None
            else _validate_positive_finite("timeout_s", timeout_s)
        )
        proc = await asyncio.create_subprocess_exec(
            *self._base_args,
            cmd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        if self._control_path is not None:
            self._control_used = True
        try:
            async with asyncio.timeout(effective_timeout):
                stdout_b, stderr_b = await proc.communicate()
        except BaseException:
            await _terminate_and_reap(proc)
            raise
        rc = proc.returncode if proc.returncode is not None else -1
        return (
            rc,
            stdout_b.decode("utf-8", errors="replace"),
            stderr_b.decode("utf-8", errors="replace"),
        )

    async def upload_file(
        self,
        local_path: str | Path,
        remote_path: str,
        *,
        timeout_s: float | None = None,
    ) -> None:
        effective_timeout = (
            self.transfer_timeout_s
            if timeout_s is None
            else _validate_positive_finite("timeout_s", timeout_s)
        )
        local_p = Path(local_path)
        if not local_p.is_file():
            raise FileNotFoundError(f"Local upload file does not exist: {local_path}")
        expected_bytes = os.path.getsize(local_p)

        remote_parent = posixpath.dirname(remote_path) or "."
        remote_tmp = f"{remote_path}.cwtmp.{secrets.token_hex(6)}"
        q_parent = shlex.quote(remote_parent)
        q_tmp = shlex.quote(remote_tmp)
        q_dst = shlex.quote(remote_path)
        umask_prefix = "umask 077 && " if posixpath.basename(remote_path) == ".api_key" else ""
        # Exact byte-count commit guard so truncated EOF `cat` (rc=0) never commits.
        remote_cmd = (
            f"{umask_prefix}mkdir -p -m 700 {q_parent} && "
            f'((cat > {q_tmp} && actual=$(wc -c < {q_tmp} | tr -d \'[:space:]\') '
            f'&& [ "$actual" = "{expected_bytes}" ] && mv -f {q_tmp} {q_dst}) '
            f'|| (rc=$?; rm -f {q_tmp}; exit "$rc"))'
        )

        proc = await asyncio.create_subprocess_exec(
            *self._base_args,
            remote_cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        if self._control_path is not None:
            self._control_used = True

        stdout_task = asyncio.create_task(
            _drain_stream_capped(proc.stdout, limit_bytes=_MAX_STDOUT_UPLOAD_BYTES)
        )
        stderr_task = asyncio.create_task(
            _drain_stream_capped(proc.stderr, limit_bytes=_MAX_STDERR_BYTES)
        )
        pipe_exc: BaseException | None = None
        try:
            async with asyncio.timeout(effective_timeout):
                assert proc.stdin is not None
                try:
                    with open(local_p, "rb") as fh:
                        while True:
                            chunk = await asyncio.to_thread(fh.read, _STREAM_CHUNK_BYTES)
                            if not chunk:
                                break
                            proc.stdin.write(chunk)
                            await proc.stdin.drain()
                except (BrokenPipeError, ConnectionResetError) as exc:
                    pipe_exc = exc
                finally:
                    try:
                        proc.stdin.close()
                        await proc.stdin.wait_closed()
                    except (BrokenPipeError, ConnectionResetError, OSError) as exc:
                        if pipe_exc is None:
                            pipe_exc = exc

                rc = await proc.wait()
                stderr_b = await stderr_task
                await stdout_task
        except BaseException:
            for t in (stdout_task, stderr_task):
                if not t.done():
                    t.cancel()
            await _terminate_and_reap(proc)
            await asyncio.gather(stdout_task, stderr_task, return_exceptions=True)
            raise

        err_text = _decode_err(stderr_b)
        if rc != 0:
            detail = err_text or (f"{type(pipe_exc).__name__}: {pipe_exc}" if pipe_exc else f"exit code {rc}")
            raise RuntimeError(f"SSH upload to {remote_path!r} failed (rc={rc}): {detail}")
        if pipe_exc is not None:
            detail = err_text or f"{type(pipe_exc).__name__}: {pipe_exc}"
            raise RuntimeError(f"SSH upload to {remote_path!r} broken pipe: {detail}")

    async def download_file(
        self,
        remote_path: str,
        local_path: str | Path,
        *,
        timeout_s: float | None = None,
    ) -> None:
        effective_timeout = (
            self.transfer_timeout_s
            if timeout_s is None
            else _validate_positive_finite("timeout_s", timeout_s)
        )
        dst = Path(local_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        fd, raw_tmp = tempfile.mkstemp(
            dir=str(dst.parent),
            prefix=f".{dst.name}.",
            suffix=".cwtmp",
        )
        tmp_path = Path(raw_tmp)

        proc = await asyncio.create_subprocess_exec(
            *self._base_args,
            f"cat -- {shlex.quote(remote_path)}",
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        if self._control_path is not None:
            self._control_used = True

        stderr_task = asyncio.create_task(
            _drain_stream_capped(proc.stderr, limit_bytes=_MAX_STDERR_BYTES)
        )
        tmp_closed = False
        fh = os.fdopen(fd, "wb")
        try:
            async with asyncio.timeout(effective_timeout):
                assert proc.stdout is not None
                while True:
                    chunk = await proc.stdout.read(_STREAM_CHUNK_BYTES)
                    if not chunk:
                        break
                    await asyncio.to_thread(fh.write, chunk)
                fh.close()
                tmp_closed = True
                rc = await proc.wait()
                stderr_b = await stderr_task
        except BaseException:
            if not tmp_closed:
                try:
                    fh.close()
                except OSError:
                    pass
                tmp_closed = True
            if not stderr_task.done():
                stderr_task.cancel()
            await _terminate_and_reap(proc)
            await asyncio.gather(stderr_task, return_exceptions=True)
            tmp_path.unlink(missing_ok=True)
            raise

        if rc != 0:
            tmp_path.unlink(missing_ok=True)
            err_text = _decode_err(stderr_b) or f"exit code {rc}"
            raise RuntimeError(f"SSH download of {remote_path!r} failed (rc={rc}): {err_text}")
        os.replace(tmp_path, dst)

    async def aclose(self) -> None:
        if self._control_path is None:
            return
        sock_path = self._control_path
        if self._control_used or sock_path.exists():
            proc: asyncio.subprocess.Process | None = None
            try:
                proc = await asyncio.create_subprocess_exec(
                    self.ssh_bin,
                    "-O",
                    "exit",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    f"ControlPath={sock_path}",
                    "--",
                    self.ssh_target,
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                async with asyncio.timeout(_CONTROL_EXIT_TIMEOUT_S):
                    await proc.wait()
            except BaseException:
                if proc is not None:
                    await _terminate_and_reap(proc)
        try:
            sock_path.unlink(missing_ok=True)
        except OSError:
            pass
