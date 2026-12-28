"""Provider-agnostic remote snapshot/nohup/pull-back job transport.

Strictly Layer 1 (pure stdlib; zero imports from ``core/``, ``mechanisms/``,
``interfaces/``, or ``colab-cli``).
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import posixpath
import shutil
import subprocess
import tarfile
import tempfile
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

DEFAULT_TOKEN_REFRESH_INTERVAL_S = 2400.0  # [VERIFIED] vs 60m proxy expiry
DEFAULT_FORCE_EXCLUDES: frozenset[str] = frozenset(
    {".git", ".venv", ".scratch", "node_modules", "__pycache__", ".pytest_cache"}
)

REMOTE_ENTRY_SCRIPT = '''"""Pure stdlib remote job entrypoint executed inside remote_job_dir."""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
from pathlib import Path

_CHILD: subprocess.Popen[bytes] | None = None


def _is_within(target: str, root: str) -> bool:
    try:
        return os.path.commonpath([root, target]) == root
    except ValueError:
        return False


def _extract_safe(archive_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_real = os.path.realpath(str(dest_dir))
    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            if member.issym() or member.islnk() or member.isdev():
                raise ValueError(f"Unsafe archive entry type: {member.name}")
            name = member.name.replace("\\\\", "/")
            if name.startswith("/") or ".." in name.split("/"):
                raise ValueError(f"Unsafe archive path: {member.name}")
            out_real = os.path.realpath(os.path.join(dest_real, name))
            if not _is_within(out_real, dest_real):
                raise ValueError(f"Archive path escapes destination: {member.name}")
            if member.isdir():
                os.makedirs(out_real, exist_ok=True)
            elif member.isfile():
                os.makedirs(os.path.dirname(out_real), exist_ok=True)
                src = tf.extractfile(member)
                if src is None:
                    continue
                with src, open(out_real, "wb") as dst:
                    shutil.copyfileobj(src, dst)


def _kill_child(signum: int, _frame: object) -> None:
    if _CHILD is not None and _CHILD.poll() is None:
        if os.name == "nt":
            _CHILD.terminate()
        else:
            try:
                os.killpg(_CHILD.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    raise SystemExit(128 + signum)


def _run_git(ws: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(ws),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def _init_baseline(ws: Path, job_dir: Path) -> str:
    base_file = job_dir / "base_commit.txt"
    if not (ws / ".git").exists():
        snap = job_dir / "snapshot.tar.gz"
        if snap.is_file():
            _extract_safe(snap, ws)
        _run_git(ws, ["init", "-q"])
        _run_git(ws, ["add", "-A"])
        commit = subprocess.run(
            [
                "git",
                "-c",
                "user.name=colab-worker",
                "-c",
                "user.email=colab-worker@local",
                "commit",
                "--no-gpg-sign",
                "--allow-empty",
                "-q",
                "-m",
                "snapshot baseline",
            ],
            cwd=str(ws),
            capture_output=True,
            text=True,
            check=False,
        )
        if commit.returncode != 0:
            raise RuntimeError(f"git baseline commit failed: {commit.stderr.strip()}")
    rev = _run_git(ws, ["rev-parse", "HEAD"])
    sha = rev.stdout.strip()
    if not base_file.is_file() and sha:
        base_file.write_text(sha + "\\n", encoding="utf-8", newline="\\n")
    return base_file.read_text(encoding="utf-8").strip() if base_file.is_file() else sha


def _export_patch(ws: Path, job_dir: Path, base_commit: str) -> None:
    if not (ws / ".git").exists() or not base_commit:
        return
    head_sha = _run_git(ws, ["rev-parse", "HEAD"]).stdout.strip()
    porcelain = _run_git(ws, ["status", "--porcelain"]).stdout
    clean = (head_sha == base_commit) and (porcelain.strip() == "")
    if clean:
        return
    untracked_raw = _run_git(ws, ["ls-files", "--others", "--exclude-standard", "-z"]).stdout
    untracked = [p for p in untracked_raw.split("\\0") if p]
    if untracked:
        _run_git(ws, ["add", "-N", "--", *untracked])
    try:
        diff_proc = subprocess.run(
            ["git", "diff", "--binary", base_commit],
            cwd=str(ws),
            capture_output=True,
            check=False,
        )
        names_proc = _run_git(ws, ["diff", "--name-only", base_commit])
        changed = [line.strip() for line in names_proc.stdout.splitlines() if line.strip()]
    finally:
        if untracked:
            _run_git(ws, ["reset", "-q", "--", *untracked])

    artifacts_dir = job_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    patch_file = artifacts_dir / "remote.patch"
    patch_file.write_bytes(diff_proc.stdout or b"")

    res_path = job_dir / "result.json"
    if res_path.is_file():
        data = json.loads(res_path.read_text(encoding="utf-8"))
    else:
        data = {}
    data["patch_path"] = "artifacts/remote.patch"
    data["changed_files"] = changed
    data["base_commit"] = base_commit
    tmp = job_dir / "result.json.tmp"
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8", newline="\\n")
    os.replace(tmp, res_path)


def _pack_pull_archive(job_dir: Path) -> None:
    pull_path = job_dir / "artifacts_pull.tar.gz"
    skip = {"workspace", "artifacts_pull.tar.gz", "snapshot.tar.gz", "remote_entry.py"}
    with tarfile.open(pull_path, "w:gz") as tf:
        for entry in sorted(job_dir.iterdir()):
            if entry.name in skip:
                continue
            tf.add(entry, arcname=entry.name)


def main() -> int:
    global _CHILD
    if os.name != "nt":
        try:
            os.setsid()
        except OSError:
            try:
                os.setpgrp()
            except OSError:
                pass
    signal.signal(signal.SIGTERM, _kill_child)

    job_dir = Path(__file__).resolve().parent
    (job_dir / "job.pid").write_text(f"{os.getpid()}\\n", encoding="utf-8", newline="\\n")

    spec_path = job_dir / "job_spec.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    ws = job_dir / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    base_commit = _init_baseline(ws, job_dir)
    spec["base_commit"] = base_commit
    spec["target_root"] = str(ws)
    spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8", newline="\\n")

    run_root = job_dir.parent
    cmd = [sys.executable, "-m", "colab_worker", "_remote-exec", "--spec", str(spec_path), "--run-root", str(run_root)]
    popen_kwargs: dict[str, object] = {"cwd": str(ws)}
    if os.name != "nt":
        popen_kwargs["start_new_session"] = True
    _CHILD = subprocess.Popen(cmd, **popen_kwargs)  # type: ignore[arg-type]
    rc = _CHILD.wait()

    if spec.get("permission_mode") == "coding":
        _export_patch(ws, job_dir, base_commit)
    _pack_pull_archive(job_dir)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _is_within_root(target_real: str, root_real: str) -> bool:
    try:
        target_cmp = os.path.normcase(target_real)
        root_cmp = os.path.normcase(root_real)
        return os.path.commonpath([root_cmp, target_cmp]) == root_cmp
    except ValueError:
        return False


def _has_excluded_segment(rel_posix: str, excludes: frozenset[str]) -> bool:
    parts = rel_posix.split("/")
    return any(part in excludes for part in parts[:-1] if part) or (
        len(parts) >= 1 and parts[-1] in excludes
    )


def pack_workspace_snapshot(
    target_root: str | Path,
    dest_archive: str | Path,
    *,
    max_snapshot_bytes: int | None = None,
    extra_excludes: Sequence[str] = (),
) -> dict[str, Any]:
    """Pack a ``.gitignore``-aware snapshot archive with strict symlink containment.

    Force-excludes ``.git``, ``.venv``, ``.scratch``, ``node_modules``, ``__pycache__``,
    and ``.pytest_cache``. ``max_snapshot_bytes=None`` imposes no default hard cap.
    """
    root_real = os.path.realpath(str(target_root))
    if not os.path.isdir(root_real):
        raise FileNotFoundError(f"Workspace root does not exist: {target_root}")

    excludes = DEFAULT_FORCE_EXCLUDES | frozenset(extra_excludes)
    candidates: list[str] = []

    if os.path.exists(os.path.join(root_real, ".git")) and shutil.which("git"):
        proc = subprocess.run(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=root_real,
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0:
            raw = proc.stdout.decode("utf-8", errors="surrogateescape")
            candidates = [entry.replace("\\", "/") for entry in raw.split("\0") if entry]

    if not candidates:
        for dirpath, dirnames, filenames in os.walk(root_real, followlinks=False):
            dirnames[:] = sorted(d for d in dirnames if d not in excludes)
            for fname in sorted(filenames):
                full = os.path.join(dirpath, fname)
                rel = os.path.relpath(full, root_real).replace(os.sep, "/")
                candidates.append(rel)

    seen_rel: set[str] = set()
    entries: list[tuple[str, str, int]] = []
    total_bytes = 0

    for raw_rel in candidates:
        rel_posix = raw_rel.strip().lstrip("./") if raw_rel.startswith("./") else raw_rel.strip()
        if not rel_posix or rel_posix in seen_rel:
            continue
        if _has_excluded_segment(rel_posix, excludes):
            continue
        full_path = os.path.join(root_real, rel_posix.replace("/", os.sep))
        if not os.path.lexists(full_path):
            continue
        real_path = os.path.realpath(full_path)
        if not _is_within_root(real_path, root_real):
            # Reject symlinks escaping target_root.
            continue
        if not os.path.isfile(real_path):
            continue
        size = os.path.getsize(real_path)
        total_bytes += size
        if max_snapshot_bytes is not None and total_bytes > max_snapshot_bytes:
            raise ValueError(
                f"Workspace snapshot exceeded max_snapshot_bytes={max_snapshot_bytes} "
                f"(reached {total_bytes} bytes at {rel_posix!r})."
            )
        seen_rel.add(rel_posix)
        entries.append((real_path, rel_posix, size))

    out_path = Path(dest_archive)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_path, "w:gz") as tf:
        for real_path, rel_posix, _ in entries:
            tf.add(real_path, arcname=rel_posix, recursive=False)

    return {
        "archive": str(out_path),
        "file_count": len(entries),
        "total_bytes": total_bytes,
        "compressed_bytes": out_path.stat().st_size,
    }


def extract_archive_safely(archive_path: str | Path, dest_dir: str | Path) -> list[str]:
    """Extract a ``.tar.gz`` archive refusing path traversal, symlinks, hardlinks, and devices."""
    dest_path = Path(dest_dir)
    dest_path.mkdir(parents=True, exist_ok=True)
    dest_real = os.path.realpath(str(dest_path))
    extracted: list[str] = []

    with tarfile.open(archive_path, "r:gz") as tf:
        members = tf.getmembers()
        # Validate every member before writing any file.
        validated: list[tuple[tarfile.TarInfo, str, str]] = []
        for member in members:
            if member.issym() or member.islnk() or member.isdev():
                raise ValueError(f"Unsafe archive entry type: {member.name!r}")
            raw_name = member.name.replace("\\", "/")
            if raw_name.startswith("/") or (len(raw_name) >= 2 and raw_name[1] == ":"):
                raise ValueError(f"Absolute archive entry rejected: {member.name!r}")
            parts = [p for p in raw_name.split("/") if p]
            if ".." in parts:
                raise ValueError(f"Path traversal archive entry rejected: {member.name!r}")
            norm_rel = posixpath.normpath(raw_name)
            if norm_rel in ("", "."):
                continue
            target_real = os.path.realpath(os.path.join(dest_real, norm_rel.replace("/", os.sep)))
            if not _is_within_root(target_real, dest_real):
                raise ValueError(f"Archive entry escapes destination root: {member.name!r}")
            validated.append((member, norm_rel, target_real))

        for member, norm_rel, target_real in validated:
            if member.isdir():
                os.makedirs(target_real, exist_ok=True)
            elif member.isfile():
                os.makedirs(os.path.dirname(target_real), exist_ok=True)
                src = tf.extractfile(member)
                if src is None:
                    continue
                with src, open(target_real, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                extracted.append(norm_rel)

    return extracted


class RemoteTransport(Protocol):
    """Minimal 3-callback provider-agnostic remote transport (zero ``colab-cli`` coupling)."""

    def exec_remote(self, cmd: str) -> tuple[int, str, str] | Awaitable[tuple[int, str, str]]:
        ...

    def upload_file(self, local_path: Path, remote_path: str) -> None | Awaitable[None]:
        ...

    def download_file(self, remote_path: str, local_path: Path) -> None | Awaitable[None]:
        ...


@dataclass(frozen=True)
class CallbackRemoteTransport:
    """Simple adapter wrapping 3 plain callbacks into ``RemoteTransport``."""

    exec_fn: Callable[[str], tuple[int, str, str] | Awaitable[tuple[int, str, str]]]
    upload_fn: Callable[[Path, str], None | Awaitable[None]]
    download_fn: Callable[[str, Path], None | Awaitable[None]]

    def exec_remote(self, cmd: str) -> tuple[int, str, str] | Awaitable[tuple[int, str, str]]:
        return self.exec_fn(cmd)

    def upload_file(self, local_path: Path, remote_path: str) -> None | Awaitable[None]:
        return self.upload_fn(local_path, remote_path)

    def download_file(self, remote_path: str, local_path: Path) -> None | Awaitable[None]:
        return self.download_fn(remote_path, local_path)


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


class RemoteJobRunner:
    """Detached remote job launcher using pure data-file uploads and PID-file cancellation."""

    def __init__(
        self,
        transport: RemoteTransport,
        *,
        remote_run_root: str = "/tmp/colab_worker_jobs",
        token_refresh_interval_s: float = DEFAULT_TOKEN_REFRESH_INTERVAL_S,
        refresh_token_fn: Callable[[], Any] | None = None,
        max_snapshot_bytes: int | None = None,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self.transport = transport
        self.remote_run_root = remote_run_root.rstrip("/")
        self.token_refresh_interval_s = token_refresh_interval_s
        self._refresh_token_fn = refresh_token_fn
        self.max_snapshot_bytes = max_snapshot_bytes
        self._clock_fn = clock_fn or time.monotonic
        self._last_refresh_at: float = self._clock_fn()

    def remote_job_dir(self, job_id: str) -> str:
        return posixpath.join(self.remote_run_root, job_id)

    async def maybe_refresh_token(self) -> bool:
        if self._refresh_token_fn is None:
            return False
        now = self._clock_fn()
        if (now - self._last_refresh_at) < self.token_refresh_interval_s:
            return False
        await _maybe_await(self._refresh_token_fn())
        self._last_refresh_at = now
        return True

    async def remote_dir_exists(self, job_id: str) -> bool:
        jdir = self.remote_job_dir(job_id)
        rc, out, _ = await _maybe_await(
            self.transport.exec_remote(f"test -d {jdir}/workspace/.git && echo EXISTS || echo MISSING")
        )
        return rc == 0 and "EXISTS" in out

    async def launch_job(
        self,
        *,
        job_id: str,
        job_spec: dict[str, Any],
        target_root: str | Path | None = None,
        messages_path: str | Path | None = None,
        upload_snapshot: bool = True,
    ) -> str:
        """Upload pure data files + ``remote_entry.py`` and launch detached via quote-free ``nohup``."""
        await self.maybe_refresh_token()
        jdir = self.remote_job_dir(job_id)
        rc, _, err = await _maybe_await(self.transport.exec_remote(f"mkdir -p {jdir}"))
        if rc != 0:
            raise RuntimeError(f"Failed to create remote job dir {jdir}: {err}")

        with tempfile.TemporaryDirectory(prefix="cw_remote_") as tmp:
            tmp_dir = Path(tmp)
            spec_file = tmp_dir / "job_spec.json"
            spec_file.write_text(
                json.dumps(job_spec, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            entry_file = tmp_dir / "remote_entry.py"
            entry_file.write_text(REMOTE_ENTRY_SCRIPT, encoding="utf-8", newline="\n")

            await _maybe_await(self.transport.upload_file(spec_file, f"{jdir}/job_spec.json"))
            await _maybe_await(self.transport.upload_file(entry_file, f"{jdir}/remote_entry.py"))

            if messages_path is not None and Path(messages_path).is_file():
                await _maybe_await(
                    self.transport.upload_file(Path(messages_path), f"{jdir}/messages.json")
                )

            if upload_snapshot:
                if target_root is None:
                    raise ValueError("target_root is required when upload_snapshot=True.")
                snap_file = tmp_dir / "snapshot.tar.gz"
                pack_workspace_snapshot(
                    target_root,
                    snap_file,
                    max_snapshot_bytes=self.max_snapshot_bytes,
                )
                await _maybe_await(
                    self.transport.upload_file(snap_file, f"{jdir}/snapshot.tar.gz")
                )

        launch_cmd = (
            f"nohup python3 {jdir}/remote_entry.py > {jdir}/entry.log 2>&1 < /dev/null &"
        )
        rc, _, err = await _maybe_await(self.transport.exec_remote(launch_cmd))
        if rc != 0:
            raise RuntimeError(f"Failed to launch remote job {job_id}: {err}")
        return jdir

    async def prepare_resume(
        self,
        *,
        job_id: str,
        job_spec: dict[str, Any],
        target_root: str | Path,
        local_job_dir: str | Path,
        permission_mode: str,
    ) -> str:
        """Plan A symmetric single-subagent remote resume.

        - If remote workspace is alive: upload updated ``job_spec.json`` + ``messages.json`` only.
        - If remote workspace is lost and ``artifacts/remote.patch`` exists locally: fail-fast.
        - If remote workspace is lost and ``read_only``: re-pack snapshot and resume cleanly.
        """
        local_dir = Path(local_job_dir)
        messages_file = local_dir / "messages.json"
        if not messages_file.is_file():
            raise FileNotFoundError(f"Cannot resume remote job {job_id}: missing {messages_file}.")

        alive = await self.remote_dir_exists(job_id)
        if alive:
            return await self.launch_job(
                job_id=job_id,
                job_spec=job_spec,
                target_root=None,
                messages_path=messages_file,
                upload_snapshot=False,
            )

        patch_file = local_dir / "artifacts" / "remote.patch"
        if permission_mode == "coding" and patch_file.is_file():
            raise RuntimeError(
                f"Cannot resume remote coding job {job_id}: remote workspace is gone while local "
                f"dirty patch exists at {patch_file}."
            )

        return await self.launch_job(
            job_id=job_id,
            job_spec=job_spec,
            target_root=target_root,
            messages_path=messages_file,
            upload_snapshot=True,
        )

    async def is_running(self, job_id: str) -> bool:
        await self.maybe_refresh_token()
        jdir = self.remote_job_dir(job_id)
        rc, out, _ = await _maybe_await(
            self.transport.exec_remote(
                f"test -f {jdir}/job.pid && kill -0 $(cat {jdir}/job.pid) 2>/dev/null && echo ALIVE || echo DEAD"
            )
        )
        return rc == 0 and "ALIVE" in out

    async def pull_artifacts(self, job_id: str, local_job_dir: str | Path) -> list[str]:
        """Download and tar-slip-safely extract ``artifacts_pull.tar.gz`` into ``local_job_dir``."""
        await self.maybe_refresh_token()
        jdir = self.remote_job_dir(job_id)
        local_dir = Path(local_job_dir)
        local_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="cw_pull_") as tmp:
            archive = Path(tmp) / "artifacts_pull.tar.gz"
            await _maybe_await(
                self.transport.download_file(f"{jdir}/artifacts_pull.tar.gz", archive)
            )
            return extract_archive_safely(archive, local_dir)

    async def cancel_job(self, job_id: str) -> bool:
        """Cancel strictly via PID file process-group ``SIGTERM`` (never ``pkill -f``)."""
        await self.maybe_refresh_token()
        jdir = self.remote_job_dir(job_id)
        rc, out, _ = await _maybe_await(self.transport.exec_remote(f"cat {jdir}/job.pid"))
        if rc != 0:
            return False
        raw_pid = out.strip()
        if not raw_pid.isdigit():
            return False
        pid = int(raw_pid)
        if pid <= 1:
            return False
        krc, _, _ = await _maybe_await(
            self.transport.exec_remote(f"kill -TERM -{pid} 2>/dev/null || kill -TERM {pid}")
        )
        return krc == 0

    async def wait_and_pull(
        self,
        job_id: str,
        local_job_dir: str | Path,
        *,
        poll_interval_s: float = 2.0,
        timeout_s: float = 3600.0,
    ) -> list[str]:
        deadline = self._clock_fn() + timeout_s
        while await self.is_running(job_id):
            if self._clock_fn() >= deadline:
                raise TimeoutError(f"Remote job {job_id} exceeded wait timeout {timeout_s}s.")
            await asyncio.sleep(poll_interval_s)
        return await self.pull_artifacts(job_id, local_job_dir)
