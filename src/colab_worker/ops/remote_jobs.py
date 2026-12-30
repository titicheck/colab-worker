"""Provider-agnostic remote snapshot/nohup/pull-back job transport.

Strictly Layer 1 (pure stdlib; zero imports from ``core/``, ``mechanisms/``,
``interfaces/``, or ``colab-cli``).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import inspect
import json
import os
import posixpath
import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from colab_worker.ops.remote_entry import (
    _is_link_or_reparse,
    _is_within_root,
    extract_archive_safely,
    validate_job_id,
)

DEFAULT_TOKEN_REFRESH_INTERVAL_S = 2400.0  # [VERIFIED] vs 60m proxy expiry
DEFAULT_FORCE_EXCLUDES: frozenset[str] = frozenset(
    {".git", ".venv", ".scratch", "node_modules", "__pycache__", ".pytest_cache"}
)

RemoteLiveness = Literal["ALIVE", "DEAD", "UNKNOWN"]

__all__ = [
    "DEFAULT_FORCE_EXCLUDES",
    "DEFAULT_TOKEN_REFRESH_INTERVAL_S",
    "CallbackRemoteTransport",
    "RemoteJobRunner",
    "RemoteLiveness",
    "RemoteTransport",
    "extract_archive_safely",
    "pack_workspace_snapshot",
]


def _parse_present_missing(rc: int, out: str) -> Literal["PRESENT", "MISSING", "UNKNOWN"]:
    if rc != 0:
        return "UNKNOWN"
    tokens = set(out.split())
    has_present = "PRESENT" in tokens
    has_missing = "MISSING" in tokens
    if has_present and not has_missing:
        return "PRESENT"
    if has_missing and not has_present:
        return "MISSING"
    return "UNKNOWN"


def _has_excluded_segment(rel_posix: str, excludes: frozenset[str]) -> bool:
    norm = rel_posix.removeprefix("./").strip("/").lower()
    if not norm:
        return False
    parts = norm.split("/")
    for ex in excludes:
        ex_norm = (
            ex.replace("\\", "/").removeprefix("./").strip("/")
            if os.sep != "/"
            else ex.removeprefix("./").strip("/")
        ).lower()
        if not ex_norm:
            continue
        if "/" in ex_norm:
            if norm == ex_norm or norm.startswith(ex_norm + "/"):
                return True
        elif ex_norm in parts:
            return True
    return False


def _has_reparse_ancestor(root_real: str, rel_posix: str) -> bool:
    cur = root_real
    for seg in rel_posix.split("/")[:-1]:
        cur = os.path.join(cur, seg)
        if _is_link_or_reparse(cur):
            return True
    return False


def _is_forced_secret(rel_posix: str) -> bool:
    name = rel_posix.rsplit("/", 1)[-1].lower()
    return (
        name == ".env"
        or name.startswith(".env.")
        or name.endswith(".pem")
        or name.endswith(".key")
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
    and ``.pytest_cache`` plus secret files (``.env``, ``.env.*``, ``*.pem``, ``*.key``).
    ``max_snapshot_bytes=None`` imposes no default hard cap.
    """
    root_real = os.path.realpath(str(target_root))
    if not os.path.isdir(root_real):
        raise FileNotFoundError(f"Workspace root does not exist: {target_root}")

    excludes = DEFAULT_FORCE_EXCLUDES | frozenset(extra_excludes)
    candidates: list[str] = []

    has_dot_git = os.path.exists(os.path.join(root_real, ".git"))
    git_bin = shutil.which("git")
    in_git_repo = has_dot_git
    if has_dot_git and not git_bin:
        raise RuntimeError("git binary is required to snapshot a git repository.")
    if git_bin and not in_git_repo:
        top_proc = subprocess.run(
            [git_bin, "rev-parse", "--show-toplevel"],
            cwd=root_real,
            capture_output=True,
            check=False,
        )
        if top_proc.returncode == 0 and top_proc.stdout.strip():
            in_git_repo = True

    if in_git_repo:
        assert git_bin is not None
        proc = subprocess.run(
            [git_bin, "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            cwd=root_real,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"git ls-files failed while packing snapshot: {err}")
        raw = proc.stdout.decode("utf-8", errors="surrogateescape")
        candidates = [
            (entry.replace("\\", "/") if os.sep != "/" else entry)
            for entry in raw.split("\0")
            if entry
        ]
    else:
        for dirpath, dirnames, filenames in os.walk(root_real, followlinks=False):
            dirnames[:] = sorted(
                d
                for d in dirnames
                if not _is_link_or_reparse(os.path.join(dirpath, d))
                and not _has_excluded_segment(
                    os.path.relpath(os.path.join(dirpath, d), root_real).replace(os.sep, "/"),
                    excludes,
                )
            )
            for fname in sorted(filenames):
                full = os.path.join(dirpath, fname)
                rel = os.path.relpath(full, root_real).replace(os.sep, "/")
                candidates.append(rel)

    allowed_candidates: list[str] = []
    candidate_set: set[str] = set()
    for raw_rel in candidates:
        rel_posix = raw_rel.removeprefix("./")
        if not rel_posix:
            continue
        if _has_excluded_segment(rel_posix, excludes) or _is_forced_secret(rel_posix):
            continue
        key = os.path.normcase(rel_posix)
        if key in candidate_set:
            continue
        candidate_set.add(key)
        allowed_candidates.append(rel_posix)

    entries: list[tuple[str, str, int]] = []
    total_bytes = 0

    for rel_posix in allowed_candidates:
        if _has_reparse_ancestor(root_real, rel_posix):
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
        # O(1) symlink containment & force-exclude re-check against resolved target.
        real_rel = os.path.relpath(real_path, root_real).replace(os.sep, "/")
        if _is_link_or_reparse(full_path) or os.path.normcase(real_rel) != os.path.normcase(rel_posix):
            if _has_excluded_segment(real_rel, excludes) or _is_forced_secret(real_rel):
                continue
            if os.path.normcase(real_rel) not in candidate_set:
                continue
        size = os.path.getsize(real_path)
        total_bytes += size
        if max_snapshot_bytes is not None and total_bytes > max_snapshot_bytes:
            raise ValueError(
                f"Workspace snapshot exceeded max_snapshot_bytes={max_snapshot_bytes} "
                f"(reached {total_bytes} bytes at {rel_posix!r})."
            )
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
        self.remote_run_root = remote_run_root.rstrip("/") or "/"
        self.token_refresh_interval_s = token_refresh_interval_s
        self._refresh_token_fn = refresh_token_fn
        self.max_snapshot_bytes = max_snapshot_bytes
        self._clock_fn = clock_fn or time.monotonic
        self._last_refresh_at: float = self._clock_fn()
        self._refresh_lock = threading.Lock()
        self._refresh_inflight: concurrent.futures.Future[bool] | None = None

    def remote_job_dir(self, job_id: str) -> str:
        return posixpath.join(self.remote_run_root, validate_job_id(job_id))

    async def maybe_refresh_token(self) -> bool:
        if self._refresh_token_fn is None:
            return False
        existing: concurrent.futures.Future[bool] | None = None
        fut: concurrent.futures.Future[bool] | None = None
        with self._refresh_lock:
            now = self._clock_fn()
            if (now - self._last_refresh_at) < self.token_refresh_interval_s:
                return False
            if self._refresh_inflight is not None:
                existing = self._refresh_inflight
            else:
                fut = concurrent.futures.Future()
                fut.set_running_or_notify_cancel()
                self._refresh_inflight = fut
        if existing is not None:
            await asyncio.wrap_future(existing)
            return False
        assert fut is not None
        ok = False
        try:
            await _maybe_await(self._refresh_token_fn())
            with self._refresh_lock:
                self._last_refresh_at = self._clock_fn()
                if self._refresh_inflight is fut:
                    self._refresh_inflight = None
            ok = True
            fut.set_result(True)
            return True
        finally:
            if not fut.done():
                with self._refresh_lock:
                    if self._refresh_inflight is fut:
                        self._refresh_inflight = None
                fut.set_result(ok)

    async def _remote_path_state(
        self, remote_path: str, test_flag: str = "-e"
    ) -> Literal["PRESENT", "MISSING", "UNKNOWN"]:
        """Tri-state zero-``exit`` remote path probe (``PRESENT`` / ``MISSING`` / ``UNKNOWN``)."""
        try:
            await self.maybe_refresh_token()
            q_path = shlex.quote(remote_path)
            rc, out, _ = await _maybe_await(
                self.transport.exec_remote(
                    f"if test {test_flag} {q_path}; then echo PRESENT; else echo MISSING; fi"
                )
            )
        except Exception:
            return "UNKNOWN"
        return _parse_present_missing(rc, out)

    async def remote_dir_exists(self, job_id: str) -> bool:
        q_git = shlex.quote(f"{self.remote_job_dir(job_id)}/workspace/.git")
        try:
            await self.maybe_refresh_token()
            rc, out, _ = await _maybe_await(
                self.transport.exec_remote(
                    f"if git --git-dir={q_git} rev-parse --verify --quiet HEAD >/dev/null 2>&1; "
                    "then echo PRESENT; else echo MISSING; fi"
                )
            )
        except Exception as exc:
            raise RuntimeError(
                f"Unable to determine remote workspace state for job {job_id!r}."
            ) from exc
        state = _parse_present_missing(rc, out)
        if state == "PRESENT":
            return True
        if state == "MISSING":
            return False
        raise RuntimeError(
            f"Unable to determine remote workspace state for job {job_id!r}."
        )

    async def launch_job(
        self,
        *,
        job_id: str,
        job_spec: dict[str, Any],
        target_root: str | Path | None = None,
        messages_path: str | Path | None = None,
        upload_snapshot: bool = True,
    ) -> str:
        """Upload pure data files + ``remote_entry.py`` and launch via ``--detach`` ``READY`` protocol."""
        await self.maybe_refresh_token()
        jdir = self.remote_job_dir(job_id)
        q_jdir = shlex.quote(jdir)
        q_entry = shlex.quote(f"{jdir}/remote_entry.py")
        q_pid = shlex.quote(f"{jdir}/job.pid")
        q_key = shlex.quote(f"{jdir}/.api_key")
        q_res = shlex.quote(f"{jdir}/result.json")
        q_pull = shlex.quote(f"{jdir}/artifacts_pull.tar.gz")

        if upload_snapshot and target_root is None:
            raise ValueError("target_root is required when upload_snapshot=True.")

        spec_copy = dict(job_spec)
        raw_api_key = spec_copy.pop("api_key", None)
        api_key = str(raw_api_key).strip() if raw_api_key is not None else ""

        entry_source = Path(__file__).with_name("remote_entry.py")
        with tempfile.TemporaryDirectory(prefix="cw_remote_") as tmp:
            tmp_dir = Path(tmp)
            spec_file = tmp_dir / "job_spec.json"
            spec_file.write_text(
                json.dumps(spec_copy, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
                newline="\n",
            )

            snap_file: Path | None = None
            if upload_snapshot:
                assert target_root is not None
                snap_file = tmp_dir / "snapshot.tar.gz"
                pack_workspace_snapshot(
                    target_root,
                    snap_file,
                    max_snapshot_bytes=self.max_snapshot_bytes,
                )

            key_file: Path | None = None
            if api_key:
                key_file = tmp_dir / ".api_key"
                key_file.write_text(api_key + "\n", encoding="utf-8", newline="\n")
                if os.name != "nt":
                    try:
                        os.chmod(key_file, 0o600)
                    except OSError:
                        pass

            # Pack-before-mutate: touch remote directory only after local snapshot & files succeed.
            setup_cmd = f"mkdir -p -m 700 {q_jdir} && chmod 700 {q_jdir}"
            if not api_key:
                setup_cmd = f"{setup_cmd} && rm -f {q_key}"
            rc, _, err = await _maybe_await(self.transport.exec_remote(setup_cmd))
            if rc != 0:
                raise RuntimeError(f"Failed to create remote job dir {jdir}: {err}")

            key_uploaded = False
            launch_started = False
            try:
                await _maybe_await(self.transport.upload_file(spec_file, f"{jdir}/job_spec.json"))
                await _maybe_await(self.transport.upload_file(entry_source, f"{jdir}/remote_entry.py"))

                if messages_path is not None and Path(messages_path).is_file():
                    await _maybe_await(
                        self.transport.upload_file(Path(messages_path), f"{jdir}/messages.json")
                    )

                if snap_file is not None:
                    await _maybe_await(
                        self.transport.upload_file(snap_file, f"{jdir}/snapshot.tar.gz")
                    )

                # Upload .api_key strictly LAST to minimize credential exposure on partial failure.
                if key_file is not None:
                    key_uploaded = True
                    await _maybe_await(self.transport.upload_file(key_file, f"{jdir}/.api_key"))

                # Fuse stale artifact cleanup and child-owned detached launch into one RPC.
                launch_cmd = f"rm -f {q_res} {q_pull} {q_pid} && python3 {q_entry} --detach"
                launch_started = True
                rc, _, err = await _maybe_await(self.transport.exec_remote(launch_cmd))
                if rc != 0:
                    raise RuntimeError(f"Failed to launch remote job {job_id}: {err}")
            except BaseException:
                if launch_started:
                    try:
                        await asyncio.wait_for(self.cancel_job(job_id), timeout=5.0)
                    except Exception:
                        pass
                elif key_uploaded:
                    try:
                        await _maybe_await(self.transport.exec_remote(f"rm -f {q_key}"))
                    except Exception:
                        pass
                raise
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

        rstate = await self.liveness(job_id)
        if rstate != "DEAD":
            raise RuntimeError(
                f"Cannot resume remote job {job_id}: remote liveness is {rstate!r} (expected 'DEAD')."
            )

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

    async def liveness(self, job_id: str) -> RemoteLiveness:
        """Return tri-state remote job liveness (``ALIVE`` / ``DEAD`` / ``UNKNOWN``)."""
        try:
            await self.maybe_refresh_token()
            jdir = self.remote_job_dir(job_id)
            q_pid = shlex.quote(f"{jdir}/job.pid")
            probe_cmd = (
                f'if [ ! -f {q_pid} ]; then echo DEAD; else '
                f'pid=$(tr -d \'\\r\' < {q_pid} 2>/dev/null); '
                'pid=${pid#"${pid%%[![:space:]]*}"}; '
                'pid=${pid%"${pid##*[![:space:]]}"}; '
                'case "$pid" in '
                "''|*[!0-9]*|0*|1) echo UNKNOWN ;; "
                '*) if kill -0 "$pid" 2>/dev/null; then '
                'if [ -r "/proc/$pid/stat" ]; then '
                'stat_line=$(cat "/proc/$pid/stat" 2>/dev/null); '
                'case "$stat_line" in '
                "*') '*) rest=${stat_line##*) }; state=${rest%% *}; "
                'if [ "$state" = "Z" ] || [ "$state" = "X" ]; then echo DEAD; else echo ALIVE; fi ;; '
                '*) if kill -0 "$pid" 2>/dev/null; then echo ALIVE; else echo DEAD; fi ;; '
                'esac; '
                'else echo ALIVE; fi; '
                'else echo DEAD; fi ;; '
                'esac; fi'
            )
            rc, out, _ = await _maybe_await(self.transport.exec_remote(probe_cmd))
        except Exception:
            return "UNKNOWN"
        if rc != 0:
            return "UNKNOWN"
        tokens = set(out.split())
        matched = tokens & {"ALIVE", "DEAD", "UNKNOWN"}
        if matched == {"ALIVE"}:
            return "ALIVE"
        if matched == {"DEAD"}:
            return "DEAD"
        return "UNKNOWN"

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
        q_pid = shlex.quote(f"{jdir}/job.pid")
        q_key = shlex.quote(f"{jdir}/.api_key")
        try:
            await _maybe_await(self.transport.exec_remote(f"rm -f {q_key}"))
        except Exception:
            pass
        rc, out, _ = await _maybe_await(self.transport.exec_remote(f"cat {q_pid}"))
        if rc != 0:
            return False
        raw_pid = out.strip()
        if not re.fullmatch(r"[1-9][0-9]*", raw_pid):
            return False
        pid = int(raw_pid)
        if pid <= 1:
            return False
        krc, _, _ = await _maybe_await(
            self.transport.exec_remote(
                f"kill -TERM -{pid} 2>/dev/null || kill -TERM {pid} 2>/dev/null"
            )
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
        while True:
            state = await self.liveness(job_id)
            if state == "DEAD":
                break
            if self._clock_fn() >= deadline:
                raise TimeoutError(f"Remote job {job_id} exceeded wait timeout {timeout_s}s.")
            await asyncio.sleep(poll_interval_s)
        return await self.pull_artifacts(job_id, local_job_dir)
