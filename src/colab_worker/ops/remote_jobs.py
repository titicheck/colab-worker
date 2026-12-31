"""Provider-agnostic remote snapshot/bundle/detach/pull-back job transport.

Strictly Layer 1 (pure stdlib; zero imports from ``core/``, ``mechanisms/``,
or ``interfaces/``).
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import posixpath
import shlex
import shutil
import subprocess
import tarfile
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from colab_worker.ops.remote_entry import (
    _build_clean_git_env,
    _is_link_or_reparse,
    _is_within_root,
    extract_archive_safely,
    validate_job_id,
)

DEFAULT_FORCE_EXCLUDES: frozenset[str] = frozenset(
    {".git", ".venv", ".scratch", "node_modules", "__pycache__", ".pytest_cache"}
)

RemoteLiveness = Literal["ALIVE", "DEAD", "UNKNOWN"]
RemoteCancelResult = Literal["SIGNALED", "ALREADY_DEAD", "UNKNOWN"]

__all__ = [
    "DEFAULT_FORCE_EXCLUDES",
    "RemoteCancelResult",
    "RemoteJobRunner",
    "RemoteLiveness",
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


def _parse_cancel_result(rc: int, out: str) -> RemoteCancelResult:
    if rc != 0:
        return "UNKNOWN"
    tokens = set(out.split()) & {"SIGNALED", "ALREADY_DEAD", "UNKNOWN"}
    if tokens == {"SIGNALED"}:
        return "SIGNALED"
    if tokens == {"ALREADY_DEAD"}:
        return "ALREADY_DEAD"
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
            env=_build_clean_git_env(),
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
            env=_build_clean_git_env(),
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


def _pack_launch_bundle(
    bundle_path: Path,
    items: Sequence[tuple[Path, str]],
) -> None:
    """Pack uncompressed POSIX ``USTAR_FORMAT`` launch bundle (never containing ``.api_key``)."""
    with tarfile.open(bundle_path, "w", format=tarfile.USTAR_FORMAT) as tf:
        for src_path, arcname in items:
            if arcname == ".api_key":
                raise ValueError("Refusing to include .api_key inside .bundle.tar.")
            tf.add(src_path, arcname=arcname, recursive=False)


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


class RemoteJobRunner:
    """Stateless detached remote job launcher bound to ``SshRemoteTransport``."""

    def __init__(
        self,
        transport: Any,
        *,
        remote_run_root: str = "/tmp/colab_worker_jobs",
        remote_python: str = "python3",
        max_snapshot_bytes: int | None = None,
    ) -> None:
        self.transport = transport
        self.remote_run_root = remote_run_root.rstrip("/") or "/"
        cleaned_py = remote_python.strip() if isinstance(remote_python, str) else ""
        if not cleaned_py:
            raise ValueError(f"remote_python must be a non-empty string, got {remote_python!r}.")
        self.remote_python = cleaned_py
        self.max_snapshot_bytes = max_snapshot_bytes

    def remote_job_dir(self, job_id: str) -> str:
        return posixpath.join(self.remote_run_root, validate_job_id(job_id))

    async def _remote_path_state(
        self, remote_path: str, test_flag: str = "-e"
    ) -> Literal["PRESENT", "MISSING", "UNKNOWN"]:
        """Tri-state zero-``exit`` remote path probe (``PRESENT`` / ``MISSING`` / ``UNKNOWN``)."""
        try:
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
            rc, out, _ = await _maybe_await(
                self.transport.exec_remote(
                    f"if test ! -e {q_git}; then echo MISSING; "
                    f"elif git --git-dir={q_git} rev-parse --verify --quiet HEAD >/dev/null 2>&1; "
                    "then echo PRESENT; else echo UNKNOWN; fi"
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
        """Upload ``.bundle.tar`` (plus optional ``.api_key`` last) and detach in 2 RPCs."""
        jdir = self.remote_job_dir(job_id)
        q_jdir = shlex.quote(jdir)
        q_bundle = shlex.quote(f"{jdir}/.bundle.tar")
        q_entry = shlex.quote(f"{jdir}/remote_entry.py")
        q_pid = shlex.quote(f"{jdir}/job.pid")
        q_key = shlex.quote(f"{jdir}/.api_key")
        q_res = shlex.quote(f"{jdir}/result.json")
        q_pull = shlex.quote(f"{jdir}/artifacts_pull.tar.gz")
        q_py = shlex.quote(self.remote_python)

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

            bundle_items: list[tuple[Path, str]] = [
                (spec_file, "job_spec.json"),
                (entry_source, "remote_entry.py"),
            ]
            if messages_path is not None and Path(messages_path).is_file():
                bundle_items.append((Path(messages_path), "messages.json"))

            if upload_snapshot:
                assert target_root is not None
                snap_file = tmp_dir / "snapshot.tar.gz"
                await asyncio.to_thread(
                    pack_workspace_snapshot,
                    target_root,
                    snap_file,
                    max_snapshot_bytes=self.max_snapshot_bytes,
                )
                bundle_items.append((snap_file, "snapshot.tar.gz"))

            bundle_file = tmp_dir / ".bundle.tar"
            await asyncio.to_thread(_pack_launch_bundle, bundle_file, bundle_items)

            key_file: Path | None = None
            if api_key:
                key_file = tmp_dir / ".api_key"
                key_file.write_text(api_key + "\n", encoding="utf-8", newline="\n")
                if os.name != "nt":
                    try:
                        os.chmod(key_file, 0o600)
                    except OSError:
                        pass

            bundle_uploaded = False
            key_uploaded = False
            launch_started = False
            try:
                bundle_uploaded = True
                await _maybe_await(self.transport.upload_file(bundle_file, f"{jdir}/.bundle.tar"))

                # Upload .api_key strictly LAST to minimize credential exposure on partial failure.
                if key_file is not None:
                    key_uploaded = True
                    await _maybe_await(self.transport.upload_file(key_file, f"{jdir}/.api_key"))

                # Fuse chmod, optional keyless cleanup, extract + unconditional bundle removal, and detach.
                parts = [f"chmod 700 {q_jdir}"]
                if not api_key:
                    parts.append(f"rm -f {q_key}")
                parts.append(
                    f'(rc=0; tar -xf {q_bundle} -C {q_jdir} || rc=$?; rm -f {q_bundle}; exit "$rc")'
                )
                parts.append(f"rm -f {q_res} {q_pull} {q_pid}")
                parts.append(f"{q_py} {q_entry} --detach")
                launch_cmd = " && ".join(parts)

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
                elif bundle_uploaded or key_uploaded:
                    rm_targets: list[str] = []
                    if bundle_uploaded:
                        rm_targets.append(q_bundle)
                    if key_uploaded:
                        rm_targets.append(q_key)
                    try:
                        await _maybe_await(
                            self.transport.exec_remote(f"rm -f {' '.join(rm_targets)}")
                        )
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
        jdir = self.remote_job_dir(job_id)
        local_dir = Path(local_job_dir)
        local_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="cw_pull_") as tmp:
            archive = Path(tmp) / "artifacts_pull.tar.gz"
            await _maybe_await(
                self.transport.download_file(f"{jdir}/artifacts_pull.tar.gz", archive)
            )
            return await asyncio.to_thread(extract_archive_safely, archive, local_dir)

    async def cancel_job(self, job_id: str) -> RemoteCancelResult:
        """1-RPC tri-state cancellation via PID file process-group ``SIGTERM`` (never ``pkill``)."""
        jdir = self.remote_job_dir(job_id)
        q_pid = shlex.quote(f"{jdir}/job.pid")
        q_key = shlex.quote(f"{jdir}/.api_key")
        cancel_cmd = (
            f"rm -f {q_key}; "
            f"if [ ! -f {q_pid} ]; then echo ALREADY_DEAD; else "
            f"pid=$(tr -d '\\r' < {q_pid} 2>/dev/null); "
            'pid=${pid#"${pid%%[![:space:]]*}"}; '
            'pid=${pid%"${pid##*[![:space:]]}"}; '
            'case "$pid" in '
            "''|*[!0-9]*|0*|1) echo UNKNOWN ;; "
            '*) if ! kill -0 "$pid" 2>/dev/null; then echo ALREADY_DEAD; '
            'elif [ -r "/proc/$pid/stat" ]; then '
            'stat_line=$(cat "/proc/$pid/stat" 2>/dev/null); '
            'case "$stat_line" in '
            "*') '*) rest=${stat_line##*) }; state=${rest%% *}; "
            'if [ "$state" = "Z" ] || [ "$state" = "X" ]; then echo ALREADY_DEAD; '
            'elif kill -TERM -"$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null; then echo SIGNALED; '
            'elif ! kill -0 "$pid" 2>/dev/null; then echo ALREADY_DEAD; '
            'else echo UNKNOWN; fi ;; '
            '*) if kill -TERM -"$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null; then echo SIGNALED; '
            'elif ! kill -0 "$pid" 2>/dev/null; then echo ALREADY_DEAD; '
            'else echo UNKNOWN; fi ;; '
            'esac; '
            'elif kill -TERM -"$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null; then echo SIGNALED; '
            'elif ! kill -0 "$pid" 2>/dev/null; then echo ALREADY_DEAD; '
            'else echo UNKNOWN; fi ;; '
            'esac; fi'
        )
        try:
            rc, out, _ = await _maybe_await(self.transport.exec_remote(cancel_cmd))
        except Exception:
            return "UNKNOWN"
        return _parse_cancel_result(rc, out)
