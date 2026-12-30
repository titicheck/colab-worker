"""Pure stdlib remote job entrypoint executed inside remote_job_dir.

Zero imports from ``colab_worker`` so this file can be uploaded verbatim and executed
as a standalone script on remote hosts.
"""

from __future__ import annotations

import ctypes
import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

_PULL_ALLOWLIST: tuple[str, ...] = (
    "result.json",
    "messages.json",
    "trajectory.jsonl",
    "artifacts",
    "base_commit.txt",
    "entry.log",
)

_DEFAULT_MAX_TOTAL_BYTES = 512 * 1024 * 1024
_DEFAULT_MAX_FILE_BYTES = 256 * 1024 * 1024
_DEFAULT_MAX_MEMBERS = 50_000
_COPY_CHUNK_BYTES = 64 * 1024
_ALLOWED_TAR_TYPES: tuple[bytes, ...] = (
    tarfile.REGTYPE,
    tarfile.AREGTYPE,
    tarfile.DIRTYPE,
)
_WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        "CONIN$",
        "CONOUT$",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
_DETACH_READY_TIMEOUT_S = 30.0

_CHILD: subprocess.Popen[bytes] | None = None
_CANCELLED_SIG: int | None = None

# F3-04 Option C-simple: remote container containment uses Linux PR_SET_CHILD_SUBREAPER.
# Local non-CLI POSIX SIGKILL orphan cleanup is an explicit boundary (cw CLI maps SIGTERM -> cancel()).
_PR_SET_CHILD_SUBREAPER = 36


def _parse_proc_stat(stat_text: str) -> tuple[str, int, int] | None:
    """Parse ``(state, ppid, pgid)`` from a Linux ``/proc/<pid>/stat`` line."""
    rparen = stat_text.rfind(")")
    if rparen < 0 or rparen + 2 >= len(stat_text) or stat_text[rparen + 1] != " ":
        return None
    fields = stat_text[rparen + 2 :].split()
    if len(fields) < 3:
        return None
    try:
        return fields[0], int(fields[1]), int(fields[2])
    except ValueError:
        return None


def _enable_child_subreaper() -> bool:
    """Enable Linux ``PR_SET_CHILD_SUBREAPER`` so detached descendants reparent here."""
    if sys.platform != "linux" or not os.path.isdir("/proc"):
        return False
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        prctl = getattr(libc, "prctl", None)
        if prctl is None:
            return False
        return (
            prctl(
                ctypes.c_int(_PR_SET_CHILD_SUBREAPER),
                ctypes.c_ulong(1),
                ctypes.c_ulong(0),
                ctypes.c_ulong(0),
                ctypes.c_ulong(0),
            )
            == 0
        )
    except (OSError, AttributeError):
        return False


def _sweep_reparented_children(*, timeout_s: float = 2.0, max_rounds: int = 10) -> int:
    """Iteratively SIGKILL and reap live Linux descendants reparented to this process."""
    if sys.platform != "linux" or not os.path.isdir("/proc"):
        return 0
    my_pid = os.getpid()
    my_pgrp = os.getpgrp()
    deadline = time.monotonic() + timeout_s
    killed = 0
    for _ in range(max_rounds):
        matches: list[tuple[int, int]] = []
        try:
            entries = os.listdir("/proc")
        except OSError:
            break
        for entry in entries:
            if not entry.isdigit():
                continue
            pid = int(entry)
            if pid == my_pid:
                continue
            try:
                with open(f"/proc/{pid}/stat", encoding="utf-8", errors="replace") as fh:
                    raw = fh.read()
            except OSError:
                continue
            parsed = _parse_proc_stat(raw)
            if parsed is None:
                continue
            state, ppid, pgid = parsed
            if state not in ("Z", "X") and ppid == my_pid:
                matches.append((pid, pgid))
        for pid, pgid in matches:
            # Anti-suicide guard (T-v5-13): never signal our own or init process group.
            if pgid > 1 and pgid != my_pgrp:
                try:
                    os.kill(-pgid, signal.SIGKILL)
                except OSError:
                    pass
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
            killed += 1
        while True:
            try:
                wpid, _ = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                break
            except OSError:
                break
            if wpid == 0:
                break
        if not matches:
            break
        if time.monotonic() >= deadline:
            break
        time.sleep(0.05)
    return killed


def validate_job_id(job_id: str) -> str:
    """Validate a job identifier as a safe single path segment across platforms."""
    if not isinstance(job_id, str) or not job_id:
        raise ValueError(f"Invalid job_id (must be a non-empty string): {job_id!r}")
    if job_id in (".", "..") or "/" in job_id or "\\" in job_id or "\x00" in job_id or ":" in job_id:
        raise ValueError(f"Invalid job_id (must be a safe single path segment): {job_id!r}")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in job_id):
        raise ValueError(f"Invalid job_id (control character rejected): {job_id!r}")
    if job_id.endswith(".") or job_id.endswith(" "):
        raise ValueError(f"Invalid job_id (trailing dot or space rejected): {job_id!r}")
    stem = job_id.split(".", 1)[0].rstrip(" ").upper()
    if stem in _WINDOWS_RESERVED_NAMES:
        raise ValueError(f"Invalid job_id (Windows reserved device name rejected): {job_id!r}")
    return job_id


def _is_link_or_reparse(path: str | os.PathLike[str]) -> bool:
    """Return True when ``path`` is a symlink, junction, or Windows mount-point reparse point."""
    try:
        if os.path.islink(path):
            return True
    except OSError:
        return False
    isjunction = getattr(os.path, "isjunction", None)
    if callable(isjunction):
        try:
            if isjunction(path):
                return True
        except OSError:
            return False
    if os.name == "nt":
        try:
            st = os.lstat(path)
        except OSError:
            return False
        tag = getattr(st, "st_reparse_tag", None)
        if tag is not None:
            return tag in (0xA000000C, 0xA0000003)
        return bool(
            getattr(st, "st_file_attributes", 0)
            & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
        )
    return False


def _is_within_root(target_real: str, root_real: str) -> bool:
    """Return True when canonical ``target_real`` stays inside canonical ``root_real``."""
    try:
        target_cmp = os.path.normcase(target_real)
        root_cmp = os.path.normcase(root_real)
        return os.path.commonpath([root_cmp, target_cmp]) == root_cmp
    except ValueError:
        return False


def _validate_archive_path(raw_member_name: str) -> str | None:
    """Validate and normalize a tar member path unconditionally across platforms.

    Returns a clean POSIX relative path, or ``None`` for a root ``.`` / ``./`` entry.
    """
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw_member_name):
        raise ValueError(f"Control character in archive entry rejected: {raw_member_name!r}")
    if ":" in raw_member_name:
        raise ValueError(f"Colon in archive entry rejected: {raw_member_name!r}")
    raw_name = raw_member_name.replace("\\", "/")
    if raw_name.startswith("/"):
        raise ValueError(f"Absolute archive entry rejected: {raw_member_name!r}")
    clean_parts: list[str] = []
    for seg in raw_name.split("/"):
        if seg in ("", "."):
            continue
        if seg == "..":
            raise ValueError(f"Path traversal archive entry rejected: {raw_member_name!r}")
        if seg.endswith(".") or seg.endswith(" "):
            raise ValueError(f"Trailing dot or space in archive entry rejected: {raw_member_name!r}")
        stem = seg.split(".", 1)[0].rstrip(" ").upper()
        if stem in _WINDOWS_RESERVED_NAMES:
            raise ValueError(f"Windows reserved name in archive entry rejected: {raw_member_name!r}")
        clean_parts.append(seg)
    if not clean_parts:
        return None
    return "/".join(clean_parts)


def _assert_safe_dest_path(dest_real: str, rel_posix: str, *, is_dir: bool) -> str:
    """Verify no ancestor or target under ``dest_real`` is a symlink or type collision."""
    parts = rel_posix.split("/")
    cur = dest_real
    for i, part in enumerate(parts):
        cur = os.path.join(cur, part)
        is_last = i == len(parts) - 1
        if _is_link_or_reparse(cur):
            raise ValueError(f"Refusing to traverse or overwrite symlink path: {rel_posix!r}")
        if not is_last and os.path.lexists(cur) and not os.path.isdir(cur):
            raise ValueError(f"Refusing to traverse non-directory ancestor: {rel_posix!r}")
        if is_last and not is_dir and os.path.isdir(cur):
            raise ValueError(f"Refusing to overwrite directory with file: {rel_posix!r}")
        if is_last and is_dir and os.path.lexists(cur) and not os.path.isdir(cur):
            raise ValueError(f"Refusing to replace file with directory: {rel_posix!r}")
    parent_real = os.path.realpath(os.path.dirname(cur))
    if not _is_within_root(parent_real, dest_real):
        raise ValueError(f"Archive entry escapes destination root: {rel_posix!r}")
    return cur


def extract_archive_safely(
    archive_path: str | Path,
    dest_dir: str | Path,
    *,
    max_total_bytes: int = _DEFAULT_MAX_TOTAL_BYTES,
    max_file_bytes: int = _DEFAULT_MAX_FILE_BYTES,
    max_members: int = _DEFAULT_MAX_MEMBERS,
) -> list[str]:
    """Extract a ``.tar.gz`` archive with strict allowlist, cross-platform validation, and staging."""
    dest_path = Path(dest_dir)
    dest_path.mkdir(parents=True, exist_ok=True)
    dest_real = os.path.realpath(str(dest_path))

    file_keys: set[str] = set()
    dir_keys: set[str] = set()
    staged_dirs: list[str] = []
    staged_files: list[tuple[str, str]] = []
    total_bytes = 0
    member_count = 0

    def _fold_key(s: str) -> str:
        return s.lower() if sys.platform == "darwin" else os.path.normcase(s)

    with tempfile.TemporaryDirectory(dir=dest_real, prefix=".cw_stage_") as stage_dir:
        with tarfile.open(archive_path, "r:gz") as tf:
            for idx, member in enumerate(tf):
                member_count += 1
                if member_count > max_members:
                    raise ValueError(f"Archive exceeded max_members={max_members}.")
                if member.type not in _ALLOWED_TAR_TYPES:
                    raise ValueError(f"Unsafe archive entry type: {member.name!r}")
                if member.size < 0:
                    raise ValueError(f"Negative archive entry size: {member.name!r}")

                norm_rel = _validate_archive_path(member.name)
                if norm_rel is None:
                    if member.type != tarfile.DIRTYPE:
                        raise ValueError(f"Unsafe root archive entry: {member.name!r}")
                    continue

                parts = norm_rel.split("/")
                rel_key = _fold_key(norm_rel)
                ancestor_keys = [
                    _fold_key("/".join(parts[:i])) for i in range(1, len(parts))
                ]
                for anc_key in ancestor_keys:
                    if anc_key in file_keys:
                        raise ValueError(f"Archive file-vs-directory collision at: {norm_rel!r}")
                    dir_keys.add(anc_key)

                if member.type == tarfile.DIRTYPE:
                    if rel_key in file_keys:
                        raise ValueError(f"Archive file-vs-directory collision at: {norm_rel!r}")
                    dir_keys.add(rel_key)
                    staged_dirs.append(norm_rel)
                    continue

                if rel_key in dir_keys:
                    raise ValueError(f"Archive file-vs-directory collision at: {norm_rel!r}")
                if rel_key in file_keys:
                    raise ValueError(f"Duplicate archive entry rejected: {norm_rel!r}")
                if member.size > max_file_bytes:
                    raise ValueError(
                        f"Archive entry {norm_rel!r} exceeded max_file_bytes={max_file_bytes}."
                    )
                file_keys.add(rel_key)

                src = tf.extractfile(member)
                if src is None:
                    raise ValueError(f"Unable to read regular archive entry: {member.name!r}")
                stage_file = os.path.join(stage_dir, f"f_{idx}")
                file_written = 0
                with src, open(stage_file, "wb") as dst:
                    while True:
                        chunk = src.read(_COPY_CHUNK_BYTES)
                        if not chunk:
                            break
                        file_written += len(chunk)
                        if file_written > max_file_bytes:
                            raise ValueError(
                                f"Archive entry {norm_rel!r} exceeded max_file_bytes={max_file_bytes}."
                            )
                        total_bytes += len(chunk)
                        if total_bytes > max_total_bytes:
                            raise ValueError(
                                f"Archive exceeded max_total_bytes={max_total_bytes}."
                            )
                        dst.write(chunk)
                staged_files.append((norm_rel, stage_file))

        # Validate all destination paths before mutating destination tree.
        commit_dirs = [
            _assert_safe_dest_path(dest_real, rel, is_dir=True) for rel in staged_dirs
        ]
        commit_files = [
            (rel, sfile, _assert_safe_dest_path(dest_real, rel, is_dir=False))
            for rel, sfile in staged_files
        ]

        for dpath in commit_dirs:
            os.makedirs(dpath, exist_ok=True)

        extracted: list[str] = []
        for norm_rel, sfile, dest_file in commit_files:
            parent = os.path.dirname(dest_file)
            os.makedirs(parent, exist_ok=True)
            if _is_link_or_reparse(dest_file) or os.path.isdir(dest_file):
                raise ValueError(f"Refusing to overwrite unsafe destination: {norm_rel!r}")
            os.replace(sfile, dest_file)
            extracted.append(norm_rel)

    return extracted


def _build_clean_git_env(base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return environment stripped of ambient ``GIT_*`` vars with safe defaults."""
    source = os.environ if base_env is None else base_env
    env = {k: v for k, v in source.items() if not k.upper().startswith("GIT_")}
    env["GIT_NO_REPLACE_OBJECTS"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def _run_git_text(
    ws: Path,
    args: Sequence[str],
    *,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    effective_env = _build_clean_git_env() if env is None else env
    return subprocess.run(
        ["git", *args],
        cwd=str(ws),
        env=effective_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def _run_git_bytes(
    ws: Path,
    args: Sequence[str],
    *,
    env: dict[str, str] | None = None,
    input_bytes: bytes | None = None,
) -> subprocess.CompletedProcess[bytes]:
    effective_env = _build_clean_git_env() if env is None else env
    return subprocess.run(
        ["git", *args],
        cwd=str(ws),
        env=effective_env,
        input=input_bytes,
        capture_output=True,
        check=False,
    )


def _git_local_head_sha(ws: Path) -> str | None:
    """Return local HEAD SHA for ``ws/.git`` (dir or worktree gitfile) without ancestor lookup."""
    dot_git = ws / ".git"
    if _is_link_or_reparse(dot_git) or not dot_git.exists():
        return None
    proc = _run_git_text(ws, [f"--git-dir={dot_git}", "rev-parse", "--verify", "--quiet", "HEAD"])
    if proc.returncode != 0:
        return None
    sha = proc.stdout.strip()
    return sha or None


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def export_git_patch(
    ws: Path,
    artifacts_dir: Path,
    base_commit: str,
    *,
    patch_name: str = "remote.patch",
    max_bytes: int = _DEFAULT_MAX_FILE_BYTES,
) -> tuple[bool, str | None, list[str]]:
    """Export binary git diff against ``base_commit`` using NUL-delimited pathspecs.

    Does NOT mutate ``result.json``. Returns ``(changed_any, patch_rel_or_none, changed_files)``.
    """
    if not base_commit:
        return False, None, []

    head_sha = _git_local_head_sha(ws)
    if head_sha is None:
        raise RuntimeError(
            f"Workspace {ws} has no valid local git HEAD for patch export against {base_commit!r}."
        )

    git_env = _build_clean_git_env()

    status_proc = _run_git_text(
        ws,
        ["-c", "color.ui=never", "status", "--porcelain", "--untracked-files=normal"],
        env=git_env,
    )
    if status_proc.returncode != 0:
        raise RuntimeError(f"git status --porcelain failed: {status_proc.stderr.strip()}")
    if head_sha == base_commit and status_proc.stdout.strip() == "":
        stale_patch = artifacts_dir / patch_name
        if stale_patch.is_file() or os.path.islink(stale_patch):
            try:
                stale_patch.unlink()
            except OSError:
                pass
        return False, None, []

    tmp_path: Path | None = None
    tmp_fh: Any = None
    total_bytes = 0
    with tempfile.TemporaryDirectory(prefix="cw_git_idx_") as tmp_idx_dir:
        tmp_idx = Path(tmp_idx_dir) / "index"
        idx_env = dict(git_env)
        idx_env["GIT_INDEX_FILE"] = str(tmp_idx)
        rt_proc = _run_git_bytes(ws, ["read-tree", base_commit], env=idx_env)
        if rt_proc.returncode != 0:
            err = rt_proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"git read-tree {base_commit} failed: {err}")

        # Pass 1: untracked non-ignored files (without -f).
        untracked_proc = _run_git_bytes(
            ws, ["ls-files", "--others", "--exclude-standard", "-z"], env=idx_env
        )
        if untracked_proc.returncode != 0:
            err = untracked_proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"git ls-files --others failed: {err}")
        untracked_paths = [p for p in (untracked_proc.stdout or b"").split(b"\0") if p]
        if untracked_paths:
            untracked_bytes = b"\0".join(untracked_paths) + b"\0"
            add_proc = _run_git_bytes(
                ws,
                [
                    "--literal-pathspecs",
                    "add",
                    "-N",
                    "--pathspec-from-file=-",
                    "--pathspec-file-nul",
                ],
                env=idx_env,
                input_bytes=untracked_bytes,
            )
            if add_proc.returncode != 0:
                err = add_proc.stderr.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"git add -N failed: {err}")

        # Pass 2: committed-since-base added files (e.g., force-added ignored files) still on disk.
        if head_sha != base_commit:
            dt_proc = _run_git_bytes(
                ws,
                [
                    "-c",
                    "diff.relative=false",
                    "diff-tree",
                    "-r",
                    "--no-renames",
                    "--name-only",
                    "--diff-filter=A",
                    "-z",
                    base_commit,
                    head_sha,
                ],
                env=idx_env,
            )
            if dt_proc.returncode != 0:
                err = dt_proc.stderr.decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"git diff-tree failed: {err}")
            committed_added: list[bytes] = []
            for raw_p in (dt_proc.stdout or b"").split(b"\0"):
                if not raw_p:
                    continue
                rel = raw_p.decode("utf-8", errors="surrogateescape")
                full = ws / rel
                if os.path.lexists(full) and (os.path.islink(full) or not os.path.isdir(full)):
                    committed_added.append(raw_p)
            if committed_added:
                add_f_proc = _run_git_bytes(
                    ws,
                    [
                        "--literal-pathspecs",
                        "add",
                        "-f",
                        "-N",
                        "--pathspec-from-file=-",
                        "--pathspec-file-nul",
                    ],
                    env=idx_env,
                    input_bytes=b"\0".join(committed_added) + b"\0",
                )
                if add_f_proc.returncode != 0:
                    err = add_f_proc.stderr.decode("utf-8", errors="replace").strip()
                    raise RuntimeError(f"git add -f -N failed: {err}")

        names_proc = _run_git_bytes(
            ws,
            [
                "-c",
                "diff.relative=false",
                "diff",
                "--name-only",
                "-z",
                "--no-ext-diff",
                "--no-textconv",
                base_commit,
            ],
            env=idx_env,
        )
        if names_proc.returncode != 0:
            err = names_proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"git diff --name-only failed: {err}")
        changed = [
            chunk.decode("utf-8", errors="replace")
            for chunk in (names_proc.stdout or b"").split(b"\0")
            if chunk
        ]

        with tempfile.TemporaryFile() as err_fh:
            diff_proc = subprocess.Popen(
                [
                    "git",
                    "-c",
                    "diff.relative=false",
                    "-c",
                    "core.quotepath=false",
                    "diff",
                    "--binary",
                    "--no-ext-diff",
                    "--no-textconv",
                    "--no-color",
                    "--src-prefix=a/",
                    "--dst-prefix=b/",
                    base_commit,
                ],
                cwd=str(ws),
                env=idx_env,
                stdout=subprocess.PIPE,
                stderr=err_fh,
            )
            try:
                assert diff_proc.stdout is not None
                while True:
                    chunk = diff_proc.stdout.read(_COPY_CHUNK_BYTES)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        try:
                            diff_proc.terminate()
                        except OSError:
                            pass
                        try:
                            diff_proc.wait(timeout=5.0)
                        except subprocess.TimeoutExpired:
                            try:
                                diff_proc.kill()
                            except OSError:
                                pass
                            diff_proc.wait()
                        raise RuntimeError(f"git patch exceeds {max_bytes} bytes")
                    if tmp_fh is None:
                        artifacts_dir.mkdir(parents=True, exist_ok=True)
                        fd, raw_tmp = tempfile.mkstemp(
                            dir=str(artifacts_dir),
                            prefix=f".{patch_name}.",
                            suffix=".tmp",
                        )
                        tmp_path = Path(raw_tmp)
                        tmp_fh = os.fdopen(fd, "wb")
                    tmp_fh.write(chunk)
                diff_proc.wait()
                if diff_proc.returncode != 0:
                    err_fh.seek(0)
                    err = err_fh.read().decode("utf-8", errors="replace").strip()
                    raise RuntimeError(f"git diff --binary failed: {err}")
            except BaseException:
                if diff_proc.poll() is None:
                    try:
                        diff_proc.kill()
                    except OSError:
                        pass
                    diff_proc.wait()
                if tmp_fh is not None:
                    try:
                        tmp_fh.close()
                    except OSError:
                        pass
                    tmp_fh = None
                if tmp_path is not None:
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
                raise
            finally:
                if diff_proc.stdout is not None:
                    try:
                        diff_proc.stdout.close()
                    except OSError:
                        pass
                if tmp_fh is not None:
                    tmp_fh.close()
                    tmp_fh = None

    patch_file = artifacts_dir / patch_name
    if tmp_path is not None:
        os.replace(tmp_path, patch_file)
        return True, f"artifacts/{patch_name}", changed
    if patch_file.is_file() or os.path.islink(patch_file):
        try:
            patch_file.unlink()
        except OSError:
            pass
    return bool(changed), None, changed


def _init_baseline(ws: Path, job_dir: Path) -> str:
    base_file = job_dir / "base_commit.txt"
    head_sha = _git_local_head_sha(ws)
    stored_base = base_file.read_text(encoding="utf-8").strip() if base_file.is_file() else ""
    if head_sha is not None and stored_base and stored_base.upper() != "HEAD":
        verify = _run_git_text(
            ws,
            [
                f"--git-dir={ws / '.git'}",
                "rev-parse",
                "--verify",
                "--quiet",
                f"{stored_base}^{{commit}}",
            ],
        )
        if verify.returncode == 0 and verify.stdout.strip():
            return stored_base
    if head_sha is not None:
        base_file.write_text(head_sha + "\n", encoding="utf-8", newline="\n")
        return head_sha

    dot_git = ws / ".git"
    if _is_link_or_reparse(dot_git):
        if os.name == "nt":
            st = os.lstat(dot_git)
            is_dir_reparse = (
                getattr(st, "st_reparse_tag", 0) == 0xA0000003
                or bool(getattr(st, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_DIRECTORY", 0x10))
            )
            if is_dir_reparse:
                os.rmdir(dot_git)
            else:
                dot_git.unlink()
        else:
            dot_git.unlink()
    elif dot_git.is_file():
        dot_git.unlink()
    elif dot_git.is_dir():
        shutil.rmtree(dot_git)
    snap = job_dir / "snapshot.tar.gz"
    if snap.is_file():
        extract_archive_safely(snap, ws)
    init_proc = _run_git_text(ws, ["init", "-q"])
    if init_proc.returncode != 0:
        raise RuntimeError(f"git init failed: {init_proc.stderr.strip()}")
    add_proc = _run_git_text(ws, ["add", "-A", "-f"])
    if add_proc.returncode != 0:
        raise RuntimeError(f"git add -A -f failed: {add_proc.stderr.strip()}")
    commit = _run_git_text(
        ws,
        [
            "-c",
            "user.name=colab-worker",
            "-c",
            "user.email=colab-worker@local",
            "commit",
            "--no-gpg-sign",
            "--no-verify",
            "--allow-empty",
            "-q",
            "-m",
            "snapshot baseline",
        ],
    )
    if commit.returncode != 0:
        raise RuntimeError(f"git baseline commit failed: {commit.stderr.strip()}")
    new_sha = _git_local_head_sha(ws)
    if not new_sha:
        raise RuntimeError("git rev-parse HEAD failed after creating snapshot baseline.")
    base_file.write_text(new_sha + "\n", encoding="utf-8", newline="\n")
    return new_sha


def _pack_pull_archive(job_dir: Path) -> Path:
    """Atomically pack strictly non-symlink regular files from the 6-item pull allowlist."""
    tmp_path = job_dir / "artifacts_pull.tar.gz.tmp"
    pull_path = job_dir / "artifacts_pull.tar.gz"
    with tarfile.open(tmp_path, "w:gz") as tf:
        for name in _PULL_ALLOWLIST:
            entry = job_dir / name
            if name == "artifacts":
                if _is_link_or_reparse(entry) or not entry.is_dir():
                    continue
                for dirpath, dirnames, filenames in os.walk(entry, followlinks=False):
                    dirnames[:] = sorted(
                        d for d in dirnames if not _is_link_or_reparse(os.path.join(dirpath, d))
                    )
                    for fname in sorted(filenames):
                        full = os.path.join(dirpath, fname)
                        if _is_link_or_reparse(full) or not os.path.isfile(full):
                            continue
                        rel = os.path.relpath(full, job_dir).replace(os.sep, "/")
                        try:
                            safe_rel = _validate_archive_path(rel)
                        except ValueError:
                            continue
                        if safe_rel is not None:
                            tf.add(full, arcname=safe_rel, recursive=False)
            else:
                if _is_link_or_reparse(entry) or not entry.is_file():
                    continue
                tf.add(entry, arcname=name, recursive=False)
    os.replace(tmp_path, pull_path)
    return pull_path


def _kill_child(signum: int, _frame: object) -> None:
    """Signal handler setting cancel flag and terminating direct child (never killpg/SystemExit)."""
    global _CANCELLED_SIG
    _CANCELLED_SIG = signum
    child = _CHILD
    if child is not None and child.poll() is None:
        try:
            child.terminate()
        except OSError:
            pass


def _mutate_result_json(
    res_path: Path,
    mutate: Callable[[dict[str, Any]], bool],
) -> None:
    if not res_path.is_file():
        return
    try:
        data = json.loads(res_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return
    except Exception:
        return
    if mutate(data):
        _atomic_write_json(res_path, data)


def main(argv: Sequence[str] | None = None) -> int:
    global _CHILD, _CANCELLED_SIG
    args = list(sys.argv[1:] if argv is None else argv)
    detach = "--detach" in args
    detached_child = "--detached-child" in args

    if detach and not detached_child:
        forwarded = [a for a in args if a != "--detach"]
        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
        }
        if os.name != "nt":
            popen_kwargs["start_new_session"] = True
        proc = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--detached-child", *forwarded],
            **popen_kwargs,
        )
        assert proc.stdout is not None and proc.stderr is not None
        line_box: list[bytes] = [b""]

        def _read_ready() -> None:
            try:
                assert proc.stdout is not None
                line_box[0] = proc.stdout.readline(64)
            except (ValueError, OSError):
                pass

        reader = threading.Thread(target=_read_ready, daemon=True)
        reader.start()
        reader.join(timeout=_DETACH_READY_TIMEOUT_S)
        if not reader.is_alive() and line_box[0].strip() == b"READY":
            proc.stdout.close()
            proc.stderr.close()
            return 0
        if reader.is_alive():
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass
            reader.join(timeout=1.0)
            proc.stdout.close()
            proc.stderr.close()
            sys.stderr.write(
                f"Detached child did not emit READY within {_DETACH_READY_TIMEOUT_S}s.\n"
            )
            sys.stderr.flush()
            return 1
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
            except OSError:
                pass
            proc.wait()
        err = proc.stderr.read().decode("utf-8", errors="replace").strip()
        proc.stdout.close()
        proc.stderr.close()
        if err:
            sys.stderr.write(err + "\n")
            sys.stderr.flush()
        return proc.returncode if proc.returncode not in (None, 0) else 1

    _CHILD = None
    _CANCELLED_SIG = None

    job_dir = Path(__file__).resolve().parent
    log_fh: Any = None
    if detached_child:
        if hasattr(signal, "SIGHUP"):
            signal.signal(signal.SIGHUP, signal.SIG_IGN)
        log_fh = open(job_dir / "entry.log", "wb")
    elif os.name != "nt":
        try:
            os.setsid()
        except OSError:
            pass

    signal.signal(signal.SIGTERM, _kill_child)
    signal.signal(signal.SIGINT, _kill_child)
    _enable_child_subreaper()

    spec: dict[str, Any] = {}
    attempt_id: Any = None
    base_commit = ""
    patch_rel: str | None = None
    changed_files: list[str] = []
    rc = 1
    entry_error: str | None = None
    ws = job_dir / "workspace"

    pid_tmp = job_dir / f"job.pid.entry.{os.getpid()}.tmp"
    pid_tmp.write_text(f"{os.getpid()}\n", encoding="utf-8", newline="\n")
    os.replace(pid_tmp, job_dir / "job.pid")

    if detached_child:
        try:
            os.write(1, b"READY\n")
        except (BrokenPipeError, OSError):
            try:
                (job_dir / "job.pid").unlink()
            except OSError:
                pass
            if log_fh is not None:
                try:
                    log_fh.close()
                except OSError:
                    pass
            return 99
        assert log_fh is not None
        log_fd = log_fh.fileno()
        os.dup2(log_fd, 1)
        os.dup2(log_fd, 2)
        log_fh.close()
        log_fh = None

    try:
        # Read and immediately unlink .api_key BEFORE spawning child.
        api_key_file = job_dir / ".api_key"
        api_key: str | None = None
        if api_key_file.is_file():
            try:
                raw_key = api_key_file.read_text(encoding="utf-8").strip()
                api_key = raw_key or None
            finally:
                try:
                    api_key_file.unlink()
                except OSError:
                    pass

        # Unlink any stale result.json and pull archive before running child.
        for stale_name in ("result.json", "artifacts_pull.tar.gz"):
            stale_file = job_dir / stale_name
            if stale_file.exists() or os.path.islink(stale_file):
                try:
                    stale_file.unlink()
                except OSError:
                    pass

        spec_path = job_dir / "job_spec.json"
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        attempt_id = spec.get("attempt_id")

        if _CANCELLED_SIG is not None:
            rc = 128 + _CANCELLED_SIG
        else:
            ws.mkdir(parents=True, exist_ok=True)
            base_commit = _init_baseline(ws, job_dir)
            spec["base_commit"] = base_commit
            spec["target_root"] = str(ws)
            _atomic_write_json(spec_path, spec)

            if _CANCELLED_SIG is not None:
                rc = 128 + _CANCELLED_SIG
            else:
                run_root = job_dir.parent
                cmd = [
                    sys.executable,
                    "-m",
                    "colab_worker",
                    "_remote-exec",
                    "--spec",
                    str(spec_path),
                    "--run-root",
                    str(run_root),
                ]
                child_env = dict(os.environ)
                if api_key:
                    child_env["COLAB_WORKER_API_KEY"] = api_key
                else:
                    child_env.pop("COLAB_WORKER_API_KEY", None)

                # Do NOT pass start_new_session=True so _CHILD stays in the same process group.
                _CHILD = subprocess.Popen(cmd, cwd=str(ws), env=child_env)
                while True:
                    try:
                        rc = _CHILD.wait(timeout=0.5)
                        break
                    except subprocess.TimeoutExpired:
                        if _CANCELLED_SIG is not None:
                            try:
                                _CHILD.terminate()
                            except OSError:
                                pass
                            try:
                                rc = _CHILD.wait(timeout=15.0)
                            except subprocess.TimeoutExpired:
                                try:
                                    _CHILD.kill()
                                except OSError:
                                    pass
                                rc = _CHILD.wait()
                            break
    except Exception as exc:
        entry_error = f"{type(exc).__name__}: {exc}"
        rc = 1
    finally:
        if os.name != "nt":
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if log_fh is not None:
            try:
                log_fh.close()
            except OSError:
                pass
        _sweep_reparented_children()

        if spec.get("permission_mode") == "coding" and base_commit:
            try:
                _changed_any, patch_rel, changed_files = export_git_patch(
                    ws,
                    job_dir / "artifacts",
                    base_commit,
                    patch_name="remote.patch",
                )
                def _apply_patch_fields(data: dict[str, Any]) -> bool:
                    data["patch_path"] = patch_rel
                    data["changed_files"] = changed_files
                    data["base_commit"] = base_commit
                    if attempt_id is not None and data.get("attempt_id") is None:
                        data["attempt_id"] = attempt_id
                    return True

                _mutate_result_json(job_dir / "result.json", _apply_patch_fields)
            except Exception as patch_exc:
                patch_err = f"{type(patch_exc).__name__}: {patch_exc}"
                if entry_error is None:
                    entry_error = patch_err
                rc = 1

                def _apply_patch_error(data: dict[str, Any]) -> bool:
                    data["status"] = "error"
                    data["error_kind"] = "patch_export_error"
                    data["error_message"] = patch_err
                    data["base_commit"] = base_commit
                    if attempt_id is not None:
                        data["attempt_id"] = attempt_id
                    return True

                _mutate_result_json(job_dir / "result.json", _apply_patch_error)

        res_path = job_dir / "result.json"
        if not res_path.is_file():
            cancelled = _CANCELLED_SIG is not None
            fallback = {
                "job_id": spec.get("job_id") or job_dir.name,
                "attempt_id": attempt_id,
                "mechanism": spec.get("mechanism") or "subagent",
                "plane": "remote",
                "status": "cancelled" if cancelled else "error",
                "error_kind": "remote_entry_cancelled" if cancelled else "remote_entry_error",
                "error_message": (
                    f"Remote entry terminated by signal {_CANCELLED_SIG}."
                    if cancelled
                    else (entry_error or f"Remote child exited with code {rc} without result.json.")
                ),
                "patch_path": patch_rel,
                "changed_files": changed_files,
                "base_commit": base_commit or None,
            }
            _atomic_write_json(res_path, fallback)
        elif attempt_id is not None:

            def _apply_attempt_id(data: dict[str, Any]) -> bool:
                if data.get("attempt_id") is not None:
                    return False
                data["attempt_id"] = attempt_id
                return True

            _mutate_result_json(res_path, _apply_attempt_id)

        try:
            _pack_pull_archive(job_dir)
        except Exception:
            pass
        try:
            (job_dir / "job.pid").unlink()
        except OSError:
            pass

    if _CANCELLED_SIG is not None:
        return 128 + _CANCELLED_SIG
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
