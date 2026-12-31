"""Mechanism-agnostic Execution Plane runtime (Layer 3, Claude-Code-aligned).

Provides a slim ``1 + 2`` surface:
- ``start(mechanism, *, payload, ...)`` — generic entry for built-in and future mechanisms.
- ``submit(...)`` — pure single-subagent facade (6 core + 3 optional params).
- ``submit_workflow(...)`` — thin workflow facade.

Zero global mutable index: every job is strictly self-contained inside
``{run_root}/{job_id}/`` with 4 flat files (``meta.json``, ``trajectory.jsonl``,
``messages.json``, ``result.json``) plus ``artifacts/`` and optional ``worktree/``.
"""

from __future__ import annotations

import asyncio
import ctypes
import dataclasses
import json
import os
import posixpath
import shutil
import signal
import subprocess
import tempfile
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from colab_worker.core.client import ClientConfig, InferenceClient, ProfileRegistry
from colab_worker.core.schema import parse_json_strict
from colab_worker.core.tools.builtins import ProcessTracker, ShellMode, is_within_root
from colab_worker.core.tools.registry import ALL_PERMISSION_MODES, PermissionMode
from colab_worker.core.trajectory import TrajectoryWriter
from colab_worker.core.worker import (
    RuntimeHooks,
    WorkerExecutionError,
    WorkerPolicy,
    normalize_backend_origin,
    resolve_effective_api_key,
)
from colab_worker.mechanisms.dispatch import dispatch_one
from colab_worker.mechanisms.workflow import WorkflowExecutionError, run_workflow
from colab_worker.ops.remote_entry import export_git_patch, run_git_text, validate_job_id
from colab_worker.ops.remote_jobs import RemoteJobRunner
from colab_worker.ops.ssh_transport import SshRemoteTransport

PlaneMode = Literal["local", "remote"]
WorkspaceMode = Literal["inherit", "worktree"]

_SYNCHRONIZE = 0x00100000
_WAIT_TIMEOUT = 0x00000102
_ERROR_ACCESS_DENIED = 5
_TERMINAL_STATES: frozenset[str] = frozenset({"ok", "error", "cancelled", "interrupted"})
_LOCAL_POLL_INTERVAL_S: float = 0.25
_REMOTE_WAIT_POLL_S: float = 2.0  # [UNVERIFIED]
_REMOTE_CANCEL_GRACE_S: float = 25.0  # [UNVERIFIED]
_REMOTE_CANCEL_POLL_S: float = 1.0  # [UNVERIFIED]
_CROSS_PROC_CANCEL_GRACE_S: float = 5.0
_CROSS_PROC_CANCEL_KILL_GRACE_S: float = 2.0
_CROSS_PROC_CANCEL_POLL_S: float = 0.1
_DEFAULT_REMOTE_BASE_URL: str = "http://127.0.0.1:8000/v1"

@dataclass(frozen=True)
class _LocalJobEntry:
    task: asyncio.Task[None]
    tracker: ProcessTracker
    loop: asyncio.AbstractEventLoop
    attempt_id: str
    origin: str = ""
    owner_runtime_id: int = 0


ATTEMPT_RESET_FIELDS: dict[str, Any] = {
    "patch_path": None,
    "changed_files": (),
    "error": None,
    "active_tool": None,
    "state": "running",
}


@dataclass
class _PreparedLocalRuntime:
    spec: MechanismSpec
    job_dir: Path
    meta: dict[str, Any]
    active_key: str
    tracker: ProcessTracker
    worker_policy: WorkerPolicy
    ctx: JobContext
    base_turn_offset: int
    is_multi_agent: bool
    latest_messages: list[dict[str, Any]]
    get_last_summary: Callable[[], Any]
    origin: str = ""


ResultReadState = Literal["missing", "corrupt", "stale", "valid"]

# Module-level registries of active/transitioning in-process jobs keyed by normalized real job_dir.
_ACTIVE_LOCAL_JOBS: dict[str, _LocalJobEntry] = {}
_TRANSITIONING_JOBS: set[str] = set()
_REMOTE_SYNC_INFLIGHT: dict[str, asyncio.Task[dict[str, Any]]] = {}

if os.name == "nt":
    from ctypes import wintypes

    _KERNEL32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _KERNEL32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _KERNEL32.OpenProcess.restype = wintypes.HANDLE
    _KERNEL32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    _KERNEL32.WaitForSingleObject.restype = wintypes.DWORD
    _KERNEL32.CloseHandle.argtypes = [wintypes.HANDLE]
    _KERNEL32.CloseHandle.restype = wintypes.BOOL
else:
    _KERNEL32 = None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_attempt_id() -> str:
    return uuid.uuid4().hex[:8]


def _job_key(job_dir: Path) -> str:
    return os.path.normcase(os.path.realpath(str(job_dir)))


def _strip_url_userinfo(url: str | None) -> str | None:
    """Strip ``user:pass@`` from a URL while preserving scheme, IPv6 brackets, port, and path."""
    if url is None:
        return None
    raw = str(url).strip()
    if not raw:
        return None
    scheme_prefix = ""
    rest = raw
    if "://" in raw:
        scheme, _, rest = raw.partition("://")
        scheme_prefix = f"{scheme}://"
    end = len(rest)
    for sep in ("/", "?", "#"):
        idx = rest.find(sep)
        if idx != -1 and idx < end:
            end = idx
    authority = rest[:end]
    tail = rest[end:]
    if "@" in authority:
        authority = authority.rsplit("@", 1)[1]
    return f"{scheme_prefix}{authority}{tail}"


async def _await_remote_sync_inflight(key: str) -> None:
    """Drain any same-loop in-flight ``sync_status`` task for ``key`` before mutating job state."""
    task = _REMOTE_SYNC_INFLIGHT.get(key)
    if task is None or task.done():
        return
    if task.get_loop() is asyncio.get_running_loop():
        await asyncio.gather(task, return_exceptions=True)


def _normalize_tokens(tokens: Mapping[str, Any] | None) -> dict[str, int]:
    src = tokens if isinstance(tokens, Mapping) else {}
    out: dict[str, int] = {}
    for key in ("prompt_tokens", "completion_tokens", "reasoning_tokens"):
        raw = src.get(key)
        if raw is None:
            out[key] = 0
            continue
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise TypeError(f"Token count {key!r} must be an integer, got {type(raw).__name__}.")
        if raw < 0:
            raise ValueError(f"Token count {key!r} must be non-negative, got {raw!r}.")
        out[key] = raw
    return out


def _stale_result_error(job_id: Any, expected: Any, got: Any) -> str:
    return f"Stale result.json for job {job_id!r}: expected attempt_id={expected!r}, got {got!r}."


def _describe_invalid_result(
    job_id: str,
    rstate: ResultReadState,
    expected_attempt_id: Any,
    result_data: Mapping[str, Any] | None,
) -> tuple[str, str]:
    if rstate == "missing":
        return "missing_result", f"Remote job {job_id!r} finished without result.json."
    if rstate == "corrupt":
        return "corrupt_result", f"Corrupt result.json for remote job {job_id!r}."
    if rstate == "stale":
        got = result_data.get("attempt_id") if result_data is not None else None
        return "stale_result", _stale_result_error(job_id, expected_attempt_id, got)
    raw_status = result_data.get("status") if result_data is not None else None
    return (
        "non_terminal_result",
        f"Remote job {job_id!r} returned non-terminal result status {raw_status!r}.",
    )


def _apply_result_to_meta(meta: dict[str, Any], result_data: Mapping[str, Any]) -> None:
    raw_status = result_data.get("status")
    if raw_status is not None and not isinstance(raw_status, str):
        raise ValueError(f"result.json status must be a string, got {type(raw_status).__name__}.")
    new_state = raw_status if isinstance(raw_status, str) and raw_status in _TERMINAL_STATES else "error"
    new_error = result_data.get("error_message")
    turn = result_data.get("current_turn")
    new_turn = turn if (isinstance(turn, int) and not isinstance(turn, bool)) else None
    raw_tokens = result_data.get("tokens")
    if raw_tokens is not None and not isinstance(raw_tokens, Mapping):
        raise ValueError(f"result.json tokens must be a mapping, got {type(raw_tokens).__name__}.")
    new_tokens = _normalize_tokens(raw_tokens) if isinstance(raw_tokens, Mapping) else None
    has_patch_path = "patch_path" in result_data
    new_patch_path = result_data.get("patch_path")
    raw_changed = result_data.get("changed_files")
    new_changed = list(raw_changed) if isinstance(raw_changed, list) else None
    new_base_commit = result_data.get("base_commit")

    meta["state"] = new_state
    meta["error"] = new_error
    meta["active_tool"] = None
    if new_turn is not None:
        meta["current_turn"] = new_turn
    if new_tokens is not None:
        meta["tokens"] = new_tokens
    if has_patch_path:
        meta["patch_path"] = new_patch_path
    if new_changed is not None:
        meta["changed_files"] = new_changed
    if new_base_commit is not None:
        meta["base_commit"] = new_base_commit


def _read_valid_result(
    result_path: Path,
    expected_attempt_id: str | None,
) -> tuple[ResultReadState, dict[str, Any] | None]:
    """Read and validate ``result.json`` into a 4-state result tuple."""
    if not result_path.is_file():
        return "missing", None
    try:
        data = parse_json_strict(result_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return "corrupt", None
    if not isinstance(data, dict):
        return "corrupt", None
    if expected_attempt_id is not None and data.get("attempt_id") != expected_attempt_id:
        return "stale", data
    if "status" in data and not isinstance(data.get("status"), str):
        return "corrupt", None
    if "tokens" in data and data["tokens"] is not None:
        if not isinstance(data["tokens"], Mapping):
            return "corrupt", None
        try:
            _normalize_tokens(data["tokens"])
        except (ValueError, TypeError):
            return "corrupt", None
    return "valid", data


def _persist_messages(
    job_dir: Path,
    messages: Any,
    *,
    create_if_missing: bool = False,
    suppress_oserror: bool = False,
) -> bool:
    """Persist ``messages.json`` without letting empty lists wipe existing history."""
    if not isinstance(messages, list):
        return False
    msg_path = job_dir / "messages.json"
    if not messages and (not create_if_missing or msg_path.exists()):
        return False
    try:
        _atomic_write_json(msg_path, messages)
        return True
    except OSError:
        if suppress_oserror:
            return False
        raise


def default_run_root() -> Path:
    """Resolve standalone CLI fallback run root (respecting ``COLAB_WORKER_HOME``)."""
    env_home = os.environ.get("COLAB_WORKER_HOME", "").strip()
    base = Path(env_home) if env_home else (Path.home() / ".colab-worker")
    return base / "runs"


def parse_bool_env(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _replace_with_retry(src: Path, dst: Path) -> None:
    for attempt in range(1, 6):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if os.name != "nt" or attempt == 5:
                raise
            time.sleep(0.01 * attempt)


def _stage_commit_files(stage_dir: Path, job_dir: Path, *, include_result: bool) -> None:
    """Move staged regular files into ``job_dir``, committing ``result.json`` last."""
    result_src: Path | None = None
    staged_files: list[tuple[Path, Path]] = []
    for dirpath, _dirnames, filenames in os.walk(stage_dir, followlinks=False):
        dir_p = Path(dirpath)
        for fname in sorted(filenames):
            src = dir_p / fname
            if os.path.islink(src) or not src.is_file():
                continue
            rel = src.relative_to(stage_dir)
            if rel == Path("result.json"):
                result_src = src
                continue
            staged_files.append((src, job_dir / rel))
    for src, dst in staged_files:
        dst.parent.mkdir(parents=True, exist_ok=True)
        _replace_with_retry(src, dst)
    if include_result and result_src is not None:
        dst = job_dir / "result.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        _replace_with_retry(result_src, dst)


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = (
        json.dumps(data, ensure_ascii=False, indent=2, default=json_default, allow_nan=False)
        + "\n"
    )
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
        _replace_with_retry(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def json_default(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    return str(obj)


def is_pid_alive(pid: Any) -> bool:
    """Check local PID liveness safely on Windows (``ctypes``) and POSIX (``os.kill`` + ``/proc``)."""
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == "nt":
        if pid > 0xFFFFFFFF:
            return False
        assert _KERNEL32 is not None
        handle = _KERNEL32.OpenProcess(_SYNCHRONIZE, False, pid)
        if not handle:
            err = ctypes.get_last_error()
            return bool(err == _ERROR_ACCESS_DENIED)
        try:
            return int(_KERNEL32.WaitForSingleObject(handle, 0)) == _WAIT_TIMEOUT
        finally:
            _KERNEL32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    except OSError:
        return False
    try:
        stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="ascii", errors="replace")
    except OSError:
        return True
    _, sep, rest = stat_text.rpartition(") ")
    if sep:
        state = rest.split(" ", 1)[0]
        if state.startswith(("Z", "X")):
            return False
    return True


def _filter_main_repo_from_allowed_roots(
    workspace_root: Path,
    original_target: Path,
    repo_top: Path,
    extra_roots: Sequence[str | Path] | None,
) -> list[str]:
    """Ensure the mutable original repo can never leak into a worktree's ``read_jail``."""
    ws_str = str(workspace_root)
    repo_real = os.path.realpath(str(repo_top))
    target_real = os.path.realpath(str(original_target))
    ws_real = os.path.realpath(ws_str)
    filtered: list[str] = [ws_str]
    seen: set[str] = {os.path.normcase(ws_real)}
    if not extra_roots:
        return filtered
    for raw in extra_roots:
        cand_real = os.path.realpath(str(raw))
        cand_key = os.path.normcase(cand_real)
        if cand_key in seen:
            continue
        if (
            is_within_root(cand_real, repo_real)
            or is_within_root(repo_real, cand_real)
            or is_within_root(cand_real, target_real)
            or is_within_root(target_real, cand_real)
        ):
            continue
        filtered.append(str(raw))
        seen.add(cand_key)
    return filtered


def _create_worktree(
    repo_top: Path,
    original_target: Path,
    wt_dir: Path,
    base_commit: str,
) -> Path:
    rel_sub = os.path.relpath(
        os.path.realpath(str(original_target)),
        os.path.realpath(str(repo_top)),
    )
    rel_posix = rel_sub.replace("\\", "/")
    if rel_posix != ".":
        check = run_git_text(repo_top, ["cat-file", "-t", f"{base_commit}:{rel_posix}"])
        if check.returncode != 0 or check.stdout.strip() != "tree":
            raise ValueError(
                f"Target subdirectory {rel_posix!r} does not exist at commit {base_commit!r}."
            )
    wt_existed = wt_dir.exists()
    wt_dir.parent.mkdir(parents=True, exist_ok=True)
    if not wt_existed:
        proc = run_git_text(repo_top, ["worktree", "add", "--detach", str(wt_dir), base_commit])
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to create git worktree at {wt_dir}: {proc.stderr.strip()}"
            )
    if rel_posix == ".":
        return wt_dir
    mapped = wt_dir / rel_sub
    try:
        if not mapped.is_dir():
            raise RuntimeError(f"Mapped worktree subdirectory missing after checkout: {mapped}")
    except BaseException:
        if not wt_existed:
            _remove_worktree_force(repo_top, wt_dir)
        raise
    return mapped


def _finalize_worktree(
    repo_top: Path,
    wt_dir: Path,
    base_commit: str,
    run_dir: Path,
) -> tuple[bool, str | None, list[str]]:
    """Inspect worktree against ``base_commit``; remove if clean, export patch if dirty."""
    if not wt_dir.exists():
        return True, None, []

    changed_any, patch_rel, changed = export_git_patch(
        wt_dir,
        run_dir / "artifacts",
        base_commit,
        patch_name="worktree.patch",
    )
    if not changed_any:
        run_git_text(repo_top, ["worktree", "remove", "--force", str(wt_dir)])
        run_git_text(repo_top, ["worktree", "prune"])
        return True, None, []
    return False, patch_rel, changed


def _remove_worktree_force(repo_top: Path | None, wt_dir: Path) -> None:
    if repo_top is not None and repo_top.exists():
        run_git_text(repo_top, ["worktree", "remove", "--force", str(wt_dir)])
        run_git_text(repo_top, ["worktree", "prune"])
    if wt_dir.exists():
        shutil.rmtree(wt_dir, ignore_errors=True)


class _CumulativeTrajectoryProxy:
    """Thin wrapper adding cumulative ``turn`` offset and ``resume_count`` without copying messages."""

    def __init__(self, writer: TrajectoryWriter, *, turn_offset: int, resume_count: int) -> None:
        self._writer = writer
        self._turn_offset = turn_offset
        self._resume_count = resume_count

    @property
    def path(self) -> Path:
        return self._writer.path

    @property
    def flush_each_turn(self) -> bool:
        return self._writer.flush_each_turn

    def record(self, event: dict[str, Any], *, flush: bool | None = None) -> None:
        enriched = {k: v for k, v in event.items() if k != "messages"}
        if self._resume_count > 0:
            enriched["resume_count"] = self._resume_count
        if enriched.get("event") in ("turn", "compaction") and isinstance(enriched.get("turn"), int):
            enriched["turn"] = self._turn_offset + enriched["turn"]
        self._writer.record(enriched, flush=flush)

    def close(self) -> None:
        self._writer.close()


@dataclass
class MechanismOutcome:
    """Normalized terminal outcome produced by a registered mechanism runner."""

    status: str
    result: Any = None
    text: str = ""
    messages: list[dict[str, Any]] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)
    elapsed_s: float = 0.0
    error_kind: str | None = None
    error_message: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class JobContext:
    """Execution context handed to a ``MechanismSpec.runner`` callback."""

    job_id: str
    run_dir: Path
    base_url: str
    workspace_root: Path
    target_root: Path
    allowed_roots: list[str]
    permission_mode: PermissionMode
    preset: str
    role: str
    plane: PlaneMode
    api_key: str | None
    profile_registry: ProfileRegistry | None
    trajectory_writer: Any
    hooks: RuntimeHooks
    payload: Mapping[str, Any]
    worker_policy: WorkerPolicy
    client: InferenceClient | None = None
    initial_messages: Sequence[dict[str, Any]] | None = None
    resume_count: int = 0


@dataclass(frozen=True)
class MechanismSpec:
    """Declarative plugin entry registering a mechanism into ``JobRuntime``."""

    name: str
    resumable: bool
    runner: Callable[[JobContext], Awaitable[MechanismOutcome]]


@dataclass(frozen=True)
class JobHandle:
    """Lightweight handle returned by ``JobRuntime.start`` / ``submit`` / ``submit_workflow``."""

    job_id: str
    mechanism: str
    plane: PlaneMode
    workspace: WorkspaceMode
    run_dir: Path
    state: str


async def _run_subagent_mechanism(ctx: JobContext) -> MechanismOutcome:
    prompt = str(ctx.payload.get("prompt") or "")
    if not prompt:
        raise ValueError("Subagent mechanism requires a non-empty 'prompt'.")
    json_schema = ctx.payload.get("json_schema")
    system_prompt = ctx.payload.get("system_prompt")
    res = await dispatch_one(
        ctx.base_url,
        ctx.workspace_root,
        ctx.preset,
        prompt,
        json_schema=json_schema,
        permission_mode=ctx.permission_mode,
        policy=ctx.worker_policy,
        system_prompt=system_prompt,
        role=ctx.role,
        operator=str(ctx.payload.get("operator") or ctx.role or "subagent"),
        allowed_roots=ctx.allowed_roots,
        profile_registry=ctx.profile_registry,
        client=ctx.client,
        trajectory_writer=ctx.trajectory_writer,
        api_key=ctx.api_key,
        hooks=ctx.hooks,
        initial_messages=ctx.initial_messages,
    )
    return MechanismOutcome(
        status=res.status,
        result=res.result,
        text=res.text,
        messages=res.messages,
        summary=res.summary.to_dict(),
        elapsed_s=res.elapsed_s,
        extra={
            "finish_unwrapped": res.finish_unwrapped,
            "loop_detected": res.loop_detected,
            "preset": res.preset,
            "role": res.role,
        },
    )


async def _run_workflow_mechanism(ctx: JobContext) -> MechanismOutcome:
    script = ctx.payload.get("script")
    script_path = ctx.payload.get("script_path")
    wf_args = ctx.payload.get("args")
    model_map = ctx.payload.get("model_map")
    res = await run_workflow(
        base_url=ctx.base_url,
        target_root=ctx.workspace_root,
        default_preset=ctx.preset,
        script=script,
        script_path=script_path,
        args=wf_args,
        permission_mode=ctx.permission_mode,
        policy=ctx.worker_policy,
        allowed_roots=ctx.allowed_roots,
        model_map=model_map,
        profile_registry=ctx.profile_registry,
        client=ctx.client,
        trajectory_writer=ctx.trajectory_writer,
        api_key=ctx.api_key,
        hooks=ctx.hooks,
    )
    return MechanismOutcome(
        status=res.status,
        result=res.value,
        text=res.output,
        summary=res.summary,
        elapsed_s=res.elapsed_s,
        extra={
            "output": res.output,
            "logs": res.logs,
            "workers": [w.to_dict() for w in res.workers],
            "trajectory_path": res.trajectory_path,
        },
    )


class JobRuntime:
    """Generic, mechanism-agnostic Execution Plane runtime."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        shell_mode: ShellMode | None = None,
        compress_requests: bool | None = None,
        api_key: str | None = None,
        profiles_dir: str | Path | None = None,
        ssh_target: str | None = None,
        remote_run_root: str = "/tmp/colab_worker_jobs",
        remote_python: str = "python3",
        remote_base_url: str | None = None,
        remote_runner: RemoteJobRunner | None = None,
        remote_runner_factory: Callable[[str, str, str], RemoteJobRunner] | None = None,
        default_run_root_path: str | Path | None = None,
        client: InferenceClient | None = None,
        worker_policy: WorkerPolicy | None = None,
        load_project_instructions: bool | None = None,
    ) -> None:
        self.base_url = base_url
        self.shell_mode: ShellMode | None = shell_mode
        self._explicit_compress_requests: bool | None = (
            None if compress_requests is None else bool(compress_requests)
        )
        self.api_key = api_key
        self.profiles_dir = Path(profiles_dir) if profiles_dir is not None else None
        self.ssh_target = ssh_target.strip() if isinstance(ssh_target, str) and ssh_target.strip() else None
        self.remote_run_root = remote_run_root.rstrip("/") or "/"
        cleaned_py = remote_python.strip() if isinstance(remote_python, str) else ""
        if not cleaned_py:
            raise ValueError(f"remote_python must be a non-empty string, got {remote_python!r}.")
        self.remote_python = cleaned_py
        self.remote_base_url = remote_base_url
        self.remote_runner = remote_runner
        self._remote_runner_factory = remote_runner_factory
        self._ssh_transports: dict[str, SshRemoteTransport] = {}
        self._default_run_root = Path(default_run_root_path) if default_run_root_path is not None else None
        self._injected_client = client
        self._explicit_worker_policy: WorkerPolicy | None = worker_policy
        self._base_worker_policy: WorkerPolicy = worker_policy or WorkerPolicy()
        self._explicit_load_project_instructions: bool | None = (
            None if load_project_instructions is None else bool(load_project_instructions)
        )

        self._mechanisms: dict[str, MechanismSpec] = {}

        self.register_mechanism(
            MechanismSpec(name="subagent", resumable=True, runner=_run_subagent_mechanism)
        )
        self.register_mechanism(
            MechanismSpec(name="workflow", resumable=False, runner=_run_workflow_mechanism)
        )

    def _remote_root_from_meta(self, meta: Mapping[str, Any] | None) -> str:
        if meta is not None:
            raw_jdir = meta.get("remote_job_dir")
            if isinstance(raw_jdir, str) and raw_jdir.strip():
                parent = posixpath.dirname(raw_jdir.strip().rstrip("/"))
                if parent:
                    return parent.rstrip("/") or "/"
        return self.remote_run_root

    def _remote_python_from_meta(
        self,
        meta: Mapping[str, Any] | None,
        *,
        explicit: str | None = None,
    ) -> str:
        for candidate in (
            explicit,
            meta.get("remote_python") if meta is not None else None,
            self.remote_python,
            "python3",
        ):
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip()
        return "python3"

    def _get_remote_runner(
        self,
        *,
        ssh_target: str | None = None,
        remote_run_root: str | None = None,
        remote_python: str | None = None,
    ) -> RemoteJobRunner:
        target = ssh_target.strip() if isinstance(ssh_target, str) and ssh_target.strip() else self.ssh_target
        root = (remote_run_root.rstrip("/") or "/") if remote_run_root is not None else self.remote_run_root
        py = self._remote_python_from_meta(None, explicit=remote_python)

        if target is None:
            if self.remote_runner is not None:
                return self.remote_runner
            raise ValueError("Remote plane requires ssh_target or remote_runner.")
        if self._remote_runner_factory is not None:
            return self._remote_runner_factory(target, root, py)
        if self.remote_runner is not None and (
            ssh_target is None or self.ssh_target is None or target == self.ssh_target
        ):
            return self.remote_runner
        transport = self._ssh_transports.get(target)
        if transport is None:
            transport = SshRemoteTransport(target)
            self._ssh_transports[target] = transport
        return RemoteJobRunner(transport, remote_run_root=root, remote_python=py)

    def active_local_counts_by_base_url(self) -> dict[str, int]:
        """Return live in-process local job counts keyed by normalized backend origin."""
        counts: dict[str, int] = {}
        for key in list(_ACTIVE_LOCAL_JOBS):
            entry = self._get_active_local_entry(Path(key))
            if entry is None or not entry.origin:
                continue
            counts[entry.origin] = counts.get(entry.origin, 0) + 1
        return counts

    def register_mechanism(self, spec: MechanismSpec, *, replace: bool = False) -> None:
        if not spec.name:
            raise ValueError("MechanismSpec.name must be non-empty.")
        if not replace and spec.name in self._mechanisms:
            raise ValueError(f"Mechanism already registered: {spec.name!r}.")
        self._mechanisms[spec.name] = spec

    def _get_mechanism(self, name: str) -> MechanismSpec:
        spec = self._mechanisms.get(name)
        if spec is None:
            available = ", ".join(sorted(self._mechanisms)) or "<none>"
            raise ValueError(f"Unknown mechanism {name!r}. Registered: {available}")
        return spec

    def _resolve_run_root(self, run_root: str | Path | None) -> Path:
        if run_root is not None:
            return Path(run_root)
        if self._default_run_root is not None:
            return self._default_run_root
        return default_run_root()

    def _resolve_job_dir(self, job_id: str, run_root: str | Path | None) -> Path:
        return self._resolve_run_root(run_root) / validate_job_id(job_id)

    def _get_active_local_entry(self, job_dir: Path) -> _LocalJobEntry | None:
        """Return live in-process job entry, reaping closed-loop zombies and finished tasks."""
        key = _job_key(job_dir)
        entry = _ACTIVE_LOCAL_JOBS.get(key)
        if entry is None:
            return None
        if entry.loop.is_closed():
            try:
                entry.tracker.kill_all()
            except Exception:
                pass
            cur = _ACTIVE_LOCAL_JOBS.get(key)
            if cur is entry:
                _ACTIVE_LOCAL_JOBS.pop(key, None)
            try:
                fresh = self._load_meta(job_dir)
            except (FileNotFoundError, OSError, json.JSONDecodeError, ValueError):
                return None
            if fresh.get("state") not in _TERMINAL_STATES:
                self._commit_terminal_if_current(
                    job_dir,
                    expected_attempt_id=fresh.get("attempt_id"),
                    terminal_state="interrupted",
                    error_kind="interrupted",
                    error_message="Local event loop closed before job finished.",
                )
            return None
        if entry.task.done():
            cur = _ACTIVE_LOCAL_JOBS.get(key)
            if cur is entry:
                _ACTIVE_LOCAL_JOBS.pop(key, None)
            return None
        return entry

    def has_active_task(self, job_id: str, run_root: str | Path | None = None) -> bool:
        return self._get_active_local_entry(self._resolve_job_dir(job_id, run_root)) is not None

    def _resolve_compress_requests(self, meta: Mapping[str, Any] | None = None) -> bool:
        if self._explicit_compress_requests is not None:
            return self._explicit_compress_requests
        if meta is not None and isinstance(meta.get("compress_requests"), bool):
            return meta["compress_requests"]
        if self._base_worker_policy.client_config is not None:
            return bool(self._base_worker_policy.client_config.compress_requests)
        return parse_bool_env("COLAB_WORKER_COMPRESS_REQUESTS", default=False)

    def _resolve_load_project_instructions(self, meta: Mapping[str, Any] | None = None) -> bool:
        if self._explicit_load_project_instructions is not None:
            return self._explicit_load_project_instructions
        if meta is not None and isinstance(meta.get("load_project_instructions"), bool):
            return meta["load_project_instructions"]
        return True

    def _build_meta(
        self,
        *,
        job_id: str,
        spec: MechanismSpec,
        plane: PlaneMode,
        workspace: WorkspaceMode,
        permission_mode: PermissionMode,
        preset: str,
        role: str,
        target_root: Path,
        workspace_root: Path,
        allowed_roots: list[str],
        payload: Mapping[str, Any],
        repo_top: Path | None = None,
        base_commit: str | None = None,
        pid: int | None = None,
        current_turn: int = 0,
        tokens: Mapping[str, int] | None = None,
        resume_count: int = 0,
        remote_job_dir: str | None = None,
        compress_requests: bool | None = None,
        load_project_instructions: bool | None = None,
        worker_policy: Mapping[str, Any] | None = None,
        attempt_id: str | None = None,
        service_tag: str | None = None,
        base_url: str | None = None,
        remote_ssh_target: str | None = None,
        remote_python: str | None = None,
    ) -> dict[str, Any]:
        now = _now_iso()
        resolved_compress = (
            self._resolve_compress_requests()
            if compress_requests is None
            else bool(compress_requests)
        )
        resolved_lpi = (
            self._resolve_load_project_instructions()
            if load_project_instructions is None
            else bool(load_project_instructions)
        )
        resolved_wp = (
            dict(worker_policy)
            if worker_policy is not None
            else self._base_worker_policy.to_remote_dict()
        )
        tok_dict = _normalize_tokens(tokens)
        return {
            "job_id": job_id,
            "attempt_id": attempt_id or _new_attempt_id(),
            "mechanism": spec.name,
            "resumable": spec.resumable,
            "plane": plane,
            "workspace": workspace,
            "permission_mode": permission_mode,
            "preset": preset,
            "role": role,
            "target_root": str(target_root),
            "workspace_root": str(workspace_root),
            "repo_top": str(repo_top) if repo_top is not None else None,
            "base_commit": base_commit,
            "allowed_roots": allowed_roots,
            "pid": pid,
            "state": "running",
            "current_turn": current_turn,
            "active_tool": None,
            "tokens": tok_dict,
            "resume_count": resume_count,
            "created_at": now,
            "updated_at": now,
            "error": None,
            "service_tag": service_tag,
            "base_url": _strip_url_userinfo(base_url),
            "remote_ssh_target": remote_ssh_target,
            "remote_python": remote_python,
            "remote_job_dir": remote_job_dir,
            "patch_path": None,
            "changed_files": [],
            "compress_requests": resolved_compress,
            "load_project_instructions": resolved_lpi,
            "worker_policy": resolved_wp,
            "payload": dict(payload),
        }

    def _build_remote_spec(
        self,
        meta: Mapping[str, Any],
        *,
        resume_count: int = 0,
        base_turn_offset: int | None = None,
        base_tokens_offset: Mapping[str, int] | None = None,
        initial_messages_file: str | None = None,
    ) -> dict[str, Any]:
        # Remote loopback defaults: never leak client base_url, api_key, or compress_requests=True.
        effective_remote_base = self.remote_base_url or _DEFAULT_REMOTE_BASE_URL
        effective_remote_key = (
            resolve_effective_api_key(
                api_key=self.api_key,
                policy=self._base_worker_policy,
            )
            if self.remote_base_url is not None
            else None
        )
        spec: dict[str, Any] = {
            "job_id": meta["job_id"],
            "attempt_id": meta.get("attempt_id"),
            "mechanism": meta["mechanism"],
            "preset": meta["preset"],
            "permission_mode": meta["permission_mode"],
            "role": meta["role"],
            "base_url": effective_remote_base,
            "api_key": effective_remote_key,
            "payload": dict(meta.get("payload") or {}),
            "shell_mode": self.shell_mode,
            "compress_requests": False,
            "load_project_instructions": (
                meta["load_project_instructions"]
                if isinstance(meta.get("load_project_instructions"), bool)
                else True
            ),
            "resume_count": resume_count,
        }
        wp_raw = meta.get("worker_policy")
        if wp_raw:
            wp_clean = WorkerPolicy.from_remote_dict(wp_raw).to_remote_dict()
            cc = wp_clean.get("client_config")
            if isinstance(cc, dict) and cc.get("compress_requests"):
                cc = {k: v for k, v in cc.items() if k != "compress_requests"}
                if cc:
                    wp_clean["client_config"] = cc
                else:
                    wp_clean.pop("client_config", None)
            if wp_clean:
                spec["worker_policy"] = wp_clean
        if base_turn_offset is not None:
            spec["base_turn_offset"] = base_turn_offset
        if base_tokens_offset is not None:
            spec["base_tokens_offset"] = dict(base_tokens_offset)
        if initial_messages_file is not None:
            spec["initial_messages_file"] = initial_messages_file
        return spec

    @staticmethod
    def _build_result_payload(
        meta: Mapping[str, Any],
        *,
        status: str,
        result: Any = None,
        text: str = "",
        summary: Mapping[str, Any] | None = None,
        elapsed_s: float = 0.0,
        error_kind: str | None = None,
        error_message: str | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        tokens_copy = _normalize_tokens(meta.get("tokens"))
        payload: dict[str, Any] = {
            "job_id": meta["job_id"],
            "attempt_id": meta.get("attempt_id"),
            "mechanism": meta["mechanism"],
            "plane": meta["plane"],
            "workspace": meta.get("workspace", "inherit"),
            "status": status,
            "result": result,
            "text": text,
            "summary": dict(summary) if summary is not None else {},
            "elapsed_s": elapsed_s,
            "error_kind": error_kind,
            "error_message": error_message,
            "current_turn": int(meta.get("current_turn") or 0),
            "tokens": tokens_copy,
            "patch_path": meta.get("patch_path"),
            "changed_files": list(meta.get("changed_files") or []),
            "base_commit": meta.get("base_commit"),
            "resume_count": int(meta.get("resume_count") or 0),
        }
        if extra:
            payload.update(extra)
        return payload

    def _commit_terminal_if_current(
        self,
        job_dir: Path,
        *,
        expected_attempt_id: str | None,
        terminal_state: str,
        error_kind: str | None = None,
        error_message: str | None = None,
        result_payload: Mapping[str, Any] | None = None,
        extra_meta: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Read fresh ``meta.json`` and commit terminal state iff ``attempt_id`` still matches."""
        try:
            fresh = self._load_meta(job_dir)
        except (FileNotFoundError, OSError, json.JSONDecodeError, ValueError):
            return None
        if expected_attempt_id is not None and fresh.get("attempt_id") != expected_attempt_id:
            return fresh
        if fresh.get("state") in _TERMINAL_STATES:
            return fresh
        if result_payload is None:
            rstate, existing = _read_valid_result(job_dir / "result.json", fresh.get("attempt_id"))
            if (
                rstate == "valid"
                and existing is not None
                and existing.get("status") in _TERMINAL_STATES
            ):
                _apply_result_to_meta(fresh, existing)
                fresh["updated_at"] = _now_iso()
                _atomic_write_json(job_dir / "meta.json", fresh)
                return fresh
        fresh["state"] = terminal_state
        fresh["active_tool"] = None
        if error_message is not None or terminal_state == "ok":
            fresh["error"] = error_message
        if extra_meta:
            fresh.update(extra_meta)
        fresh["updated_at"] = _now_iso()
        payload_to_write: Mapping[str, Any] | None = result_payload
        if payload_to_write is None and error_kind is not None:
            payload_to_write = self._build_result_payload(
                fresh,
                status=terminal_state,
                error_kind=error_kind,
                error_message=error_message,
            )
        if payload_to_write is not None:
            try:
                _atomic_write_json(job_dir / "result.json", dict(payload_to_write))
            except (ValueError, TypeError, RecursionError) as exc:
                err_msg = f"Result payload is not valid RFC-8259 JSON: {exc}"
                fresh["state"] = "error"
                fresh["error"] = err_msg
                fallback_payload = self._build_result_payload(
                    fresh,
                    status="error",
                    result=None,
                    error_kind="result_serialization_error",
                    error_message=err_msg,
                )
                _atomic_write_json(job_dir / "result.json", fallback_payload)
        _atomic_write_json(job_dir / "meta.json", fresh)
        return fresh

    def _commit_and_spawn_local(
        self,
        job_dir: Path,
        meta: dict[str, Any],
        prepared: _PreparedLocalRuntime,
        *,
        unlink_stale_result: bool = False,
    ) -> None:
        job_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(job_dir / "meta.json", meta)
        try:
            if unlink_stale_result:
                try:
                    (job_dir / "result.json").unlink(missing_ok=True)
                except OSError:
                    pass
            self._spawn_local_task(prepared)
        except BaseException as exc:
            self._commit_terminal_if_current(
                job_dir,
                expected_attempt_id=meta.get("attempt_id"),
                terminal_state="error",
                error_kind="spawn_error",
                error_message=f"{type(exc).__name__}: {exc}",
            )
            raise

    async def _commit_remote_launch(
        self,
        runner: RemoteJobRunner,
        job_dir: Path,
        meta: dict[str, Any],
        *,
        unlink_stale_result: bool = False,
    ) -> None:
        """Persist remote launch/resume ``meta.json``, rolling back remotely on local ``OSError``."""
        job_id = str(meta["job_id"])
        try:
            meta["updated_at"] = _now_iso()
            _atomic_write_json(job_dir / "meta.json", meta)
        except BaseException:
            try:
                await runner.cancel_job(job_id)
            except Exception:
                pass
            raise
        if unlink_stale_result:
            try:
                (job_dir / "result.json").unlink(missing_ok=True)
            except OSError:
                pass

    async def _probe_remote(self, runner: RemoteJobRunner, attr: str, *args: Any) -> str:
        fn = getattr(runner, attr, None)
        if fn is None:
            return "UNKNOWN"
        try:
            return str(await fn(*args))
        except Exception:
            return "UNKNOWN"

    def _sync_remote_meta_from_result(
        self,
        job_dir: Path,
        meta: dict[str, Any],
        result_data: dict[str, Any],
    ) -> dict[str, Any]:
        expected_attempt = meta.get("attempt_id")
        if expected_attempt is not None and result_data.get("attempt_id") != expected_attempt:
            raise RuntimeError(
                _stale_result_error(
                    meta.get("job_id"),
                    expected_attempt,
                    result_data.get("attempt_id"),
                )
            )
        if result_data.get("patch_path") is None:
            patch_file = job_dir / "artifacts" / "remote.patch"
            if patch_file.is_file() or os.path.islink(patch_file):
                try:
                    patch_file.unlink()
                except OSError:
                    pass
        _apply_result_to_meta(meta, result_data)
        meta["updated_at"] = _now_iso()
        _atomic_write_json(job_dir / "meta.json", meta)
        return meta

    def _load_meta(self, job_dir: Path) -> dict[str, Any]:
        meta_path = job_dir / "meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Job metadata not found: {meta_path}")
        return json.loads(meta_path.read_text(encoding="utf-8"))

    async def start(
        self,
        mechanism: str,
        *,
        payload: Mapping[str, Any],
        preset: str,
        target_root: str | Path,
        permission_mode: PermissionMode = "read_only",
        workspace: WorkspaceMode = "inherit",
        run_root: str | Path | None = None,
        plane: PlaneMode = "local",
        role: str = "worker",
        allowed_roots: Sequence[str | Path] | None = None,
        base_url: str | None = None,
        ssh_target: str | None = None,
        service_tag: str | None = None,
        remote_python: str | None = None,
    ) -> JobHandle:
        """Start any registered mechanism asynchronously in ``local`` or ``remote`` plane."""
        spec = self._get_mechanism(mechanism)
        if permission_mode not in ALL_PERMISSION_MODES:
            raise ValueError(
                f"Invalid permission_mode {permission_mode!r}; expected one of {sorted(ALL_PERMISSION_MODES)}."
            )
        if workspace not in ("inherit", "worktree"):
            raise ValueError(f"Invalid workspace {workspace!r}; expected 'inherit' or 'worktree'.")
        if plane not in ("local", "remote"):
            raise ValueError(f"Invalid plane {plane!r}; expected 'local' or 'remote'.")
        if plane == "remote" and workspace == "worktree":
            raise ValueError(
                "plane='remote' does not support workspace='worktree'; use workspace='inherit'."
            )

        effective_base_url: str | None = None
        effective_ssh_target: str | None = None
        effective_remote_python: str | None = None
        runner: RemoteJobRunner | None = None

        if plane == "remote":
            effective_ssh_target = (
                ssh_target.strip()
                if isinstance(ssh_target, str) and ssh_target.strip()
                else self.ssh_target
            )
            effective_remote_python = self._remote_python_from_meta(None, explicit=remote_python)
            runner = self._get_remote_runner(
                ssh_target=effective_ssh_target,
                remote_run_root=self.remote_run_root,
                remote_python=effective_remote_python,
            )
        else:
            raw_base = base_url if base_url is not None else self.base_url
            if not isinstance(raw_base, str) or not raw_base.strip():
                raise ValueError("Local plane requires base_url.")
            effective_base_url = raw_base.strip()

        root_path = self._resolve_run_root(run_root)
        job_id = uuid.uuid4().hex[:12]
        job_dir = root_path / job_id

        target_path = Path(target_root).resolve()
        effective_payload = dict(payload)
        if plane == "remote":
            target_real = os.path.realpath(str(target_path))
            for extra in allowed_roots or ():
                extra_real = os.path.realpath(str(extra))
                if not is_within_root(extra_real, target_real):
                    raise ValueError(
                        f"Remote plane does not support allowed_root outside target_root: "
                        f"{extra!r} (target_root={str(target_path)!r})."
                    )
            if mechanism == "workflow":
                has_script = effective_payload.get("script") is not None
                has_script_path = effective_payload.get("script_path") is not None
                if has_script and has_script_path:
                    raise ValueError("Specify exactly one of 'script' or 'script_path'.")
                if not has_script and has_script_path:
                    effective_payload["script"] = Path(
                        str(effective_payload["script_path"])
                    ).read_text(encoding="utf-8")
                    effective_payload["script_path"] = None
        repo_top: Path | None = None
        base_commit: str | None = None
        workspace_root = target_path
        wt_dir: Path | None = None
        wt_created = False

        try:
            if plane == "local" and workspace == "worktree":
                wt_dir = job_dir / "worktree"

                def _setup_worktree() -> tuple[Path, str, Path, bool]:
                    top_proc = run_git_text(target_path, ["rev-parse", "--show-toplevel"])
                    if top_proc.returncode != 0 or not top_proc.stdout.strip():
                        raise ValueError(
                            f"workspace='worktree' requires a git repository, but {target_path} is not inside one."
                        )
                    r_top = Path(top_proc.stdout.strip()).resolve()
                    head_proc = run_git_text(r_top, ["rev-parse", "HEAD"])
                    if head_proc.returncode != 0 or not head_proc.stdout.strip():
                        raise ValueError(
                            f"Failed to resolve HEAD commit in {r_top}: {head_proc.stderr.strip()}"
                        )
                    b_commit = head_proc.stdout.strip()
                    existed = wt_dir.exists()
                    ws_root = _create_worktree(r_top, target_path, wt_dir, b_commit)
                    return r_top, b_commit, ws_root, not existed

                repo_top, base_commit, workspace_root, wt_created = await asyncio.to_thread(
                    _setup_worktree
                )
                effective_allowed = _filter_main_repo_from_allowed_roots(
                    workspace_root, target_path, repo_top, allowed_roots
                )
            else:
                effective_allowed = [str(target_path)]
                seen = {os.path.normcase(os.path.realpath(str(target_path)))}
                for extra in allowed_roots or ():
                    extra_real = os.path.realpath(str(extra))
                    key = os.path.normcase(extra_real)
                    if key not in seen:
                        effective_allowed.append(str(extra))
                        seen.add(key)

            meta = self._build_meta(
                job_id=job_id,
                spec=spec,
                plane=plane,
                workspace=workspace,
                permission_mode=permission_mode,
                preset=preset,
                role=role,
                target_root=target_path,
                workspace_root=workspace_root,
                allowed_roots=effective_allowed,
                payload=effective_payload,
                repo_top=repo_top,
                base_commit=base_commit,
                pid=os.getpid() if plane == "local" else None,
                service_tag=service_tag,
                base_url=None if plane == "remote" else effective_base_url,
                remote_ssh_target=effective_ssh_target if plane == "remote" else None,
                remote_python=effective_remote_python if plane == "remote" else None,
            )

            if plane == "remote":
                assert runner is not None
                job_dir_existed = job_dir.exists()
                job_dir.mkdir(parents=True, exist_ok=True)
                try:
                    remote_spec = self._build_remote_spec(meta, resume_count=0)
                    try:
                        remote_jdir = await runner.launch_job(
                            job_id=job_id,
                            job_spec=remote_spec,
                            target_root=target_path,
                            upload_snapshot=True,
                        )
                    except asyncio.CancelledError:
                        try:
                            await asyncio.wait_for(
                                runner.cancel_job(job_id),
                                timeout=5.0,
                            )
                        except Exception:
                            pass
                        raise
                    meta["remote_job_dir"] = remote_jdir
                    await self._commit_remote_launch(runner, job_dir, meta, unlink_stale_result=False)
                except BaseException:
                    if not job_dir_existed:
                        try:
                            job_dir.rmdir()
                        except OSError:
                            pass
                    raise
                return JobHandle(
                    job_id=job_id,
                    mechanism=spec.name,
                    plane=plane,
                    workspace=workspace,
                    run_dir=job_dir,
                    state="running",
                )

            assert effective_base_url is not None
            prepared = self._prepare_local_runtime(
                spec=spec,
                job_id=job_id,
                job_dir=job_dir,
                meta=meta,
                initial_messages=None,
                base_turn_offset=0,
                base_tokens_offset=_normalize_tokens(None),
                effective_base_url=effective_base_url,
            )
            self._commit_and_spawn_local(job_dir, meta, prepared, unlink_stale_result=False)
            return JobHandle(
                job_id=job_id,
                mechanism=spec.name,
                plane=plane,
                workspace=workspace,
                run_dir=job_dir,
                state="running",
            )
        except BaseException:
            if wt_created and wt_dir is not None:
                _remove_worktree_force(repo_top, wt_dir)
            raise

    async def submit(
        self,
        prompt: str,
        preset: str,
        target_root: str | Path,
        permission_mode: PermissionMode = "read_only",
        workspace: WorkspaceMode = "inherit",
        run_root: str | Path | None = None,
        *,
        plane: PlaneMode = "local",
        role: str = "worker",
        allowed_roots: Sequence[str | Path] | None = None,
        base_url: str | None = None,
        ssh_target: str | None = None,
        service_tag: str | None = None,
        remote_python: str | None = None,
    ) -> JobHandle:
        """Pure 6+3 single-subagent facade delegating to ``start('subagent', ...)``."""
        return await self.start(
            "subagent",
            payload={"prompt": prompt},
            preset=preset,
            target_root=target_root,
            permission_mode=permission_mode,
            workspace=workspace,
            run_root=run_root,
            plane=plane,
            role=role,
            allowed_roots=allowed_roots,
            base_url=base_url,
            ssh_target=ssh_target,
            service_tag=service_tag,
            remote_python=remote_python,
        )

    async def submit_workflow(
        self,
        script: str | None = None,
        preset: str = "",
        target_root: str | Path = ".",
        permission_mode: PermissionMode = "read_only",
        workspace: WorkspaceMode = "inherit",
        run_root: str | Path | None = None,
        *,
        script_path: str | Path | None = None,
        args: Mapping[str, Any] | None = None,
        model_map: Mapping[str, str] | None = None,
        plane: PlaneMode = "local",
        role: str = "workflow",
        allowed_roots: Sequence[str | Path] | None = None,
        base_url: str | None = None,
        ssh_target: str | None = None,
        service_tag: str | None = None,
        remote_python: str | None = None,
    ) -> JobHandle:
        """Thin workflow facade delegating to ``start('workflow', ...)``."""
        if (script is None) == (script_path is None):
            raise ValueError("Specify exactly one of 'script' or 'script_path'.")
        payload: dict[str, Any] = {
            "script": script,
            "script_path": str(script_path) if script_path is not None else None,
            "args": dict(args) if args is not None else None,
            "model_map": dict(model_map) if model_map is not None else None,
        }
        return await self.start(
            "workflow",
            payload=payload,
            preset=preset,
            target_root=target_root,
            permission_mode=permission_mode,
            workspace=workspace,
            run_root=run_root,
            plane=plane,
            role=role,
            allowed_roots=allowed_roots,
            base_url=base_url,
            ssh_target=ssh_target,
            service_tag=service_tag,
            remote_python=remote_python,
        )

    def _prepare_local_runtime(
        self,
        *,
        spec: MechanismSpec,
        job_id: str,
        job_dir: Path,
        meta: dict[str, Any],
        initial_messages: Sequence[dict[str, Any]] | None,
        base_turn_offset: int,
        base_tokens_offset: dict[str, int],
        effective_base_url: str,
    ) -> _PreparedLocalRuntime:
        """Prepare in-memory runtime state before mutating disk or spawning tasks."""
        tracker = ProcessTracker()
        active_key = _job_key(job_dir)
        meta_wp_raw = meta.get("worker_policy")
        meta_wp = WorkerPolicy.from_remote_dict(meta_wp_raw) if meta_wp_raw else WorkerPolicy()
        resolved_compress = (
            meta["compress_requests"]
            if isinstance(meta.get("compress_requests"), bool)
            else False
        )
        resolved_lpi = (
            meta["load_project_instructions"]
            if isinstance(meta.get("load_project_instructions"), bool)
            else True
        )
        base_cfg = meta_wp.client_config or ClientConfig(base_url=effective_base_url)
        worker_policy = dataclasses.replace(
            meta_wp,
            client_config=dataclasses.replace(
                base_cfg,
                base_url=effective_base_url,
                compress_requests=resolved_compress,
            ),
        )
        origin = normalize_backend_origin(effective_base_url)
        effective_api_key = resolve_effective_api_key(
            api_key=self.api_key,
            policy=self._base_worker_policy,
        )
        profile_registry = (
            ProfileRegistry(profiles_dir=self.profiles_dir)
            if self.profiles_dir is not None
            else None
        )
        is_multi_agent = spec.name == "workflow"
        run_prompt_tok = 0
        run_comp_tok = 0
        run_reas_tok = 0
        latest_messages: list[dict[str, Any]] = []
        last_summary: Any = None

        def _on_summary(ws: Any) -> None:
            nonlocal last_summary
            last_summary = ws

        def _get_last_summary() -> Any:
            return last_summary

        def _on_event(event: dict[str, Any]) -> None:
            nonlocal run_prompt_tok, run_comp_tok, run_reas_tok
            etype = event.get("event")
            if (
                not is_multi_agent
                and etype != "compaction"
                and "messages" in event
                and isinstance(event["messages"], list)
                and event["messages"]
            ):
                latest_messages[:] = event["messages"]
                _persist_messages(job_dir, latest_messages, create_if_missing=False, suppress_oserror=False)
            dirty = False
            if etype == "tool_start":
                meta["active_tool"] = event.get("tool")
                dirty = True
            elif etype in ("turn", "compaction"):
                run_prompt_tok += int(event.get("prompt_tokens") or 0)
                run_comp_tok += int(event.get("completion_tokens") or 0)
                run_reas_tok += int(event.get("reasoning_tokens") or 0)
                if etype == "turn":
                    if not is_multi_agent:
                        meta["current_turn"] = base_turn_offset + int(event.get("turn") or 0)
                    meta["active_tool"] = None
                meta["tokens"] = {
                    "prompt_tokens": int(base_tokens_offset.get("prompt_tokens", 0)) + run_prompt_tok,
                    "completion_tokens": int(base_tokens_offset.get("completion_tokens", 0)) + run_comp_tok,
                    "reasoning_tokens": int(base_tokens_offset.get("reasoning_tokens", 0)) + run_reas_tok,
                }
                dirty = True
            elif etype == "worker_end":
                meta["active_tool"] = None
                dirty = True
            if dirty:
                meta["updated_at"] = _now_iso()
                _atomic_write_json(job_dir / "meta.json", meta)

        hooks = RuntimeHooks(
            shell_mode=self.shell_mode,
            on_event=_on_event,
            on_summary=(None if is_multi_agent else _on_summary),
            process_tracker=tracker,
            load_project_instructions=resolved_lpi,
        )

        ctx = JobContext(
            job_id=job_id,
            run_dir=job_dir,
            base_url=effective_base_url,
            workspace_root=Path(meta["workspace_root"]),
            target_root=Path(meta["target_root"]),
            allowed_roots=list(meta["allowed_roots"]),
            permission_mode=meta["permission_mode"],
            preset=meta["preset"],
            role=meta["role"],
            plane=meta["plane"],
            api_key=effective_api_key,
            profile_registry=profile_registry,
            trajectory_writer=None,
            hooks=hooks,
            payload=meta["payload"],
            worker_policy=worker_policy,
            client=self._injected_client,
            initial_messages=initial_messages,
            resume_count=int(meta.get("resume_count") or 0),
        )
        return _PreparedLocalRuntime(
            spec=spec,
            job_dir=job_dir,
            meta=meta,
            active_key=active_key,
            tracker=tracker,
            worker_policy=worker_policy,
            ctx=ctx,
            base_turn_offset=base_turn_offset,
            is_multi_agent=is_multi_agent,
            latest_messages=latest_messages,
            get_last_summary=_get_last_summary,
            origin=origin,
        )

    def _spawn_local_task(self, prepared: _PreparedLocalRuntime) -> None:
        spec = prepared.spec
        job_dir = prepared.job_dir
        meta = prepared.meta
        active_key = prepared.active_key
        tracker = prepared.tracker
        worker_policy = prepared.worker_policy
        ctx = prepared.ctx
        base_turn_offset = prepared.base_turn_offset
        is_multi_agent = prepared.is_multi_agent
        latest_messages = prepared.latest_messages
        get_last_summary = prepared.get_last_summary
        attempt_id = meta.get("attempt_id")
        loop = asyncio.get_running_loop()

        started = False
        committed = False
        traj_writer: TrajectoryWriter | None = None
        result_payload: dict[str, Any] | None = None

        def _commit_local_teardown(
            *,
            reason_state: str | None = None,
            reason_error_kind: str | None = None,
            reason_error: str | None = None,
        ) -> None:
            nonlocal committed, result_payload
            if committed:
                return
            committed = True
            try:
                # Strict teardown order for Windows lock safety: kill children & close trajectory
                # BEFORE diffing or removing git worktree.
                try:
                    tracker.kill_all()
                except Exception:
                    pass
                if traj_writer is not None:
                    try:
                        traj_writer.close()
                    except Exception:
                        pass

                if reason_state is not None and meta.get("state") not in _TERMINAL_STATES:
                    meta["state"] = reason_state
                    meta["error"] = reason_error
                    last_sum = get_last_summary()
                    result_payload = self._build_result_payload(
                        meta,
                        status=reason_state,
                        summary=last_sum.to_dict() if last_sum is not None else None,
                        error_kind=reason_error_kind or reason_state,
                        error_message=reason_error,
                    )

                if (
                    meta["workspace"] == "worktree"
                    and meta.get("repo_top")
                    and meta.get("base_commit")
                ):
                    wt_dir = job_dir / "worktree"
                    try:
                        _, patch_rel, changed = _finalize_worktree(
                            Path(meta["repo_top"]),
                            wt_dir,
                            str(meta["base_commit"]),
                            job_dir,
                        )
                        meta["patch_path"] = patch_rel
                        meta["changed_files"] = changed
                        if result_payload is not None:
                            result_payload["patch_path"] = patch_rel
                            result_payload["changed_files"] = changed
                    except Exception as wt_exc:
                        wt_err = f"Worktree finalization failed: {type(wt_exc).__name__}: {wt_exc}"
                        if meta.get("state") == "ok":
                            meta["state"] = "error"
                            meta["error"] = wt_err
                            if result_payload is not None:
                                result_payload["status"] = "error"
                                result_payload["error_kind"] = "worktree_finalize_error"
                                result_payload["error_message"] = wt_err
                        else:
                            meta["worktree_error"] = wt_err
                            if result_payload is not None:
                                result_payload["worktree_error"] = wt_err

                extra_meta: dict[str, Any] = {
                    "current_turn": meta.get("current_turn"),
                    "tokens": _normalize_tokens(meta.get("tokens")),
                    "patch_path": meta.get("patch_path"),
                    "changed_files": list(meta.get("changed_files") or []),
                    "error": meta.get("error"),
                }
                if "worktree_error" in meta:
                    extra_meta["worktree_error"] = meta["worktree_error"]

                terminal_state = str(meta.get("state") or "error")
                # Atomic commit barrier inside _commit_terminal_if_current writes result.json BEFORE meta.json.
                self._commit_terminal_if_current(
                    job_dir,
                    expected_attempt_id=attempt_id,
                    terminal_state=terminal_state,
                    error_message=meta.get("error"),
                    result_payload=result_payload,
                    extra_meta=extra_meta,
                )
            finally:
                cur = _ACTIVE_LOCAL_JOBS.get(active_key)
                if cur is not None and cur.tracker is tracker:
                    _ACTIVE_LOCAL_JOBS.pop(active_key, None)

        async def _runner() -> None:
            nonlocal started, traj_writer, result_payload
            started = True
            final_messages: Any = latest_messages
            try:
                traj_writer = TrajectoryWriter(
                    job_dir / "trajectory.jsonl",
                    flush_each_turn=worker_policy.trajectory_flush_each_turn,
                )
                ctx.trajectory_writer = _CumulativeTrajectoryProxy(
                    traj_writer,
                    turn_offset=base_turn_offset,
                    resume_count=int(meta.get("resume_count") or 0),
                )
                outcome = await spec.runner(ctx)
                meta["state"] = outcome.status
                meta["error"] = outcome.error_message
                result_payload = self._build_result_payload(
                    meta,
                    status=outcome.status,
                    result=outcome.result,
                    text=outcome.text,
                    summary=outcome.summary,
                    elapsed_s=outcome.elapsed_s,
                    error_kind=outcome.error_kind,
                    error_message=outcome.error_message,
                    extra=outcome.extra,
                )
                if not is_multi_agent and outcome.messages:
                    final_messages = outcome.messages
            except asyncio.CancelledError:
                last_sum = get_last_summary()
                meta["state"] = "cancelled"
                meta["error"] = "Job cancelled."
                result_payload = self._build_result_payload(
                    meta,
                    status="cancelled",
                    summary=last_sum.to_dict() if last_sum is not None else None,
                    error_kind="cancelled",
                    error_message="Job cancelled.",
                )
                raise
            except WorkerExecutionError as exc:
                meta["state"] = "error"
                meta["error"] = str(exc)
                result_payload = self._build_result_payload(
                    meta,
                    status="error",
                    summary=exc.summary.to_dict(),
                    error_kind=exc.error_kind,
                    error_message=str(exc),
                    extra={"loop_detected": exc.loop_detected},
                )
                if not is_multi_agent and exc.messages:
                    final_messages = exc.messages
            except WorkflowExecutionError as exc:
                meta["state"] = "error"
                meta["error"] = str(exc)
                result_payload = self._build_result_payload(
                    meta,
                    status="error",
                    text=exc.output,
                    summary=exc.summary,
                    error_kind="workflow_error",
                    error_message=str(exc),
                    extra={
                        "output": exc.output,
                        "logs": exc.logs,
                        "workers": [w.to_dict() for w in exc.workers],
                    },
                )
            except (KeyboardInterrupt, SystemExit) as exc:
                last_sum = get_last_summary()
                meta["state"] = "interrupted"
                meta["error"] = f"Job interrupted: {type(exc).__name__}: {exc}"
                result_payload = self._build_result_payload(
                    meta,
                    status="interrupted",
                    summary=last_sum.to_dict() if last_sum is not None else None,
                    error_kind=type(exc).__name__,
                    error_message=meta["error"],
                )
                raise
            except Exception as exc:
                meta["state"] = "error"
                meta["error"] = f"{type(exc).__name__}: {exc}"
                result_payload = self._build_result_payload(
                    meta,
                    status="error",
                    error_kind=type(exc).__name__,
                    error_message=f"{type(exc).__name__}: {exc}",
                )
            finally:
                _persist_messages(
                    job_dir,
                    final_messages,
                    create_if_missing=True,
                    suppress_oserror=True,
                )
                _commit_local_teardown()

        def _on_done(t: asyncio.Task[None]) -> None:
            if committed:
                return
            if t.cancelled():
                _commit_local_teardown(
                    reason_state="cancelled",
                    reason_error_kind="cancelled",
                    reason_error="Job cancelled." if started else "Job cancelled before start.",
                )
                return
            exc = t.exception()
            if exc is not None:
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    _commit_local_teardown(
                        reason_state="interrupted",
                        reason_error_kind=type(exc).__name__,
                        reason_error=f"Job interrupted: {type(exc).__name__}: {exc}",
                    )
                else:
                    _commit_local_teardown(
                        reason_state="error",
                        reason_error_kind=type(exc).__name__,
                        reason_error=f"{type(exc).__name__}: {exc}",
                    )
                return
            _commit_local_teardown(
                reason_state="error",
                reason_error_kind="unexpected_exit",
                reason_error="Job exited without committing terminal state.",
            )

        task = asyncio.create_task(_runner())
        task.add_done_callback(_on_done)
        _ACTIVE_LOCAL_JOBS[active_key] = _LocalJobEntry(
            task=task,
            tracker=tracker,
            loop=loop,
            attempt_id=str(attempt_id or ""),
            origin=prepared.origin,
            owner_runtime_id=id(self),
        )

    async def run_existing_spec(
        self,
        spec_data: Mapping[str, Any],
        *,
        run_root: str | Path,
    ) -> dict[str, Any]:
        """Execute a pre-specified job directly into ``{run_root}/{job_id}/`` (used by ``_remote-exec``)."""
        job_id = validate_job_id(spec_data["job_id"])
        mechanism = str(spec_data.get("mechanism") or "subagent")
        spec = self._get_mechanism(mechanism)
        if "worker_policy" in spec_data and spec_data["worker_policy"] is not None:
            wp_spec = WorkerPolicy.from_remote_dict(spec_data["worker_policy"]).to_remote_dict()
        else:
            wp_spec = self._base_worker_policy.to_remote_dict()
        if "load_project_instructions" in spec_data:
            lpi_raw = spec_data["load_project_instructions"]
            if not isinstance(lpi_raw, bool):
                raise ValueError(
                    f"Invalid load_project_instructions in spec: expected bool, got {type(lpi_raw).__name__}."
                )
            lpi_spec: bool | None = lpi_raw
        else:
            lpi_spec = None
        permission_mode = spec_data.get("permission_mode", "read_only")
        if permission_mode not in ALL_PERMISSION_MODES:
            raise ValueError(
                f"Invalid permission_mode {permission_mode!r}; expected one of {sorted(ALL_PERMISSION_MODES)}."
            )
        root_path = Path(run_root)
        job_dir = root_path / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        target_path = Path(str(spec_data["target_root"])).resolve()

        initial_messages: Sequence[dict[str, Any]] | None = None
        msg_rel = spec_data.get("initial_messages_file")
        if msg_rel:
            msg_path = job_dir / str(msg_rel)
            if not is_within_root(os.path.realpath(str(msg_path)), os.path.realpath(str(job_dir))):
                raise ValueError(
                    f"initial_messages_file escapes job directory: {msg_rel!r}"
                )
            if msg_path.is_file():
                loaded_messages = json.loads(msg_path.read_text(encoding="utf-8"))
                initial_messages = loaded_messages if loaded_messages else None

        base_turn_offset = int(spec_data.get("base_turn_offset") or 0)
        base_tokens_offset = _normalize_tokens(spec_data.get("base_tokens_offset"))
        resume_count = int(spec_data.get("resume_count") or 0)
        compress_spec = (
            spec_data.get("compress_requests")
            if isinstance(spec_data.get("compress_requests"), bool)
            else None
        )
        attempt_id = (
            str(spec_data["attempt_id"])
            if spec_data.get("attempt_id") is not None
            else _new_attempt_id()
        )

        effective_base_url = str(
            spec_data.get("base_url") or self.base_url or _DEFAULT_REMOTE_BASE_URL
        )
        meta = self._build_meta(
            job_id=job_id,
            spec=spec,
            plane="remote",
            workspace="inherit",
            permission_mode=permission_mode,
            preset=str(spec_data["preset"]),
            role=str(spec_data.get("role") or "worker"),
            target_root=target_path,
            workspace_root=target_path,
            allowed_roots=[str(target_path)],
            payload=spec_data.get("payload") or {},
            base_commit=spec_data.get("base_commit"),
            pid=os.getpid(),
            current_turn=base_turn_offset,
            tokens=base_tokens_offset,
            resume_count=resume_count,
            remote_job_dir=str(job_dir),
            compress_requests=compress_spec,
            load_project_instructions=lpi_spec,
            worker_policy=wp_spec,
            attempt_id=attempt_id,
            base_url=effective_base_url,
        )
        prepared = self._prepare_local_runtime(
            spec=spec,
            job_id=job_id,
            job_dir=job_dir,
            meta=meta,
            initial_messages=initial_messages,
            base_turn_offset=base_turn_offset,
            base_tokens_offset=base_tokens_offset,
            effective_base_url=effective_base_url,
        )
        self._commit_and_spawn_local(job_dir, meta, prepared, unlink_stale_result=False)
        try:
            return await self.wait(job_id, run_root=root_path)
        except asyncio.CancelledError:
            await self.cancel(job_id, run_root=root_path)
            raise

    async def _pull_and_commit_remote_result(
        self,
        runner: RemoteJobRunner,
        job_id: str,
        job_dir: Path,
        expected_attempt_id: str | None,
    ) -> dict[str, Any] | None:
        """Pull remote artifacts into staging and commit terminal state per 4-state contract.

        Returns the committed ``meta`` dict on terminal commit (or stale-attempt skip),
        or ``None`` when download failed transiently without confirming ``MISSING`` archive.
        """
        meta = self._load_meta(job_dir)
        with tempfile.TemporaryDirectory(
            dir=job_dir.parent,
            prefix=f".cw_pull_{job_id}_",
        ) as stage_tmp:
            stage_dir = Path(stage_tmp)
            try:
                await runner.pull_artifacts(job_id, stage_dir)
            except Exception as exc:
                remote_jdir = str(
                    meta.get("remote_job_dir") or runner.remote_job_dir(job_id)
                )
                archive_state = await self._probe_remote(
                    runner,
                    "_remote_path_state",
                    f"{remote_jdir}/artifacts_pull.tar.gz",
                    "-f",
                )
                if archive_state == "MISSING":
                    return self._commit_terminal_if_current(
                        job_dir,
                        expected_attempt_id=expected_attempt_id,
                        terminal_state="error",
                        error_kind="remote_pull_missing",
                        error_message=f"{type(exc).__name__}: {exc}",
                    )
                return None

            rstate, result_data = _read_valid_result(
                stage_dir / "result.json", expected_attempt_id
            )
            fresh = self._load_meta(job_dir)
            if fresh.get("attempt_id") != expected_attempt_id:
                return fresh
            if fresh.get("state") in _TERMINAL_STATES:
                return fresh
            if (
                rstate in ("missing", "corrupt", "stale")
                or result_data is None
                or not isinstance(result_data.get("status"), str)
                or result_data.get("status") not in _TERMINAL_STATES
            ):
                err_kind, err_msg = _describe_invalid_result(
                    job_id, rstate, expected_attempt_id, result_data
                )
                return self._commit_terminal_if_current(
                    job_dir,
                    expected_attempt_id=expected_attempt_id,
                    terminal_state="error",
                    error_kind=err_kind,
                    error_message=err_msg,
                )
            _stage_commit_files(stage_dir, job_dir, include_result=True)
            return self._sync_remote_meta_from_result(
                job_dir, fresh, result_data=result_data
            )

    async def _sync_remote_status(
        self,
        job_id: str,
        job_dir: Path,
        *,
        ssh_target: str | None = None,
    ) -> dict[str, Any]:
        """Internal coalesced remote sync (shares ``_REMOTE_SYNC_INFLIGHT``)."""
        meta = self._load_meta(job_dir)
        if meta.get("state") in _TERMINAL_STATES or meta.get("plane") != "remote":
            return meta

        key = _job_key(job_dir)
        loop = asyncio.get_running_loop()
        existing = _REMOTE_SYNC_INFLIGHT.get(key)
        if existing is not None and not existing.done() and existing.get_loop() is loop:
            return await asyncio.shield(existing)

        async def _do_sync() -> dict[str, Any]:
            try:
                cur_meta = self._load_meta(job_dir)
                if cur_meta.get("state") in _TERMINAL_STATES or cur_meta.get("plane") != "remote":
                    return cur_meta
                target = ssh_target or cur_meta.get("remote_ssh_target") or self.ssh_target
                runner = self._get_remote_runner(
                    ssh_target=target,
                    remote_run_root=self._remote_root_from_meta(cur_meta),
                    remote_python=self._remote_python_from_meta(cur_meta),
                )
                rstate = await self._probe_remote(runner, "liveness", job_id)
                if rstate != "DEAD":
                    return self._load_meta(job_dir)
                committed = await self._pull_and_commit_remote_result(
                    runner, job_id, job_dir, cur_meta.get("attempt_id")
                )
                return committed if committed is not None else self._load_meta(job_dir)
            finally:
                if _REMOTE_SYNC_INFLIGHT.get(key) is task:
                    _REMOTE_SYNC_INFLIGHT.pop(key, None)

        task = asyncio.create_task(_do_sync())
        _REMOTE_SYNC_INFLIGHT[key] = task
        return await asyncio.shield(task)

    async def sync_status(
        self,
        job_id: str,
        *,
        run_root: str | Path | None = None,
        ssh_target: str | None = None,
    ) -> dict[str, Any]:
        """Synchronize remote job status per the 4-state contract (zero network on terminal/local/transitioning)."""
        job_dir = self._resolve_job_dir(job_id, run_root)
        meta = self.status(job_id, run_root=run_root)
        if (
            meta.get("state") in _TERMINAL_STATES
            or meta.get("plane") != "remote"
            or _job_key(job_dir) in _TRANSITIONING_JOBS
        ):
            return meta
        return await self._sync_remote_status(job_id, job_dir, ssh_target=ssh_target)

    async def wait(
        self,
        job_id: str,
        *,
        run_root: str | Path | None = None,
        poll_interval_s: float = _REMOTE_WAIT_POLL_S,  # [UNVERIFIED]
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Wait for a job to reach a terminal state and return its ``result.json``."""
        job_dir = self._resolve_job_dir(job_id, run_root)
        active = self._get_active_local_entry(job_dir)
        current_loop = asyncio.get_running_loop()
        if active is not None and active.loop is current_loop:
            try:
                await asyncio.shield(active.task)
            except asyncio.CancelledError:
                cur = asyncio.current_task()
                if cur is not None and cur.cancelling() > 0:
                    raise
        elif active is not None:
            raise RuntimeError(f"Local job {job_id!r} is owned by another event loop.")
        else:
            meta = self.status(job_id, run_root=run_root)
            if meta.get("plane") == "remote" and meta.get("state") == "running":
                deadline = (time.monotonic() + timeout_s) if timeout_s is not None else None
                while meta.get("state") == "running":
                    meta = await self.sync_status(job_id, run_root=run_root)
                    if meta.get("state") in _TERMINAL_STATES:
                        break
                    if deadline is not None and time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"Remote job {job_id!r} exceeded wait timeout {timeout_s}s."
                        )
                    await asyncio.sleep(poll_interval_s)
            elif meta.get("plane") == "local" and meta.get("state") == "running":
                while meta.get("state") == "running":
                    await asyncio.sleep(_LOCAL_POLL_INTERVAL_S)
                    meta = self.status(job_id, run_root=run_root)

        meta = self._load_meta(job_dir)
        if not (job_dir / "result.json").is_file() and meta.get("state") in _TERMINAL_STATES:
            raise RuntimeError(
                f"Job {job_id!r} ended in state {meta.get('state')!r} without result.json: "
                f"{meta.get('error')}"
            )
        return self.result(job_id, run_root=run_root)

    def status(self, job_id: str, *, run_root: str | Path | None = None) -> dict[str, Any]:
        """Return live ``meta.json`` status, transitioning dead local PIDs to ``interrupted``."""
        job_dir = self._resolve_job_dir(job_id, run_root)
        active = self._get_active_local_entry(job_dir)
        meta = self._load_meta(job_dir)
        if (
            meta.get("plane") == "local"
            and meta.get("state") == "running"
            and active is None
        ):
            if not is_pid_alive(meta.get("pid")):
                updated = self._commit_terminal_if_current(
                    job_dir,
                    expected_attempt_id=meta.get("attempt_id"),
                    terminal_state="interrupted",
                    error_message=f"Local process (pid={meta.get('pid')}) is no longer running.",
                )
                return updated if updated is not None else meta
        return meta

    def result(self, job_id: str, *, run_root: str | Path | None = None) -> dict[str, Any]:
        """Read ``result.json`` for a finished job, validating ``attempt_id`` against ``meta.json``."""
        job_dir = self._resolve_job_dir(job_id, run_root)
        result_path = job_dir / "result.json"
        expected_attempt_id: str | None = None
        if (job_dir / "meta.json").is_file():
            meta = self._load_meta(job_dir)
            expected_attempt_id = meta.get("attempt_id")
        rstate, data = _read_valid_result(result_path, expected_attempt_id)
        if rstate == "missing":
            raise FileNotFoundError(f"Job result not ready: {result_path}")
        if rstate == "corrupt":
            raise RuntimeError(f"Corrupt result.json for job {job_id!r}.")
        if rstate == "stale":
            raise RuntimeError(
                _stale_result_error(
                    job_id,
                    expected_attempt_id,
                    data.get("attempt_id") if data is not None else None,
                )
            )
        assert data is not None
        return data

    def list_jobs(self, *, run_root: str | Path | None = None) -> list[dict[str, Any]]:
        """List all jobs under ``run_root`` by reading each directory's ``meta.json`` directly."""
        root = self._resolve_run_root(run_root)
        if not root.is_dir():
            return []
        jobs: list[dict[str, Any]] = []
        for entry in sorted(root.iterdir()):
            if not entry.is_dir():
                continue
            meta_path = entry / "meta.json"
            if not meta_path.is_file():
                continue
            try:
                jobs.append(self.status(entry.name, run_root=root))
            except Exception:
                continue
        return jobs

    async def resume(
        self,
        job_id: str,
        prompt: str,
        *,
        run_root: str | Path | None = None,
        base_url: str | None = None,
        ssh_target: str | None = None,
        service_tag: str | None = None,
        remote_python: str | None = None,
    ) -> JobHandle:
        """Resume a prior job whose registered mechanism declares ``resumable=True``."""
        job_dir = self._resolve_job_dir(job_id, run_root)
        key = _job_key(job_dir)
        if key in _TRANSITIONING_JOBS:
            raise RuntimeError(f"Job {job_id!r} is already transitioning (resume in progress).")
        _TRANSITIONING_JOBS.add(key)
        try:
            await _await_remote_sync_inflight(key)
            meta = self.status(job_id, run_root=run_root)
            if (
                meta.get("plane") == "remote"
                and not self.has_active_task(job_id, run_root=run_root)
                and meta.get("state") == "running"
            ):
                # Use internal sync helper under _TRANSITIONING_JOBS against persisted host (no self-deadlock).
                meta = await self._sync_remote_status(
                    job_id, job_dir, ssh_target=meta.get("remote_ssh_target")
                )
            if self.has_active_task(job_id, run_root=run_root) or meta.get("state") == "running":
                raise RuntimeError(f"Job {job_id!r} is still running and cannot be resumed yet.")

            spec = self._get_mechanism(str(meta["mechanism"]))
            if not spec.resumable:
                raise ValueError(
                    f"Mechanism {spec.name!r} is not resumable (cannot resume job {job_id!r})."
                )

            messages_path = job_dir / "messages.json"
            if not messages_path.is_file():
                raise FileNotFoundError(f"Cannot resume job {job_id!r}: missing {messages_path}")
            prior_messages = json.loads(messages_path.read_text(encoding="utf-8"))
            initial_messages = prior_messages if prior_messages else None

            if (
                meta.get("plane") == "local"
                and meta.get("workspace") == "worktree"
                and meta.get("permission_mode") == "coding"
                and not (job_dir / "worktree").exists()
                and (job_dir / "artifacts" / "worktree.patch").is_file()
            ):
                raise RuntimeError(
                    f"Cannot resume coding worktree job {job_id!r}: worktree/ is missing while "
                    "artifacts/worktree.patch exists (dirty patch would be lost)."
                )

            base_turn_offset = int(meta.get("current_turn") or 0)
            base_tokens_offset = _normalize_tokens(meta.get("tokens"))
            new_resume_count = int(meta.get("resume_count") or 0) + 1
            prior_wp_raw = meta.get("worker_policy")
            prior_wp = (
                WorkerPolicy.from_remote_dict(prior_wp_raw)
                if prior_wp_raw is not None
                else WorkerPolicy()
            )
            resolved_wp = (
                self._explicit_worker_policy
                if self._explicit_worker_policy is not None
                else prior_wp
            ).to_remote_dict()
            next_meta = {
                **meta,
                "attempt_id": _new_attempt_id(),
                "resume_count": new_resume_count,
                "compress_requests": self._resolve_compress_requests(meta),
                "load_project_instructions": self._resolve_load_project_instructions(meta),
                "worker_policy": resolved_wp,
                "service_tag": service_tag if service_tag is not None else meta.get("service_tag"),
                "payload": {**dict(meta.get("payload") or {}), "prompt": prompt},
                "updated_at": _now_iso(),
            }
            next_meta.pop("worktree_error", None)
            for _field, _val in ATTEMPT_RESET_FIELDS.items():
                next_meta[_field] = [] if _val == () else _val

            if meta.get("plane") == "remote":
                effective_ssh_target = (
                    ssh_target.strip()
                    if isinstance(ssh_target, str) and ssh_target.strip()
                    else (meta.get("remote_ssh_target") or self.ssh_target)
                )
                effective_remote_python = self._remote_python_from_meta(
                    meta, explicit=remote_python
                )
                effective_remote_root = self._remote_root_from_meta(meta)
                runner = self._get_remote_runner(
                    ssh_target=effective_ssh_target,
                    remote_run_root=effective_remote_root,
                    remote_python=effective_remote_python,
                )
                target_real = os.path.realpath(str(meta["target_root"]))
                for extra in meta.get("allowed_roots") or ():
                    extra_real = os.path.realpath(str(extra))
                    if not is_within_root(extra_real, target_real):
                        raise ValueError(
                            f"Remote plane does not support allowed_root outside target_root: "
                            f"{extra!r} (target_root={str(meta['target_root'])!r})."
                        )
                next_meta["base_url"] = None
                remote_spec = self._build_remote_spec(
                    next_meta,
                    resume_count=new_resume_count,
                    base_turn_offset=base_turn_offset,
                    base_tokens_offset=base_tokens_offset,
                    initial_messages_file="messages.json",
                )
                remote_jdir = await runner.prepare_resume(
                    job_id=job_id,
                    job_spec=remote_spec,
                    target_root=meta["target_root"],
                    local_job_dir=job_dir,
                    permission_mode=meta["permission_mode"],
                )
                # Persist updated remote host/python only after prepare_resume succeeds.
                next_meta["remote_ssh_target"] = effective_ssh_target
                next_meta["remote_python"] = effective_remote_python
                next_meta["remote_job_dir"] = remote_jdir
                await self._commit_remote_launch(
                    runner, job_dir, next_meta, unlink_stale_result=True
                )
                return JobHandle(
                    job_id=job_id,
                    mechanism=spec.name,
                    plane="remote",
                    workspace=meta["workspace"],
                    run_dir=job_dir,
                    state="running",
                )

            effective_base_url = base_url or meta.get("base_url") or self.base_url
            if not isinstance(effective_base_url, str) or not effective_base_url.strip():
                raise ValueError("Local resume requires base_url.")
            effective_base_url = effective_base_url.strip()
            next_meta["base_url"] = _strip_url_userinfo(effective_base_url)

            wt_created = False
            wt_dir: Path | None = None
            repo_top_path: Path | None = Path(meta["repo_top"]) if meta.get("repo_top") else None
            if meta.get("workspace") == "worktree" and repo_top_path is not None and meta.get("base_commit"):
                wt_dir = job_dir / "worktree"
                if not wt_dir.exists():
                    ws_root = await asyncio.to_thread(
                        _create_worktree,
                        repo_top_path,
                        Path(meta["target_root"]),
                        wt_dir,
                        str(meta["base_commit"]),
                    )
                    wt_created = True
                    next_meta["workspace_root"] = str(ws_root)

            try:
                next_meta["pid"] = os.getpid()
                prepared = self._prepare_local_runtime(
                    spec=spec,
                    job_id=job_id,
                    job_dir=job_dir,
                    meta=next_meta,
                    initial_messages=initial_messages,
                    base_turn_offset=base_turn_offset,
                    base_tokens_offset=base_tokens_offset,
                    effective_base_url=effective_base_url,
                )
                self._commit_and_spawn_local(job_dir, next_meta, prepared, unlink_stale_result=True)
            except BaseException:
                if wt_created and wt_dir is not None:
                    _remove_worktree_force(repo_top_path, wt_dir)
                raise
            return JobHandle(
                job_id=job_id,
                mechanism=spec.name,
                plane="local",
                workspace=meta["workspace"],
                run_dir=job_dir,
                state="running",
            )
        finally:
            _TRANSITIONING_JOBS.discard(key)

    async def cancel(
        self,
        job_id: str,
        *,
        run_root: str | Path | None = None,
        ssh_target: str | None = None,
    ) -> dict[str, Any]:
        """Cancel a running local or remote job, verifying termination before committing."""
        job_dir = self._resolve_job_dir(job_id, run_root)
        key = _job_key(job_dir)
        if key in _TRANSITIONING_JOBS:
            raise RuntimeError(
                f"Job {job_id!r} is currently transitioning and cannot be cancelled yet."
            )
        _TRANSITIONING_JOBS.add(key)
        try:
            await _await_remote_sync_inflight(key)
            meta = self.status(job_id, run_root=run_root)
            if meta.get("state") in _TERMINAL_STATES:
                return meta
            target_attempt_id = meta.get("attempt_id")

            active = self._get_active_local_entry(job_dir)
            if active is not None:
                if target_attempt_id is not None and active.attempt_id != target_attempt_id:
                    return self._load_meta(job_dir)
                current_loop = asyncio.get_running_loop()
                if active.loop is not current_loop:
                    raise RuntimeError(f"Local job {job_id!r} is owned by another event loop.")
                active.tracker.kill_all()
                active.task.cancel()
                try:
                    await active.task
                except asyncio.CancelledError:
                    cur = asyncio.current_task()
                    if cur is not None and cur.cancelling() > 0:
                        raise
                return self._load_meta(job_dir)

            if meta.get("plane") == "remote":
                effective_ssh = (
                    ssh_target.strip()
                    if isinstance(ssh_target, str) and ssh_target.strip()
                    else (meta.get("remote_ssh_target") or self.ssh_target)
                )
                runner = self._get_remote_runner(
                    ssh_target=effective_ssh,
                    remote_run_root=self._remote_root_from_meta(meta),
                    remote_python=self._remote_python_from_meta(meta),
                )
                try:
                    cancel_res = await runner.cancel_job(job_id)
                except Exception:
                    cancel_res = "UNKNOWN"

                if cancel_res == "ALREADY_DEAD":
                    rstate = "DEAD"
                elif cancel_res == "UNKNOWN":
                    rstate = await self._probe_remote(runner, "liveness", job_id)
                    if rstate != "DEAD":
                        await asyncio.sleep(_REMOTE_CANCEL_POLL_S)
                        rstate = await self._probe_remote(runner, "liveness", job_id)
                else:
                    deadline = time.monotonic() + _REMOTE_CANCEL_GRACE_S
                    rstate = await self._probe_remote(runner, "liveness", job_id)
                    while rstate != "DEAD" and time.monotonic() < deadline:
                        remaining = deadline - time.monotonic()
                        await asyncio.sleep(min(_REMOTE_CANCEL_POLL_S, max(0.0, remaining)))
                        rstate = await self._probe_remote(runner, "liveness", job_id)
                if rstate != "DEAD":
                    raise RuntimeError(
                        f"Remote job {job_id!r} could not be confirmed terminated "
                        f"(liveness={rstate!r})."
                    )
                pull_fn = getattr(runner, "pull_artifacts", None)
                if pull_fn is not None:
                    with tempfile.TemporaryDirectory(
                        dir=job_dir.parent,
                        prefix=f".cw_pull_{job_id}_",
                    ) as stage_tmp:
                        stage_dir = Path(stage_tmp)
                        try:
                            await pull_fn(job_id, stage_dir)
                        except Exception:
                            pass
                        rstate_read, result_data = _read_valid_result(
                            stage_dir / "result.json", target_attempt_id
                        )
                        fresh = self._load_meta(job_dir)
                        if (
                            fresh.get("attempt_id") != target_attempt_id
                            or fresh.get("state") in _TERMINAL_STATES
                        ):
                            return fresh
                        if (
                            rstate_read == "valid"
                            and result_data is not None
                            and isinstance(result_data.get("status"), str)
                            and result_data.get("status") in _TERMINAL_STATES
                        ):
                            _stage_commit_files(stage_dir, job_dir, include_result=True)
                            return self._sync_remote_meta_from_result(
                                job_dir, fresh, result_data=result_data
                            )
                        if rstate_read != "stale":
                            _stage_commit_files(stage_dir, job_dir, include_result=False)
                updated = self._commit_terminal_if_current(
                    job_dir,
                    expected_attempt_id=target_attempt_id,
                    terminal_state="cancelled",
                    error_kind="cancelled",
                    error_message="Job cancelled.",
                )
                return updated if updated is not None else meta

            if meta.get("plane") == "local":
                pid = meta.get("pid")
                if isinstance(pid, int) and not isinstance(pid, bool) and pid > 1 and pid != os.getpid():
                    if os.name == "nt":
                        try:
                            await asyncio.to_thread(
                                subprocess.run,
                                ["taskkill", "/F", "/T", "/PID", str(pid)],
                                capture_output=True,
                                timeout=10,
                                check=False,
                            )
                        except Exception:
                            pass
                        if is_pid_alive(pid):
                            try:
                                os.kill(pid, signal.SIGTERM)
                            except (ProcessLookupError, PermissionError, OSError):
                                pass
                    else:
                        try:
                            os.kill(pid, signal.SIGTERM)
                        except (ProcessLookupError, PermissionError, OSError):
                            pass

                    deadline = time.monotonic() + _CROSS_PROC_CANCEL_GRACE_S
                    while time.monotonic() < deadline:
                        latest = self._load_meta(job_dir)
                        if latest.get("state") in _TERMINAL_STATES:
                            return latest
                        if not is_pid_alive(pid):
                            break
                        await asyncio.sleep(_CROSS_PROC_CANCEL_POLL_S)

                    if is_pid_alive(pid) and os.name != "nt":
                        sigkill = getattr(signal, "SIGKILL", None)
                        if sigkill is not None:
                            try:
                                os.kill(pid, sigkill)
                            except (ProcessLookupError, PermissionError, OSError):
                                pass
                        kill_deadline = time.monotonic() + _CROSS_PROC_CANCEL_KILL_GRACE_S
                        while time.monotonic() < kill_deadline:
                            latest = self._load_meta(job_dir)
                            if latest.get("state") in _TERMINAL_STATES:
                                return latest
                            if not is_pid_alive(pid):
                                break
                            await asyncio.sleep(_CROSS_PROC_CANCEL_POLL_S)

                    latest = self._load_meta(job_dir)
                    if latest.get("state") in _TERMINAL_STATES:
                        return latest
                    if is_pid_alive(pid):
                        raise RuntimeError(
                            f"Local job {job_id!r} (pid={pid}) could not be confirmed terminated."
                        )

            latest = self._load_meta(job_dir)
            if latest.get("state") in _TERMINAL_STATES:
                return latest
            updated = self._commit_terminal_if_current(
                job_dir,
                expected_attempt_id=meta.get("attempt_id"),
                terminal_state="cancelled",
                error_kind="cancelled",
                error_message="Job cancelled.",
            )
            return updated if updated is not None else latest
        finally:
            _TRANSITIONING_JOBS.discard(key)

    def cleanup(
        self,
        job_id: str,
        *,
        run_root: str | Path | None = None,
        remove_job_dir: bool = False,
    ) -> dict[str, Any]:
        """Remove a job's preserved ``worktree/`` (and optionally the entire job directory)."""
        job_dir = self._resolve_job_dir(job_id, run_root)
        if _job_key(job_dir) in _TRANSITIONING_JOBS:
            raise RuntimeError(
                f"Job {job_id!r} is currently transitioning and cannot be cleaned up yet."
            )
        meta = self.status(job_id, run_root=run_root)
        active = self._get_active_local_entry(job_dir)
        if active is not None or meta.get("state") == "running":
            raise RuntimeError(f"Job {job_id!r} is still running and cannot be cleaned up yet.")
        wt_dir = job_dir / "worktree"
        repo_top = Path(meta["repo_top"]) if meta.get("repo_top") else None
        if wt_dir.exists():
            _remove_worktree_force(repo_top, wt_dir)
        if remove_job_dir and job_dir.exists():
            shutil.rmtree(job_dir, ignore_errors=True)
            removed = not job_dir.exists()
            return {"job_id": job_id, "cleaned": removed, "removed_job_dir": removed}
        return {"job_id": job_id, "cleaned": not wt_dir.exists(), "removed_job_dir": False}

    async def acleanup(
        self,
        job_id: str,
        *,
        run_root: str | Path | None = None,
        remove_job_dir: bool = False,
    ) -> dict[str, Any]:
        """Async concurrency-safe cleanup draining any in-flight remote sync before removing."""
        job_dir = self._resolve_job_dir(job_id, run_root)
        key = _job_key(job_dir)
        if key in _TRANSITIONING_JOBS:
            raise RuntimeError(
                f"Job {job_id!r} is currently transitioning and cannot be cleaned up yet."
            )
        _TRANSITIONING_JOBS.add(key)
        try:
            await _await_remote_sync_inflight(key)
            meta = self.status(job_id, run_root=run_root)
            active = self._get_active_local_entry(job_dir)
            if active is not None or meta.get("state") == "running":
                raise RuntimeError(
                    f"Job {job_id!r} is still running and cannot be cleaned up yet."
                )
            wt_dir = job_dir / "worktree"
            repo_top = Path(meta["repo_top"]) if meta.get("repo_top") else None

            def _do_remove() -> dict[str, Any]:
                if wt_dir.exists():
                    _remove_worktree_force(repo_top, wt_dir)
                if remove_job_dir and job_dir.exists():
                    shutil.rmtree(job_dir, ignore_errors=True)
                    removed = not job_dir.exists()
                    return {"job_id": job_id, "cleaned": removed, "removed_job_dir": removed}
                return {
                    "job_id": job_id,
                    "cleaned": not wt_dir.exists(),
                    "removed_job_dir": False,
                }

            return await asyncio.to_thread(_do_remove)
        finally:
            _TRANSITIONING_JOBS.discard(key)

    async def aclose(self) -> None:
        """Tear down active local tasks owned by this runtime and close cached SSH transports.

        Detached remote jobs are intentionally left running.
        """
        current_loop = asyncio.get_running_loop()
        my_id = id(self)
        owned_tasks: list[asyncio.Task[None]] = []
        for entry in list(_ACTIVE_LOCAL_JOBS.values()):
            if entry.owner_runtime_id != my_id or entry.loop is not current_loop:
                continue
            if entry.task.done():
                continue
            try:
                entry.tracker.kill_all()
            except Exception:
                pass
            entry.task.cancel()
            owned_tasks.append(entry.task)
        if owned_tasks:
            await asyncio.gather(*owned_tasks, return_exceptions=True)

        transports = list(self._ssh_transports.values())
        self._ssh_transports.clear()
        if transports:
            await asyncio.gather(
                *(t.aclose() for t in transports),
                return_exceptions=True,
            )
