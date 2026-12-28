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
import shutil
import subprocess
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from colab_worker.core.client import ClientConfig, InferenceClient, ProfileRegistry
from colab_worker.core.tools.builtins import ProcessTracker, ShellMode
from colab_worker.core.tools.registry import ALL_PERMISSION_MODES, PermissionMode
from colab_worker.core.trajectory import TrajectoryWriter
from colab_worker.core.worker import (
    AdaptiveConcurrencyController,
    ConcurrencyPolicy,
    RuntimeHooks,
    WorkerExecutionError,
    WorkerPolicy,
    get_concurrency_controller,
)
from colab_worker.mechanisms.dispatch import TaskSpec, dispatch_many, dispatch_one
from colab_worker.mechanisms.workflow import WorkflowExecutionError, run_workflow
from colab_worker.ops.remote_jobs import RemoteJobRunner, RemoteTransport

PlaneMode = Literal["local", "remote"]
WorkspaceMode = Literal["inherit", "worktree"]

_STILL_ACTIVE = 259
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_ERROR_ACCESS_DENIED = 5


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def default_run_root() -> Path:
    """Resolve standalone CLI fallback run root (respecting ``COLAB_WORKER_HOME``)."""
    env_home = os.environ.get("COLAB_WORKER_HOME", "").strip()
    base = Path(env_home) if env_home else (Path.home() / ".colab-worker")
    return base / "runs"


def _parse_bool_env(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    text = json.dumps(data, ensure_ascii=False, indent=2, default=_json_default) + "\n"
    with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
        fh.flush()
    os.replace(tmp_path, path)


def _json_default(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def is_pid_alive(pid: int) -> bool:
    """Check local PID liveness safely on Windows (``ctypes``) and POSIX (``os.kill``)."""
    if not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == "nt":
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            err = kernel32.GetLastError()
            return bool(err == _ERROR_ACCESS_DENIED)
        try:
            exit_code = ctypes.c_ulong(0)
            ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
            if not ok:
                return False
            return int(exit_code.value) == _STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _run_git(cwd: Path, args: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def _git_repo_top(target_root: Path) -> Path:
    proc = _run_git(target_root, ["rev-parse", "--show-toplevel"])
    if proc.returncode != 0 or not proc.stdout.strip():
        raise ValueError(
            f"workspace='worktree' requires a git repository, but {target_root} is not inside one."
        )
    return Path(proc.stdout.strip()).resolve()


def _git_head_sha(cwd: Path) -> str:
    proc = _run_git(cwd, ["rev-parse", "HEAD"])
    if proc.returncode != 0 or not proc.stdout.strip():
        raise ValueError(f"Failed to resolve HEAD commit in {cwd}: {proc.stderr.strip()}")
    return proc.stdout.strip()


def _is_same_or_inside(candidate_real: str, base_real: str) -> bool:
    try:
        cand_cmp = os.path.normcase(candidate_real)
        base_cmp = os.path.normcase(base_real)
        return os.path.commonpath([base_cmp, cand_cmp]) == base_cmp
    except ValueError:
        return False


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
        if _is_same_or_inside(cand_real, repo_real) or _is_same_or_inside(cand_real, target_real):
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
    wt_dir.parent.mkdir(parents=True, exist_ok=True)
    if not wt_dir.exists():
        proc = _run_git(repo_top, ["worktree", "add", "--detach", str(wt_dir), base_commit])
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to create git worktree at {wt_dir}: {proc.stderr.strip()}"
            )
    rel_sub = os.path.relpath(
        os.path.realpath(str(original_target)),
        os.path.realpath(str(repo_top)),
    )
    if rel_sub == ".":
        return wt_dir
    mapped = wt_dir / rel_sub
    return mapped if mapped.exists() else wt_dir


def _finalize_worktree(
    repo_top: Path,
    wt_dir: Path,
    base_commit: str,
    run_dir: Path,
) -> tuple[bool, str | None, list[str]]:
    """Inspect worktree against ``base_commit``; remove if clean, export patch if dirty."""
    if not wt_dir.exists():
        return True, None, []

    head_sha = _run_git(wt_dir, ["rev-parse", "HEAD"]).stdout.strip()
    porcelain = _run_git(wt_dir, ["status", "--porcelain"]).stdout
    clean = (head_sha == base_commit) and (porcelain.strip() == "")

    if clean:
        _run_git(repo_top, ["worktree", "remove", "--force", str(wt_dir)])
        _run_git(repo_top, ["worktree", "prune"])
        return True, None, []

    untracked_raw = _run_git(wt_dir, ["ls-files", "--others", "--exclude-standard", "-z"]).stdout
    untracked = [p for p in untracked_raw.split("\0") if p]
    if untracked:
        _run_git(wt_dir, ["add", "-N", "--", *untracked])
    try:
        diff_proc = subprocess.run(
            ["git", "diff", "--binary", base_commit],
            cwd=str(wt_dir),
            capture_output=True,
            check=False,
        )
        names_proc = _run_git(wt_dir, ["diff", "--name-only", base_commit])
        changed = [line.strip() for line in names_proc.stdout.splitlines() if line.strip()]
    finally:
        if untracked:
            _run_git(wt_dir, ["reset", "-q", "--", *untracked])

    artifacts_dir = run_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    patch_file = artifacts_dir / "worktree.patch"
    patch_file.write_bytes(diff_proc.stdout or b"")
    return False, "artifacts/worktree.patch", changed


def _remove_worktree_force(repo_top: Path | None, wt_dir: Path) -> None:
    if repo_top is not None and repo_top.exists():
        _run_git(repo_top, ["worktree", "remove", "--force", str(wt_dir)])
        _run_git(repo_top, ["worktree", "prune"])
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

    @flush_each_turn.setter
    def flush_each_turn(self, value: bool) -> None:
        self._writer.flush_each_turn = value

    def record(self, event: dict[str, Any]) -> None:
        enriched = {k: v for k, v in event.items() if k != "messages"}
        if self._resume_count > 0:
            enriched["resume_count"] = self._resume_count
        if enriched.get("event") == "turn" and isinstance(enriched.get("turn"), int):
            enriched["turn"] = self._turn_offset + enriched["turn"]
        self._writer.record(enriched)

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
    controller: AdaptiveConcurrencyController
    profile_registry: ProfileRegistry | None
    trajectory_writer: Any
    hooks: RuntimeHooks
    payload: Mapping[str, Any]
    worker_policy: WorkerPolicy
    include_batch_search_alias: bool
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
        include_batch_search_alias=ctx.include_batch_search_alias,
        profile_registry=ctx.profile_registry,
        client=ctx.client,
        controller=ctx.controller,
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
        include_batch_search_alias=ctx.include_batch_search_alias,
        model_map=model_map,
        profile_registry=ctx.profile_registry,
        client=ctx.client,
        controller=ctx.controller,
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


async def _run_dispatch_many_mechanism(ctx: JobContext) -> MechanismOutcome:
    raw_tasks = ctx.payload.get("tasks") or []
    task_specs: list[TaskSpec] = []
    for item in raw_tasks:
        if isinstance(item, TaskSpec):
            task_specs.append(item)
        elif isinstance(item, Mapping):
            task_specs.append(
                TaskSpec(
                    prompt=str(item["prompt"]),
                    preset=item.get("preset"),
                    json_schema=item.get("json_schema"),
                    role=str(item.get("role") or "worker"),
                    operator=str(item.get("operator") or "dispatch"),
                    system_prompt=item.get("system_prompt"),
                    permission_mode=item.get("permission_mode"),
                )
            )
        else:
            raise ValueError(f"Unsupported task entry in dispatch_many: {type(item).__name__}")
    res = await dispatch_many(
        ctx.base_url,
        ctx.workspace_root,
        task_specs,
        default_preset=ctx.preset,
        permission_mode=ctx.permission_mode,
        policy=ctx.worker_policy,
        allowed_roots=ctx.allowed_roots,
        include_batch_search_alias=ctx.include_batch_search_alias,
        profile_registry=ctx.profile_registry,
        client=ctx.client,
        controller=ctx.controller,
        trajectory_writer=ctx.trajectory_writer,
        api_key=ctx.api_key,
        hooks=ctx.hooks,
    )
    return MechanismOutcome(
        status="ok",
        result=[r.result for r in res.results],
        text="\n\n".join(r.text for r in res.results if r.text),
        summary=res.summary,
        elapsed_s=res.elapsed_s,
    )


class JobRuntime:
    """Generic, mechanism-agnostic Execution Plane runtime (alias: ``JobManager``)."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8000/v1",
        profile_env: str | Path | None = None,
        shell_mode: ShellMode | None = None,
        compress_requests: bool | None = None,
        api_key: str | None = None,
        profiles_dir: str | Path | None = None,
        mcp_servers: Sequence[Any] | None = None,
        include_batch_search_alias: bool = False,
        remote_transport: RemoteTransport | None = None,
        remote_base_url: str | None = None,
        remote_runner: RemoteJobRunner | None = None,
        default_run_root_path: str | Path | None = None,
        client: InferenceClient | None = None,
        controller: AdaptiveConcurrencyController | None = None,
        worker_policy: WorkerPolicy | None = None,
        load_project_instructions: bool = True,
    ) -> None:
        self.base_url = base_url
        env_profile = os.environ.get("COLAB_WORKER_PROFILE_ENV", "").strip()
        self.profile_env: Path | None = (
            Path(profile_env) if profile_env is not None else (Path(env_profile) if env_profile else None)
        )
        self.shell_mode: ShellMode | None = shell_mode
        if compress_requests is None:
            self.compress_requests = _parse_bool_env("COLAB_WORKER_COMPRESS_REQUESTS", default=False)
        else:
            self.compress_requests = bool(compress_requests)
        self.api_key = api_key
        self.profiles_dir = Path(profiles_dir) if profiles_dir is not None else None
        self.mcp_servers = list(mcp_servers) if mcp_servers is not None else []
        self.include_batch_search_alias = include_batch_search_alias
        self.remote_transport = remote_transport
        self.remote_base_url = remote_base_url
        self.remote_runner = remote_runner or (
            RemoteJobRunner(remote_transport) if remote_transport is not None else None
        )
        self._default_run_root = Path(default_run_root_path) if default_run_root_path is not None else None
        self._injected_client = client
        self._injected_controller = controller
        self._base_worker_policy = worker_policy or WorkerPolicy()
        self._load_project_instructions = load_project_instructions

        self._mechanisms: dict[str, MechanismSpec] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._trackers: dict[str, ProcessTracker] = {}

        self.register_mechanism(
            MechanismSpec(name="subagent", resumable=True, runner=_run_subagent_mechanism)
        )
        self.register_mechanism(
            MechanismSpec(name="workflow", resumable=False, runner=_run_workflow_mechanism)
        )
        self.register_mechanism(
            MechanismSpec(name="dispatch_many", resumable=False, runner=_run_dispatch_many_mechanism)
        )

    def register_mechanism(self, spec: MechanismSpec, *, replace: bool = False) -> None:
        if not spec.name:
            raise ValueError("MechanismSpec.name must be non-empty.")
        if not replace and spec.name in self._mechanisms:
            raise ValueError(f"Mechanism already registered: {spec.name!r}.")
        self._mechanisms[spec.name] = spec

    def list_mechanisms(self) -> list[str]:
        return sorted(self._mechanisms)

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
        return self._resolve_run_root(run_root) / job_id

    def _build_worker_policy(self) -> WorkerPolicy:
        base_pol = self._base_worker_policy
        base_cfg = base_pol.client_config or ClientConfig(
            base_url=self.base_url,
            request_timeout_s=base_pol.request_timeout_s,
        )
        merged_cfg = dataclasses.replace(base_cfg, compress_requests=self.compress_requests)
        return dataclasses.replace(base_pol, client_config=merged_cfg)

    def _build_controller(self) -> AdaptiveConcurrencyController:
        if self._injected_controller is not None:
            return self._injected_controller
        policy = (
            ConcurrencyPolicy.from_env_file(self.profile_env)
            if self.profile_env is not None and self.profile_env.is_file()
            else None
        )
        return get_concurrency_controller(
            self.base_url,
            policy=policy,
            api_key=self.api_key,
        )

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

        root_path = self._resolve_run_root(run_root)
        job_id = uuid.uuid4().hex[:12]
        job_dir = root_path / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        target_path = Path(target_root).resolve()
        repo_top: Path | None = None
        base_commit: str | None = None
        workspace_root = target_path

        if plane == "local" and workspace == "worktree":
            repo_top = _git_repo_top(target_path)
            base_commit = _git_head_sha(repo_top)
            wt_dir = job_dir / "worktree"
            workspace_root = _create_worktree(repo_top, target_path, wt_dir, base_commit)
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

        now = _now_iso()
        meta: dict[str, Any] = {
            "job_id": job_id,
            "mechanism": spec.name,
            "resumable": spec.resumable,
            "plane": plane,
            "workspace": workspace,
            "permission_mode": permission_mode,
            "preset": preset,
            "role": role,
            "target_root": str(target_path),
            "workspace_root": str(workspace_root),
            "repo_top": str(repo_top) if repo_top is not None else None,
            "base_commit": base_commit,
            "allowed_roots": effective_allowed,
            "pid": os.getpid() if plane == "local" else None,
            "state": "running",
            "current_turn": 0,
            "active_tool": None,
            "tokens": {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0},
            "resume_count": 0,
            "created_at": now,
            "updated_at": now,
            "error": None,
            "remote_job_dir": None,
            "patch_path": None,
            "changed_files": [],
            "payload": dict(payload),
        }
        _atomic_write_json(job_dir / "meta.json", meta)

        if plane == "remote":
            if self.remote_runner is None:
                meta["state"] = "error"
                meta["error"] = "Remote plane requires remote_transport or remote_runner."
                meta["updated_at"] = _now_iso()
                _atomic_write_json(job_dir / "meta.json", meta)
                raise ValueError("Remote plane requires remote_transport or remote_runner.")
            remote_spec = {
                "job_id": job_id,
                "mechanism": spec.name,
                "preset": preset,
                "permission_mode": permission_mode,
                "role": role,
                "base_url": self.remote_base_url or self.base_url,
                "api_key": self.api_key,
                "payload": dict(payload),
                "shell_mode": self.shell_mode,
                "compress_requests": self.compress_requests,
                "include_batch_search_alias": self.include_batch_search_alias,
                "resume_count": 0,
            }
            remote_jdir = await self.remote_runner.launch_job(
                job_id=job_id,
                job_spec=remote_spec,
                target_root=target_path,
                upload_snapshot=True,
            )
            meta["remote_job_dir"] = remote_jdir
            meta["updated_at"] = _now_iso()
            _atomic_write_json(job_dir / "meta.json", meta)
            return JobHandle(
                job_id=job_id,
                mechanism=spec.name,
                plane=plane,
                workspace=workspace,
                run_dir=job_dir,
                state="running",
            )

        self._spawn_local_task(
            spec=spec,
            job_id=job_id,
            job_dir=job_dir,
            meta=meta,
            initial_messages=None,
            base_turn_offset=0,
            base_tokens_offset={"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0},
        )
        return JobHandle(
            job_id=job_id,
            mechanism=spec.name,
            plane=plane,
            workspace=workspace,
            run_dir=job_dir,
            state="running",
        )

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
        )

    def _spawn_local_task(
        self,
        *,
        spec: MechanismSpec,
        job_id: str,
        job_dir: Path,
        meta: dict[str, Any],
        initial_messages: Sequence[dict[str, Any]] | None,
        base_turn_offset: int,
        base_tokens_offset: dict[str, int],
    ) -> None:
        tracker = ProcessTracker()
        self._trackers[job_id] = tracker
        worker_policy = self._build_worker_policy()
        profile_registry = (
            ProfileRegistry(profiles_dir=self.profiles_dir)
            if self.profiles_dir is not None
            else None
        )
        controller = self._build_controller()
        traj_writer = TrajectoryWriter(
            job_dir / "trajectory.jsonl",
            flush_each_turn=worker_policy.trajectory_flush_each_turn,
        )
        traj_proxy = _CumulativeTrajectoryProxy(
            traj_writer,
            turn_offset=base_turn_offset,
            resume_count=int(meta.get("resume_count") or 0),
        )
        run_prompt_tok = 0
        run_comp_tok = 0
        run_reas_tok = 0
        latest_messages: list[dict[str, Any]] = []

        def _on_event(event: dict[str, Any]) -> None:
            nonlocal run_prompt_tok, run_comp_tok, run_reas_tok, latest_messages
            etype = event.get("event")
            if "messages" in event and isinstance(event["messages"], list):
                latest_messages = event["messages"]
                _atomic_write_json(job_dir / "messages.json", latest_messages)
            if etype == "tool_start":
                meta["active_tool"] = event.get("tool")
                meta["updated_at"] = _now_iso()
                _atomic_write_json(job_dir / "meta.json", meta)
            elif etype == "turn":
                run_prompt_tok += int(event.get("prompt_tokens") or 0)
                run_comp_tok += int(event.get("completion_tokens") or 0)
                run_reas_tok += int(event.get("reasoning_tokens") or 0)
                meta["current_turn"] = base_turn_offset + int(event.get("turn") or 0)
                meta["active_tool"] = None
                meta["tokens"] = {
                    "prompt_tokens": int(base_tokens_offset.get("prompt_tokens", 0)) + run_prompt_tok,
                    "completion_tokens": int(base_tokens_offset.get("completion_tokens", 0)) + run_comp_tok,
                    "reasoning_tokens": int(base_tokens_offset.get("reasoning_tokens", 0)) + run_reas_tok,
                }
                meta["updated_at"] = _now_iso()
                _atomic_write_json(job_dir / "meta.json", meta)
            elif etype == "worker_end":
                meta["active_tool"] = None
                meta["updated_at"] = _now_iso()
                _atomic_write_json(job_dir / "meta.json", meta)

        hooks = RuntimeHooks(
            shell_mode=self.shell_mode,
            on_event=_on_event,
            process_tracker=tracker,
            load_project_instructions=self._load_project_instructions,
        )

        ctx = JobContext(
            job_id=job_id,
            run_dir=job_dir,
            base_url=self.base_url,
            workspace_root=Path(meta["workspace_root"]),
            target_root=Path(meta["target_root"]),
            allowed_roots=list(meta["allowed_roots"]),
            permission_mode=meta["permission_mode"],
            preset=meta["preset"],
            role=meta["role"],
            plane="local",
            api_key=self.api_key,
            controller=controller,
            profile_registry=profile_registry,
            trajectory_writer=traj_proxy,
            hooks=hooks,
            payload=meta["payload"],
            worker_policy=worker_policy,
            include_batch_search_alias=self.include_batch_search_alias,
            client=self._injected_client,
            initial_messages=initial_messages,
            resume_count=int(meta.get("resume_count") or 0),
        )

        async def _runner() -> None:
            result_payload: dict[str, Any]
            try:
                outcome = await spec.runner(ctx)
                if outcome.messages:
                    latest_messages_local = outcome.messages
                    _atomic_write_json(job_dir / "messages.json", latest_messages_local)
                elif not (job_dir / "messages.json").exists():
                    _atomic_write_json(job_dir / "messages.json", latest_messages)
                result_payload = {
                    "job_id": job_id,
                    "mechanism": spec.name,
                    "plane": "local",
                    "workspace": meta["workspace"],
                    "status": outcome.status,
                    "result": outcome.result,
                    "text": outcome.text,
                    "summary": outcome.summary,
                    "elapsed_s": outcome.elapsed_s,
                    "error_kind": outcome.error_kind,
                    "error_message": outcome.error_message,
                    "patch_path": None,
                    "changed_files": [],
                    "base_commit": meta.get("base_commit"),
                    "resume_count": meta.get("resume_count", 0),
                    **outcome.extra,
                }
                meta["state"] = "ok" if outcome.status == "ok" else outcome.status
                meta["error"] = outcome.error_message
            except asyncio.CancelledError:
                tracker.kill_all()
                if latest_messages or not (job_dir / "messages.json").exists():
                    _atomic_write_json(job_dir / "messages.json", latest_messages)
                meta["state"] = "cancelled"
                meta["error"] = "Job cancelled."
                result_payload = {
                    "job_id": job_id,
                    "mechanism": spec.name,
                    "plane": "local",
                    "workspace": meta["workspace"],
                    "status": "cancelled",
                    "result": None,
                    "text": "",
                    "summary": {},
                    "error_kind": "cancelled",
                    "error_message": "Job cancelled.",
                    "patch_path": None,
                    "changed_files": [],
                    "base_commit": meta.get("base_commit"),
                    "resume_count": meta.get("resume_count", 0),
                }
                raise
            except WorkerExecutionError as exc:
                tracker.kill_all()
                if exc.messages:
                    _atomic_write_json(job_dir / "messages.json", exc.messages)
                elif not (job_dir / "messages.json").exists():
                    _atomic_write_json(job_dir / "messages.json", latest_messages)
                meta["state"] = "error"
                meta["error"] = str(exc)
                result_payload = {
                    "job_id": job_id,
                    "mechanism": spec.name,
                    "plane": "local",
                    "workspace": meta["workspace"],
                    "status": "error",
                    "result": None,
                    "text": "",
                    "summary": exc.summary.to_dict(),
                    "error_kind": exc.error_kind,
                    "error_message": str(exc),
                    "loop_detected": exc.loop_detected,
                    "patch_path": None,
                    "changed_files": [],
                    "base_commit": meta.get("base_commit"),
                    "resume_count": meta.get("resume_count", 0),
                }
            except WorkflowExecutionError as exc:
                tracker.kill_all()
                if not (job_dir / "messages.json").exists():
                    _atomic_write_json(job_dir / "messages.json", latest_messages)
                meta["state"] = "error"
                meta["error"] = str(exc)
                result_payload = {
                    "job_id": job_id,
                    "mechanism": spec.name,
                    "plane": "local",
                    "workspace": meta["workspace"],
                    "status": "error",
                    "result": None,
                    "text": exc.output,
                    "output": exc.output,
                    "logs": exc.logs,
                    "summary": exc.summary,
                    "workers": [w.to_dict() for w in exc.workers],
                    "error_kind": "workflow_error",
                    "error_message": str(exc),
                    "patch_path": None,
                    "changed_files": [],
                    "base_commit": meta.get("base_commit"),
                    "resume_count": meta.get("resume_count", 0),
                }
            except Exception as exc:
                tracker.kill_all()
                if not (job_dir / "messages.json").exists():
                    _atomic_write_json(job_dir / "messages.json", latest_messages)
                meta["state"] = "error"
                meta["error"] = f"{type(exc).__name__}: {exc}"
                result_payload = {
                    "job_id": job_id,
                    "mechanism": spec.name,
                    "plane": "local",
                    "workspace": meta["workspace"],
                    "status": "error",
                    "result": None,
                    "text": "",
                    "summary": {},
                    "error_kind": type(exc).__name__,
                    "error_message": f"{type(exc).__name__}: {exc}",
                    "patch_path": None,
                    "changed_files": [],
                    "base_commit": meta.get("base_commit"),
                    "resume_count": meta.get("resume_count", 0),
                }
            finally:
                # Strict teardown order for Windows lock safety: kill children & close trajectory
                # BEFORE diffing or removing git worktree.
                tracker.kill_all()
                traj_writer.close()

                if meta["workspace"] == "worktree" and meta.get("repo_top") and meta.get("base_commit"):
                    wt_dir = job_dir / "worktree"
                    _, patch_rel, changed = _finalize_worktree(
                        Path(meta["repo_top"]),
                        wt_dir,
                        str(meta["base_commit"]),
                        job_dir,
                    )
                    meta["patch_path"] = patch_rel
                    meta["changed_files"] = changed
                    if "result_payload" in locals():
                        result_payload["patch_path"] = patch_rel
                        result_payload["changed_files"] = changed

                meta["active_tool"] = None
                meta["updated_at"] = _now_iso()
                _atomic_write_json(job_dir / "meta.json", meta)
                if "result_payload" in locals():
                    _atomic_write_json(job_dir / "result.json", result_payload)
                self._tasks.pop(job_id, None)
                self._trackers.pop(job_id, None)

        self._tasks[job_id] = asyncio.create_task(_runner())

    async def run_existing_spec(
        self,
        spec_data: Mapping[str, Any],
        *,
        run_root: str | Path,
    ) -> dict[str, Any]:
        """Execute a pre-specified job directly into ``{run_root}/{job_id}/`` (used by ``_remote-exec``)."""
        job_id = str(spec_data["job_id"])
        mechanism = str(spec_data.get("mechanism") or "subagent")
        spec = self._get_mechanism(mechanism)
        root_path = Path(run_root)
        job_dir = root_path / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        target_path = Path(str(spec_data["target_root"])).resolve()
        now = _now_iso()

        initial_messages: Sequence[dict[str, Any]] | None = None
        msg_rel = spec_data.get("initial_messages_file")
        if msg_rel:
            msg_path = job_dir / str(msg_rel)
            if msg_path.is_file():
                initial_messages = json.loads(msg_path.read_text(encoding="utf-8"))

        base_turn_offset = int(spec_data.get("base_turn_offset") or 0)
        raw_tokens = spec_data.get("base_tokens_offset")
        base_tokens_offset = (
            {
                "prompt_tokens": int(raw_tokens.get("prompt_tokens") or 0),
                "completion_tokens": int(raw_tokens.get("completion_tokens") or 0),
                "reasoning_tokens": int(raw_tokens.get("reasoning_tokens") or 0),
            }
            if isinstance(raw_tokens, Mapping)
            else {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0}
        )
        resume_count = int(spec_data.get("resume_count") or 0)

        meta: dict[str, Any] = {
            "job_id": job_id,
            "mechanism": spec.name,
            "resumable": spec.resumable,
            "plane": "remote",
            "workspace": "inherit",
            "permission_mode": spec_data.get("permission_mode", "read_only"),
            "preset": str(spec_data["preset"]),
            "role": str(spec_data.get("role") or "worker"),
            "target_root": str(target_path),
            "workspace_root": str(target_path),
            "repo_top": None,
            "base_commit": spec_data.get("base_commit"),
            "allowed_roots": [str(target_path)],
            "pid": os.getpid(),
            "state": "running",
            "current_turn": base_turn_offset,
            "active_tool": None,
            "tokens": dict(base_tokens_offset),
            "resume_count": resume_count,
            "created_at": now,
            "updated_at": now,
            "error": None,
            "remote_job_dir": str(job_dir),
            "patch_path": None,
            "changed_files": [],
            "payload": dict(spec_data.get("payload") or {}),
        }
        _atomic_write_json(job_dir / "meta.json", meta)
        self._spawn_local_task(
            spec=spec,
            job_id=job_id,
            job_dir=job_dir,
            meta=meta,
            initial_messages=initial_messages,
            base_turn_offset=base_turn_offset,
            base_tokens_offset=base_tokens_offset,
        )
        return await self.wait(job_id, run_root=root_path)

    async def wait(self, job_id: str, *, run_root: str | Path | None = None) -> dict[str, Any]:
        """Wait for a job to reach a terminal state and return its ``result.json``."""
        task = self._tasks.get(job_id)
        if task is not None:
            try:
                await task
            except asyncio.CancelledError:
                pass
        else:
            job_dir = self._resolve_job_dir(job_id, run_root)
            meta = self._load_meta(job_dir)
            if meta.get("plane") == "remote" and meta.get("state") == "running" and self.remote_runner:
                await self.remote_runner.wait_and_pull(job_id, job_dir)
        return self.result(job_id, run_root=run_root)

    def status(self, job_id: str, *, run_root: str | Path | None = None) -> dict[str, Any]:
        """Return live ``meta.json`` status, transitioning dead local PIDs to ``interrupted``."""
        job_dir = self._resolve_job_dir(job_id, run_root)
        meta = self._load_meta(job_dir)
        if (
            meta.get("plane") == "local"
            and meta.get("state") == "running"
            and job_id not in self._tasks
        ):
            pid = meta.get("pid")
            if isinstance(pid, int) and not is_pid_alive(pid):
                meta["state"] = "interrupted"
                meta["active_tool"] = None
                meta["error"] = f"Local process (pid={pid}) is no longer running."
                meta["updated_at"] = _now_iso()
                _atomic_write_json(job_dir / "meta.json", meta)
        return meta

    def result(self, job_id: str, *, run_root: str | Path | None = None) -> dict[str, Any]:
        """Read ``result.json`` for a finished job."""
        job_dir = self._resolve_job_dir(job_id, run_root)
        result_path = job_dir / "result.json"
        if not result_path.is_file():
            raise FileNotFoundError(f"Job result not ready: {result_path}")
        return json.loads(result_path.read_text(encoding="utf-8"))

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
    ) -> JobHandle:
        """Resume a prior job whose registered mechanism declares ``resumable=True``."""
        job_dir = self._resolve_job_dir(job_id, run_root)
        meta = self.status(job_id, run_root=run_root)
        if job_id in self._tasks or meta.get("state") == "running":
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

        base_turn_offset = int(meta.get("current_turn") or 0)
        prev_tokens = meta.get("tokens") if isinstance(meta.get("tokens"), dict) else {}
        base_tokens_offset = {
            "prompt_tokens": int(prev_tokens.get("prompt_tokens") or 0),
            "completion_tokens": int(prev_tokens.get("completion_tokens") or 0),
            "reasoning_tokens": int(prev_tokens.get("reasoning_tokens") or 0),
        }
        new_resume_count = int(meta.get("resume_count") or 0) + 1
        meta["resume_count"] = new_resume_count
        meta["state"] = "running"
        meta["error"] = None
        meta["active_tool"] = None
        meta["payload"] = {**dict(meta.get("payload") or {}), "prompt": prompt}
        meta["updated_at"] = _now_iso()

        if meta.get("plane") == "remote":
            if self.remote_runner is None:
                raise ValueError("Remote resume requires remote_transport or remote_runner.")
            remote_spec = {
                "job_id": job_id,
                "mechanism": spec.name,
                "preset": meta["preset"],
                "permission_mode": meta["permission_mode"],
                "role": meta["role"],
                "base_url": self.remote_base_url or self.base_url,
                "api_key": self.api_key,
                "payload": dict(meta["payload"]),
                "shell_mode": self.shell_mode,
                "compress_requests": self.compress_requests,
                "include_batch_search_alias": self.include_batch_search_alias,
                "resume_count": new_resume_count,
                "base_turn_offset": base_turn_offset,
                "base_tokens_offset": base_tokens_offset,
                "initial_messages_file": "messages.json",
            }
            _atomic_write_json(job_dir / "meta.json", meta)
            remote_jdir = await self.remote_runner.prepare_resume(
                job_id=job_id,
                job_spec=remote_spec,
                target_root=meta["target_root"],
                local_job_dir=job_dir,
                permission_mode=meta["permission_mode"],
            )
            meta["remote_job_dir"] = remote_jdir
            meta["updated_at"] = _now_iso()
            _atomic_write_json(job_dir / "meta.json", meta)
            return JobHandle(
                job_id=job_id,
                mechanism=spec.name,
                plane="remote",
                workspace=meta["workspace"],
                run_dir=job_dir,
                state="running",
            )

        if meta.get("workspace") == "worktree" and meta.get("repo_top") and meta.get("base_commit"):
            wt_dir = job_dir / "worktree"
            if not wt_dir.exists():
                ws_root = _create_worktree(
                    Path(meta["repo_top"]),
                    Path(meta["target_root"]),
                    wt_dir,
                    str(meta["base_commit"]),
                )
                meta["workspace_root"] = str(ws_root)

        meta["pid"] = os.getpid()
        _atomic_write_json(job_dir / "meta.json", meta)
        self._spawn_local_task(
            spec=spec,
            job_id=job_id,
            job_dir=job_dir,
            meta=meta,
            initial_messages=prior_messages,
            base_turn_offset=base_turn_offset,
            base_tokens_offset=base_tokens_offset,
        )
        return JobHandle(
            job_id=job_id,
            mechanism=spec.name,
            plane="local",
            workspace=meta["workspace"],
            run_dir=job_dir,
            state="running",
        )

    async def cancel(self, job_id: str, *, run_root: str | Path | None = None) -> dict[str, Any]:
        """Cancel a running local or remote job, killing its active subprocess tree."""
        job_dir = self._resolve_job_dir(job_id, run_root)
        meta = self._load_meta(job_dir)
        tracker = self._trackers.get(job_id)
        if tracker is not None:
            tracker.kill_all()
        task = self._tasks.get(job_id)
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            return self._load_meta(job_dir)

        if meta.get("plane") == "remote" and self.remote_runner is not None:
            await self.remote_runner.cancel_job(job_id)
        meta["state"] = "cancelled"
        meta["active_tool"] = None
        meta["error"] = "Job cancelled."
        meta["updated_at"] = _now_iso()
        _atomic_write_json(job_dir / "meta.json", meta)
        return meta

    def cleanup(
        self,
        job_id: str,
        *,
        run_root: str | Path | None = None,
        remove_job_dir: bool = False,
    ) -> dict[str, Any]:
        """Remove a job's preserved ``worktree/`` (and optionally the entire job directory)."""
        job_dir = self._resolve_job_dir(job_id, run_root)
        meta = self._load_meta(job_dir)
        tracker = self._trackers.get(job_id)
        if tracker is not None:
            tracker.kill_all()
        wt_dir = job_dir / "worktree"
        repo_top = Path(meta["repo_top"]) if meta.get("repo_top") else None
        if wt_dir.exists():
            _remove_worktree_force(repo_top, wt_dir)
        if remove_job_dir and job_dir.exists():
            shutil.rmtree(job_dir, ignore_errors=True)
            return {"job_id": job_id, "cleaned": True, "removed_job_dir": True}
        meta["updated_at"] = _now_iso()
        _atomic_write_json(job_dir / "meta.json", meta)
        return {"job_id": job_id, "cleaned": True, "removed_job_dir": False}


JobManager = JobRuntime
