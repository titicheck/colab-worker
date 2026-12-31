"""CLI entry point (``cw presets``, ``cw run``, ``cw workflow``, ``cw jobs``, ``cw cache``, ``cw mcp``)."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping, Sequence, TypeVar

from colab_worker.core.client import (
    ClientConfig,
    ProfileRegistry,
    parse_env_file,
    resolve_bundled_dir,
)
from colab_worker.core.tools.builtins import resolve_windows_bash
from colab_worker.core.worker import (
    RuntimeHooks,
    WorkerPolicy,
)
from colab_worker.interfaces._endpoint import EndpointConfig, EndpointResolver
from colab_worker.mechanisms.dispatch import dispatch_one
from colab_worker.mechanisms.jobs import JobRuntime, json_default, parse_bool_env
from colab_worker.mechanisms.workflow import run_workflow

_T = TypeVar("_T")

__all__ = [
    "build_parser",
    "compute_compile_cache_key",
    "main",
]


def _slug(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9._-]+", "-", str(value or "").strip().lower()).strip("-")
    return cleaned or "unknown"


def _rev_slug(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "", str(value or "").strip().lower())
    return cleaned[:8] or "unknown"


def _canonical_json_or_str(raw: str) -> Any:
    text = str(raw or "").strip()
    if not text:
        return ""
    try:
        return json.loads(text)
    except Exception:
        return text


def _int_or_str(raw: str | int | None) -> int | str:
    text = str(raw if raw is not None else "").strip()
    if text.isascii() and text.isdigit():
        return int(text)
    return text


def compute_compile_cache_key(
    *,
    sm_arch: str = "",
    model_id: str = "",
    model_rev: str = "",
    vllm_version: str = "",
    torch_version: str = "",
    cuda_version: str = "",
    python_version: str = "",
    kv_cache_dtype: str = "",
    indexer_kv_dtype: str = "",
    max_num_seqs: str | int = "",
    max_num_batched_tokens: str | int = "",
    max_model_len: str | int = "",
    language_model_only: str | int = "",
    spec_config: str = "",
    engram_config: str = "",
    hf_overrides: str = "",
) -> str:
    """Compute the deterministic, host-independent 7-dim Compile Cache Key matching ``server/cache_sync.sh``."""
    # [VERIFIED] — see docs/research/02-live-calibration-and-qwen38-27b.md §9.5
    engine_opts = {
        "engram_config": _canonical_json_or_str(engram_config),
        "hf_overrides": _canonical_json_or_str(hf_overrides),
        "indexer_kv_dtype": str(indexer_kv_dtype or "").strip(),
        "kv_cache_dtype": str(kv_cache_dtype or "").strip(),
        "language_model_only": str(language_model_only if language_model_only is not None else "").strip(),
        "max_model_len": _int_or_str(max_model_len),
        "max_num_batched_tokens": _int_or_str(max_num_batched_tokens),
        "max_num_seqs": _int_or_str(max_num_seqs),
        "spec_config": _canonical_json_or_str(spec_config),
    }
    canonical = json.dumps(engine_opts, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    eng_sha8 = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:8]
    return (
        f"{_slug(sm_arch)}__{_slug(model_id)}__{_rev_slug(model_rev)}"
        f"__vllm{_slug(vllm_version)}__torch{_slug(torch_version)}__cu{_slug(cuda_version)}"
        f"__py{_slug(python_version)}__eng{eng_sha8}"
    )


_CACHE_DIM_ATTRS: tuple[tuple[str, str], ...] = (
    ("SM_ARCH", "sm_arch"),
    ("MODEL_ID", "model_id"),
    ("MODEL_REV", "model_rev"),
    ("VLLM_VERSION", "vllm_version"),
    ("TORCH_VERSION", "torch_version"),
    ("CUDA_VERSION", "cuda_version"),
    ("PYTHON_VERSION", "python_version"),
    ("KV_CACHE_DTYPE", "kv_cache_dtype"),
    ("INDEXER_KV_DTYPE", "indexer_kv_dtype"),
    ("MAX_NUM_SEQS", "max_num_seqs"),
    ("MAX_NUM_BATCHED_TOKENS", "max_num_batched_tokens"),
    ("MAX_MODEL_LEN", "max_model_len"),
    ("LANGUAGE_MODEL_ONLY", "language_model_only"),
    ("SPEC_CONFIG", "spec_config"),
    ("ENGRAM_CONFIG", "engram_config"),
    ("HF_OVERRIDES", "hf_overrides"),
)


def _resolve_cache_env(args: argparse.Namespace) -> dict[str, str]:
    merged: dict[str, str] = {}
    profile_env = args.profile_env or os.environ.get("PROFILE_ENV", "").strip() or None
    if profile_env:
        merged.update(parse_env_file(profile_env))

    for env_name, attr_name in _CACHE_DIM_ATTRS:
        cli_val = getattr(args, attr_name)
        if cli_val is not None:
            merged[env_name] = str(cli_val)
        elif env_name in os.environ:
            merged[env_name] = os.environ[env_name]
    return merged


def _cmd_presets(args: argparse.Namespace) -> int:
    registry = ProfileRegistry(profiles_dir=args.profiles_dir)
    names = registry.list_presets()
    if args.json:
        print(json.dumps(names))
    else:
        for name in names:
            print(name)
    return 0


def _read_text_arg(inline: str | None, file_path: str | None, label: str) -> str:
    if (inline is None) == (file_path is None):
        raise ValueError(f"Specify exactly one of --{label} or --{label}-file.")
    if file_path is not None:
        return Path(file_path).read_text(encoding="utf-8")
    assert inline is not None
    return inline


def _resolve_allowed_roots(target_root: str, extra_roots: Sequence[str] | None) -> list[str] | None:
    if not extra_roots:
        return None
    roots: list[str] = []
    seen: set[str] = set()
    for root in (target_root, *extra_roots):
        if root not in seen:
            roots.append(root)
            seen.add(root)
    return roots


def _make_resolver(args: argparse.Namespace) -> EndpointResolver:
    cfg = EndpointConfig.from_env(
        base_url=getattr(args, "base_url", None),
        ssh_target=getattr(args, "ssh_target", None),
        service_tag=getattr(args, "tailscale_tag", None),
        tailscale_port=getattr(args, "tailscale_port", None),
        tailscale_user=getattr(args, "tailscale_user", None),
        api_key=getattr(args, "api_key", None),
        remote_python=getattr(args, "remote_python", None),
        remote_run_root=getattr(args, "remote_run_root", None),
    )
    return EndpointResolver(cfg)


def _make_runtime(
    args: argparse.Namespace,
    *,
    base_url: str | None = None,
    ssh_target: str | None = None,
) -> JobRuntime:
    return JobRuntime(
        base_url=base_url,
        shell_mode=getattr(args, "shell", None),
        compress_requests=getattr(args, "compress_requests", None),
        api_key=getattr(args, "api_key", None),
        profiles_dir=getattr(args, "profiles_dir", None),
        ssh_target=ssh_target or getattr(args, "ssh_target", None),
        remote_run_root=getattr(args, "remote_run_root", None) or "/tmp/colab_worker_jobs",
        remote_python=getattr(args, "remote_python", None) or "python3",
        default_run_root_path=getattr(args, "run_root", None),
    )


def _run_no_persist_setup(
    args: argparse.Namespace,
    *,
    base_url: str,
) -> tuple[ProfileRegistry | None, WorkerPolicy, RuntimeHooks]:
    profile_registry = ProfileRegistry(profiles_dir=args.profiles_dir) if args.profiles_dir else None
    compress = (
        bool(args.compress_requests)
        if args.compress_requests is not None
        else parse_bool_env("COLAB_WORKER_COMPRESS_REQUESTS", False)
    )
    worker_policy = WorkerPolicy(
        client_config=ClientConfig(base_url=base_url, compress_requests=compress)
    )
    hooks = RuntimeHooks(shell_mode=args.shell)
    return profile_registry, worker_policy, hooks


def _validate_execution_flags(args: argparse.Namespace) -> None:
    plane = getattr(args, "plane", "local")
    no_persist = bool(getattr(args, "no_persist", False))
    no_wait = bool(getattr(args, "no_wait", False))
    workspace = getattr(args, "workspace", "inherit")
    if no_persist and workspace == "worktree":
        raise ValueError("--no-persist cannot be combined with --workspace worktree.")
    if plane == "remote" and no_persist:
        raise ValueError("--plane remote cannot be combined with --no-persist.")
    if plane == "remote" and workspace == "worktree":
        raise ValueError("--plane remote cannot be combined with --workspace worktree.")
    if no_wait and no_persist:
        raise ValueError("--no-wait cannot be combined with --no-persist.")
    if no_wait and plane == "local":
        raise ValueError("--no-wait requires --plane remote.")


def _copy_trajectory_if_requested(run_dir: Path, explicit_path: str | None) -> None:
    if not explicit_path:
        return
    src = run_dir / "trajectory.jsonl"
    if not src.is_file():
        return
    dst = Path(explicit_path)
    if dst.resolve() == src.resolve():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)


def _run_persisted_cli_job(
    args: argparse.Namespace,
    start_coro_fn: Callable[[JobRuntime, Any], Awaitable[Any]],
    *,
    resolved: Any | None = None,
) -> tuple[Any, dict[str, Any] | None] | None:
    plane = getattr(args, "plane", "local")
    no_wait = bool(getattr(args, "no_wait", False))
    resolver = _make_resolver(args)
    runtime = _make_runtime(
        args,
        base_url=(resolved.base_url if resolved is not None else args.base_url),
        ssh_target=(resolved.ssh_target if resolved is not None else args.ssh_target),
    )
    holder: dict[str, str | None] = {"job_id": None}

    async def _exec() -> tuple[Any, dict[str, Any] | None]:
        try:
            ep = resolved
            if ep is None:
                ep = await resolver.resolve(
                    plane,
                    base_url=args.base_url,
                    ssh_target=args.ssh_target,
                    service_tag=args.tailscale_tag,
                    active_local_counts=runtime.active_local_counts_by_base_url(),
                )
            handle = await start_coro_fn(runtime, ep)
            holder["job_id"] = handle.job_id
            if no_wait:
                return handle, None
            res = await runtime.wait(handle.job_id, run_root=args.run_root)
            return handle, res
        finally:
            await runtime.aclose()

    try:
        handle, res = asyncio.run(
            _run_cli_job(runtime, _exec(), run_root=args.run_root, job_id_holder=holder)
        )
    except asyncio.CancelledError:
        return None
    if res is not None:
        _copy_trajectory_if_requested(handle.run_dir, args.trajectory)
    return handle, res


def _cmd_run(args: argparse.Namespace) -> int:
    _validate_execution_flags(args)

    prompt = _read_text_arg(args.prompt, args.prompt_file, "prompt")
    schema = (
        json.loads(Path(args.schema_file).read_text(encoding="utf-8"))
        if args.schema_file
        else None
    )
    allowed_roots = _resolve_allowed_roots(args.target_root, args.allowed_root)

    if args.no_persist:
        resolver = _make_resolver(args)
        try:
            resolved = asyncio.run(
                resolver.resolve(
                    "local",
                    base_url=args.base_url,
                    ssh_target=args.ssh_target,
                    service_tag=args.tailscale_tag,
                )
            )
            assert resolved.base_url is not None
            profile_registry, worker_policy, hooks = _run_no_persist_setup(
                args, base_url=resolved.base_url
            )
            result = asyncio.run(
                _run_with_sigterm(
                    lambda: dispatch_one(
                        resolved.base_url,
                        args.target_root,
                        args.preset,
                        prompt,
                        json_schema=schema,
                        permission_mode=args.permission_mode,
                        policy=worker_policy,
                        allowed_roots=allowed_roots,
                        profile_registry=profile_registry,
                        trajectory_path=args.trajectory,
                        api_key=args.api_key,
                        hooks=hooks,
                    )
                )
            )
        except asyncio.CancelledError:
            return 143
        if args.json:
            payload = {
                "job_id": None,
                "run_dir": None,
                "status": result.status,
                "result": result.result,
                "text": result.text,
                "role": result.role,
                "preset": result.preset,
                "elapsed_s": result.elapsed_s,
                "finish_unwrapped": result.finish_unwrapped,
                "loop_detected": result.loop_detected,
                "summary": result.summary,
            }
            print(json.dumps(payload, default=json_default))
        else:
            if result.result is not None:
                print(json.dumps(result.result, ensure_ascii=False, indent=2, default=json_default))
            else:
                print(result.text)
        return 0 if result.status == "ok" else 1

    def _start(runtime: JobRuntime, ep: Any) -> Awaitable[Any]:
        payload: dict[str, Any] = {"prompt": prompt}
        if schema is not None:
            payload["json_schema"] = schema
        return runtime.start(
            "subagent",
            payload=payload,
            preset=args.preset,
            target_root=args.target_root,
            permission_mode=args.permission_mode,
            workspace=args.workspace,
            run_root=args.run_root,
            plane=args.plane,
            allowed_roots=allowed_roots,
            base_url=ep.base_url,
            ssh_target=ep.ssh_target,
            service_tag=ep.service_tag,
            remote_python=args.remote_python,
        )

    outcome = _run_persisted_cli_job(args, _start)
    if outcome is None:
        return 143
    handle, res = outcome
    if res is None:
        payload = {
            "job_id": handle.job_id,
            "run_dir": str(handle.run_dir),
            "plane": handle.plane,
            "state": handle.state,
            "status": handle.state,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=None if args.json else 2, default=json_default))
        return 0

    if args.json:
        payload = {
            "job_id": handle.job_id,
            "run_dir": str(handle.run_dir),
            "status": res.get("status"),
            "result": res.get("result"),
            "text": res.get("text", ""),
            "role": res.get("role", "worker"),
            "preset": res.get("preset", args.preset),
            "elapsed_s": res.get("elapsed_s", 0.0),
            "finish_unwrapped": res.get("finish_unwrapped", False),
            "loop_detected": res.get("loop_detected", False),
            "patch_path": res.get("patch_path"),
            "changed_files": res.get("changed_files", []),
            "error_kind": res.get("error_kind"),
            "error_message": res.get("error_message"),
            "summary": res.get("summary", {}),
        }
        print(json.dumps(payload, default=json_default))
    else:
        if res.get("result") is not None:
            print(json.dumps(res.get("result"), ensure_ascii=False, indent=2, default=json_default))
        else:
            print(res.get("text", ""))
    return 0 if res.get("status") == "ok" else 1


def _cmd_workflow(args: argparse.Namespace) -> int:
    _validate_execution_flags(args)

    script = _read_text_arg(args.script, args.script_file, "script")
    if args.args is not None and args.args_file is not None:
        raise ValueError("Specify at most one of --args or --args-file.")
    if args.args_file is not None:
        wf_args = json.loads(Path(args.args_file).read_text(encoding="utf-8"))
    elif args.args is not None:
        wf_args = json.loads(args.args)
    else:
        wf_args = None
    if wf_args is not None and not isinstance(wf_args, Mapping):
        raise ValueError("--args / --args-file must decode to a JSON object.")
    model_map = json.loads(args.model_map) if args.model_map else None
    if model_map is not None and not isinstance(model_map, Mapping):
        raise ValueError("--model-map must decode to a JSON object.")
    allowed_roots = _resolve_allowed_roots(args.target_root, args.allowed_root)

    if args.no_persist:
        resolver = _make_resolver(args)
        try:
            resolved = asyncio.run(
                resolver.resolve(
                    "local",
                    base_url=args.base_url,
                    ssh_target=args.ssh_target,
                    service_tag=args.tailscale_tag,
                )
            )
            assert resolved.base_url is not None
            profile_registry, worker_policy, hooks = _run_no_persist_setup(
                args, base_url=resolved.base_url
            )
            result = asyncio.run(
                _run_with_sigterm(
                    lambda: run_workflow(
                        base_url=resolved.base_url,
                        target_root=args.target_root,
                        default_preset=args.preset,
                        script=script,
                        args=wf_args,
                        permission_mode=args.permission_mode,
                        policy=worker_policy,
                        allowed_roots=allowed_roots,
                        model_map=model_map,
                        profile_registry=profile_registry,
                        trajectory_path=args.trajectory,
                        api_key=args.api_key,
                        hooks=hooks,
                    )
                )
            )
        except asyncio.CancelledError:
            return 143
        if args.json:
            payload = {
                "job_id": None,
                "run_dir": None,
                "status": result.status,
                "value": result.value,
                "output": result.output,
                "logs": result.logs,
                "elapsed_s": result.elapsed_s,
                "trajectory_path": result.trajectory_path,
                "summary": result.summary,
                "workers": result.workers,
            }
            print(json.dumps(payload, default=json_default))
        else:
            if result.output:
                print(result.output, end="" if result.output.endswith("\n") else "\n")
            if result.value is not None:
                print(json.dumps(result.value, ensure_ascii=False, indent=2, default=json_default))
        return 0 if result.status == "ok" else 1

    outcome = _run_persisted_cli_job(
        args,
        lambda runtime, ep: runtime.submit_workflow(
            script=script,
            preset=args.preset,
            target_root=args.target_root,
            permission_mode=args.permission_mode,
            workspace=args.workspace,
            run_root=args.run_root,
            args=wf_args,
            model_map=model_map,
            plane=args.plane,
            allowed_roots=allowed_roots,
            base_url=ep.base_url,
            ssh_target=ep.ssh_target,
            service_tag=ep.service_tag,
            remote_python=args.remote_python,
        ),
    )
    if outcome is None:
        return 143
    handle, res = outcome
    if res is None:
        payload = {
            "job_id": handle.job_id,
            "run_dir": str(handle.run_dir),
            "plane": handle.plane,
            "state": handle.state,
            "status": handle.state,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=None if args.json else 2, default=json_default))
        return 0

    if args.json:
        payload = {
            "job_id": handle.job_id,
            "run_dir": str(handle.run_dir),
            "status": res.get("status"),
            "value": res.get("result"),
            "output": res.get("output", res.get("text", "")),
            "logs": res.get("logs", []),
            "elapsed_s": res.get("elapsed_s", 0.0),
            "trajectory_path": str(handle.run_dir / "trajectory.jsonl"),
            "patch_path": res.get("patch_path"),
            "changed_files": res.get("changed_files", []),
            "error_kind": res.get("error_kind"),
            "error_message": res.get("error_message"),
            "summary": res.get("summary", {}),
            "workers": res.get("workers", []),
        }
        print(json.dumps(payload, default=json_default))
    else:
        out = res.get("output", "")
        if out:
            print(out, end="" if out.endswith("\n") else "\n")
        if res.get("result") is not None:
            print(json.dumps(res.get("result"), ensure_ascii=False, indent=2, default=json_default))
    return 0 if res.get("status") == "ok" else 1


def _cmd_jobs(args: argparse.Namespace) -> int:
    action = args.jobs_action
    runtime = _make_runtime(
        args,
        base_url=getattr(args, "base_url", None),
        ssh_target=getattr(args, "ssh_target", None),
    )

    if action == "list":
        jobs = runtime.list_jobs(run_root=args.run_root)
        if args.json:
            print(json.dumps(jobs, default=json_default))
        else:
            for item in jobs:
                print(f"{item.get('job_id')}\t{item.get('state')}\t{item.get('mechanism')}\t{item.get('preset')}")
        return 0

    if action == "status":
        async def _do_status() -> dict[str, Any]:
            try:
                return await runtime.sync_status(
                    args.job_id,
                    run_root=args.run_root,
                    ssh_target=getattr(args, "ssh_target", None),
                )
            finally:
                await runtime.aclose()

        meta = asyncio.run(_do_status())
        print(json.dumps(meta, ensure_ascii=False, indent=None if args.json else 2, default=json_default))
        return 0

    if action == "result":
        async def _do_result() -> dict[str, Any]:
            try:
                meta = runtime.status(args.job_id, run_root=args.run_root)
                if meta.get("plane") == "remote" and meta.get("state") == "running":
                    await runtime.sync_status(
                        args.job_id,
                        run_root=args.run_root,
                        ssh_target=getattr(args, "ssh_target", None),
                    )
                return runtime.result(args.job_id, run_root=args.run_root)
            finally:
                await runtime.aclose()

        res = asyncio.run(_do_result())
        print(json.dumps(res, ensure_ascii=False, indent=None if args.json else 2, default=json_default))
        return 0 if res.get("status") == "ok" else 1

    if action == "resume":
        prompt = _read_text_arg(args.prompt, args.prompt_file, "prompt")
        resolver = _make_resolver(args)
        holder: dict[str, str | None] = {"job_id": None}
        no_wait = bool(getattr(args, "no_wait", False))

        async def _do_resume() -> dict[str, Any]:
            try:
                handle = await resolver.resume_job(
                    runtime,
                    args.job_id,
                    prompt,
                    run_root=args.run_root,
                    base_url=getattr(args, "base_url", None),
                    ssh_target=getattr(args, "ssh_target", None),
                    service_tag=getattr(args, "tailscale_tag", None),
                    remote_python=getattr(args, "remote_python", None),
                )
                holder["job_id"] = handle.job_id
                if no_wait:
                    if handle.plane != "remote":
                        raise ValueError("--no-wait on 'jobs resume' is supported only for plane='remote'.")
                    return {
                        "job_id": handle.job_id,
                        "run_dir": str(handle.run_dir),
                        "plane": handle.plane,
                        "state": handle.state,
                        "status": handle.state,
                    }
                return await runtime.wait(handle.job_id, run_root=args.run_root)
            finally:
                await runtime.aclose()

        try:
            res = asyncio.run(
                _run_cli_job(runtime, _do_resume(), run_root=args.run_root, job_id_holder=holder)
            )
        except asyncio.CancelledError:
            return 143
        print(json.dumps(res, ensure_ascii=False, indent=None if args.json else 2, default=json_default))
        return 0 if res.get("status") in ("ok", "running") else 1

    if action == "cancel":
        async def _do_cancel() -> dict[str, Any]:
            try:
                return await runtime.cancel(
                    args.job_id,
                    run_root=args.run_root,
                    ssh_target=getattr(args, "ssh_target", None),
                )
            finally:
                await runtime.aclose()

        meta = asyncio.run(_do_cancel())
        print(json.dumps(meta, ensure_ascii=False, indent=None if args.json else 2, default=json_default))
        return 0

    if action == "cleanup":
        async def _do_cleanup() -> dict[str, Any]:
            try:
                return await runtime.acleanup(
                    args.job_id,
                    run_root=args.run_root,
                    remove_job_dir=bool(args.remove_dir),
                )
            finally:
                await runtime.aclose()

        out = asyncio.run(_do_cleanup())
        print(json.dumps(out, ensure_ascii=False, indent=None if args.json else 2, default=json_default))
        return 0

    raise ValueError(f"Unsupported jobs action: {action}")


async def _run_with_sigterm(
    coro_factory: Callable[[], Awaitable[_T]],
    *,
    on_sigterm: Callable[[asyncio.Task[Any] | None], asyncio.Task[Any] | None] | None = None,
) -> _T:
    """Run a coroutine with idempotent POSIX SIGTERM handling yielding ``CancelledError`` (exit 143)."""
    loop = asyncio.get_running_loop()
    main_task = asyncio.current_task()
    cancel_task: asyncio.Task[Any] | None = None
    sigterm_received = False
    handler_installed = False

    def _handle_sigterm() -> None:
        nonlocal cancel_task, sigterm_received
        if sigterm_received:
            return
        sigterm_received = True
        if on_sigterm is not None:
            cancel_task = on_sigterm(main_task)
        elif main_task is not None and not main_task.done():
            main_task.cancel()

    if os.name != "nt":
        try:
            loop.add_signal_handler(signal.SIGTERM, _handle_sigterm)
            handler_installed = True
        except (NotImplementedError, RuntimeError, ValueError):
            handler_installed = False
    try:
        try:
            return await coro_factory()
        finally:
            if handler_installed:
                try:
                    loop.remove_signal_handler(signal.SIGTERM)
                except (NotImplementedError, RuntimeError, ValueError):
                    pass
            if cancel_task is not None:
                try:
                    await cancel_task
                except Exception:
                    pass
    finally:
        if sigterm_received:
            raise asyncio.CancelledError()


async def _run_cli_job(
    runtime: JobRuntime,
    coro: Awaitable[_T],
    *,
    run_root: str | Path | None = None,
    job_id_holder: dict[str, str | None] | None = None,
) -> _T:
    """Run a CLI job coroutine with idempotent POSIX SIGTERM -> ``runtime.cancel`` handling."""

    def _cancel_active(main_task: asyncio.Task[Any] | None) -> asyncio.Task[Any] | None:
        active_id = job_id_holder.get("job_id") if job_id_holder is not None else None
        if active_id is not None and runtime.has_active_task(active_id, run_root=run_root):
            return asyncio.create_task(runtime.cancel(active_id, run_root=run_root))
        if main_task is not None and not main_task.done():
            main_task.cancel()
        return None

    return await _run_with_sigterm(lambda: coro, on_sigterm=_cancel_active)


def _cmd_remote_exec(args: argparse.Namespace) -> int:
    spec_data = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    api_key = os.environ.pop("COLAB_WORKER_API_KEY", None) or spec_data.get("api_key")
    base_url = str(spec_data.get("base_url") or "http://127.0.0.1:8000/v1")
    runtime = JobRuntime(
        base_url=base_url,
        shell_mode=spec_data.get("shell_mode"),
        compress_requests=bool(spec_data.get("compress_requests", False)),
        api_key=api_key,
        default_run_root_path=args.run_root,
    )
    holder: dict[str, str | None] = {
        "job_id": str(spec_data["job_id"]) if spec_data.get("job_id") else None
    }
    async def _exec_remote() -> dict[str, Any]:
        try:
            return await runtime.run_existing_spec(spec_data, run_root=args.run_root)
        finally:
            await runtime.aclose()

    try:
        res = asyncio.run(
            _run_cli_job(
                runtime,
                _exec_remote(),
                run_root=args.run_root,
                job_id_holder=holder,
            )
        )
    except asyncio.CancelledError:
        return 143
    return 0 if res.get("status") == "ok" else 1


def _cmd_cache(args: argparse.Namespace) -> int:
    if args.cache_action == "key" and not args.detect:
        env_values = _resolve_cache_env(args)
        key = compute_compile_cache_key(
            **{attr: env_values.get(env_name, "") for env_name, attr in _CACHE_DIM_ATTRS}
        )
        print(key)
        return 0

    server_dir = resolve_bundled_dir("server")
    script_path = (server_dir / "cache_sync.sh") if server_dir is not None else None
    if script_path is None or not script_path.is_file():
        print("cache_sync.sh not found in bundled or repo server directory.", file=sys.stderr)
        return 1

    bash_bin = resolve_windows_bash() if os.name == "nt" else shutil.which("bash")
    if not bash_bin:
        print("bash executable not found (install Git Bash on Windows).", file=sys.stderr)
        return 1

    # Single .env parser lives in cache_sync.sh: pass caller env + explicit non-None CLI flags only.
    child_env = dict(os.environ)
    child_env["MSYS_NO_PATHCONV"] = "1"
    child_env["MSYS2_ARG_CONV_EXCL"] = "*"
    child_env["CW_PYTHON"] = sys.executable

    for env_name, attr_name in _CACHE_DIM_ATTRS:
        cli_val = getattr(args, attr_name)
        if cli_val is not None:
            child_env[env_name] = str(cli_val)

    # Guard storage/release env assignments on non-None (SM-01) and pass as CLI flags
    # so CLI > caller env > PROFILE_ENV > defaults holds identically inside cache_sync.sh.
    cmd = [bash_bin, str(script_path), args.cache_action]
    if args.profile_env:
        cmd.extend(["--profile-env", args.profile_env])
    storage_flag_map = (
        ("--repo", args.repo),
        ("--tag", args.tag),
        ("--cache-dir", args.cache_dir),
        ("--flashinfer-cache-dir", args.flashinfer_cache_dir),
        ("--torchinductor-cache-dir", args.torchinductor_cache_dir),
    )
    for flag_name, cli_val in storage_flag_map:
        if cli_val is not None:
            cmd.extend([flag_name, cli_val])

    proc = subprocess.run(cmd, env=child_env, check=False)
    return proc.returncode


def _cmd_mcp(args: argparse.Namespace) -> int:
    # Lazy import keeps non-MCP CLI commands free of mcp/starlette/pydantic startup cost.
    from colab_worker.interfaces.mcp_server import MCPServerConfig, run_mcp_server

    cfg = MCPServerConfig(
        transport=args.transport,
        host=args.host,
        port=args.port,
        path=args.path,
        base_url=args.base_url,
        ssh_target=args.ssh_target,
        tailscale_tag=args.tailscale_tag,
        tailscale_port=args.tailscale_port,
        tailscale_user=args.tailscale_user,
        profiles_dir=args.profiles_dir,
        shell_mode=args.shell,
        compress_requests=args.compress_requests,
        run_root=args.run_root,
        remote_run_root=args.remote_run_root,
        remote_python=args.remote_python,
    )
    run_mcp_server(cfg)
    return 0


def _add_remote_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--ssh-target", default=None)
    parser.add_argument("--remote-run-root", default=None)
    parser.add_argument("--remote-python", default=None)


def _add_endpoint_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--tailscale-tag", default=None)
    parser.add_argument("--tailscale-port", type=int, default=None)
    parser.add_argument("--tailscale-user", default="root")
    _add_remote_flags(parser)


def _add_runtime_flags(parser: argparse.ArgumentParser) -> None:
    _add_endpoint_flags(parser)
    parser.add_argument("--run-root", default=None)
    parser.add_argument("--shell", choices=("auto", "bash", "powershell"), default=None)
    parser.add_argument("--compress-requests", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--profiles-dir", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--json", action="store_true")


def _add_execution_flags(parser: argparse.ArgumentParser) -> None:
    _add_runtime_flags(parser)
    parser.add_argument("--plane", choices=("local", "remote"), default="local")
    parser.add_argument("--no-wait", action="store_true")
    parser.add_argument("--workspace", choices=("inherit", "worktree"), default="inherit")
    parser.add_argument("--no-persist", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``cw`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="cw",
        description="colab-worker CLI (presets, run, workflow, jobs, cache, mcp).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_presets = sub.add_parser("presets", help="List discovered black-box Preset names.")
    p_presets.add_argument("--profiles-dir", default=None, help="Directory containing <model>/presets.json.")
    p_presets.add_argument("--json", action="store_true", help="Emit JSON array output.")
    p_presets.set_defaults(handler=_cmd_presets)

    p_run = sub.add_parser("run", help="Dispatch a single subagent task via JobRuntime.")
    p_run.add_argument("--target-root", required=True)
    p_run.add_argument("--preset", required=True)
    p_run.add_argument("--prompt", default=None)
    p_run.add_argument("--prompt-file", default=None)
    p_run.add_argument("--schema-file", default=None)
    p_run.add_argument("--permission-mode", choices=("read_only", "coding"), default="read_only")
    p_run.add_argument("--allowed-root", action="append", default=None, help="Additional read-only reference root (repeatable).")
    p_run.add_argument("--trajectory", default=None)
    _add_execution_flags(p_run)
    p_run.set_defaults(handler=_cmd_run)

    p_wf = sub.add_parser("workflow", help="Execute a workflow script via JobRuntime.")
    p_wf.add_argument("--target-root", required=True)
    p_wf.add_argument("--preset", required=True)
    p_wf.add_argument("--script", default=None)
    p_wf.add_argument("--script-file", default=None)
    p_wf.add_argument("--args", default=None)
    p_wf.add_argument("--args-file", default=None)
    p_wf.add_argument("--permission-mode", choices=("read_only", "coding"), default="read_only")
    p_wf.add_argument("--allowed-root", action="append", default=None, help="Additional read-only reference root (repeatable).")
    p_wf.add_argument("--model-map", default=None)
    p_wf.add_argument("--trajectory", default=None)
    _add_execution_flags(p_wf)
    p_wf.set_defaults(handler=_cmd_workflow)

    p_jobs = sub.add_parser("jobs", help="Inspect, resume, cancel, or clean up persisted jobs.")
    jobs_sub = p_jobs.add_subparsers(dest="jobs_action", required=True)

    pj_list = jobs_sub.add_parser("list", help="List jobs in run_root.")
    pj_list.add_argument("--run-root", default=None)
    pj_list.add_argument("--json", action="store_true")
    pj_list.set_defaults(handler=_cmd_jobs)

    pj_status = jobs_sub.add_parser("status", help="Show job meta.json status (syncs remote jobs).")
    pj_status.add_argument("job_id")
    pj_status.add_argument("--run-root", default=None)
    _add_remote_flags(pj_status)
    pj_status.add_argument("--json", action="store_true")
    pj_status.set_defaults(handler=_cmd_jobs)

    pj_result = jobs_sub.add_parser("result", help="Show job result.json (auto-syncs running remote jobs).")
    pj_result.add_argument("job_id")
    pj_result.add_argument("--run-root", default=None)
    _add_remote_flags(pj_result)
    pj_result.add_argument("--json", action="store_true")
    pj_result.set_defaults(handler=_cmd_jobs)

    pj_resume = jobs_sub.add_parser("resume", help="Resume a resumable subagent job.")
    pj_resume.add_argument("job_id")
    pj_resume.add_argument("--prompt", default=None)
    pj_resume.add_argument("--prompt-file", default=None)
    pj_resume.add_argument("--no-wait", action="store_true")
    _add_runtime_flags(pj_resume)
    pj_resume.set_defaults(handler=_cmd_jobs)

    pj_cancel = jobs_sub.add_parser("cancel", help="Cancel a job.")
    pj_cancel.add_argument("job_id")
    pj_cancel.add_argument("--run-root", default=None)
    _add_remote_flags(pj_cancel)
    pj_cancel.add_argument("--json", action="store_true")
    pj_cancel.set_defaults(handler=_cmd_jobs)

    pj_cleanup = jobs_sub.add_parser("cleanup", help="Clean up a job's worktree (and optionally dir).")
    pj_cleanup.add_argument("job_id")
    pj_cleanup.add_argument("--run-root", default=None)
    pj_cleanup.add_argument("--remove-dir", action="store_true")
    pj_cleanup.add_argument("--json", action="store_true")
    pj_cleanup.set_defaults(handler=_cmd_jobs)

    p_remote_exec = sub.add_parser("_remote-exec", help=argparse.SUPPRESS)
    p_remote_exec.add_argument("--spec", required=True)
    p_remote_exec.add_argument("--run-root", required=True)
    p_remote_exec.set_defaults(handler=_cmd_remote_exec)

    p_cache = sub.add_parser(
        "cache",
        help="Compute deterministic 7-dim Compile Cache Keys (use --detect to probe host via cache_sync.sh) or sync caches.",
    )
    p_cache.add_argument("cache_action", choices=("key", "pull", "push"))
    p_cache.add_argument(
        "--detect",
        action="store_true",
        help="Delegate 'cache key' host probing (GPU/torch/vllm/cuda/python) to server/cache_sync.sh.",
    )
    p_cache.add_argument("--profile-env", default=None)
    p_cache.add_argument("--repo", default=None)
    p_cache.add_argument("--tag", default=None)
    p_cache.add_argument("--cache-dir", default=None)
    p_cache.add_argument("--flashinfer-cache-dir", default=None)
    p_cache.add_argument("--torchinductor-cache-dir", default=None)
    for _env_name, attr_name in _CACHE_DIM_ATTRS:
        p_cache.add_argument(f"--{attr_name.replace('_', '-')}", default=None)
    p_cache.set_defaults(handler=_cmd_cache)

    p_mcp = sub.add_parser(
        "mcp",
        help="Run the thin async MCP server over stdio (default) or streamable-http.",
    )
    p_mcp.add_argument("--transport", choices=("stdio", "streamable-http"), default="stdio")
    p_mcp.add_argument("--host", default="127.0.0.1")
    p_mcp.add_argument("--port", type=int, default=8765)
    p_mcp.add_argument("--path", default="/mcp")
    p_mcp.add_argument("--tailscale-tag", default=None)
    p_mcp.add_argument("--tailscale-port", type=int, default=None)
    p_mcp.add_argument("--tailscale-user", default=None)
    p_mcp.add_argument("--base-url", default=None)
    p_mcp.add_argument("--ssh-target", default=None)
    p_mcp.add_argument("--profiles-dir", default=None)
    p_mcp.add_argument("--shell", choices=("auto", "bash", "powershell"), default=None)
    p_mcp.add_argument("--compress-requests", action=argparse.BooleanOptionalAction, default=None)
    p_mcp.add_argument("--run-root", default=None)
    p_mcp.add_argument("--remote-run-root", default=None)
    p_mcp.add_argument("--remote-python", default=None)
    p_mcp.set_defaults(handler=_cmd_mcp)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``cw`` and ``python -m colab_worker``."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
