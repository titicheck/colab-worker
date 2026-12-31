"""Free single-task and dynamic concurrent fan-out dispatcher over core.worker."""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from colab_worker.core.client import InferenceClient, ProfileRegistry
from colab_worker.core.tools.builtins import ProcessTracker, bind_process_tracker
from colab_worker.core.tools.registry import PermissionMode, ToolRegistry
from colab_worker.core.trajectory import TrajectoryWriter, summarize_workers
from colab_worker.core.worker import (
    RuntimeHooks,
    WorkerPolicy,
    WorkerResult,
    run_worker,
)


async def _await_any(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


@asynccontextmanager
async def mechanism_context(
    *,
    policy: WorkerPolicy | None = None,
    trajectory_path: str | Path | None = None,
    trajectory_writer: TrajectoryWriter | None = None,
    hooks: RuntimeHooks | None = None,
) -> AsyncIterator[tuple[TrajectoryWriter | None, RuntimeHooks, ProcessTracker]]:
    """Shared lifecycle context owning trajectory writer and ProcessTracker binding."""
    policy_flush = (
        policy.trajectory_flush_each_turn
        if policy is not None
        else True
    )
    owns_writer = trajectory_path is not None and trajectory_writer is None
    active_writer = (
        TrajectoryWriter(trajectory_path, flush_each_turn=policy_flush)
        if owns_writer and trajectory_path is not None
        else trajectory_writer
    )

    base_hooks = hooks or RuntimeHooks()
    exc_active = False
    try:
        with bind_process_tracker(base_hooks.process_tracker) as shared_tracker:
            effective_hooks = replace(base_hooks, process_tracker=shared_tracker)
            yield active_writer, effective_hooks, shared_tracker
    except BaseException:
        exc_active = True
        raise
    finally:
        if owns_writer and active_writer is not None:
            try:
                active_writer.close()
            except OSError:
                if not exc_active:
                    raise


async def run_concurrent_fail_fast(
    items: Sequence[Any],
    fn: Callable[[Any], Any],
    *,
    tracker: ProcessTracker | None = None,
) -> list[Any]:
    """Run ``fn(item)`` concurrently, cancelling siblings and killing ``tracker`` on first error."""
    if not items:
        return []

    tasks: list[asyncio.Task[Any]] = []
    try:
        for item in items:
            raw = fn(item)
            tasks.append(asyncio.create_task(_await_any(raw)))

        pending: set[asyncio.Task[Any]] = set(tasks)
        first_exc: BaseException | None = None
        while pending:
            done, pending = await asyncio.wait(
                pending,
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in tasks:
                if task not in done:
                    continue
                if task.cancelled():
                    first_exc = asyncio.CancelledError()
                    break
                exc = task.exception()
                if exc is not None:
                    first_exc = exc
                    break
            if first_exc is not None:
                raise first_exc

        return [task.result() for task in tasks]
    except BaseException:
        if tracker is not None:
            tracker.kill_all()
        remaining = [task for task in tasks if not task.done()]
        for task in remaining:
            task.cancel()
        if remaining:
            await asyncio.gather(*remaining, return_exceptions=True)
        raise


@dataclass(frozen=True)
class TaskSpec:
    """Self-contained task specification for ``dispatch_many``."""

    prompt: str
    preset: str | None = None
    json_schema: dict[str, Any] | None = None
    role: str = "worker"
    operator: str = "dispatch"
    system_prompt: str | None = None
    permission_mode: PermissionMode | None = None


@dataclass
class DispatchResult:
    """Aggregated outcome returned by ``dispatch_many``."""

    results: list[WorkerResult]
    summary: dict[str, Any]
    elapsed_s: float


async def dispatch_one(
    base_url: str,
    target_root: str | Path,
    preset: str,
    prompt: str,
    *,
    json_schema: dict[str, Any] | None = None,
    permission_mode: PermissionMode = "read_only",
    registry: ToolRegistry | None = None,
    policy: WorkerPolicy | None = None,
    system_prompt: str | None = None,
    role: str = "worker",
    operator: str = "dispatch",
    allowed_roots: Sequence[str | Path] | None = None,
    profile_registry: ProfileRegistry | None = None,
    client: InferenceClient | None = None,
    trajectory_path: str | Path | None = None,
    trajectory_writer: TrajectoryWriter | None = None,
    api_key: str | None = None,
    model: str | None = None,
    hooks: RuntimeHooks | None = None,
    initial_messages: Sequence[dict[str, Any]] | None = None,
) -> WorkerResult:
    """Dispatch a single task through ``core.worker.run_worker``."""
    async with mechanism_context(
        policy=policy,
        trajectory_path=trajectory_path,
        trajectory_writer=trajectory_writer,
        hooks=hooks,
    ) as (active_writer, effective_hooks, _shared_tracker):
        return await run_worker(
            base_url=base_url,
            target_root=target_root,
            preset=preset,
            prompt=prompt,
            json_schema=json_schema,
            permission_mode=permission_mode,
            registry=registry,
            policy=policy,
            system_prompt=system_prompt,
            role=role,
            operator=operator,
            allowed_roots=allowed_roots,
            profile_registry=profile_registry,
            client=client,
            trajectory_writer=active_writer,
            api_key=api_key,
            model=model,
            hooks=effective_hooks,
            initial_messages=initial_messages,
        )


async def dispatch_many(
    base_url: str,
    target_root: str | Path,
    tasks: Sequence[TaskSpec],
    *,
    default_preset: str,
    permission_mode: PermissionMode = "read_only",
    registry: ToolRegistry | None = None,
    policy: WorkerPolicy | None = None,
    allowed_roots: Sequence[str | Path] | None = None,
    profile_registry: ProfileRegistry | None = None,
    client: InferenceClient | None = None,
    trajectory_path: str | Path | None = None,
    trajectory_writer: TrajectoryWriter | None = None,
    api_key: str | None = None,
    model: str | None = None,
    hooks: RuntimeHooks | None = None,
) -> DispatchResult:
    """Concurrently fan out ``tasks`` with fail-fast sibling cancellation.

    Preserves input order on success. If any task raises, cancels remaining
    sibling tasks cleanly and re-raises the first error (in input order)
    without swallowing failures.
    """
    started = time.monotonic()
    async with mechanism_context(
        policy=policy,
        trajectory_path=trajectory_path,
        trajectory_writer=trajectory_writer,
        hooks=hooks,
    ) as (active_writer, effective_hooks, shared_tracker):
        if not tasks:
            return DispatchResult(
                results=[],
                summary=summarize_workers([]),
                elapsed_s=time.monotonic() - started,
            )

        async def _launch_spec(spec: TaskSpec) -> WorkerResult:
            return await run_worker(
                base_url=base_url,
                target_root=target_root,
                preset=spec.preset if spec.preset is not None else default_preset,
                prompt=spec.prompt,
                json_schema=spec.json_schema,
                permission_mode=(
                    spec.permission_mode if spec.permission_mode is not None else permission_mode
                ),
                registry=registry,
                policy=policy,
                system_prompt=spec.system_prompt,
                role=spec.role,
                operator=spec.operator,
                allowed_roots=allowed_roots,
                profile_registry=profile_registry,
                client=client,
                trajectory_writer=active_writer,
                api_key=api_key,
                model=model,
                hooks=effective_hooks,
            )

        results = await run_concurrent_fail_fast(
            tasks,
            _launch_spec,
            tracker=shared_tracker,
        )
        summary = summarize_workers([res.summary for res in results])
        return DispatchResult(
            results=results,
            summary=summary,
            elapsed_s=time.monotonic() - started,
        )
