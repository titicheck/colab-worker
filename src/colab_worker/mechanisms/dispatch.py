"""Free single-task and dynamic concurrent fan-out dispatcher over core.worker."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from colab_worker.core.client import InferenceClient, ProfileRegistry
from colab_worker.core.tools.builtins import ProcessTracker
from colab_worker.core.tools.registry import PermissionMode, ToolRegistry
from colab_worker.core.trajectory import TrajectoryWriter, summarize_workers
from colab_worker.core.worker import (
    AdaptiveConcurrencyController,
    RuntimeHooks,
    WorkerPolicy,
    WorkerResult,
    get_concurrency_controller,
    run_worker,
)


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
    include_batch_search_alias: bool = False,
    profile_registry: ProfileRegistry | None = None,
    client: InferenceClient | None = None,
    controller: AdaptiveConcurrencyController | None = None,
    trajectory_path: str | Path | None = None,
    trajectory_writer: TrajectoryWriter | None = None,
    api_key: str | None = None,
    model: str | None = None,
    hooks: RuntimeHooks | None = None,
    initial_messages: Sequence[dict[str, Any]] | None = None,
) -> WorkerResult:
    """Dispatch a single task through ``core.worker.run_worker``."""
    active_controller = (
        controller
        if controller is not None
        else get_concurrency_controller(base_url)  # [UNVERIFIED] — see docs/research/01-qwen4-multiturn-benchmark.md §8
    )
    policy_flush = (
        policy.trajectory_flush_each_turn
        if policy is not None
        else True  # [UNVERIFIED] — see docs/research/01-qwen4-multiturn-benchmark.md §8
    )

    owns_writer = trajectory_path is not None and trajectory_writer is None
    active_writer = (
        TrajectoryWriter(trajectory_path, flush_each_turn=policy_flush)
        if owns_writer and trajectory_path is not None
        else trajectory_writer
    )
    try:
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
            include_batch_search_alias=include_batch_search_alias,
            profile_registry=profile_registry,
            client=client,
            controller=active_controller,
            trajectory_writer=active_writer,
            api_key=api_key,
            model=model,
            hooks=hooks,
            initial_messages=initial_messages,
        )
    finally:
        if owns_writer and active_writer is not None:
            active_writer.close()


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
    include_batch_search_alias: bool = False,
    profile_registry: ProfileRegistry | None = None,
    client: InferenceClient | None = None,
    controller: AdaptiveConcurrencyController | None = None,
    trajectory_path: str | Path | None = None,
    trajectory_writer: TrajectoryWriter | None = None,
    api_key: str | None = None,
    model: str | None = None,
    hooks: RuntimeHooks | None = None,
) -> DispatchResult:
    """Concurrently fan out ``tasks`` through one shared concurrency controller.

    Preserves input order on success. If any task raises, cancels remaining
    sibling tasks cleanly and re-raises the first error (in input order)
    without swallowing failures.
    """
    started = time.monotonic()
    active_controller = (
        controller
        if controller is not None
        else get_concurrency_controller(base_url)  # [UNVERIFIED] — see docs/research/01-qwen4-multiturn-benchmark.md §8
    )
    policy_flush = (
        policy.trajectory_flush_each_turn
        if policy is not None
        else True  # [UNVERIFIED] — see docs/research/01-qwen4-multiturn-benchmark.md §8
    )

    owns_writer = trajectory_path is not None and trajectory_writer is None
    active_writer = (
        TrajectoryWriter(trajectory_path, flush_each_turn=policy_flush)
        if owns_writer and trajectory_path is not None
        else trajectory_writer
    )

    base_hooks = hooks or RuntimeHooks()
    shared_tracker = (
        base_hooks.process_tracker
        if base_hooks.process_tracker is not None
        else ProcessTracker()
    )
    effective_hooks = replace(base_hooks, process_tracker=shared_tracker)

    try:
        if not tasks:
            return DispatchResult(
                results=[],
                summary=summarize_workers([]),
                elapsed_s=time.monotonic() - started,
            )

        running: list[asyncio.Task[WorkerResult]] = []
        try:
            for spec in tasks:
                coro = run_worker(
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
                    include_batch_search_alias=include_batch_search_alias,
                    profile_registry=profile_registry,
                    client=client,
                    controller=active_controller,
                    trajectory_writer=active_writer,
                    api_key=api_key,
                    model=model,
                    hooks=effective_hooks,
                )
                running.append(asyncio.create_task(coro))

            done, pending = await asyncio.wait(
                running,
                return_when=asyncio.FIRST_EXCEPTION,
            )
            first_exc: BaseException | None = None
            for task in running:
                if task in done and not task.cancelled():
                    exc = task.exception()
                    if exc is not None:
                        first_exc = exc
                        break

            if first_exc is not None:
                shared_tracker.kill_all()
                for task in pending:
                    task.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
                raise first_exc

            results = [task.result() for task in running]
            summary = summarize_workers([res.summary for res in results])
            return DispatchResult(
                results=results,
                summary=summary,
                elapsed_s=time.monotonic() - started,
            )
        except BaseException:
            shared_tracker.kill_all()
            remaining = [task for task in running if not task.done()]
            for task in remaining:
                task.cancel()
            if remaining:
                await asyncio.gather(*remaining, return_exceptions=True)
            raise
    finally:
        if owns_writer and active_writer is not None:
            active_writer.close()
