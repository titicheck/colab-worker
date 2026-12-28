"""Code-constrained run_workflow engine built strictly on core.worker."""

from __future__ import annotations

import ast
import asyncio
import builtins
import contextvars
import inspect
import io
import json
import re
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from colab_worker.core.client import InferenceClient, ProfileRegistry
from colab_worker.core.tools.builtins import ProcessTracker, register_builtin_tools
from colab_worker.core.tools.registry import PermissionMode, ToolRegistry
from colab_worker.core.trajectory import TrajectoryWriter, WorkerSummary, summarize_workers
from colab_worker.core.worker import (
    AdaptiveConcurrencyController,
    RuntimeHooks,
    WorkerPolicy,
    WorkerResult,
    get_concurrency_controller,
    run_worker,
)

_DENIED_RE = re.compile(
    r"not permitted|outside allowed|path escape|denied|disallowed|forbidden",
    re.IGNORECASE,
)


class WorkflowError(RuntimeError):
    """Base error raised by the workflow engine."""


class BudgetExceeded(WorkflowError):
    """Raised when a ``with_budget`` token, agent, or wall-clock cap is breached."""


class ToolError(WorkflowError):
    """Raised when ``call_tool`` fails or is denied by Permission Mode / PathJail."""

    def __init__(self, tool: str, message: str, *, denied: bool = False) -> None:
        super().__init__(f"Tool '{tool}' failed: {message}")
        self.tool = tool
        self.message = message
        self.denied = denied


class WorkflowExecutionError(WorkflowError):
    """Raised when a workflow script fails, carrying partial logs and telemetry."""

    def __init__(
        self,
        message: str,
        *,
        logs: list[str],
        output: str,
        workers: list[WorkerSummary],
        summary: dict[str, Any],
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(message)
        self.logs = logs
        self.output = output
        self.workers = workers
        self.summary = summary
        self.cause = cause


@dataclass
class WorkflowResult:
    """Structured outcome returned by ``run_workflow``."""

    status: str
    value: Any
    output: str
    logs: list[str]
    workers: list[WorkerSummary]
    summary: dict[str, Any]
    elapsed_s: float
    trajectory_path: str | None = None


class _LazyAwaitable:
    """Reusable lazy awaitable wrapper ensuring nothing runs until awaited."""

    def __init__(self, factory: Callable[[], Awaitable[Any]]) -> None:
        self._factory = factory
        self._task: asyncio.Task[Any] | None = None
        self._done = False
        self._has_result = False
        self._result: Any = None
        self._error: BaseException | None = None

    async def _run(self) -> Any:
        if self._has_result:
            return self._result
        if self._error is not None:
            raise self._error
        try:
            value = await self._factory()
        except BaseException as exc:
            self._error = exc
            self._done = True
            raise
        self._result = value
        self._has_result = True
        self._done = True
        return value

    def __await__(self) -> Any:
        if self._has_result:
            return self._return_cached().__await__()
        if self._error is not None:
            return self._raise_cached().__await__()
        if self._task is None:
            self._task = asyncio.create_task(self._run())
        return self._task.__await__()

    async def _return_cached(self) -> Any:
        return self._result

    async def _raise_cached(self) -> Any:
        assert self._error is not None
        raise self._error


@dataclass
class _BudgetScope:
    """Mutable token/agent/time accounting scope tracked via ``contextvars``."""

    max_tokens: int | None = None
    max_agents: int | None = None
    max_seconds: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    agent_count: int = 0
    started_at: float = field(default_factory=time.monotonic)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def check_before_agent(self) -> None:
        if self.max_agents is not None and self.agent_count >= self.max_agents:
            raise BudgetExceeded(
                f"Agent budget exceeded: {self.agent_count}/{self.max_agents} agents already started."
            )
        if self.max_tokens is not None and self.total_tokens >= self.max_tokens:
            raise BudgetExceeded(
                f"Token budget exceeded: {self.total_tokens}/{self.max_tokens} tokens used."
            )
        if self.max_seconds is not None and (time.monotonic() - self.started_at) > self.max_seconds:
            raise BudgetExceeded(
                f"Time budget exceeded: max_seconds={self.max_seconds}s."
            )

    def record_worker(self, input_tokens: int, output_tokens: int) -> None:
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        if self.max_tokens is not None and self.total_tokens > self.max_tokens:
            raise BudgetExceeded(
                f"Token budget exceeded: {self.total_tokens}/{self.max_tokens} tokens used."
            )


def _parse_schema(schema: dict[str, Any] | str | None) -> dict[str, Any] | None:
    if schema is None:
        return None
    if isinstance(schema, dict):
        return schema
    if isinstance(schema, str):
        try:
            parsed = json.loads(schema)
        except json.JSONDecodeError as exc:
            raise WorkflowError(f"Invalid JSON schema string: {exc}") from exc
        if not isinstance(parsed, dict):
            raise WorkflowError(
                f"JSON schema string must decode to an object, got {type(parsed).__name__}."
            )
        return parsed
    raise WorkflowError(f"Unsupported schema type: {type(schema).__name__}.")


def _format_tokens(input_tokens: int, output_tokens: int) -> dict[str, int]:
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cache_read_tokens": 0,
        "total_tokens": input_tokens + output_tokens,
    }


def _summary_token_totals(summary: WorkerSummary) -> tuple[int, int]:
    input_tokens = sum(t.prompt_tokens for t in summary.turns)
    output_tokens = sum(t.completion_tokens for t in summary.turns)
    return input_tokens, output_tokens


def _resolve_preset(
    model: str | None,
    default_preset: str,
    model_map: Mapping[str, str] | None,
) -> str:
    if model is None or model == "inherit":
        return default_preset
    if model_map and model in model_map:
        return model_map[model]
    return model


def _is_denied_error(message: str) -> bool:
    return bool(_DENIED_RE.search(message))


def _call_budget_target(fn: Callable[..., Any], scope: _BudgetScope) -> Any:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn()
    positional = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    if has_varargs or len(positional) >= 1:
        # Call with scope only when 1 required positional arg or explicit single parameter.
        required_pos = [p for p in positional if p.default is inspect.Parameter.empty]
        if required_pos or len(positional) == 1:
            return fn(scope)
    return fn()


async def _await_any(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


def _build_multiturn_prompt(
    standing_prompt: str | None,
    history: list[tuple[str, str]],
    turn_prompt: str,
) -> str:
    parts: list[str] = []
    if standing_prompt:
        parts.append(standing_prompt.strip())
    if history:
        prior_lines = ["Prior turns:"]
        for idx, (u_msg, a_msg) in enumerate(history, start=1):
            prior_lines.append(f"Turn {idx} User: {u_msg}")
            prior_lines.append(f"Turn {idx} Assistant: {a_msg}")
        parts.append("\n".join(prior_lines))
    parts.append(turn_prompt.strip())
    return "\n\n".join(p for p in parts if p)


async def _run_concurrent_fail_fast(
    items: Sequence[Any],
    fn: Callable[[Any], Any],
) -> list[Any]:
    if not items:
        return []

    tasks: list[asyncio.Task[Any]] = []
    try:
        for item in items:
            raw = fn(item)
            tasks.append(asyncio.create_task(_await_any(raw)))

        done, pending = await asyncio.wait(
            tasks,
            return_when=asyncio.FIRST_EXCEPTION,
        )
        first_exc: BaseException | None = None
        for task in tasks:
            if task in done and not task.cancelled():
                exc = task.exception()
                if exc is not None:
                    first_exc = exc
                    break

        if first_exc is not None:
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            raise first_exc

        return [task.result() for task in tasks]
    except BaseException:
        remaining = [task for task in tasks if not task.done()]
        for task in remaining:
            task.cancel()
        if remaining:
            await asyncio.gather(*remaining, return_exceptions=True)
        raise


class _AgentHandle:
    """Lazy handle supporting either single-use ``await a`` or multi-turn ``await a(prompt)``."""

    def __init__(
        self,
        *,
        executor: Callable[[str, dict[str, Any] | None, str, str, str], Awaitable[WorkerResult]],
        prompt: str | None,
        schema: dict[str, Any] | None,
        role: str,
        operator: str,
        preset: str,
    ) -> None:
        self._executor = executor
        self._standing_prompt = prompt
        self._default_schema = schema
        self._role = role
        self._operator = operator
        self._preset = preset

        self._awaited_directly = False
        self._called_multiturn = False
        self._single_awaitable: _LazyAwaitable | None = None
        self._history: list[tuple[str, str]] = []
        self._turn_lock: Any = None
        self._turn_lock_loop: Any = None

        self.input_tokens: int = 0
        self.output_tokens: int = 0

    def _get_turn_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._turn_lock is None or self._turn_lock_loop is not loop:
            self._turn_lock = asyncio.Lock()
            self._turn_lock_loop = loop
        return self._turn_lock

    def _record_usage(self, summary: WorkerSummary) -> None:
        inp, out = _summary_token_totals(summary)
        self.input_tokens += inp
        self.output_tokens += out

    def __await__(self) -> Any:
        if self._called_multiturn:
            raise WorkflowError(
                "Cannot await an AgentHandle directly after calling it for multi-turn execution."
            )
        self._awaited_directly = True
        if self._single_awaitable is None:
            async def _run_once() -> Any:
                if self._standing_prompt is None:
                    raise WorkflowError("Single-use agent() handle requires a prompt.")
                res = await self._executor(
                    self._standing_prompt,
                    self._default_schema,
                    self._role,
                    self._operator,
                    self._preset,
                )
                self._record_usage(res.summary)
                return res.result if self._default_schema is not None else res.text

            self._single_awaitable = _LazyAwaitable(_run_once)
        return self._single_awaitable.__await__()

    def __call__(
        self,
        turn_prompt: str,
        turn_schema: dict[str, Any] | str | None = None,
    ) -> _LazyAwaitable:
        if self._awaited_directly:
            raise WorkflowError(
                "Cannot call an AgentHandle for multi-turn execution after awaiting it directly."
            )
        self._called_multiturn = True
        parsed_schema = (
            _parse_schema(turn_schema) if turn_schema is not None else self._default_schema
        )

        async def _run_turn() -> Any:
            async with self._get_turn_lock():
                effective_prompt = _build_multiturn_prompt(
                    self._standing_prompt,
                    self._history,
                    turn_prompt,
                )
                res = await self._executor(
                    effective_prompt,
                    parsed_schema,
                    self._role,
                    self._operator,
                    self._preset,
                )
                self._record_usage(res.summary)
                self._history.append((turn_prompt, res.text))
                return res.result if parsed_schema is not None else res.text

        return _LazyAwaitable(_run_turn)


async def run_workflow(
    *,
    base_url: str,
    target_root: str | Path,
    default_preset: str,
    script: str | None = None,
    script_path: str | Path | None = None,
    args: Mapping[str, Any] | None = None,
    permission_mode: PermissionMode = "read_only",
    registry: ToolRegistry | None = None,
    policy: WorkerPolicy | None = None,
    allowed_roots: Sequence[str | Path] | None = None,
    include_batch_search_alias: bool = False,
    model_map: Mapping[str, str] | None = None,
    profile_registry: ProfileRegistry | None = None,
    client: InferenceClient | None = None,
    controller: AdaptiveConcurrencyController | None = None,
    trajectory_path: str | Path | None = None,
    trajectory_writer: TrajectoryWriter | None = None,
    api_key: str | None = None,
    model: str | None = None,
    on_log: Callable[[str], Any] | None = None,
    on_phase: Callable[[str], Any] | None = None,
    hooks: RuntimeHooks | None = None,
) -> WorkflowResult:
    """Execute a top-level ``await`` workflow script over ``core.worker.run_worker``.

    Enforces a single shared ``AdaptiveConcurrencyController`` across all
    agents (including arbitrarily nested ``parallel()`` calls) and unconditionally
    flushes Trajectory telemetry in ``finally:`` even when a step raises.
    """
    if (script is None) == (script_path is None):
        raise ValueError("Specify exactly one of 'script' or 'script_path'.")

    if script_path is not None:
        resolved_script_path = Path(script_path)
        source = resolved_script_path.read_text(encoding="utf-8")
        filename = str(resolved_script_path)
    else:
        assert script is not None
        source = script
        filename = "<workflow>"

    started = time.monotonic()
    conversation_id = uuid.uuid4().hex
    resolved_root = str(Path(target_root).resolve())
    effective_roots = allowed_roots if allowed_roots is not None else [target_root]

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
    if active_writer is not None and active_writer.flush_each_turn != policy_flush:
        active_writer.flush_each_turn = policy_flush

    base_hooks = hooks or RuntimeHooks()
    shared_tracker = (
        base_hooks.process_tracker
        if base_hooks.process_tracker is not None
        else ProcessTracker()
    )
    effective_hooks = replace(base_hooks, process_tracker=shared_tracker)

    if registry is not None:
        tool_registry = registry
    else:
        tool_registry = ToolRegistry(permission_mode=permission_mode)
        register_builtin_tools(
            tool_registry,
            effective_roots,
            include_batch_search_alias=include_batch_search_alias,
            shell_mode=effective_hooks.shell_mode,
            process_tracker=shared_tracker,
        )

    logs: list[str] = []
    output_buf = io.StringIO()
    workers: list[WorkerSummary] = []
    workflow_input_tokens = 0
    workflow_output_tokens = 0
    current_phase = ""
    active_budgets: contextvars.ContextVar[tuple[_BudgetScope, ...]] = contextvars.ContextVar(
        f"colab_worker_budgets_{conversation_id}",
        default=(),
    )

    terminal_status = "error"
    terminal_error: str | None = None

    def _emit(event: dict[str, Any]) -> None:
        if active_writer is None:
            return
        active_writer.record(event)

    def _phase(name: str) -> None:
        nonlocal current_phase
        current_phase = str(name)
        line = f"[phase] {current_phase}"
        logs.append(line)
        _emit({"event": "phase", "phase": current_phase, "conversation_id": conversation_id})
        if on_phase is not None:
            on_phase(current_phase)

    def _log(*items: Any) -> None:
        line = " ".join(str(item) for item in items)
        logs.append(line)
        _emit({"event": "log", "message": line, "phase": current_phase, "conversation_id": conversation_id})
        if on_log is not None:
            on_log(line)

    def _captured_print(
        *objects: Any,
        sep: str = " ",
        end: str = "\n",
        file: Any = None,
        flush: bool = False,
    ) -> None:
        if file is not None:
            builtins.print(*objects, sep=sep, end=end, file=file, flush=flush)
            return
        output_buf.write(sep.join(str(obj) for obj in objects))
        output_buf.write(end)

    async def _execute_agent(
        effective_prompt: str,
        parsed_schema: dict[str, Any] | None,
        role: str,
        operator: str,
        preset: str,
    ) -> WorkerResult:
        nonlocal workflow_input_tokens, workflow_output_tokens

        scopes = active_budgets.get()
        for scope in scopes:
            scope.check_before_agent()
        for scope in scopes:
            scope.agent_count += 1

        res = await run_worker(
            base_url=base_url,
            target_root=target_root,
            preset=preset,
            prompt=effective_prompt,
            json_schema=parsed_schema,
            permission_mode=permission_mode,
            registry=registry,
            policy=policy,
            role=role,
            operator=operator,
            allowed_roots=effective_roots,
            include_batch_search_alias=include_batch_search_alias,
            profile_registry=profile_registry,
            client=client,
            controller=active_controller,
            trajectory_writer=active_writer,
            api_key=api_key,
            model=model,
            hooks=effective_hooks,
        )
        workers.append(res.summary)
        inp, out = _summary_token_totals(res.summary)
        workflow_input_tokens += inp
        workflow_output_tokens += out
        for scope in scopes:
            scope.record_worker(inp, out)
        return res

    def _agent(
        prompt: str | None = None,
        schema: dict[str, Any] | str | None = None,
        role: str | None = None,
        type_name: str = "self",
        workspace: str = "inherit",
        model: str | None = None,
    ) -> _AgentHandle:
        del workspace  # Inherit workflow target_root without mutating unrelated workspaces.
        parsed_schema = _parse_schema(schema)
        resolved_preset = _resolve_preset(model, default_preset, model_map)
        effective_role = role or type_name or "worker"
        effective_operator = role or type_name or "workflow_agent"
        return _AgentHandle(
            executor=_execute_agent,
            prompt=prompt,
            schema=parsed_schema,
            role=effective_role,
            operator=effective_operator,
            preset=resolved_preset,
        )

    def _parallel(items: Iterable[Any], fn: Callable[[Any], Any]) -> _LazyAwaitable:
        item_list = list(items)
        return _LazyAwaitable(lambda: _run_concurrent_fail_fast(item_list, fn))

    def _pipeline(items: Iterable[Any], fn: Callable[[Any], Any]) -> _LazyAwaitable:
        item_list = list(items)

        async def _run_sequential() -> list[Any]:
            results: list[Any] = []
            for item in item_list:
                results.append(await _await_any(fn(item)))
            return results

        return _LazyAwaitable(_run_sequential)

    def _call_tool(name: str, **kwargs: Any) -> _LazyAwaitable:
        async def _run_tool() -> Any:
            res = await tool_registry.call(name, kwargs)
            if res.is_error:
                msg = res.error_message or res.output
                raise ToolError(tool=name, message=msg, denied=_is_denied_error(msg))
            return res.output

        return _LazyAwaitable(_run_tool)

    def _tokens_used(target: Any = None) -> dict[str, int]:
        if target is None:
            return _format_tokens(workflow_input_tokens, workflow_output_tokens)
        if isinstance(target, _AgentHandle):
            return _format_tokens(target.input_tokens, target.output_tokens)
        if isinstance(target, _BudgetScope):
            return _format_tokens(target.input_tokens, target.output_tokens)
        raise TypeError(
            f"tokens_used() expected None, an agent handle, or a budget scope, got {type(target).__name__}."
        )

    def _with_budget(
        target: Any,
        max_tokens: int | None = None,
        max_agents: int | None = None,
        max_seconds: float | None = None,
        *,
        timeout: float | None = None,
    ) -> _LazyAwaitable:
        if max_seconds is not None and timeout is not None:
            effective_timeout: float | None = min(max_seconds, timeout)
        elif max_seconds is not None:
            effective_timeout = max_seconds
        else:
            effective_timeout = timeout

        async def _run_scoped() -> Any:
            scope = _BudgetScope(
                max_tokens=max_tokens,
                max_agents=max_agents,
                max_seconds=effective_timeout,
            )
            token = active_budgets.set((*active_budgets.get(), scope))
            try:
                if inspect.isawaitable(target):
                    coro = _await_any(target)
                elif callable(target):
                    coro = _await_any(_call_budget_target(target, scope))
                else:
                    coro = _await_any(target)

                if effective_timeout is not None:
                    try:
                        value = await asyncio.wait_for(coro, timeout=effective_timeout)
                    except TimeoutError as exc:
                        raise BudgetExceeded(
                            f"Time budget exceeded: max_seconds={effective_timeout}s."
                        ) from exc
                else:
                    value = await coro

                if max_tokens is not None and scope.total_tokens > max_tokens:
                    raise BudgetExceeded(
                        f"Token budget exceeded: {scope.total_tokens}/{max_tokens} tokens used."
                    )
                return value
            finally:
                active_budgets.reset(token)

        return _LazyAwaitable(_run_scoped)

    script_globals: dict[str, Any] = {
        "__name__": "__workflow__",
        "__file__": filename,
        "args": dict(args) if args is not None else {},
        "WORKSPACES": (resolved_root,),
        "CONVERSATION_ID": conversation_id,
        "STEP_INDEX": 0,
        "phase": _phase,
        "log": _log,
        "print": _captured_print,
        "agent": _agent,
        "parallel": _parallel,
        "pipeline": _pipeline,
        "call_tool": _call_tool,
        "tokens_used": _tokens_used,
        "with_budget": _with_budget,
        "BudgetExceeded": BudgetExceeded,
        "ToolError": ToolError,
        "WorkflowError": WorkflowError,
    }

    try:
        code = compile(source, filename, "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        maybe_coro = eval(code, script_globals)
        if inspect.iscoroutine(maybe_coro):
            value = await maybe_coro
        else:
            value = maybe_coro
        if value is None and "result" in script_globals:
            value = script_globals["result"]
        terminal_status = "ok"
        summary = summarize_workers(workers)
        return WorkflowResult(
            status="ok",
            value=value,
            output=output_buf.getvalue(),
            logs=logs,
            workers=workers,
            summary=summary,
            elapsed_s=time.monotonic() - started,
            trajectory_path=str(active_writer.path) if active_writer is not None else None,
        )
    except BaseException as exc:
        shared_tracker.kill_all()
        if isinstance(exc, asyncio.CancelledError):
            terminal_status = "cancelled"
            terminal_error = "Workflow cancelled."
            raise
        terminal_status = "budget_exceeded" if isinstance(exc, BudgetExceeded) else "error"
        terminal_error = f"{type(exc).__name__}: {exc}"
        summary = summarize_workers(workers)
        raise WorkflowExecutionError(
            terminal_error,
            logs=logs,
            output=output_buf.getvalue(),
            workers=workers,
            summary=summary,
            cause=exc,
        ) from exc
    finally:
        elapsed = time.monotonic() - started
        _emit(
            {
                "event": "workflow_end",
                "conversation_id": conversation_id,
                "status": terminal_status,
                "error_message": terminal_error,
                "phase": current_phase,
                "workers": len(workers),
                "elapsed_s": elapsed,
                "input_tokens": workflow_input_tokens,
                "output_tokens": workflow_output_tokens,
                "summary": summarize_workers(workers),
            }
        )
        if owns_writer and active_writer is not None:
            active_writer.close()
