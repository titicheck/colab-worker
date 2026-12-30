"""Official MCP Python SDK stdio client bridge registering remote tools into ToolRegistry."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from colab_worker.core.tools.registry import (
    ALL_PERMISSION_MODES,
    PermissionMode,
    ToolCallResult,
    ToolLoadingMode,
    ToolRegistry,
    ToolSpec,
    _DISCOVERY_TOOL_NAMES,
)

DEFAULT_MCP_STARTUP_TIMEOUT_S = 15.0  # [UNVERIFIED] — see docs/research/01-qwen4-multiturn-benchmark.md §8
DEFAULT_MCP_TOOL_TIMEOUT_S = 60.0  # [UNVERIFIED] — see docs/research/01-qwen4-multiturn-benchmark.md §8


@dataclass(frozen=True)
class MCPServerConfig:
    """Configuration for connecting a local stdio MCP server."""

    name: str
    command: str
    args: list[str] = field(default_factory=list)
    env: dict[str, str] | None = None
    cwd: str | Path | None = None
    loading: ToolLoadingMode = "auto"
    allowed_modes: frozenset[PermissionMode] = field(default_factory=lambda: ALL_PERMISSION_MODES)
    startup_timeout_s: float = DEFAULT_MCP_STARTUP_TIMEOUT_S
    tool_timeout_s: float = DEFAULT_MCP_TOOL_TIMEOUT_S
    namespace_prefix: bool = False


def _extract_input_schema(remote_tool: Any) -> dict[str, Any]:
    raw = getattr(remote_tool, "input_schema", None)
    if raw is None:
        raw = getattr(remote_tool, "inputSchema", None)
    if isinstance(raw, dict):
        return raw
    return {"type": "object", "properties": {}}


def _format_mcp_result(result: Any) -> ToolCallResult:
    is_error = bool(getattr(result, "is_error", getattr(result, "isError", False)))
    content = getattr(result, "content", None) or []
    parts: list[str] = []
    for item in content:
        text = getattr(item, "text", None)
        if isinstance(text, str):
            parts.append(text)
        else:
            parts.append(str(item))
    if not parts:
        structured = getattr(result, "structured_content", getattr(result, "structuredContent", None))
        if structured is not None:
            parts.append(json.dumps(structured, ensure_ascii=False))
    output = "\n".join(parts)
    return ToolCallResult(
        output=output,
        is_error=is_error,
        norm_count=0,
        error_message=output if is_error else None,
    )


def _make_mcp_invoker(
    session: Any,
    remote_name: str,
    timeout_s: float,
) -> Callable[..., Awaitable[ToolCallResult]]:
    async def _invoke(**kwargs: Any) -> ToolCallResult:
        res = await asyncio.wait_for(
            session.call_tool(remote_name, arguments=kwargs),
            timeout=timeout_s,
        )
        return _format_mcp_result(res)

    return _invoke


def _unregister_specs(registry: ToolRegistry, specs: Sequence[ToolSpec]) -> None:
    for spec in specs:
        if registry._tools.get(spec.name) is spec:
            registry._tools.pop(spec.name, None)
            registry._enabled_lazy.discard(spec.name)


class MCPBridge:
    """Async context manager bridging one or more stdio MCP servers into ``ToolRegistry``."""

    def __init__(self) -> None:
        self._stack = AsyncExitStack()
        self._session_tools: dict[str, tuple[ToolRegistry, list[ToolSpec]]] = {}
        self._connecting: set[str] = set()
        self._connecting_tasks: set[asyncio.Task[Any]] = set()
        self._draining_tasks: set[asyncio.Task[Any]] = set()
        self._closed: bool = False

    async def __aenter__(self) -> MCPBridge:
        await self._stack.__aenter__()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    async def close(self) -> None:
        """Close all connected MCP server sessions and unregister their tools."""
        self._closed = True
        current = asyncio.current_task()
        to_cancel = [
            t for t in list(self._connecting_tasks) if t is not current and not t.done()
        ]
        for task in to_cancel:
            task.cancel()
        to_await = [
            t for t in (self._connecting_tasks | self._draining_tasks) if t is not current and not t.done()
        ]
        if to_await:
            await asyncio.gather(*to_await, return_exceptions=True)
        try:
            await self._stack.aclose()
        finally:
            try:
                for registry, specs in list(self._session_tools.values()):
                    _unregister_specs(registry, specs)
            finally:
                self._session_tools.clear()

    async def connect_server(
        self,
        config: MCPServerConfig,
        registry: ToolRegistry,
    ) -> list[str]:
        """Connect a stdio MCP server, discover its tools, and atomically register them."""
        if self._closed:
            raise RuntimeError("MCPBridge is closed.")
        if config.name in self._session_tools or config.name in self._connecting:
            raise ValueError(f"MCP server already connected or connecting: {config.name!r}.")
        if config.loading not in ("auto", "eager", "lazy"):
            raise ValueError(f"Invalid loading mode {config.loading!r} for MCP server {config.name!r}.")

        task = asyncio.current_task()
        self._connecting.add(config.name)
        if task is not None:
            self._connecting_tasks.add(task)
        committed_names: list[str] = []
        committed_specs: list[ToolSpec] = []
        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client

            server_stack = AsyncExitStack()
            await server_stack.__aenter__()
            try:
                params = StdioServerParameters(
                    command=config.command,
                    args=list(config.args),
                    env=dict(config.env) if config.env is not None else None,
                    cwd=str(config.cwd) if config.cwd is not None else None,
                )
                async with asyncio.timeout(config.startup_timeout_s):
                    read_stream, write_stream = await server_stack.enter_async_context(
                        stdio_client(params)
                    )
                    session = await server_stack.enter_async_context(
                        ClientSession(read_stream, write_stream)
                    )
                    await session.initialize()
                    list_result = await session.list_tools()

                # Phase 1: validate every remote tool BEFORE mutating registry or self._session_tools.
                pending_specs: list[ToolSpec] = []
                seen_names: set[str] = set()
                for remote_tool in list_result.tools:
                    remote_name = remote_tool.name
                    if not isinstance(remote_name, str) or not remote_name.strip():
                        raise ValueError(f"Invalid MCP tool name {remote_name!r} from server {config.name!r}.")
                    reg_name = f"{config.name}__{remote_name}" if config.namespace_prefix else remote_name
                    if reg_name in _DISCOVERY_TOOL_NAMES:
                        raise ValueError(f"MCP tool name {reg_name!r} is reserved for registry discovery.")
                    if reg_name in seen_names:
                        raise ValueError(
                            f"Duplicate MCP tool name {reg_name!r} reported by server {config.name!r}."
                        )
                    if reg_name in registry._tools:
                        raise ValueError(f"Tool already registered: {reg_name!r}.")
                    seen_names.add(reg_name)

                    description = (
                        getattr(remote_tool, "description", None)
                        or f"MCP tool '{remote_name}' from {config.name}."
                    )
                    parameters = _extract_input_schema(remote_tool)
                    pending_specs.append(
                        ToolSpec(
                            name=reg_name,
                            description=description,
                            parameters=parameters,
                            handler=_make_mcp_invoker(session, remote_name, config.tool_timeout_s),
                            allowed_modes=config.allowed_modes,
                            is_builtin=False,
                            loading=config.loading,
                        )
                    )

                # Phase 2: commit atomically (zero await points).
                if self._closed:
                    raise RuntimeError("MCPBridge closed while connecting server.")
                for spec in pending_specs:
                    registry.register(spec)
                    committed_specs.append(spec)
                    committed_names.append(spec.name)
                self._stack.push_async_callback(server_stack.aclose)
                self._session_tools[config.name] = (registry, committed_specs)
            except BaseException:
                _unregister_specs(registry, committed_specs)
                if task is not None:
                    self._connecting_tasks.discard(task)
                    self._draining_tasks.add(task)
                await server_stack.aclose()
                raise
        finally:
            self._connecting.discard(config.name)
            if task is not None:
                self._connecting_tasks.discard(task)
                self._draining_tasks.discard(task)

        return committed_names
