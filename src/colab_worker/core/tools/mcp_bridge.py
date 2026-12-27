"""Official MCP Python SDK stdio client bridge registering remote tools into ToolRegistry."""

from __future__ import annotations

import asyncio
import json
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from colab_worker.core.tools.registry import (
    ALL_PERMISSION_MODES,
    PermissionMode,
    ToolCallResult,
    ToolLoadingMode,
    ToolRegistry,
    ToolSpec,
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


class MCPBridge:
    """Async context manager bridging one or more stdio MCP servers into ``ToolRegistry``."""

    def __init__(self) -> None:
        self._stack = AsyncExitStack()
        self._sessions: dict[str, ClientSession] = {}

    async def __aenter__(self) -> MCPBridge:
        await self._stack.__aenter__()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self._stack.__aexit__(exc_type, exc, tb)

    async def close(self) -> None:
        """Close all connected MCP server sessions and stdio transports."""
        await self._stack.aclose()
        self._sessions.clear()

    async def connect_server(
        self,
        config: MCPServerConfig,
        registry: ToolRegistry,
    ) -> list[str]:
        """Connect a stdio MCP server, discover its tools, and register them into ``registry``."""
        server_stack = AsyncExitStack()
        await server_stack.__aenter__()
        try:
            params = StdioServerParameters(
                command=config.command,
                args=list(config.args),
                env=dict(config.env) if config.env is not None else None,
                cwd=str(config.cwd) if config.cwd is not None else None,
            )
            read_stream, write_stream = await server_stack.enter_async_context(stdio_client(params))
            session = await server_stack.enter_async_context(ClientSession(read_stream, write_stream))

            async def _startup() -> Any:
                await session.initialize()
                return await session.list_tools()

            list_result = await asyncio.wait_for(_startup(), timeout=config.startup_timeout_s)
        except BaseException:
            await server_stack.aclose()
            raise

        self._stack.push_async_callback(server_stack.aclose)
        self._sessions[config.name] = session

        registered_names: list[str] = []
        for remote_tool in list_result.tools:
            remote_name = remote_tool.name
            reg_name = f"{config.name}__{remote_name}" if config.namespace_prefix else remote_name
            description = getattr(remote_tool, "description", None) or f"MCP tool '{remote_name}' from {config.name}."
            parameters = _extract_input_schema(remote_tool)

            async def _invoke(
                _session: ClientSession = session,
                _remote_name: str = remote_name,
                _timeout_s: float = config.tool_timeout_s,
                **kwargs: Any,
            ) -> ToolCallResult:
                res = await asyncio.wait_for(
                    _session.call_tool(_remote_name, arguments=kwargs),
                    timeout=_timeout_s,
                )
                return _format_mcp_result(res)

            registry.register(
                ToolSpec(
                    name=reg_name,
                    description=description,
                    parameters=parameters,
                    handler=_invoke,
                    allowed_modes=config.allowed_modes,
                    is_builtin=False,
                    loading=config.loading,
                )
            )
            registered_names.append(reg_name)

        return registered_names
