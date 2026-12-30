"""Unified tool registry with Permission Mode gating, Eager/Lazy loading, and schema normalization."""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from colab_worker.core.schema import (
    format_retry_diagnostic,
    normalize_arguments,
    parse_json_strict,
    strip_code_fence,
    validate_arguments,
)

PermissionMode = Literal["read_only", "coding"]
ToolLoadingMode = Literal["auto", "eager", "lazy"]

ALL_PERMISSION_MODES: frozenset[PermissionMode] = frozenset({"read_only", "coding"})

DEFAULT_LAZY_THRESHOLD = 16  # [UNVERIFIED] — see docs/research/01-qwen4-multiturn-benchmark.md §8

SEARCH_TOOLS_NAME = "search_tools"
ENABLE_TOOLS_NAME = "enable_tools"
_DISCOVERY_TOOL_NAMES: frozenset[str] = frozenset({SEARCH_TOOLS_NAME, ENABLE_TOOLS_NAME})


@dataclass(frozen=True)
class ToolSpec:
    """Declarative specification for a built-in or external MCP tool."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Any]
    allowed_modes: frozenset[PermissionMode]
    is_builtin: bool = False
    loading: ToolLoadingMode = "auto"


@dataclass(frozen=True)
class ToolCallResult:
    """Structured result returned by ``ToolRegistry.call``."""

    output: str
    is_error: bool
    norm_count: int
    error_message: str | None = None


class ToolRegistry:
    """Registry managing permission filtering, eager/lazy discovery, and pre-call normalization."""

    def __init__(
        self,
        permission_mode: PermissionMode = "read_only",
        lazy_threshold: int = DEFAULT_LAZY_THRESHOLD,
    ) -> None:
        if permission_mode not in ALL_PERMISSION_MODES:
            raise ValueError(
                f"Invalid permission_mode {permission_mode!r}; expected one of {sorted(ALL_PERMISSION_MODES)}."
            )
        if lazy_threshold < 0:
            raise ValueError(f"lazy_threshold must be >= 0, got {lazy_threshold}.")
        self.permission_mode: PermissionMode = permission_mode
        self.lazy_threshold: int = lazy_threshold
        self._tools: dict[str, ToolSpec] = {}
        self._enabled_lazy: set[str] = set()
        self._discovery_specs: dict[str, ToolSpec] = self._build_discovery_specs()

    def _build_discovery_specs(self) -> dict[str, ToolSpec]:
        search_spec = ToolSpec(
            name=SEARCH_TOOLS_NAME,
            description=(
                "Search lazy-loaded tools that are not yet enabled in the active toolset. "
                "Use this before calling enable_tools to activate needed tools in batches."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Case-insensitive keyword matched against tool names and descriptions.",
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100,
                        "default": 10,
                        "description": "Maximum number of matching tools to return.",
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            handler=self._handle_search_tools,
            allowed_modes=ALL_PERMISSION_MODES,
            is_builtin=True,
            loading="eager",
        )
        enable_spec = ToolSpec(
            name=ENABLE_TOOLS_NAME,
            description=(
                "Batch-enable one or more lazy-loaded tools by exact name so they can be called "
                "in subsequent turns (batch multiple names together to minimize Prefix Cache invalidation)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "names": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "description": "Exact tool names to enable.",
                    },
                },
                "required": ["names"],
                "additionalProperties": False,
            },
            handler=self._handle_enable_tools,
            allowed_modes=ALL_PERMISSION_MODES,
            is_builtin=True,
            loading="eager",
        )
        return {SEARCH_TOOLS_NAME: search_spec, ENABLE_TOOLS_NAME: enable_spec}

    def register(self, spec: ToolSpec, *, replace: bool = False) -> None:
        """Register a tool specification into the registry."""
        if not spec.name or not isinstance(spec.name, str):
            raise ValueError("ToolSpec.name must be a non-empty string.")
        if spec.name in _DISCOVERY_TOOL_NAMES:
            raise ValueError(f"Tool name {spec.name!r} is reserved for registry discovery.")
        if spec.loading not in ("auto", "eager", "lazy"):
            raise ValueError(f"Invalid loading mode {spec.loading!r} for tool {spec.name!r}.")
        if not replace and spec.name in self._tools:
            raise ValueError(f"Tool already registered: {spec.name!r}.")
        self._tools[spec.name] = spec

    def _eligible_specs(self) -> list[ToolSpec]:
        return [spec for spec in self._tools.values() if self.permission_mode in spec.allowed_modes]

    def _partition_tools(self) -> tuple[list[ToolSpec], list[ToolSpec]]:
        """Partition permission-eligible tools into ``(eager_specs, lazy_pool_specs)``."""
        eligible = self._eligible_specs()
        eager_set: set[str] = set()
        lazy_set: set[str] = set()

        # Pass 1: built-ins and explicit eager/lazy overrides always win.
        for spec in eligible:
            if spec.is_builtin or spec.loading == "eager":
                eager_set.add(spec.name)
            elif spec.loading == "lazy":
                lazy_set.add(spec.name)

        # Pass 2: auto-loaded non-builtin tools stay eager while total eager <= lazy_threshold.
        eager_count = len(eager_set)
        for spec in eligible:
            if spec.name in eager_set or spec.name in lazy_set:
                continue
            if eager_count < self.lazy_threshold:
                eager_set.add(spec.name)
                eager_count += 1
            else:
                lazy_set.add(spec.name)

        eager_specs = [spec for spec in eligible if spec.name in eager_set]
        lazy_specs = [spec for spec in eligible if spec.name in lazy_set]
        return eager_specs, lazy_specs

    def _unenabled_lazy_specs(self) -> list[ToolSpec]:
        _, lazy_specs = self._partition_tools()
        return [spec for spec in lazy_specs if spec.name not in self._enabled_lazy]

    def eager_tool_names(self) -> list[str]:
        """Return names of eager permission-eligible tools."""
        eager_specs, _ = self._partition_tools()
        return [spec.name for spec in eager_specs]

    def active_tool_names(self) -> list[str]:
        """Return names of all currently callable tools (excluding discovery helpers)."""
        eager_specs, lazy_specs = self._partition_tools()
        names = [spec.name for spec in eager_specs]
        for spec in lazy_specs:
            if spec.name in self._enabled_lazy:
                names.append(spec.name)
        return names

    def _handle_search_tools(self, query: str, limit: int = 10) -> str:
        needle = query.strip().lower()
        unenabled = self._unenabled_lazy_specs()
        matches: list[dict[str, str]] = []
        for spec in unenabled:
            haystack = f"{spec.name}\n{spec.description}".lower()
            if not needle or needle in haystack:
                matches.append({"name": spec.name, "description": spec.description})
                if len(matches) >= limit:
                    break
        return json.dumps(
            {
                "query": query,
                "matches": matches,
                "total_lazy_remaining": len(unenabled),
            },
            ensure_ascii=False,
        )

    def _handle_enable_tools(self, names: list[str]) -> str:
        _, lazy_specs = self._partition_tools()
        lazy_by_name = {spec.name: spec for spec in lazy_specs}
        enabled: list[str] = []
        already_enabled: list[str] = []
        unknown: list[str] = []
        for raw_name in names:
            name = raw_name.strip()
            if name in lazy_by_name:
                if name in self._enabled_lazy:
                    already_enabled.append(name)
                else:
                    self._enabled_lazy.add(name)
                    enabled.append(name)
            else:
                unknown.append(name)
        return json.dumps(
            {
                "enabled": enabled,
                "already_enabled": already_enabled,
                "unknown": unknown,
                "total_lazy_remaining": len(self._unenabled_lazy_specs()),
            },
            ensure_ascii=False,
        )

    @staticmethod
    def _to_openai_tool(spec: ToolSpec) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.parameters,
            },
        }

    def openai_tools(self) -> list[dict[str, Any]]:
        """Export currently active tools in OpenAI function-calling schema format."""
        eager_specs, lazy_specs = self._partition_tools()
        specs: list[ToolSpec] = list(eager_specs)
        for spec in lazy_specs:
            if spec.name in self._enabled_lazy:
                specs.append(spec)
        if any(spec.name not in self._enabled_lazy for spec in lazy_specs):
            specs.append(self._discovery_specs[SEARCH_TOOLS_NAME])
            specs.append(self._discovery_specs[ENABLE_TOOLS_NAME])
        return [self._to_openai_tool(spec) for spec in specs]

    async def call(self, name: str, raw_args: dict[str, Any] | str) -> ToolCallResult:
        """Normalize, validate, and invoke a registered tool by name."""
        norm_count = 0
        try:
            if isinstance(raw_args, str):
                cleaned = strip_code_fence(raw_args)
                if not cleaned:
                    args: Any = {}
                else:
                    try:
                        args = parse_json_strict(cleaned)
                    except json.JSONDecodeError as exc:
                        msg = f"Invalid JSON arguments for tool '{name}': {exc}"
                        return ToolCallResult(output=msg, is_error=True, norm_count=0, error_message=msg)
            else:
                args = raw_args

            if not isinstance(args, dict):
                msg = f"Tool '{name}' arguments must be a JSON object, got {type(args).__name__}."
                return ToolCallResult(output=msg, is_error=True, norm_count=0, error_message=msg)

            spec: ToolSpec | None = None
            if name in _DISCOVERY_TOOL_NAMES:
                if self._unenabled_lazy_specs():
                    spec = self._discovery_specs[name]
                else:
                    msg = f"Unknown tool '{name}' (no lazy-loaded tools are pending discovery)."
                    return ToolCallResult(output=msg, is_error=True, norm_count=0, error_message=msg)
            else:
                candidate = self._tools.get(name)
                if candidate is None:
                    msg = f"Unknown tool: '{name}'."
                    return ToolCallResult(output=msg, is_error=True, norm_count=0, error_message=msg)
                if self.permission_mode not in candidate.allowed_modes:
                    msg = f"Tool '{name}' is not permitted in '{self.permission_mode}' mode."
                    return ToolCallResult(output=msg, is_error=True, norm_count=0, error_message=msg)
                _, lazy_specs = self._partition_tools()
                lazy_names = {s.name for s in lazy_specs}
                if name in lazy_names and name not in self._enabled_lazy:
                    msg = (
                        f"Tool '{name}' is lazy-loaded and not currently enabled. "
                        f"Call {ENABLE_TOOLS_NAME}(names=['{name}']) (or batch multiple tool names) first."
                    )
                    return ToolCallResult(output=msg, is_error=True, norm_count=0, error_message=msg)
                spec = candidate

            normalized, norm_count = normalize_arguments(args, spec.parameters)
            errors = validate_arguments(normalized, spec.parameters)
            if errors:
                msg = format_retry_diagnostic(errors)
                return ToolCallResult(
                    output=msg,
                    is_error=True,
                    norm_count=norm_count,
                    error_message=msg,
                )

            result = spec.handler(**normalized)
            if inspect.isawaitable(result):
                result = await result

            if isinstance(result, ToolCallResult):
                return ToolCallResult(
                    output=result.output,
                    is_error=result.is_error,
                    norm_count=norm_count + result.norm_count,
                    error_message=result.error_message,
                )
            if isinstance(result, str):
                return ToolCallResult(output=result, is_error=False, norm_count=norm_count)
            return ToolCallResult(
                output=json.dumps(result, ensure_ascii=False),
                is_error=False,
                norm_count=norm_count,
            )
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            return ToolCallResult(
                output=msg,
                is_error=True,
                norm_count=norm_count,
                error_message=msg,
            )
