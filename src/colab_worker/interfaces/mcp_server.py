"""Thin async multi-client MCP server (Layer 4, pure ``mcp`` 2.x ``MCPServer``).

Supports both official transports:
- ``stdio`` (default): ``cw mcp`` / ``python -m colab_worker.interfaces.mcp_server``
- ``streamable-http``: ``cw mcp --transport streamable-http --host 127.0.0.1 --port 8765``

Runs inside a single ``asyncio`` event loop sharing one ``JobRuntime`` and one
``EndpointResolver``. Performs zero network or Tailscale probes at startup so
zero-backend cold starts stay fast and gateway-safe, exposes an exact 10-tool
non-blocking static schema, and shuts down active ``local`` jobs via a shielded
``lifespan`` ``runtime.aclose()`` without disturbing detached ``remote`` jobs.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeVar

import anyio
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations

from colab_worker.core.client import ProfileRegistry
from colab_worker.core.tools.builtins import ShellMode
from colab_worker.core.tools.registry import PermissionMode
from colab_worker.core.worker import normalize_backend_origin, parse_vllm_metrics
from colab_worker.interfaces._endpoint import EndpointConfig, EndpointResolver
from colab_worker.mechanisms.jobs import (
    JobRuntime,
    PlaneMode,
    WorkspaceMode,
    default_run_root,
)
from colab_worker.ops.proxy import validate_private_bind_host
from colab_worker.ops.remote_entry import validate_job_id
from colab_worker.ops.tailscale import TailscaleEndpoint

TransportMode = Literal["stdio", "streamable-http"]

_DEFAULT_HOST = "127.0.0.1"
_DEFAULT_PORT = 8765
_DEFAULT_PATH = "/mcp"
_DEFAULT_SHUTDOWN_TIMEOUT_S = 15.0  # [VERIFIED] (0.187s idle graceful lifespan teardown on Windows)
_LOOPBACK_LITERALS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
_DOMAIN_ERRORS = (ValueError, FileNotFoundError, RuntimeError, TimeoutError)

_T = TypeVar("_T")

__all__ = [
    "MCPServerConfig",
    "build_mcp_parser",
    "build_transport_security_settings",
    "create_mcp_server",
    "main",
    "run_mcp_server",
    "run_mcp_server_async",
]


@dataclass(frozen=True)
class MCPServerConfig:
    """Bootstrap-only configuration for the thin async MCP server."""

    transport: TransportMode = "stdio"
    host: str = _DEFAULT_HOST
    port: int = _DEFAULT_PORT
    path: str = _DEFAULT_PATH
    base_url: str | None = None
    ssh_target: str | None = None
    tailscale_tag: str | None = None
    tailscale_port: int | None = None
    tailscale_user: str | None = None
    api_key: str | None = None
    profiles_dir: str | Path | None = None
    shell_mode: ShellMode | None = None
    compress_requests: bool | None = None
    run_root: str | Path | None = None
    remote_run_root: str | None = None
    remote_python: str | None = None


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


def _resolve_job_dir(
    job_id: str,
    *,
    run_root: str | None,
    default_root: str | Path | None,
) -> Path:
    safe_id = validate_job_id(job_id)
    if run_root is not None:
        base = Path(run_root)
    elif default_root is not None:
        base = Path(default_root)
    else:
        base = default_run_root()
    return base.resolve() / safe_id


async def _call_with_tool_errors(coro_fn: Callable[[], Awaitable[_T]]) -> _T:
    """Translate anticipated domain errors to ``ToolError``; leave unexpected errors sanitized."""
    try:
        return await coro_fn()
    except ToolError:
        raise
    except _DOMAIN_ERRORS as exc:
        raise ToolError(str(exc)) from exc


def _call_sync_with_tool_errors(fn: Callable[[], _T]) -> _T:
    """Synchronous variant of ``_call_with_tool_errors``."""
    try:
        return fn()
    except ToolError:
        raise
    except _DOMAIN_ERRORS as exc:
        raise ToolError(str(exc)) from exc


def build_transport_security_settings(
    host: str,
) -> tuple[str, TransportSecuritySettings | None]:
    """Validate Streamable HTTP bind host (``F3-03``) and build DNS rebinding settings.

    Exact loopback literals (``127.0.0.1``, ``localhost``, ``::1``) return ``None``
    so ``mcp`` 2.x applies its native loopback protection. All other allowed
    private/mesh/loopback hosts receive explicit ``TransportSecuritySettings`` with
    bracketed IPv6 literals, bare port-80 entries, and ``:*`` wildcard-port entries.
    """
    normalized = validate_private_bind_host(host)
    if normalized in _LOOPBACK_LITERALS:
        return normalized, None
    display_host = f"[{normalized}]" if ":" in normalized else normalized
    return (
        normalized,
        TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=[
                display_host,
                f"{display_host}:*",
                "127.0.0.1",
                "127.0.0.1:*",
                "localhost",
                "localhost:*",
                "[::1]",
                "[::1]:*",
            ],
            allowed_origins=[
                f"http://{display_host}",
                f"http://{display_host}:*",
                "http://127.0.0.1",
                "http://127.0.0.1:*",
                "http://localhost",
                "http://localhost:*",
                "http://[::1]",
                "http://[::1]:*",
            ],
        ),
    )


def create_mcp_server(
    config: MCPServerConfig | None = None,
    *,
    runtime: JobRuntime | None = None,
    resolver: EndpointResolver | None = None,
) -> MCPServer:
    """Build a configured ``mcp`` 2.x ``MCPServer`` with the exact 10-tool static schema."""
    cfg = config or MCPServerConfig()
    env_api_key = os.environ.get("COLAB_WORKER_API_KEY", "").strip() or None
    effective_api_key = cfg.api_key if cfg.api_key is not None else env_api_key

    endpoint_cfg = EndpointConfig.from_env(
        base_url=cfg.base_url,
        ssh_target=cfg.ssh_target,
        service_tag=cfg.tailscale_tag,
        tailscale_port=cfg.tailscale_port,
        tailscale_user=cfg.tailscale_user,
        api_key=effective_api_key,
        remote_python=cfg.remote_python,
        remote_run_root=cfg.remote_run_root,
    )

    active_runtime = runtime or JobRuntime(
        base_url=None,
        shell_mode=cfg.shell_mode,
        compress_requests=cfg.compress_requests,
        api_key=endpoint_cfg.api_key,
        profiles_dir=cfg.profiles_dir,
        ssh_target=endpoint_cfg.ssh_target,
        remote_run_root=endpoint_cfg.remote_run_root,
        remote_python=endpoint_cfg.remote_python,
        default_run_root_path=cfg.run_root,
    )
    active_resolver = resolver or EndpointResolver(endpoint_cfg)
    active_cfg = active_resolver.config

    @asynccontextmanager
    async def _lifespan(_server: MCPServer) -> AsyncIterator[dict[str, Any]]:
        try:
            yield {"runtime": active_runtime, "resolver": active_resolver}
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    await asyncio.wait_for(
                        active_runtime.aclose(),
                        timeout=_DEFAULT_SHUTDOWN_TIMEOUT_S,  # [VERIFIED]
                    )
                except BaseException:
                    pass

    server = MCPServer(
        name="colab-worker",
        instructions=(
            "Async multi-agent worker runtime. Dispatch jobs via submit_job or run_workflow "
            "(host main sessions should pass their session run_root), then poll job_status "
            "and fetch outputs with job_result."
        ),
        lifespan=_lifespan,
    )

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    async def list_presets() -> dict[str, Any]:
        """List registered black-box Preset names available for dispatch."""
        return _call_sync_with_tool_errors(
            lambda: {"presets": ProfileRegistry(profiles_dir=cfg.profiles_dir).list_presets()}
        )

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=True,
        )
    )
    async def list_backends(service_tag: str | None = None) -> dict[str, Any]:
        """Run a side-effect-free live probe of candidate backends without mutating router state."""

        async def _run() -> dict[str, Any]:
            counts = active_runtime.active_local_counts_by_base_url()
            tag_override = service_tag.strip() if isinstance(service_tag, str) and service_tag.strip() else None
            effective_tag = tag_override or active_cfg.service_tag
            if effective_tag:
                rows = await active_resolver.list_backends(
                    service_tag=effective_tag,
                    active_local_counts=counts,
                )
                return {
                    "backends": [
                        {
                            "hostname": row.get("hostname"),
                            "ip": row.get("ip"),
                            "base_url": _strip_url_userinfo(row.get("base_url")),
                            "ssh_target": row.get("ssh_target"),
                            "service_tag": effective_tag,
                            "ready": row.get("ready"),
                            "models": list(row.get("models") or ()),
                            "kv_cache_usage": row.get("kv_cache_usage"),
                            "requests_waiting": row.get("requests_waiting"),
                            "requests_running": row.get("requests_running"),
                            "active_local_jobs": int(row.get("active_local") or 0),
                        }
                        for row in rows
                    ]
                }

            if active_cfg.base_url:
                static_ep = TailscaleEndpoint(
                    hostname="static",
                    ip="",
                    base_url=active_cfg.base_url,
                    ssh_target=active_cfg.ssh_target or "",
                )
                probes = await active_resolver._probe_fn(
                    [static_ep],
                    timeout_s=active_resolver.probe_timeout_s,
                    api_key=active_cfg.api_key,
                )
                backends: list[dict[str, Any]] = []
                for p in probes:
                    metrics = parse_vllm_metrics(p.metrics_text) if (p.ready and p.metrics_text) else None
                    origin = normalize_backend_origin(p.endpoint.base_url)
                    backends.append(
                        {
                            "hostname": p.endpoint.hostname,
                            "ip": p.endpoint.ip,
                            "base_url": _strip_url_userinfo(p.endpoint.base_url),
                            "ssh_target": active_cfg.ssh_target,
                            "service_tag": None,
                            "ready": p.ready,
                            "models": list(p.models),
                            "kv_cache_usage": metrics.kv_cache_usage if metrics is not None else None,
                            "requests_waiting": metrics.requests_waiting if metrics is not None else None,
                            "requests_running": metrics.requests_running if metrics is not None else None,
                            "active_local_jobs": int(counts.get(origin, 0)),
                        }
                    )
                return {"backends": backends}

            if active_cfg.ssh_target:
                return {
                    "backends": [
                        {
                            "hostname": "static",
                            "ip": "",
                            "base_url": None,
                            "ssh_target": active_cfg.ssh_target,
                            "service_tag": None,
                            "ready": None,
                            "models": [],
                            "kv_cache_usage": None,
                            "requests_waiting": None,
                            "requests_running": None,
                            "active_local_jobs": 0,
                        }
                    ]
                }

            return {"backends": []}

        return await _call_with_tool_errors(_run)

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    async def job_list(run_root: str | None = None) -> dict[str, Any]:
        """List persisted jobs under ``run_root`` (newest first)."""
        return _call_sync_with_tool_errors(
            lambda: {"jobs": active_runtime.list_jobs(run_root=run_root)}
        )

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=True,
        )
    )
    async def submit_job(
        prompt: str,
        preset: str,
        target_root: str,
        permission_mode: PermissionMode = "read_only",
        workspace: WorkspaceMode = "inherit",
        run_root: str | None = None,
        plane: PlaneMode = "local",
        role: str = "worker",
        allowed_roots: list[str] | None = None,
        service_tag: str | None = None,
    ) -> dict[str, Any]:
        """Submit a single-subagent async job and return ``job_id`` immediately.

        Host main sessions should pass their session ``run_root`` so persisted
        job state and artifacts stay colocated with the session.
        """

        async def _run() -> dict[str, Any]:
            resolved = await active_resolver.resolve(
                plane,
                service_tag=service_tag,
                active_local_counts=active_runtime.active_local_counts_by_base_url(),
            )
            try:
                handle = await active_runtime.submit(
                    prompt,
                    preset,
                    target_root,
                    permission_mode=permission_mode,
                    workspace=workspace,
                    run_root=run_root,
                    plane=plane,
                    role=role,
                    allowed_roots=allowed_roots,
                    base_url=resolved.base_url,
                    ssh_target=resolved.ssh_target,
                    service_tag=resolved.service_tag,
                    remote_python=(active_cfg.remote_python if plane == "remote" else None),
                )
            except Exception:
                if plane == "remote" and resolved.service_tag:
                    active_resolver.invalidate_pool(resolved.service_tag)
                raise
            meta = active_runtime.status(handle.job_id, run_root=run_root)
            return {
                "job_id": handle.job_id,
                "mechanism": handle.mechanism,
                "plane": handle.plane,
                "workspace": handle.workspace,
                "run_dir": str(handle.run_dir),
                "state": handle.state,
                "base_url": _strip_url_userinfo(meta.get("base_url")),
                "remote_ssh_target": meta.get("remote_ssh_target"),
                "service_tag": meta.get("service_tag"),
                "hostname": resolved.hostname,
            }

        return await _call_with_tool_errors(_run)

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=True,
        )
    )
    async def run_workflow(
        preset: str,
        target_root: str,
        script: str | None = None,
        script_path: str | None = None,
        args: dict[str, Any] | None = None,
        model_map: dict[str, str] | None = None,
        permission_mode: PermissionMode = "read_only",
        workspace: WorkspaceMode = "inherit",
        run_root: str | None = None,
        plane: PlaneMode = "local",
        role: str = "workflow",
        allowed_roots: list[str] | None = None,
        service_tag: str | None = None,
    ) -> dict[str, Any]:
        """Submit an async workflow script pinned to one resolved host and return ``job_id``."""

        async def _run() -> dict[str, Any]:
            resolved = await active_resolver.resolve(
                plane,
                service_tag=service_tag,
                active_local_counts=active_runtime.active_local_counts_by_base_url(),
            )
            try:
                handle = await active_runtime.submit_workflow(
                    script=script,
                    preset=preset,
                    target_root=target_root,
                    permission_mode=permission_mode,
                    workspace=workspace,
                    run_root=run_root,
                    script_path=script_path,
                    args=args,
                    model_map=model_map,
                    plane=plane,
                    role=role,
                    allowed_roots=allowed_roots,
                    base_url=resolved.base_url,
                    ssh_target=resolved.ssh_target,
                    service_tag=resolved.service_tag,
                    remote_python=(active_cfg.remote_python if plane == "remote" else None),
                )
            except Exception:
                if plane == "remote" and resolved.service_tag:
                    active_resolver.invalidate_pool(resolved.service_tag)
                raise
            meta = active_runtime.status(handle.job_id, run_root=run_root)
            return {
                "job_id": handle.job_id,
                "mechanism": handle.mechanism,
                "plane": handle.plane,
                "workspace": handle.workspace,
                "run_dir": str(handle.run_dir),
                "state": handle.state,
                "base_url": _strip_url_userinfo(meta.get("base_url")),
                "remote_ssh_target": meta.get("remote_ssh_target"),
                "service_tag": meta.get("service_tag"),
                "hostname": resolved.hostname,
            }

        return await _call_with_tool_errors(_run)

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=True,
        )
    )
    async def job_status(job_id: str, run_root: str | None = None) -> dict[str, Any]:
        """Return current job status (non-blocking remote liveness sync + auto-pull on DEAD)."""
        return await _call_with_tool_errors(
            lambda: active_runtime.sync_status(job_id, run_root=run_root)
        )

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=True,
        )
    )
    async def job_result(job_id: str, run_root: str | None = None) -> dict[str, Any]:
        """Read terminal ``result.json`` and artifact paths, or return a non-blocking running status."""

        async def _run() -> dict[str, Any]:
            meta = active_runtime.status(job_id, run_root=run_root)
            if meta.get("plane") == "remote" and meta.get("state") == "running":
                meta = await active_runtime.sync_status(job_id, run_root=run_root)
            if meta.get("state") == "running" or active_runtime.has_active_task(job_id, run_root=run_root):
                return {
                    "job_id": job_id,
                    "ready": False,
                    "state": meta.get("state"),
                    "plane": meta.get("plane"),
                    "current_turn": int(meta.get("current_turn") or 0),
                    "active_tool": meta.get("active_tool"),
                    "message": "Job is still running; poll job_status or retry job_result once terminal.",
                }
            res = active_runtime.result(job_id, run_root=run_root)
            job_dir = _resolve_job_dir(job_id, run_root=run_root, default_root=cfg.run_root)
            return {
                **res,
                "ready": True,
                "run_dir": str(job_dir),
                "artifacts_dir": str(job_dir / "artifacts"),
            }

        return await _call_with_tool_errors(_run)

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=True,
        )
    )
    async def resume_job(
        job_id: str,
        prompt: str,
        run_root: str | None = None,
        service_tag: str | None = None,
    ) -> dict[str, Any]:
        """Resume a terminal job via the 4-step same-pool affinity-first resume flow."""

        async def _run() -> dict[str, Any]:
            handle = await active_resolver.resume_job(
                active_runtime,
                job_id,
                prompt,
                run_root=run_root,
                service_tag=service_tag,
            )
            meta = active_runtime.status(handle.job_id, run_root=run_root)
            return {
                "job_id": handle.job_id,
                "mechanism": handle.mechanism,
                "plane": handle.plane,
                "workspace": handle.workspace,
                "run_dir": str(handle.run_dir),
                "state": handle.state,
                "resume_count": int(meta.get("resume_count") or 0),
                "base_url": _strip_url_userinfo(meta.get("base_url")),
                "remote_ssh_target": meta.get("remote_ssh_target"),
                "service_tag": meta.get("service_tag"),
            }

        return await _call_with_tool_errors(_run)

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=True,
            idempotent_hint=True,
            open_world_hint=True,
        )
    )
    async def cancel_job(job_id: str, run_root: str | None = None) -> dict[str, Any]:
        """Cancel an active ``local`` or pinned ``remote`` job."""
        return await _call_with_tool_errors(
            lambda: active_runtime.cancel(job_id, run_root=run_root)
        )

    @server.tool(
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=True,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    async def cleanup_job(
        job_id: str,
        run_root: str | None = None,
        remove_job_dir: bool = False,
    ) -> dict[str, Any]:
        """Clean up a job's worktree (and optionally remove the job directory)."""
        return await _call_with_tool_errors(
            lambda: active_runtime.acleanup(
                job_id,
                run_root=run_root,
                remove_job_dir=remove_job_dir,
            )
        )

    # Internal attributes for tests and diagnostics.
    setattr(server, "_cw_runtime", active_runtime)
    setattr(server, "_cw_resolver", active_resolver)
    return server


async def run_mcp_server_async(config: MCPServerConfig) -> None:
    """Run the MCP server over the configured official transport."""
    if config.transport == "streamable-http":
        bind_host, transport_security = build_transport_security_settings(config.host)
        server = create_mcp_server(config)
        await server.run_streamable_http_async(
            host=bind_host,
            port=config.port,
            streamable_http_path=config.path,
            transport_security=transport_security,
        )
        return
    if config.transport == "stdio":
        server = create_mcp_server(config)
        await server.run_stdio_async()
        return
    raise ValueError(f"Unsupported MCP transport: {config.transport!r}")


def run_mcp_server(config: MCPServerConfig) -> None:
    """Synchronous entry wrapper running ``run_mcp_server_async`` inside one event loop."""
    asyncio.run(run_mcp_server_async(config))


def build_mcp_parser() -> argparse.ArgumentParser:
    """Build the argument parser for ``python -m colab_worker.interfaces.mcp_server``."""
    parser = argparse.ArgumentParser(
        prog="python -m colab_worker.interfaces.mcp_server",
        description="Run the thin async colab-worker MCP server.",
    )
    parser.add_argument("--transport", choices=("stdio", "streamable-http"), default="stdio")
    parser.add_argument("--host", default=_DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=_DEFAULT_PORT)
    parser.add_argument("--path", default=_DEFAULT_PATH)
    parser.add_argument("--tailscale-tag", default=None)
    parser.add_argument("--tailscale-port", type=int, default=None)
    parser.add_argument("--tailscale-user", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--ssh-target", default=None)
    parser.add_argument("--profiles-dir", default=None)
    parser.add_argument("--shell", choices=("auto", "bash", "powershell"), default=None)
    parser.add_argument("--compress-requests", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--run-root", default=None)
    parser.add_argument("--remote-run-root", default=None)
    parser.add_argument("--remote-python", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Module entry point for ``python -m colab_worker.interfaces.mcp_server``."""
    args = build_mcp_parser().parse_args(argv)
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
    try:
        run_mcp_server(cfg)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
