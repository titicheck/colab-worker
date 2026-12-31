"""Offline tests for the thin async MCP server (Layer 4, pure mcp 2.x MCPServer)."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import anyio
import httpx
import pytest
from mcp.client.session import ClientSession
from mcp.server.mcpserver import MCPServer
from mcp.shared.memory import create_client_server_memory_streams

from colab_worker.interfaces._endpoint import EndpointConfig, EndpointResolver
from colab_worker.interfaces.mcp_server import (
    MCPServerConfig,
    _call_with_tool_errors,
    build_mcp_parser,
    build_transport_security_settings,
    create_mcp_server,
    main as mcp_main,
)
from colab_worker.mechanisms.jobs import JobHandle, JobRuntime, PlaneMode, WorkspaceMode
from colab_worker.ops.tailscale import EndpointProbeResult, TailscaleEndpoint

EXPECTED_TOOLS = frozenset(
    {
        "list_presets",
        "list_backends",
        "job_list",
        "submit_job",
        "run_workflow",
        "job_status",
        "job_result",
        "resume_job",
        "cancel_job",
        "cleanup_job",
    }
)


@asynccontextmanager
async def _open_session(server: MCPServer) -> AsyncIterator[ClientSession]:
    async with create_client_server_memory_streams() as (client_streams, server_streams):
        cli_read, cli_write = client_streams
        srv_read, srv_write = server_streams
        async with anyio.create_task_group() as tg:
            tg.start_soon(
                server._lowlevel_server.run,
                srv_read,
                srv_write,
                server._lowlevel_server.create_initialization_options(),
            )
            async with ClientSession(cli_read, cli_write) as session:
                await session.initialize()
                try:
                    yield session
                finally:
                    tg.cancel_scope.cancel()


def _parse_tool_json(result: Any) -> dict[str, Any]:
    assert result.is_error is False, f"Unexpected tool error: {result.content}"
    if result.structured_content is not None:
        assert isinstance(result.structured_content, dict)
        return dict(result.structured_content)
    assert result.content
    text = getattr(result.content[0], "text", "")
    data = json.loads(text)
    assert isinstance(data, dict)
    return data


def _error_text(result: Any) -> str:
    assert result.is_error is True, f"Expected tool error, got: {result}"
    return "\n".join(getattr(item, "text", "") for item in result.content)


class _FakeJobRuntime:
    """In-memory spy implementing the public JobRuntime surface used by mcp_server."""

    def __init__(self, default_root: Path) -> None:
        self.default_root = default_root
        self.jobs: dict[str, dict[str, Any]] = {}
        self.results: dict[str, dict[str, Any]] = {}
        self.active: set[str] = set()
        self.events: list[str] = []
        self.fail_submit_error: Exception | None = None
        self.fail_workflow_error: Exception | None = None
        self.active_local_map: dict[str, int] = {}
        self.aclose_started = asyncio.Event()
        self.aclose_cancelled = False
        self.aclose_count = 0

    def _job_dir(self, job_id: str, run_root: str | Path | None) -> Path:
        root = Path(run_root) if run_root is not None else self.default_root
        return root / job_id

    def active_local_counts_by_base_url(self) -> dict[str, int]:
        return dict(self.active_local_map)

    def list_jobs(self, *, run_root: str | Path | None = None) -> list[dict[str, Any]]:
        self.events.append("list_jobs")
        return [dict(meta) for meta in self.jobs.values()]

    async def submit(
        self,
        prompt: str,
        preset: str,
        target_root: str | Path,
        permission_mode: str = "read_only",
        workspace: WorkspaceMode = "inherit",
        run_root: str | Path | None = None,
        *,
        plane: PlaneMode = "local",
        role: str = "worker",
        allowed_roots: Any = None,
        base_url: str | None = None,
        ssh_target: str | None = None,
        service_tag: str | None = None,
        remote_python: str | None = None,
    ) -> JobHandle:
        self.events.append(f"submit:{plane}:{service_tag}:{base_url or ssh_target}")
        if self.fail_submit_error is not None:
            raise self.fail_submit_error
        job_id = f"sub-{len(self.jobs) + 1}"
        job_dir = self._job_dir(job_id, run_root)
        self.jobs[job_id] = {
            "job_id": job_id,
            "mechanism": "subagent",
            "plane": plane,
            "workspace": workspace,
            "state": "running",
            "preset": preset,
            "role": role,
            "current_turn": 1,
            "active_tool": "read_file",
            "resume_count": 0,
            "base_url": base_url,
            "remote_ssh_target": ssh_target,
            "service_tag": service_tag,
            "remote_python": remote_python,
            "prompt": prompt,
        }
        self.active.add(job_id)
        return JobHandle(
            job_id=job_id,
            mechanism="subagent",
            plane=plane,
            workspace=workspace,
            run_dir=job_dir,
            state="running",
        )

    async def submit_workflow(
        self,
        script: str | None = None,
        preset: str = "",
        target_root: str | Path = ".",
        permission_mode: str = "read_only",
        workspace: WorkspaceMode = "inherit",
        run_root: str | Path | None = None,
        *,
        script_path: str | Path | None = None,
        args: Any = None,
        model_map: Any = None,
        plane: PlaneMode = "local",
        role: str = "workflow",
        allowed_roots: Any = None,
        base_url: str | None = None,
        ssh_target: str | None = None,
        service_tag: str | None = None,
        remote_python: str | None = None,
    ) -> JobHandle:
        self.events.append(f"submit_workflow:{plane}:{service_tag}:{base_url or ssh_target}")
        if self.fail_workflow_error is not None:
            raise self.fail_workflow_error
        job_id = f"wf-{len(self.jobs) + 1}"
        job_dir = self._job_dir(job_id, run_root)
        self.jobs[job_id] = {
            "job_id": job_id,
            "mechanism": "workflow",
            "plane": plane,
            "workspace": workspace,
            "state": "running",
            "preset": preset,
            "role": role,
            "current_turn": 0,
            "active_tool": None,
            "resume_count": 0,
            "base_url": base_url,
            "remote_ssh_target": ssh_target,
            "service_tag": service_tag,
            "remote_python": remote_python,
        }
        self.active.add(job_id)
        return JobHandle(
            job_id=job_id,
            mechanism="workflow",
            plane=plane,
            workspace=workspace,
            run_dir=job_dir,
            state="running",
        )

    def status(self, job_id: str, *, run_root: str | Path | None = None) -> dict[str, Any]:
        if job_id not in self.jobs:
            raise FileNotFoundError(f"Job not found: {job_id}")
        return dict(self.jobs[job_id])

    async def sync_status(
        self,
        job_id: str,
        *,
        run_root: str | Path | None = None,
        ssh_target: str | None = None,
    ) -> dict[str, Any]:
        self.events.append(f"sync_status:{job_id}")
        meta = self.status(job_id, run_root=run_root)
        if meta.get("plane") == "remote" and job_id in self.results:
            meta["state"] = self.results[job_id].get("status", "ok")
            meta["active_tool"] = None
            self.jobs[job_id] = dict(meta)
            self.active.discard(job_id)
        return meta

    def has_active_task(self, job_id: str, run_root: str | Path | None = None) -> bool:
        return job_id in self.active

    def result(self, job_id: str, *, run_root: str | Path | None = None) -> dict[str, Any]:
        self.events.append(f"result:{job_id}")
        if job_id not in self.results:
            raise FileNotFoundError(f"Result not found for job: {job_id}")
        return dict(self.results[job_id])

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
        self.events.append(f"resume:{job_id}:{service_tag}:{base_url or ssh_target}")
        meta = self.status(job_id, run_root=run_root)
        meta["state"] = "running"
        meta["resume_count"] = int(meta.get("resume_count") or 0) + 1
        meta["base_url"] = base_url
        meta["remote_ssh_target"] = ssh_target
        meta["service_tag"] = service_tag
        self.jobs[job_id] = meta
        self.active.add(job_id)
        return JobHandle(
            job_id=job_id,
            mechanism=meta["mechanism"],
            plane=meta["plane"],
            workspace=meta["workspace"],
            run_dir=self._job_dir(job_id, run_root),
            state="running",
        )

    async def cancel(
        self,
        job_id: str,
        *,
        run_root: str | Path | None = None,
        ssh_target: str | None = None,
    ) -> dict[str, Any]:
        self.events.append(f"cancel:{job_id}")
        meta = self.status(job_id, run_root=run_root)
        meta["state"] = "cancelled"
        meta["active_tool"] = None
        self.jobs[job_id] = meta
        self.active.discard(job_id)
        return dict(meta)

    async def acleanup(
        self,
        job_id: str,
        *,
        run_root: str | Path | None = None,
        remove_job_dir: bool = False,
    ) -> dict[str, Any]:
        self.events.append(f"acleanup:{job_id}:{remove_job_dir}")
        if remove_job_dir:
            self.jobs.pop(job_id, None)
            self.results.pop(job_id, None)
        return {"job_id": job_id, "removed_job_dir": remove_job_dir, "removed_worktree": False}

    async def aclose(self) -> None:
        self.aclose_count += 1
        self.aclose_started.set()
        self.events.append("aclose")
        try:
            await asyncio.sleep(0)
        except asyncio.CancelledError:
            self.aclose_cancelled = True
            raise


def test_endpoint_config_reads_remote_env_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COLAB_WORKER_REMOTE_PYTHON", " /opt/venv/bin/python ")
    monkeypatch.setenv("COLAB_WORKER_REMOTE_RUN_ROOT", " /data/cw_jobs/ ")
    cfg = EndpointConfig.from_env()
    assert cfg.remote_python == "/opt/venv/bin/python"
    assert cfg.remote_run_root == "/data/cw_jobs"

    override = EndpointConfig.from_env(remote_python="/usr/bin/python3", remote_run_root="/tmp/x/")
    assert override.remote_python == "/usr/bin/python3"
    assert override.remote_run_root == "/tmp/x"


def test_zero_backend_cold_start_and_exact_10_tool_schema(tmp_path: Path) -> None:
    async def _run() -> None:
        fake_rt = _FakeJobRuntime(tmp_path)
        server = create_mcp_server(
            MCPServerConfig(run_root=tmp_path),
            runtime=fake_rt,  # type: ignore[arg-type]
        )
        async with _open_session(server) as session:
            tools_resp = await session.list_tools()
            names = {tool.name for tool in tools_resp.tools}
            assert names == EXPECTED_TOOLS
            assert len(names) == 10
            assert not any(n.startswith("server_") for n in names)
            assert "wait" not in names

            # Verify explicit MCP ToolAnnotations for read/write/destructive gateway routing
            by_name = {tool.name: tool for tool in tools_resp.tools}
            expected_annotations = {
                "list_presets": (True, False, True, False),
                "list_backends": (True, False, True, True),
                "job_list": (True, False, True, False),
                "job_status": (True, False, True, True),
                "job_result": (True, False, True, True),
                "submit_job": (False, False, False, True),
                "run_workflow": (False, False, False, True),
                "resume_job": (False, False, False, True),
                "cancel_job": (False, True, True, True),
                "cleanup_job": (False, True, True, False),
            }
            for tname, exp_tuple in expected_annotations.items():
                ann = by_name[tname].annotations
                assert ann is not None, f"Missing ToolAnnotations on {tname}"
                assert (
                    ann.read_only_hint,
                    ann.destructive_hint,
                    ann.idempotent_hint,
                    ann.open_world_hint,
                ) == exp_tuple, f"Unexpected ToolAnnotations on {tname}: {ann}"

            submit_tool = next(t for t in tools_resp.tools if t.name == "submit_job")
            props = submit_tool.input_schema.get("properties", {})
            assert "system_prompt" not in props
            assert "json_schema" not in props
            assert "run_root" in (submit_tool.description or "")

            presets = _parse_tool_json(await session.call_tool("list_presets", {}))
            assert isinstance(presets["presets"], list)

            backends = _parse_tool_json(await session.call_tool("list_backends", {}))
            assert backends == {"backends": []}

            jobs = _parse_tool_json(await session.call_tool("job_list", {"run_root": str(tmp_path)}))
            assert jobs == {"jobs": []}

            cleaned = _parse_tool_json(
                await session.call_tool(
                    "cleanup_job",
                    {"job_id": "missing-id", "run_root": str(tmp_path), "remove_job_dir": False},
                )
            )
            assert cleaned["job_id"] == "missing-id"
            assert "acleanup:missing-id:False" in fake_rt.events

            err_res = await session.call_tool(
                "submit_job",
                {
                    "prompt": "hello",
                    "preset": "qwen4-low",
                    "target_root": str(tmp_path),
                },
            )
            assert "Local plane requires" in _error_text(err_res)

    asyncio.run(_run())


def test_full_async_lifecycle_subagent_workflow_and_list_backends(tmp_path: Path) -> None:
    async def _run() -> None:
        fake_rt = _FakeJobRuntime(tmp_path)
        fake_rt.active_local_map = {"http://100.64.0.1:8080": 2}
        peers = [
            TailscaleEndpoint(
                hostname="gpu-a",
                ip="100.64.0.1",
                base_url="http://100.64.0.1:8080/v1",
                ssh_target="root@100.64.0.1",
            ),
            TailscaleEndpoint(
                hostname="gpu-b",
                ip="100.64.0.2",
                base_url="http://100.64.0.2:8080/v1",
                ssh_target="root@100.64.0.2",
            ),
        ]
        probe_calls = 0

        async def _discover(tag: str, **_kw: Any) -> list[TailscaleEndpoint]:
            return list(peers)

        async def _probe(eps: list[TailscaleEndpoint], **_kw: Any) -> list[EndpointProbeResult]:
            nonlocal probe_calls
            probe_calls += 1
            return [
                EndpointProbeResult(
                    endpoint=ep,
                    ready=True,
                    models=("qwen4-35b-a3b",),
                    metrics_text=(
                        "vllm:kv_cache_usage_perc 0.10\n"
                        "vllm:num_requests_waiting 0\n"
                        "vllm:num_requests_running 1\n"
                    ),
                )
                for ep in eps
            ]

        cfg = EndpointConfig(service_tag="tag:vllm", remote_python="/opt/py")
        resolver = EndpointResolver(cfg, discover_fn=_discover, probe_fn=_probe)
        server = create_mcp_server(
            MCPServerConfig(run_root=tmp_path, tailscale_tag="tag:vllm", remote_python="/opt/py"),
            runtime=fake_rt,  # type: ignore[arg-type]
            resolver=resolver,
        )

        async with _open_session(server) as session:
            # Dispatch first job so router records dispatches on gpu-a.
            sub = _parse_tool_json(
                await session.call_tool(
                    "submit_job",
                    {
                        "prompt": "inspect",
                        "preset": "qwen4-low",
                        "target_root": str(tmp_path),
                        "plane": "remote",
                        "run_root": str(tmp_path),
                    },
                )
            )
            sub_id = sub["job_id"]
            assert sub["plane"] == "remote"
            assert sub["hostname"] == "gpu-a"
            assert sub["base_url"] is None or sub["base_url"] == "http://100.64.0.1:8080/v1"
            assert sub["remote_ssh_target"] == "root@100.64.0.1"
            assert sub["service_tag"] == "tag:vllm"

            # Side-effect-free list_backends must not expose or reset internal router dispatches.
            listed = _parse_tool_json(await session.call_tool("list_backends", {}))
            rows = listed["backends"]
            assert len(rows) == 2
            assert rows[0]["models"] == ["qwen4-35b-a3b"]
            assert rows[0]["active_local_jobs"] == 2
            assert rows[0]["service_tag"] == "tag:vllm"
            assert "dispatches" not in rows[0]
            assert "active_local" not in rows[0]

            # Next submit must pick gpu-b (dispatches=0) proving list_backends did not reset cache.
            wf = _parse_tool_json(
                await session.call_tool(
                    "run_workflow",
                    {
                        "preset": "qwen4-low",
                        "target_root": str(tmp_path),
                        "script": "return {'ok': True}",
                        "plane": "local",
                        "run_root": str(tmp_path),
                    },
                )
            )
            wf_id = wf["job_id"]
            assert wf["hostname"] == "gpu-b"
            assert wf["mechanism"] == "workflow"

            # Running job_result is non-blocking.
            st = _parse_tool_json(
                await session.call_tool("job_status", {"job_id": sub_id, "run_root": str(tmp_path)})
            )
            assert st["state"] == "running"
            pending = _parse_tool_json(
                await session.call_tool("job_result", {"job_id": sub_id, "run_root": str(tmp_path)})
            )
            assert pending["ready"] is False
            assert pending["state"] == "running"
            assert f"sync_status:{sub_id}" in fake_rt.events

            # Remote job_result auto-syncs when result becomes available.
            fake_rt.results[sub_id] = {"job_id": sub_id, "status": "ok", "text": "done"}
            term = _parse_tool_json(
                await session.call_tool("job_result", {"job_id": sub_id, "run_root": str(tmp_path)})
            )
            assert term["ready"] is True
            assert term["status"] == "ok"
            assert term["run_dir"] == str((tmp_path / sub_id).resolve())
            assert term["artifacts_dir"] == str((tmp_path / sub_id).resolve() / "artifacts")

            # Resume follows 4-step affinity-first (stays pinned to gpu-a).
            resumed = _parse_tool_json(
                await session.call_tool(
                    "resume_job",
                    {"job_id": sub_id, "prompt": "continue", "run_root": str(tmp_path)},
                )
            )
            assert resumed["resume_count"] == 1
            assert resumed["remote_ssh_target"] == "root@100.64.0.1"

            # Cancel and cleanup (remove_job_dir=False then True).
            cancelled = _parse_tool_json(
                await session.call_tool("cancel_job", {"job_id": wf_id, "run_root": str(tmp_path)})
            )
            assert cancelled["state"] == "cancelled"
            cleaned_keep = _parse_tool_json(
                await session.call_tool(
                    "cleanup_job",
                    {"job_id": wf_id, "run_root": str(tmp_path), "remove_job_dir": False},
                )
            )
            assert cleaned_keep["removed_job_dir"] is False
            cleaned_rm = _parse_tool_json(
                await session.call_tool(
                    "cleanup_job",
                    {"job_id": wf_id, "run_root": str(tmp_path), "remove_job_dir": True},
                )
            )
            assert cleaned_rm["removed_job_dir"] is True
            assert f"acleanup:{wf_id}:True" in fake_rt.events

            # Pool invalidation on remote submit failure.
            fake_rt.fail_submit_error = RuntimeError("ssh down")
            err = await session.call_tool(
                "submit_job",
                {
                    "prompt": "boom",
                    "preset": "qwen4-low",
                    "target_root": str(tmp_path),
                    "plane": "remote",
                    "run_root": str(tmp_path),
                },
            )
            assert "ssh down" in _error_text(err)
            assert probe_calls == 2  # initial pool load + list_backends; cache invalidated next

            fake_rt.fail_submit_error = None
            after_inv = _parse_tool_json(
                await session.call_tool(
                    "submit_job",
                    {
                        "prompt": "retry",
                        "preset": "qwen4-low",
                        "target_root": str(tmp_path),
                        "plane": "remote",
                        "run_root": str(tmp_path),
                    },
                )
            )
            assert after_inv["job_id"].startswith("sub-")
            assert probe_calls == 3

    asyncio.run(_run())


def test_list_backends_static_base_url_and_ssh_target(tmp_path: Path) -> None:
    async def _run() -> None:
        fake_rt = _FakeJobRuntime(tmp_path)
        fake_rt.active_local_map = {"http://127.0.0.1:8080": 1}

        async def _probe(eps: list[TailscaleEndpoint], **_kw: Any) -> list[EndpointProbeResult]:
            return [
                EndpointProbeResult(
                    endpoint=eps[0],
                    ready=True,
                    models=("static-model",),
                    metrics_text="vllm:kv_cache_usage_perc 0.25\nvllm:num_requests_waiting 0\nvllm:num_requests_running 2\n",
                )
            ]

        resolver_http = EndpointResolver(
            EndpointConfig(base_url="http://user:secret@127.0.0.1:8080/v1"),
            probe_fn=_probe,
        )
        srv_http = create_mcp_server(
            MCPServerConfig(run_root=tmp_path),
            runtime=fake_rt,  # type: ignore[arg-type]
            resolver=resolver_http,
        )
        async with _open_session(srv_http) as session:
            data = _parse_tool_json(await session.call_tool("list_backends", {}))
            assert len(data["backends"]) == 1
            b = data["backends"][0]
            assert b["base_url"] == "http://127.0.0.1:8080/v1"
            assert "secret" not in b["base_url"]
            assert b["ready"] is True
            assert b["models"] == ["static-model"]
            assert b["active_local_jobs"] == 1

        resolver_ssh = EndpointResolver(EndpointConfig(ssh_target="root@100.64.0.9"))
        srv_ssh = create_mcp_server(
            MCPServerConfig(run_root=tmp_path),
            runtime=fake_rt,  # type: ignore[arg-type]
            resolver=resolver_ssh,
        )
        async with _open_session(srv_ssh) as session:
            data = _parse_tool_json(await session.call_tool("list_backends", {}))
            assert data["backends"] == [
                {
                    "hostname": "static",
                    "ip": "",
                    "base_url": None,
                    "ssh_target": "root@100.64.0.9",
                    "service_tag": None,
                    "ready": None,
                    "models": [],
                    "kv_cache_usage": None,
                    "requests_waiting": None,
                    "requests_running": None,
                    "active_local_jobs": 0,
                }
            ]

    asyncio.run(_run())


def test_tool_error_translation_and_unexpected_error_sanitization(tmp_path: Path) -> None:
    async def _run() -> None:
        from mcp.server.mcpserver.exceptions import ToolError

        for exc in (
            ValueError("bad value"),
            FileNotFoundError("missing file"),
            RuntimeError("runtime failed"),
            TimeoutError("timed out"),
        ):
            with pytest.raises(ToolError, match=str(exc)):
                async def _boom(e: Exception = exc) -> None:
                    raise e

                await _call_with_tool_errors(_boom)

        fake_rt = _FakeJobRuntime(tmp_path)
        fake_rt.fail_submit_error = KeyError("SECRET_INTERNAL_TOKEN")
        resolver = EndpointResolver(EndpointConfig(base_url="http://127.0.0.1:8080/v1"))
        server = create_mcp_server(
            MCPServerConfig(run_root=tmp_path),
            runtime=fake_rt,  # type: ignore[arg-type]
            resolver=resolver,
        )
        async with _open_session(server) as session:
            res = await session.call_tool(
                "submit_job",
                {"prompt": "hi", "preset": "qwen4-low", "target_root": str(tmp_path)},
            )
            text = _error_text(res)
            assert "SECRET_INTERNAL_TOKEN" not in text

    asyncio.run(_run())


def test_tailscale_hot_switching_coalescing_and_multi_tag(tmp_path: Path) -> None:
    async def _run() -> None:
        fake_rt = _FakeJobRuntime(tmp_path)
        now = 100.0
        discover_calls: dict[str, int] = {}
        probe_calls: dict[str, int] = {}
        pool_ips: dict[str, list[str]] = {
            "tag:fp8": ["100.64.0.10"],
            "tag:awq": ["100.64.0.20"],
        }

        async def _discover(tag: str, **_kw: Any) -> list[TailscaleEndpoint]:
            discover_calls[tag] = discover_calls.get(tag, 0) + 1
            await asyncio.sleep(0.02)
            return [
                TailscaleEndpoint(
                    hostname=f"{tag}-{ip}",
                    ip=ip,
                    base_url=f"http://{ip}:8080/v1",
                    ssh_target=f"root@{ip}",
                )
                for ip in pool_ips[tag]
            ]

        async def _probe(eps: list[TailscaleEndpoint], **_kw: Any) -> list[EndpointProbeResult]:
            tag = eps[0].hostname.split("-", 1)[0]
            probe_calls[tag] = probe_calls.get(tag, 0) + 1
            return [
                EndpointProbeResult(
                    endpoint=ep,
                    ready=True,
                    models=("m",),
                    metrics_text="vllm:kv_cache_usage_perc 0.0\nvllm:num_requests_waiting 0\nvllm:num_requests_running 0\n",
                )
                for ep in eps
            ]

        resolver = EndpointResolver(
            EndpointConfig(service_tag="tag:fp8"),
            cache_ttl_s=5.0,
            discover_fn=_discover,
            probe_fn=_probe,
            clock_fn=lambda: now,
        )
        server = create_mcp_server(
            MCPServerConfig(run_root=tmp_path),
            runtime=fake_rt,  # type: ignore[arg-type]
            resolver=resolver,
        )
        async with _open_session(server) as session:
            # Parallel burst fan-out coalesces into 1 discover + 1 probe.
            burst = await asyncio.gather(
                *[
                    session.call_tool(
                        "submit_job",
                        {
                            "prompt": f"p{i}",
                            "preset": "qwen4-low",
                            "target_root": str(tmp_path),
                            "service_tag": "tag:fp8",
                        },
                    )
                    for i in range(4)
                ]
            )
            for r in burst:
                assert _parse_tool_json(r)["base_url"] == "http://100.64.0.10:8080/v1"
            assert discover_calls["tag:fp8"] == 1
            assert probe_calls["tag:fp8"] == 1

            # Multi-service_tag routing hits distinct pool.
            awq = _parse_tool_json(
                await session.call_tool(
                    "submit_job",
                    {
                        "prompt": "awq",
                        "preset": "qwen4-low",
                        "target_root": str(tmp_path),
                        "service_tag": "tag:awq",
                    },
                )
            )
            assert awq["base_url"] == "http://100.64.0.20:8080/v1"

            # Hot GPU IP rotation picked up after TTL expires with zero server restart.
            pool_ips["tag:fp8"] = ["100.64.0.99"]
            now += 6.0
            rotated = _parse_tool_json(
                await session.call_tool(
                    "submit_job",
                    {
                        "prompt": "after-rotation",
                        "preset": "qwen4-low",
                        "target_root": str(tmp_path),
                        "service_tag": "tag:fp8",
                    },
                )
            )
            assert rotated["base_url"] == "http://100.64.0.99:8080/v1"
            assert discover_calls["tag:fp8"] == 2

    asyncio.run(_run())


def test_streamable_http_bind_guard_and_transport_security() -> None:
    for loopback in ("127.0.0.1", "localhost", "LOCALHOST", "::1", "[::1]"):
        host, sec = build_transport_security_settings(loopback)
        assert host in ("127.0.0.1", "localhost", "::1")
        assert sec is None

    for bad_host in ("0.0.0.0", "::", "::ffff:0.0.0.0", "8.8.8.8", "example.com"):
        with pytest.raises(ValueError):
            build_transport_security_settings(bad_host)

    assert mcp_main(["--transport", "streamable-http", "--host", "0.0.0.0"]) == 2
    parser_opts = {
        opt for action in build_mcp_parser()._actions for opt in action.option_strings
    }
    assert "--api-key" not in parser_opts
    assert "--profile-env" not in parser_opts
    assert "--stateless-http" not in parser_opts

    async def _check_http(bind_input: str, valid_host_hdrs: list[str], valid_origins: list[str]) -> None:
        bind_host, sec = build_transport_security_settings(bind_input)
        assert sec is not None
        assert sec.enable_dns_rebinding_protection is True
        server = create_mcp_server(MCPServerConfig(transport="streamable-http", host=bind_host))
        app = server.streamable_http_app(
            streamable_http_path="/mcp",
            transport_security=sec,
            host=bind_host,
        )
        init_payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "0"},
            },
        }
        transport = httpx.ASGITransport(app=app)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                for hdr in valid_host_hdrs:
                    resp = await client.post(
                        "/mcp",
                        json=init_payload,
                        headers={
                            "Host": hdr,
                            "Accept": "application/json, text/event-stream",
                        },
                    )
                    assert resp.status_code not in (421, 403), f"{bind_input} rejected Host={hdr}: {resp.status_code}"
                for origin in valid_origins:
                    resp = await client.post(
                        "/mcp",
                        json=init_payload,
                        headers={
                            "Host": valid_host_hdrs[0],
                            "Origin": origin,
                            "Accept": "application/json, text/event-stream",
                        },
                    )
                    assert resp.status_code not in (421, 403), f"{bind_input} rejected Origin={origin}: {resp.status_code}"

                bad_host_resp = await client.post(
                    "/mcp",
                    json=init_payload,
                    headers={
                        "Host": "evil.example.com",
                        "Accept": "application/json, text/event-stream",
                    },
                )
                assert bad_host_resp.status_code == 421

                bad_origin_resp = await client.post(
                    "/mcp",
                    json=init_payload,
                    headers={
                        "Host": valid_host_hdrs[0],
                        "Origin": "http://evil.example.com",
                        "Accept": "application/json, text/event-stream",
                    },
                )
                assert bad_origin_resp.status_code == 403

    async def _run_all() -> None:
        await _check_http(
            "127.0.0.2",
            ["127.0.0.2", "127.0.0.2:8765"],
            ["http://127.0.0.2", "http://127.0.0.2:8765"],
        )
        await _check_http(
            "192.168.1.50",
            ["192.168.1.50", "192.168.1.50:8765"],
            ["http://192.168.1.50", "http://192.168.1.50:8765"],
        )
        await _check_http(
            "100.64.0.1",
            ["100.64.0.1", "100.64.0.1:8765"],
            ["http://100.64.0.1", "http://100.64.0.1:8765"],
        )
        await _check_http(
            "fd7a:115c:a1e0::1",
            ["[fd7a:115c:a1e0::1]", "[fd7a:115c:a1e0::1]:8765"],
            ["http://[fd7a:115c:a1e0::1]", "http://[fd7a:115c:a1e0::1]:8765"],
        )

    asyncio.run(_run_all())


def test_shielded_lifespan_aclose_cancels_local_and_leaves_remote_running(tmp_path: Path) -> None:
    async def _run() -> None:
        runtime = JobRuntime(base_url=None, default_run_root_path=tmp_path)
        local_cancelled = asyncio.Event()
        remote_dir = tmp_path / "rem-detached"
        remote_dir.mkdir(parents=True)
        (remote_dir / "meta.json").write_text(
            json.dumps(
                {
                    "job_id": "rem-detached",
                    "mechanism": "subagent",
                    "plane": "remote",
                    "workspace": "inherit",
                    "state": "running",
                    "remote_ssh_target": "root@100.64.0.1",
                }
            ),
            encoding="utf-8",
        )

        # Register a fake in-flight local task owned by this runtime.
        from colab_worker.core.tools.builtins import ProcessTracker
        from colab_worker.mechanisms import jobs as jobs_mod

        async def _stuck_local() -> None:
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                local_cancelled.set()
                raise

        local_dir = tmp_path / "loc-active"
        local_dir.mkdir(parents=True)
        key = jobs_mod._job_key(local_dir)
        task = asyncio.create_task(_stuck_local())
        await asyncio.sleep(0)
        entry = jobs_mod._LocalJobEntry(
            task=task,
            tracker=ProcessTracker(),
            loop=asyncio.get_running_loop(),
            attempt_id="a1",
            origin="http://127.0.0.1:8080",
            owner_runtime_id=id(runtime),
        )
        jobs_mod._ACTIVE_LOCAL_JOBS[key] = entry

        server = create_mcp_server(MCPServerConfig(run_root=tmp_path), runtime=runtime)
        try:
            async with server._lowlevel_server.lifespan(server._lowlevel_server):
                # Force outer cancellation while exiting lifespan; shield must still run aclose().
                with anyio.CancelScope() as outer:
                    outer.cancel()
        finally:
            jobs_mod._ACTIVE_LOCAL_JOBS.pop(key, None)

        assert local_cancelled.is_set()
        assert task.cancelled() or task.done()
        remote_meta = json.loads((remote_dir / "meta.json").read_text(encoding="utf-8"))
        assert remote_meta["state"] == "running"

    asyncio.run(_run())
