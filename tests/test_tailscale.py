"""Offline unit tests for ops.tailscale and interfaces._endpoint."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
import textwrap
from pathlib import Path
from typing import Any

import httpx
import pytest
from conftest import write_json

from colab_worker.interfaces._endpoint import EndpointConfig, EndpointResolver
from colab_worker.mechanisms import JobRuntime
from colab_worker.ops.tailscale import (
    DEFAULT_TAILSCALE_PORT,
    EndpointProbeResult,
    TailscaleEndpoint,
    discover_tailscale_peers,
    probe_ready_endpoints,
)


def _make_ts_shim(tmp_path: Path, payload: dict[str, Any], rc: int = 0) -> Path:
    data_file = tmp_path / "ts_status.json"
    data_file.write_text(json.dumps(payload), encoding="utf-8", newline="\n")
    py = tmp_path / "ts_shim.py"
    py.write_text(
        textwrap.dedent(
            f"""
            import sys
            from pathlib import Path
            if {rc} != 0:
                sys.stderr.write("tailscale error\\n")
                sys.exit({rc})
            sys.stdout.write(Path({str(data_file)!r}).read_text(encoding="utf-8"))
            sys.exit(0)
            """
        ),
        encoding="utf-8",
        newline="\n",
    )
    if os.name == "nt":
        cmd = tmp_path / "ts_shim.cmd"
        cmd.write_text(f'@echo off\r\n"{sys.executable}" -B "{py}" %*\r\n', encoding="ascii", newline="\r\n")
        return cmd
    sh = tmp_path / "ts_shim.sh"
    sh.write_text(f'#!/bin/sh\nexec "{sys.executable}" -B "{py}" "$@"\n', encoding="utf-8", newline="\n")
    sh.chmod(sh.stat().st_mode | stat.S_IEXEC)
    return sh


async def test_discover_tailscale_peers_dual_stack_and_fail_closed(tmp_path: Path) -> None:
    payload = {
        "Peer": {
            "p2": {
                "HostName": "gpu-b",
                "Online": True,
                "Tags": ["tag:vllm"],
                "TailscaleIPs": ["fd7a:115c:a1e0::2"],
            },
            "p1": {
                "HostName": "gpu-a",
                "Online": True,
                "Tags": ["tag:vllm"],
                "TailscaleIPs": ["fd7a:115c:a1e0::1", "100.64.0.10"],
            },
            "off": {
                "HostName": "gpu-off",
                "Online": False,
                "Tags": ["tag:vllm"],
                "TailscaleIPs": ["100.64.0.99"],
            },
            "other": {
                "HostName": "gpu-other",
                "Online": True,
                "Tags": ["tag:db"],
                "TailscaleIPs": ["100.64.0.50"],
            },
        }
    }
    shim = _make_ts_shim(tmp_path, payload)
    eps = await discover_tailscale_peers("vllm", tailscale_bin=str(shim), port=8080, ssh_user="ubuntu")
    assert [e.hostname for e in eps] == ["gpu-a", "gpu-b"]
    # Prefers 100.64.0.0/10 IPv4 when available
    assert eps[0].ip == "100.64.0.10"
    assert eps[0].base_url == "http://100.64.0.10:8080/v1"
    assert eps[0].ssh_target == "ubuntu@100.64.0.10"
    # IPv6 formatted bracketed in base_url and unbracketed in ssh_target
    assert eps[1].ip == "fd7a:115c:a1e0::2"
    assert eps[1].base_url == "http://[fd7a:115c:a1e0::2]:8080/v1"
    assert eps[1].ssh_target == "ubuntu@fd7a:115c:a1e0::2"

    with pytest.raises(RuntimeError, match="No online Tailscale peers"):
        await discover_tailscale_peers("tag:missing", tailscale_bin=str(shim))

    bad_shim = _make_ts_shim(tmp_path, {}, rc=1)
    with pytest.raises(RuntimeError, match="failed"):
        await discover_tailscale_peers("tag:vllm", tailscale_bin=str(bad_shim))


async def test_probe_ready_endpoints_auth_json_validation_and_bounded_metrics() -> None:
    eps = [
        TailscaleEndpoint("ok-metrics", "100.64.0.1", "http://100.64.0.1:8080/v1", "root@100.64.0.1"),
        TailscaleEndpoint("empty-data", "100.64.0.2", "http://100.64.0.2:8080/v1", "root@100.64.0.2"),
        TailscaleEndpoint("html-metrics", "100.64.0.3", "http://100.64.0.3:8080/v1", "root@100.64.0.3"),
        TailscaleEndpoint("big-metrics", "100.64.0.4", "http://100.64.0.4:8080/v1", "root@100.64.0.4"),
    ]
    seen_auth: list[tuple[str, str | None]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_auth.append((str(req.url), req.headers.get("authorization")))
        host = req.url.host
        if req.url.path == "/v1/models":
            if host == "100.64.0.2":
                return httpx.Response(200, json={"data": []})
            return httpx.Response(200, json={"data": [{"id": "qwen4"}, {"id": "qwen4"}, {"id": ""}]})
        if req.url.path == "/metrics":
            if host == "100.64.0.1":
                body = (
                    "# HELP foo\n"
                    "other_metric 1\n"
                    "vllm:kv_cache_usage_perc 0.25\n"
                    "vllm:num_requests_waiting 0\n"
                )
                return httpx.Response(200, text=body, headers={"content-type": "text/plain; version=0.0.4"})
            if host == "100.64.0.3":
                return httpx.Response(200, text="<html>nope</html>", headers={"content-type": "text/html"})
            if host == "100.64.0.4":
                huge = "vllm:kv_cache_usage_perc 0.1\n" + ("x" * (5 * 1024 * 1024))
                return httpx.Response(200, text=huge, headers={"content-type": "text/plain"})
        return httpx.Response(404)

    res = await probe_ready_endpoints(eps, api_key="tok-123", transport=httpx.MockTransport(handler))
    by_host = {r.endpoint.hostname: r for r in res}

    assert by_host["ok-metrics"].ready is True
    assert by_host["ok-metrics"].models == ("qwen4",)
    assert by_host["ok-metrics"].metrics_text is not None
    assert "vllm:kv_cache_usage_perc 0.25" in by_host["ok-metrics"].metrics_text
    assert "other_metric" not in by_host["ok-metrics"].metrics_text

    assert by_host["empty-data"].ready is False
    assert by_host["html-metrics"].ready is True and by_host["html-metrics"].metrics_text is None
    assert by_host["big-metrics"].ready is True and by_host["big-metrics"].metrics_text is None

    # Bearer token attached to BOTH /v1/models and /metrics
    assert ("http://100.64.0.1:8080/v1/models", "Bearer tok-123") in seen_auth
    assert ("http://100.64.0.1:8080/metrics", "Bearer tok-123") in seen_auth


async def test_endpoint_resolver_4_tier_routing_ttl_coalesce_and_list_backends() -> None:
    ep_a = TailscaleEndpoint("a", "100.64.0.1", "http://100.64.0.1:8080/v1", "root@100.64.0.1")
    ep_b = TailscaleEndpoint("b", "100.64.0.2", "http://100.64.0.2:8080/v1", "root@100.64.0.2")
    ep_c = TailscaleEndpoint("c", "100.64.0.3", "http://100.64.0.3:8080/v1", "root@100.64.0.3")
    ep_d = TailscaleEndpoint("d", "100.64.0.4", "http://100.64.0.4:8080/v1", "root@100.64.0.4")

    now = [0.0]
    discover_calls = 0
    probe_data: list[EndpointProbeResult] = [
        EndpointProbeResult(ep_a, True, ("m",), "vllm:kv_cache_usage_perc 0.5\nvllm:num_requests_waiting 0"),
        EndpointProbeResult(ep_b, True, ("m",), "vllm:kv_cache_usage_perc 0.1\nvllm:num_requests_waiting 0"),
        EndpointProbeResult(ep_c, True, ("m",), None),  # Tier 2
        EndpointProbeResult(ep_d, True, ("m",), "vllm:kv_cache_usage_perc 0.9\nvllm:num_requests_waiting 2"),  # Tier 3
    ]

    async def _discover(_tag: str, **_kw: Any) -> list[TailscaleEndpoint]:
        nonlocal discover_calls
        discover_calls += 1
        await asyncio.sleep(0.01)
        return [ep_a, ep_b, ep_c, ep_d]

    async def _probe(_eps: Any, **_kw: Any) -> list[EndpointProbeResult]:
        return list(probe_data)

    resolver = EndpointResolver(
        EndpointConfig(service_tag="tag:vllm"),
        cache_ttl_s=5.0,
        discover_fn=_discover,
        probe_fn=_probe,
        clock_fn=lambda: now[0],
    )

    # Single-flight coalescing under concurrent resolve()
    r1, r2 = await asyncio.gather(resolver.resolve("local"), resolver.resolve("local"))
    assert discover_calls == 1
    # Tier 0: b (kv=0.1) then a (kv=0.5)
    assert {r1.hostname, r2.hostname} == {"b", "a"}

    # Tier 1: both a and b have dispatches=1; spreads evenly
    r3 = await resolver.resolve("local")
    r4 = await resolver.resolve("local")
    assert {r3.hostname, r4.hostname} == {"b", "a"}

    # Side-effect-free list_backends does NOT reset dispatches or expose internal dispatches
    listed = await resolver.list_backends()
    assert discover_calls == 2
    assert all("dispatches" not in item for item in listed)
    r5 = await resolver.resolve("local")
    assert discover_calls == 2  # still cached
    assert r5.hostname in {"b", "a"}

    # Refresh after TTL resets dispatches
    now[0] = 6.0
    probe_data = [
        EndpointProbeResult(ep_c, True, ("m",), None),
        EndpointProbeResult(ep_d, True, ("m",), "vllm:kv_cache_usage_perc 0.9\nvllm:num_requests_waiting 1"),
    ]
    r6 = await resolver.resolve("local", active_local_counts={"http://100.64.0.3:8080": 0})
    assert discover_calls == 3
    assert r6.hostname == "c"  # Tier 2 beats Tier 3 (waiting > 0)

    # Queue-only spread in Tier 3
    now[0] = 12.0
    probe_data = [
        EndpointProbeResult(ep_a, True, ("m",), "vllm:kv_cache_usage_perc 0.9\nvllm:num_requests_waiting 2"),
        EndpointProbeResult(ep_b, True, ("m",), "vllm:kv_cache_usage_perc 0.9\nvllm:num_requests_waiting 2"),
    ]
    t3_1 = await resolver.resolve("remote")
    t3_2 = await resolver.resolve("remote")
    assert {t3_1.hostname, t3_2.hostname} == {"a", "b"}
    assert t3_1.base_url is None and t3_1.ssh_target is not None


async def test_endpoint_resolver_precedence_and_affinity_resume(tmp_path: Path) -> None:
    ep_1 = TailscaleEndpoint("h1", "100.64.0.1", "http://100.64.0.1:8080/v1", "root@100.64.0.1")
    ep_2 = TailscaleEndpoint("h2", "100.64.0.2", "http://100.64.0.2:8080/v1", "root@100.64.0.2")
    ready_set = [ep_1, ep_2]

    async def _discover(_tag: str, **_kw: Any) -> list[TailscaleEndpoint]:
        return list(ready_set)

    async def _probe(eps: Any, **_kw: Any) -> list[EndpointProbeResult]:
        return [
            EndpointProbeResult(e, True, ("m",), "vllm:kv_cache_usage_perc 0.8\nvllm:num_requests_waiting 0" if e.hostname == "h1" else "vllm:kv_cache_usage_perc 0.1\nvllm:num_requests_waiting 0")
            for e in eps
        ]

    resolver = EndpointResolver(
        EndpointConfig(service_tag="tag:pool"),
        discover_fn=_discover,
        probe_fn=_probe,
    )

    # Plane-aware explicit override
    r_exp = await resolver.resolve("remote", ssh_target="root@manual")
    assert r_exp.ssh_target == "root@manual" and r_exp.base_url is None

    # 4-step same-pool affinity-first resume
    run_root = tmp_path / "runs"
    jdir = run_root / "aff1"
    write_json(
        jdir / "meta.json",
        {
            "job_id": "aff1",
            "attempt_id": "a1",
            "mechanism": "subagent",
            "resumable": True,
            "plane": "remote",
            "workspace": "inherit",
            "permission_mode": "read_only",
            "preset": "p",
            "role": "worker",
            "target_root": str(tmp_path),
            "workspace_root": str(tmp_path),
            "allowed_roots": [str(tmp_path)],
            "state": "ok",
            "service_tag": "tag:pool",
            "base_url": None,
            "remote_ssh_target": "root@100.64.0.1",
            "remote_python": "/opt/py",
            "payload": {"prompt": "old"},
        },
    )
    write_json(jdir / "messages.json", [{"role": "user", "content": "hi"}])

    resumed_targets: list[tuple[str, str]] = []

    class _FakeRunner:
        def __init__(self, target: str, _root: str, py: str) -> None:
            self.target = target
            self.py = py

        def remote_job_dir(self, jid: str) -> str:
            return f"/remote/{jid}"

        async def liveness(self, _jid: str) -> str:
            return "DEAD"

        async def prepare_resume(self, **kw: Any) -> str:
            resumed_targets.append((self.target, self.py))
            return f"/remote/{kw['job_id']}"

    rt = JobRuntime(
        default_run_root_path=run_root,
        remote_runner_factory=lambda t, r, p: _FakeRunner(t, r, p),  # type: ignore[arg-type,return-value]
    )

    # Affinity keeps h1 even though h2 has lower KV cache
    await resolver.resume_job(rt, "aff1", "next", run_root=run_root)
    assert resumed_targets[-1] == ("root@100.64.0.1", "/opt/py")

    # Fail-closed when still running (UNKNOWN liveness)
    write_json(jdir / "meta.json", {**json.loads((jdir / "meta.json").read_text(encoding="utf-8")), "state": "running"})

    class _UnknownRunner(_FakeRunner):
        async def liveness(self, _jid: str) -> str:
            return "UNKNOWN"

    rt_unk = JobRuntime(
        default_run_root_path=run_root,
        remote_runner_factory=lambda t, r, p: _UnknownRunner(t, r, p),  # type: ignore[arg-type,return-value]
    )
    with pytest.raises(RuntimeError, match="still running"):
        await resolver.resume_job(rt_unk, "aff1", "blocked", run_root=run_root)

    # Failover within same pool when h1 disappears
    write_json(jdir / "meta.json", {**json.loads((jdir / "meta.json").read_text(encoding="utf-8")), "state": "ok"})
    resolver.invalidate_pool("tag:pool")
    ready_set = [ep_2]
    await resolver.resume_job(rt, "aff1", "failover", run_root=run_root)
    assert resumed_targets[-1] == ("root@100.64.0.2", "/opt/py")


async def test_tailscale_calibrated_defaults_d5_and_d7(tmp_path: Path) -> None:
    import inspect

    assert DEFAULT_TAILSCALE_PORT == 8081
    assert EndpointConfig().tailscale_port == 8081
    assert EndpointResolver().probe_timeout_s == 5.0
    assert inspect.signature(probe_ready_endpoints).parameters["timeout_s"].default == 5.0

    payload = {
        "Peer": {
            "p1": {
                "HostName": "gpu-a",
                "Online": True,
                "Tags": ["tag:vllm"],
                "TailscaleIPs": ["100.64.0.10"],
            },
            "p2": {
                "HostName": "gpu-b",
                "Online": True,
                "Tags": ["tag:vllm"],
                "TailscaleIPs": ["fd7a:115c:a1e0::2"],
            },
        }
    }
    shim = _make_ts_shim(tmp_path, payload)
    eps = await discover_tailscale_peers("vllm", tailscale_bin=str(shim))
    assert eps[0].base_url == f"http://{eps[0].ip}:8081/v1"
    assert eps[1].base_url == f"http://[{eps[1].ip}]:8081/v1"
