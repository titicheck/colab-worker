"""Shared Layer 4 endpoint resolution, 4-tier routing, and affinity-first resume."""

from __future__ import annotations

import asyncio
import os
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from colab_worker.core.worker import MetricsSnapshot, normalize_backend_origin, parse_vllm_metrics
from colab_worker.mechanisms.jobs import JobHandle, JobRuntime, PlaneMode
from colab_worker.ops.tailscale import (
    DEFAULT_TAILSCALE_PORT,
    EndpointProbeResult,
    TailscaleEndpoint,
    discover_tailscale_peers,
    probe_ready_endpoints,
)

_DEFAULT_CACHE_TTL_S = 5.0  # [UNVERIFIED]
_DEFAULT_PROBE_TIMEOUT_S = 5.0  # [VERIFIED]
_DEFAULT_DISCOVER_TIMEOUT_S = 10.0  # [UNVERIFIED]
_DEFAULT_TAILSCALE_PORT = DEFAULT_TAILSCALE_PORT
_DEFAULT_TAILSCALE_USER = "root"

__all__ = [
    "EndpointConfig",
    "EndpointResolver",
    "ResolvedEndpoint",
]


@dataclass(frozen=True)
class EndpointConfig:
    """Default endpoint configuration derived from CLI flags or environment."""

    base_url: str | None = None
    ssh_target: str | None = None
    service_tag: str | None = None
    tailscale_port: int = _DEFAULT_TAILSCALE_PORT
    tailscale_user: str = _DEFAULT_TAILSCALE_USER
    api_key: str | None = None
    remote_python: str = "python3"
    remote_run_root: str = "/tmp/colab_worker_jobs"

    @classmethod
    def from_env(
        cls,
        *,
        base_url: str | None = None,
        ssh_target: str | None = None,
        service_tag: str | None = None,
        tailscale_port: int | None = None,
        tailscale_user: str | None = None,
        api_key: str | None = None,
        remote_python: str | None = None,
        remote_run_root: str | None = None,
    ) -> EndpointConfig:
        env_port_raw = os.environ.get("COLAB_WORKER_TAILSCALE_PORT", "").strip()
        if tailscale_port is not None:
            resolved_port = int(tailscale_port)
        elif env_port_raw:
            resolved_port = int(env_port_raw)
        else:
            resolved_port = _DEFAULT_TAILSCALE_PORT

        resolved_user = (
            tailscale_user
            or os.environ.get("COLAB_WORKER_TAILSCALE_USER", "").strip()
            or _DEFAULT_TAILSCALE_USER
        )
        resolved_base = base_url or os.environ.get("COLAB_WORKER_BASE_URL", "").strip() or None
        resolved_ssh = ssh_target or os.environ.get("COLAB_WORKER_SSH_TARGET", "").strip() or None
        resolved_tag = service_tag or os.environ.get("COLAB_WORKER_TAILSCALE_TAG", "").strip() or None
        resolved_py = (
            remote_python
            or os.environ.get("COLAB_WORKER_REMOTE_PYTHON", "").strip()
            or "python3"
        ).strip() or "python3"
        resolved_root = (
            remote_run_root
            or os.environ.get("COLAB_WORKER_REMOTE_RUN_ROOT", "").strip()
            or "/tmp/colab_worker_jobs"
        ).strip().rstrip("/") or "/"
        return cls(
            base_url=resolved_base,
            ssh_target=resolved_ssh,
            service_tag=resolved_tag,
            tailscale_port=resolved_port,
            tailscale_user=resolved_user,
            api_key=api_key,
            remote_python=resolved_py,
            remote_run_root=resolved_root,
        )


@dataclass(frozen=True)
class ResolvedEndpoint:
    """Resolved target for launching or resuming a job."""

    plane: PlaneMode
    base_url: str | None
    ssh_target: str | None
    service_tag: str | None
    hostname: str | None = None
    ip: str | None = None


@dataclass
class _PoolEntry:
    hostname: str
    ip: str
    base_url: str
    ssh_target: str
    models: tuple[str, ...]
    metrics: MetricsSnapshot | None
    dispatches: int = 0
    last_dispatch_seq: int = 0


@dataclass
class _PoolCache:
    expires_at: float
    entries: list[_PoolEntry]
    inflight: asyncio.Task[list[_PoolEntry]] | None = None


def _norm_tag(tag: str) -> str:
    cleaned = tag.strip()
    if not cleaned:
        raise ValueError("service_tag must be non-empty.")
    if not cleaned.lower().startswith("tag:"):
        cleaned = f"tag:{cleaned}"
    return cleaned.lower()


def _selection_key(
    entry: _PoolEntry,
    active_local_counts: Mapping[str, int],
) -> tuple[int, float, int, str, str]:
    """Coefficient-free 4-tier total-order selection key."""
    host_key = entry.hostname.lower()
    if entry.metrics is not None:
        if entry.metrics.requests_waiting == 0:
            if entry.dispatches == 0:
                return (0, entry.metrics.kv_cache_usage, entry.last_dispatch_seq, host_key, entry.ip)
            return (1, float(entry.dispatches), entry.last_dispatch_seq, host_key, entry.ip)
        return (
            3,
            float(entry.metrics.requests_waiting + entry.dispatches),
            entry.last_dispatch_seq,
            host_key,
            entry.ip,
        )
    origin = normalize_backend_origin(entry.base_url)
    active_local = int(active_local_counts.get(origin, 0))
    return (2, float(active_local + entry.dispatches), entry.last_dispatch_seq, host_key, entry.ip)


class EndpointResolver:
    """Plane-aware endpoint resolver with 5s single-flight TTL cache and 4-tier routing."""

    def __init__(
        self,
        config: EndpointConfig | None = None,
        *,
        cache_ttl_s: float = _DEFAULT_CACHE_TTL_S,  # [UNVERIFIED]
        probe_timeout_s: float = _DEFAULT_PROBE_TIMEOUT_S,  # [VERIFIED]
        discover_timeout_s: float = _DEFAULT_DISCOVER_TIMEOUT_S,  # [UNVERIFIED]
        discover_fn: Callable[..., Awaitable[list[TailscaleEndpoint]]] | None = None,
        probe_fn: Callable[..., Awaitable[list[EndpointProbeResult]]] | None = None,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self.config = config or EndpointConfig.from_env()
        self.cache_ttl_s = cache_ttl_s
        self.probe_timeout_s = probe_timeout_s
        self.discover_timeout_s = discover_timeout_s
        self._discover_fn = discover_fn or discover_tailscale_peers
        self._probe_fn = probe_fn or probe_ready_endpoints
        self._clock_fn = clock_fn or time.monotonic
        self._pools: dict[str, _PoolCache] = {}
        self._seq = 0

    def invalidate_pool(self, service_tag: str | None = None) -> None:
        """Synchronously drop cached pool entries (called on ``plane='remote'`` failures)."""
        if service_tag is None:
            self._pools.clear()
            return
        try:
            key = _norm_tag(service_tag)
        except ValueError:
            return
        cache = self._pools.get(key)
        if cache is not None:
            cache.expires_at = 0.0
            cache.entries = []

    async def _probe_pool_live(self, tag: str) -> list[EndpointProbeResult]:
        peers = await self._discover_fn(
            tag,
            port=self.config.tailscale_port,
            ssh_user=self.config.tailscale_user,
            timeout_s=self.discover_timeout_s,
        )
        return await self._probe_fn(
            peers,
            timeout_s=self.probe_timeout_s,
            api_key=self.config.api_key,
        )

    async def _get_ready_entries(self, tag: str) -> list[_PoolEntry]:
        key = _norm_tag(tag)
        now = self._clock_fn()
        cache = self._pools.get(key)
        if cache is not None and cache.entries and now < cache.expires_at:
            return cache.entries
        if cache is None:
            cache = _PoolCache(expires_at=0.0, entries=[], inflight=None)
            self._pools[key] = cache

        if cache.inflight is not None and not cache.inflight.done():
            if cache.inflight.get_loop() is asyncio.get_running_loop():
                return await asyncio.shield(cache.inflight)

        async def _refresh() -> list[_PoolEntry]:
            try:
                probes = await self._probe_pool_live(tag)
                entries: list[_PoolEntry] = []
                for p in probes:
                    if not p.ready:
                        continue
                    metrics = parse_vllm_metrics(p.metrics_text) if p.metrics_text else None
                    entries.append(
                        _PoolEntry(
                            hostname=p.endpoint.hostname,
                            ip=p.endpoint.ip,
                            base_url=p.endpoint.base_url,
                            ssh_target=p.endpoint.ssh_target,
                            models=p.models,
                            metrics=metrics,
                            dispatches=0,
                            last_dispatch_seq=0,
                        )
                    )
                if not entries:
                    raise RuntimeError(f"No ready backends found for Tailscale tag {tag!r}.")
                cache.entries = entries
                cache.expires_at = self._clock_fn() + self.cache_ttl_s
                return entries
            finally:
                if cache.inflight is refresh_task:
                    cache.inflight = None

        refresh_task = asyncio.create_task(_refresh())
        cache.inflight = refresh_task
        return await asyncio.shield(refresh_task)

    def _record_dispatch(self, entry: _PoolEntry) -> None:
        self._seq += 1
        entry.dispatches += 1
        entry.last_dispatch_seq = self._seq

    def _pick_entry(
        self,
        entries: list[_PoolEntry],
        active_local_counts: Mapping[str, int] | None,
    ) -> _PoolEntry:
        counts = active_local_counts or {}
        best = min(entries, key=lambda e: _selection_key(e, counts))
        self._record_dispatch(best)
        return best

    async def list_backends(
        self,
        service_tag: str | None = None,
        *,
        active_local_counts: Mapping[str, int] | None = None,
    ) -> list[dict[str, Any]]:
        """Live side-effect-free backend probe (never mutates router cache or exposes ``dispatches``)."""
        tag = service_tag or self.config.service_tag
        if not tag:
            raise ValueError("service_tag or COLAB_WORKER_TAILSCALE_TAG is required to list backends.")
        probes = await self._probe_pool_live(tag)
        counts = active_local_counts or {}
        out: list[dict[str, Any]] = []
        for p in probes:
            metrics = parse_vllm_metrics(p.metrics_text) if (p.ready and p.metrics_text) else None
            origin = normalize_backend_origin(p.endpoint.base_url)
            out.append(
                {
                    "hostname": p.endpoint.hostname,
                    "ip": p.endpoint.ip,
                    "base_url": p.endpoint.base_url,
                    "ssh_target": p.endpoint.ssh_target,
                    "ready": p.ready,
                    "models": list(p.models),
                    "kv_cache_usage": metrics.kv_cache_usage if metrics is not None else None,
                    "requests_waiting": metrics.requests_waiting if metrics is not None else None,
                    "requests_running": metrics.requests_running if metrics is not None else None,
                    "active_local": int(counts.get(origin, 0)),
                }
            )
        return out

    async def resolve(
        self,
        plane: PlaneMode,
        *,
        base_url: str | None = None,
        ssh_target: str | None = None,
        service_tag: str | None = None,
        active_local_counts: Mapping[str, int] | None = None,
    ) -> ResolvedEndpoint:
        """Resolve an endpoint using plane-aware precedence."""
        if plane == "remote":
            if ssh_target and ssh_target.strip():
                return ResolvedEndpoint(
                    plane="remote",
                    base_url=None,
                    ssh_target=ssh_target.strip(),
                    service_tag=service_tag,
                )
            if service_tag and service_tag.strip():
                tag = service_tag.strip()
                entries = await self._get_ready_entries(tag)
                chosen = self._pick_entry(entries, active_local_counts)
                return ResolvedEndpoint(
                    plane="remote",
                    base_url=None,
                    ssh_target=chosen.ssh_target,
                    service_tag=tag,
                    hostname=chosen.hostname,
                    ip=chosen.ip,
                )
            if self.config.ssh_target:
                return ResolvedEndpoint(
                    plane="remote",
                    base_url=None,
                    ssh_target=self.config.ssh_target,
                    service_tag=self.config.service_tag,
                )
            if self.config.service_tag:
                tag = self.config.service_tag
                entries = await self._get_ready_entries(tag)
                chosen = self._pick_entry(entries, active_local_counts)
                return ResolvedEndpoint(
                    plane="remote",
                    base_url=None,
                    ssh_target=chosen.ssh_target,
                    service_tag=tag,
                    hostname=chosen.hostname,
                    ip=chosen.ip,
                )
            raise ValueError(
                "Remote plane requires --ssh-target, COLAB_WORKER_SSH_TARGET, or --tailscale-tag."
            )

        # plane == "local"
        if base_url and base_url.strip():
            return ResolvedEndpoint(
                plane="local",
                base_url=base_url.strip(),
                ssh_target=None,
                service_tag=service_tag,
            )
        if service_tag and service_tag.strip():
            tag = service_tag.strip()
            entries = await self._get_ready_entries(tag)
            chosen = self._pick_entry(entries, active_local_counts)
            return ResolvedEndpoint(
                plane="local",
                base_url=chosen.base_url,
                ssh_target=None,
                service_tag=tag,
                hostname=chosen.hostname,
                ip=chosen.ip,
            )
        if self.config.base_url:
            return ResolvedEndpoint(
                plane="local",
                base_url=self.config.base_url,
                ssh_target=None,
                service_tag=self.config.service_tag,
            )
        if self.config.service_tag:
            tag = self.config.service_tag
            entries = await self._get_ready_entries(tag)
            chosen = self._pick_entry(entries, active_local_counts)
            return ResolvedEndpoint(
                plane="local",
                base_url=chosen.base_url,
                ssh_target=None,
                service_tag=tag,
                hostname=chosen.hostname,
                ip=chosen.ip,
            )
        raise ValueError(
            "Local plane requires --base-url, COLAB_WORKER_BASE_URL, or --tailscale-tag."
        )

    async def resume_job(
        self,
        runtime: JobRuntime,
        job_id: str,
        prompt: str,
        *,
        run_root: str | Path | None = None,
        base_url: str | None = None,
        ssh_target: str | None = None,
        service_tag: str | None = None,
        remote_python: str | None = None,
    ) -> JobHandle:
        """Unified 4-step same-pool affinity-first resume helper."""
        # Step 1: sync persisted status against original host before making any routing decision.
        meta = await runtime.sync_status(job_id, run_root=run_root)

        # Step 2: fail-closed if still active/running.
        if runtime.has_active_task(job_id, run_root=run_root) or meta.get("state") == "running":
            raise RuntimeError(f"Job {job_id!r} is still running and cannot be resumed yet.")

        plane: PlaneMode = "remote" if meta.get("plane") == "remote" else "local"
        persisted_tag = meta.get("service_tag") if isinstance(meta.get("service_tag"), str) and meta.get("service_tag") else None
        persisted_base = meta.get("base_url") if isinstance(meta.get("base_url"), str) and meta.get("base_url") else None
        persisted_ssh = meta.get("remote_ssh_target") if isinstance(meta.get("remote_ssh_target"), str) and meta.get("remote_ssh_target") else None
        effective_py = remote_python or (meta.get("remote_python") if isinstance(meta.get("remote_python"), str) else None) or self.config.remote_python
        active_counts = runtime.active_local_counts_by_base_url()

        # Step 3: same-pool affinity-first endpoint selection.
        used_tag = service_tag or persisted_tag
        chosen_base: str | None = None
        chosen_ssh: str | None = None

        if plane == "remote":
            if ssh_target and ssh_target.strip():
                chosen_ssh = ssh_target.strip()
            elif service_tag and service_tag.strip():
                resolved = await self.resolve(
                    "remote",
                    service_tag=service_tag.strip(),
                    active_local_counts=active_counts,
                )
                chosen_ssh = resolved.ssh_target
                used_tag = resolved.service_tag
            elif persisted_tag:
                entries = await self._get_ready_entries(persisted_tag)
                match = next((e for e in entries if e.ssh_target == persisted_ssh), None)
                if match is not None:
                    self._record_dispatch(match)
                    chosen_ssh = match.ssh_target
                else:
                    chosen = self._pick_entry(entries, active_counts)
                    chosen_ssh = chosen.ssh_target
                used_tag = persisted_tag
            elif persisted_ssh:
                chosen_ssh = persisted_ssh
            else:
                resolved = await self.resolve("remote", active_local_counts=active_counts)
                chosen_ssh = resolved.ssh_target
                used_tag = resolved.service_tag
        else:
            if base_url and base_url.strip():
                chosen_base = base_url.strip()
            elif service_tag and service_tag.strip():
                resolved = await self.resolve(
                    "local",
                    service_tag=service_tag.strip(),
                    active_local_counts=active_counts,
                )
                chosen_base = resolved.base_url
                used_tag = resolved.service_tag
            elif persisted_tag:
                entries = await self._get_ready_entries(persisted_tag)
                persisted_origin = normalize_backend_origin(persisted_base) if persisted_base else None
                match = (
                    next(
                        (e for e in entries if normalize_backend_origin(e.base_url) == persisted_origin),
                        None,
                    )
                    if persisted_origin
                    else None
                )
                if match is not None:
                    self._record_dispatch(match)
                    chosen_base = match.base_url
                else:
                    chosen = self._pick_entry(entries, active_counts)
                    chosen_base = chosen.base_url
                used_tag = persisted_tag
            elif persisted_base:
                chosen_base = persisted_base
            else:
                resolved = await self.resolve("local", active_local_counts=active_counts)
                chosen_base = resolved.base_url
                used_tag = resolved.service_tag

        # Step 4: invoke runtime.resume; invalidate pool synchronously on remote failure.
        try:
            return await runtime.resume(
                job_id,
                prompt,
                run_root=run_root,
                base_url=chosen_base,
                ssh_target=chosen_ssh,
                service_tag=used_tag,
                remote_python=effective_py if plane == "remote" else None,
            )
        except Exception:
            if plane == "remote":
                self.invalidate_pool(used_tag)
            raise
