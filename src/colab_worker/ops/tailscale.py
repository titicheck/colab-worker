"""Pure-async Tailscale peer discovery and readiness/metrics probing.

Strictly Layer 1 (zero imports from ``core/``, ``mechanisms/``, or ``interfaces/``).
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import os
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

_TAILSCALE_IPV4_NET = ipaddress.IPv4Network("100.64.0.0/10")
_WIN_TAILSCALE_EXE = Path(r"C:\Program Files\Tailscale\tailscale.exe")
_ALLOWED_METRICS_MEDIA_TYPES: frozenset[str] = frozenset(
    {"", "text/plain", "application/openmetrics-text"}
)
_MAX_METRICS_TOTAL_BYTES = 4 * 1024 * 1024
_MAX_METRICS_LINE_BYTES = 64 * 1024
_MAX_RETAINED_METRICS_BYTES = 256 * 1024
_TERMINATE_GRACE_S = 2.0  # [UNVERIFIED]
DEFAULT_TAILSCALE_PORT = 8081

__all__ = [
    "DEFAULT_TAILSCALE_PORT",
    "EndpointProbeResult",
    "TailscaleEndpoint",
    "discover_tailscale_peers",
    "probe_ready_endpoints",
]


@dataclass(frozen=True)
class TailscaleEndpoint:
    """Resolved Tailscale peer endpoint with dual-stack URL and SSH target formatting."""

    hostname: str
    ip: str
    base_url: str
    ssh_target: str


@dataclass(frozen=True)
class EndpointProbeResult:
    """Readiness probe outcome for a single ``TailscaleEndpoint``."""

    endpoint: TailscaleEndpoint
    ready: bool
    models: tuple[str, ...]
    metrics_text: str | None = None


def _normalize_tag(tag: str) -> str:
    cleaned = tag.strip() if isinstance(tag, str) else ""
    if not cleaned:
        raise ValueError("Tailscale service tag must be non-empty.")
    if not cleaned.lower().startswith("tag:"):
        cleaned = f"tag:{cleaned}"
    return cleaned


def _resolve_tailscale_bin(tailscale_bin: str | None) -> str:
    if tailscale_bin is not None:
        return str(tailscale_bin)
    found = shutil.which("tailscale")
    if found:
        return found
    if os.name == "nt" and _WIN_TAILSCALE_EXE.is_file():
        return str(_WIN_TAILSCALE_EXE)
    raise RuntimeError("tailscale binary not found on PATH.")


def _select_peer_ip(raw_ips: Any) -> str | None:
    if not isinstance(raw_ips, list):
        return None
    parsed: list[tuple[ipaddress.IPv4Address | ipaddress.IPv6Address, str]] = []
    for entry in raw_ips:
        if not isinstance(entry, str):
            continue
        cleaned = entry.strip()
        if not cleaned:
            continue
        try:
            addr = ipaddress.ip_address(cleaned)
        except ValueError:
            continue
        parsed.append((addr, str(addr)))
    if not parsed:
        return None
    for addr, text in parsed:
        if isinstance(addr, ipaddress.IPv4Address) and addr in _TAILSCALE_IPV4_NET:
            return text
    for addr, text in parsed:
        if isinstance(addr, ipaddress.IPv4Address):
            return text
    return parsed[0][1]


async def _terminate_and_reap(proc: asyncio.subprocess.Process) -> None:
    try:
        if proc.returncode is None:
            try:
                proc.terminate()
            except (ProcessLookupError, OSError):
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=_TERMINATE_GRACE_S)
            except (TimeoutError, asyncio.TimeoutError):
                if proc.returncode is None:
                    try:
                        proc.kill()
                    except (ProcessLookupError, OSError):
                        pass
                    await proc.wait()
            except BaseException:
                if proc.returncode is None:
                    try:
                        proc.kill()
                    except (ProcessLookupError, OSError):
                        pass
                    await proc.wait()
                raise
    finally:
        transport = getattr(proc, "_transport", None)
        if transport is not None:
            try:
                transport.close()
            except Exception:
                pass
        await asyncio.sleep(0)


async def discover_tailscale_peers(
    tag: str,
    *,
    tailscale_bin: str | None = None,
    port: int = DEFAULT_TAILSCALE_PORT,
    ssh_user: str = "root",
    timeout_s: float = 10.0,  # [UNVERIFIED]
) -> list[TailscaleEndpoint]:
    """Discover online Tailscale peers carrying ``tag`` via ``tailscale status --json``."""
    norm_tag = _normalize_tag(tag)
    norm_tag_cmp = norm_tag.lower()
    if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
        raise ValueError(f"port must be an integer in 1..65535, got {port!r}.")
    user = ssh_user.strip() if isinstance(ssh_user, str) else ""
    if not user or any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in user):
        raise ValueError(f"ssh_user must be a non-empty username, got {ssh_user!r}.")
    bin_path = _resolve_tailscale_bin(tailscale_bin)

    proc = await asyncio.create_subprocess_exec(
        bin_path,
        "status",
        "--json",
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        async with asyncio.timeout(timeout_s):
            stdout_b, stderr_b = await proc.communicate()
    except BaseException:
        await _terminate_and_reap(proc)
        raise

    if proc.returncode != 0:
        err = stderr_b.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"tailscale status --json failed (rc={proc.returncode}): {err or 'no stderr'}"
        )
    try:
        payload = json.loads(stdout_b.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Invalid JSON from tailscale status --json: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise RuntimeError("tailscale status --json did not return a JSON object.")

    peers_raw = payload.get("Peer")
    if peers_raw is None:
        peers_raw = {}
    if not isinstance(peers_raw, Mapping):
        raise RuntimeError("tailscale status --json field 'Peer' is not an object.")

    endpoints: list[TailscaleEndpoint] = []
    for peer in peers_raw.values():
        if not isinstance(peer, Mapping):
            continue
        if peer.get("Online") is not True:
            continue
        tags = peer.get("Tags")
        if not isinstance(tags, list):
            continue
        if not any(isinstance(t, str) and t.strip().lower() == norm_tag_cmp for t in tags):
            continue
        ip = _select_peer_ip(peer.get("TailscaleIPs"))
        if ip is None:
            continue
        raw_host = str(peer.get("HostName") or peer.get("DNSName") or ip).strip().rstrip(".")
        hostname = raw_host or ip
        host_for_url = f"[{ip}]" if ":" in ip else ip
        base_url = f"http://{host_for_url}:{port}/v1"
        # OpenSSH 9.5p2 accepts unbracketed IPv6 in user@host targets.
        ssh_target = f"{user}@{ip}"
        endpoints.append(
            TailscaleEndpoint(
                hostname=hostname,
                ip=ip,
                base_url=base_url,
                ssh_target=ssh_target,
            )
        )

    endpoints.sort(key=lambda ep: (ep.hostname.lower(), ep.ip))
    if not endpoints:
        raise RuntimeError(f"No online Tailscale peers found with tag {norm_tag!r}.")
    return endpoints


def _metrics_url_for_base(base_url: str) -> str:
    stripped = base_url.rstrip("/")
    if stripped.endswith("/v1"):
        stripped = stripped[:-3].rstrip("/")
    return f"{stripped}/metrics"


async def _scrape_vllm_metrics(
    client: httpx.AsyncClient,
    metrics_url: str,
    headers: dict[str, str],
) -> str | None:
    try:
        async with client.stream("GET", metrics_url, headers=headers) as resp:
            if resp.status_code != 200:
                return None
            media_type = resp.headers.get("content-type", "").split(";", 1)[0].strip().lower()
            if media_type not in _ALLOWED_METRICS_MEDIA_TYPES:
                return None

            total_bytes = 0
            retained_bytes = 0
            retained: list[str] = []
            pending = bytearray()

            async for chunk in resp.aiter_bytes():
                if not chunk:
                    continue
                total_bytes += len(chunk)
                if total_bytes > _MAX_METRICS_TOTAL_BYTES:
                    return None
                pending.extend(chunk)
                while True:
                    nl_idx = pending.find(b"\n")
                    if nl_idx < 0:
                        if len(pending) > _MAX_METRICS_LINE_BYTES:
                            return None
                        break
                    line_b = bytes(pending[:nl_idx])
                    del pending[: nl_idx + 1]
                    if len(line_b) > _MAX_METRICS_LINE_BYTES:
                        return None
                    stripped = line_b.strip()
                    if stripped.startswith(b"vllm:"):
                        retained_bytes += len(stripped) + 1
                        if retained_bytes > _MAX_RETAINED_METRICS_BYTES:
                            return None
                        retained.append(stripped.decode("utf-8", errors="replace"))

            if pending:
                if len(pending) > _MAX_METRICS_LINE_BYTES:
                    return None
                stripped = bytes(pending).strip()
                if stripped.startswith(b"vllm:"):
                    retained_bytes += len(stripped) + 1
                    if retained_bytes > _MAX_RETAINED_METRICS_BYTES:
                        return None
                    retained.append(stripped.decode("utf-8", errors="replace"))

            return "\n".join(retained) if retained else None
    except Exception:
        return None


async def _probe_one(
    client: httpx.AsyncClient,
    ep: TailscaleEndpoint,
    headers: dict[str, str],
) -> EndpointProbeResult:
    models_url = f"{ep.base_url.rstrip('/')}/models"
    try:
        resp = await client.get(models_url, headers=headers)
    except Exception:
        return EndpointProbeResult(endpoint=ep, ready=False, models=(), metrics_text=None)
    if resp.status_code != 200:
        return EndpointProbeResult(endpoint=ep, ready=False, models=(), metrics_text=None)
    try:
        body = resp.json()
    except Exception:
        return EndpointProbeResult(endpoint=ep, ready=False, models=(), metrics_text=None)
    if not isinstance(body, Mapping):
        return EndpointProbeResult(endpoint=ep, ready=False, models=(), metrics_text=None)
    data = body.get("data")
    if not isinstance(data, list) or not data:
        return EndpointProbeResult(endpoint=ep, ready=False, models=(), metrics_text=None)

    models: list[str] = []
    seen: set[str] = set()
    for item in data:
        if not isinstance(item, Mapping):
            continue
        mid = item.get("id")
        if isinstance(mid, str):
            clean = mid.strip()
            if clean and clean not in seen:
                models.append(clean)
                seen.add(clean)
    if not models:
        return EndpointProbeResult(endpoint=ep, ready=False, models=(), metrics_text=None)

    metrics_text = await _scrape_vllm_metrics(client, _metrics_url_for_base(ep.base_url), headers)
    return EndpointProbeResult(
        endpoint=ep,
        ready=True,
        models=tuple(models),
        metrics_text=metrics_text,
    )


async def probe_ready_endpoints(
    endpoints: Sequence[TailscaleEndpoint],
    *,
    timeout_s: float = 5.0,  # [VERIFIED] (1.14-1.38s warm / 753ms cold DERP cross-Pacific RTT)
    api_key: str | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[EndpointProbeResult]:
    """Probe ``/v1/models`` and bounded ``/metrics`` concurrently using native ``httpx``."""
    if not endpoints:
        return []
    clean_key = api_key.strip() if isinstance(api_key, str) else ""
    headers: dict[str, str] = {}
    if clean_key:
        headers["Authorization"] = f"Bearer {clean_key}"
    # Standard native httpx client (F3-05: preserve ambient proxy/env behavior).
    async with httpx.AsyncClient(timeout=timeout_s, transport=transport) as client:
        results = await asyncio.gather(
            *(_probe_one(client, ep, headers) for ep in endpoints)
        )
    return list(results)
