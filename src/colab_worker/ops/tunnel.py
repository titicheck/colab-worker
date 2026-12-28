"""Pure ASGI Bearer/gzip/SSE-keepalive reverse proxy & decoupled tunnel launcher.

Strictly Layer 1 (zero imports from ``core/``, ``mechanisms/``, or ``interfaces/``).
Only needed for NAT-trapped backends (e.g., Colab); direct local/LAN/cloud endpoints
bypass this module completely.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import hmac
import json
import os
import re
import shutil
import socket
import subprocess
import sys
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Protocol

import httpx
import uvicorn

DEFAULT_KEEPALIVE_INTERVAL_S = 20.0
_TRYCLOUDFLARE_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com", re.IGNORECASE)
_HOP_BY_HOP_HEADERS: frozenset[bytes] = frozenset(
    {
        b"connection",
        b"keep-alive",
        b"proxy-authenticate",
        b"proxy-authorization",
        b"te",
        b"trailers",
        b"transfer-encoding",
        b"upgrade",
    }
)
_REQ_DROP_HEADERS: frozenset[bytes] = _HOP_BY_HOP_HEADERS | frozenset(
    {b"host", b"content-length", b"content-encoding", b"accept-encoding"}
)
_RESP_DROP_HEADERS: frozenset[bytes] = _HOP_BY_HOP_HEADERS | frozenset(
    {b"content-length", b"content-encoding"}
)

ASGIReceive = Callable[[], Awaitable[dict[str, Any]]]
ASGISend = Callable[[dict[str, Any]], Awaitable[None]]
ASGIApp = Callable[[dict[str, Any], ASGIReceive, ASGISend], Awaitable[None]]


def _is_allowed_path(path: str) -> bool:
    return path == "/metrics" or path == "/v1" or path.startswith("/v1/")


def _get_header(headers: list[tuple[bytes, bytes]], name_lower: bytes) -> bytes | None:
    for key, val in headers:
        if key.lower() == name_lower:
            return val
    return None


def _is_authorized(headers: list[tuple[bytes, bytes]], expected_header: str) -> bool:
    raw = _get_header(headers, b"authorization")
    if raw is None:
        return False
    try:
        provided = raw.decode("latin-1").strip()
    except Exception:
        return False
    return hmac.compare_digest(provided, expected_header)


async def _send_json(
    send: ASGISend,
    status: int,
    payload: dict[str, Any],
    *,
    extra_headers: list[tuple[bytes, bytes]] | None = None,
) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers: list[tuple[bytes, bytes]] = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode("ascii")),
    ]
    if extra_headers:
        headers.extend(extra_headers)
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body, "more_body": False})


async def _read_request_body(receive: ASGIReceive) -> bytes:
    chunks: list[bytes] = []
    while True:
        event = await receive()
        if event.get("type") == "http.disconnect":
            break
        chunk = event.get("body") or b""
        if chunk:
            chunks.append(chunk)
        if not event.get("more_body", False):
            break
    return b"".join(chunks)


def build_remote_auth_proxy_app(
    upstream_url: str,
    token: str,
    *,
    keepalive_interval_s: float = DEFAULT_KEEPALIVE_INTERVAL_S,
    upstream_transport: httpx.AsyncBaseTransport | None = None,
    connect_timeout_s: float = 15.0,
    read_timeout_s: float = 1800.0,
) -> ASGIApp:
    """Build a pure ASGI reverse proxy enforcing Bearer auth, gzip inflate, and SSE keepalive.

    Uses a single ``pending = asyncio.create_task(anext(it))`` + ``asyncio.wait`` loop for
    SSE ``: keepalive`` comments so upstream async generators are never cancelled on idle ticks.
    """
    clean_token = token.strip()
    if not clean_token:
        raise ValueError("RemoteAuthProxy requires a non-empty Bearer token.")
    if keepalive_interval_s <= 0:
        raise ValueError(f"keepalive_interval_s must be > 0, got {keepalive_interval_s}.")

    expected_auth = f"Bearer {clean_token}"
    base_upstream = upstream_url.rstrip("/")
    client_holder: dict[str, Any] = {"client": None, "loop": None}

    def _get_client() -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        client: httpx.AsyncClient | None = client_holder["client"]
        if client is None or client_holder["loop"] is not loop:
            timeout = httpx.Timeout(
                connect=connect_timeout_s,
                read=read_timeout_s,
                write=connect_timeout_s,
                pool=connect_timeout_s,
            )
            client = httpx.AsyncClient(timeout=timeout, transport=upstream_transport)
            client_holder["client"] = client
            client_holder["loop"] = loop
        return client

    async def _close_client() -> None:
        client: httpx.AsyncClient | None = client_holder["client"]
        client_holder["client"] = None
        client_holder["loop"] = None
        if client is not None:
            await client.aclose()

    async def app(scope: dict[str, Any], receive: ASGIReceive, send: ASGISend) -> None:
        scope_type = scope.get("type")
        if scope_type == "lifespan":
            while True:
                msg = await receive()
                if msg["type"] == "lifespan.startup":
                    _get_client()
                    await send({"type": "lifespan.startup.complete"})
                elif msg["type"] == "lifespan.shutdown":
                    await _close_client()
                    await send({"type": "lifespan.shutdown.complete"})
                    return
        if scope_type != "http":
            return

        path: str = scope.get("path", "/")
        if not _is_allowed_path(path):
            await _send_json(send, 404, {"error": "not found"})
            return

        raw_headers: list[tuple[bytes, bytes]] = list(scope.get("headers") or [])
        if not _is_authorized(raw_headers, expected_auth):
            await _send_json(
                send,
                401,
                {"error": "unauthorized"},
                extra_headers=[(b"www-authenticate", b"Bearer")],
            )
            return

        body = await _read_request_body(receive)
        enc_hdr = _get_header(raw_headers, b"content-encoding")
        if enc_hdr is not None and b"gzip" in enc_hdr.lower():
            try:
                body = gzip.decompress(body)
            except (OSError, EOFError) as exc:
                await _send_json(send, 400, {"error": f"invalid gzip body: {exc}"})
                return

        fwd_headers: dict[str, str] = {}
        for k, v in raw_headers:
            kl = k.lower()
            if kl in _REQ_DROP_HEADERS:
                continue
            fwd_headers[kl.decode("latin-1")] = v.decode("latin-1")
        fwd_headers["accept-encoding"] = "identity"

        qs: bytes = scope.get("query_string") or b""
        target_url = f"{base_upstream}{path}"
        if qs:
            target_url = f"{target_url}?{qs.decode('latin-1')}"
        method: str = str(scope.get("method") or "GET").upper()

        client = _get_client()
        try:
            stream_ctx = client.stream(method, target_url, content=body, headers=fwd_headers)
            resp = await stream_ctx.__aenter__()
        except httpx.HTTPError as exc:
            await _send_json(send, 502, {"error": f"upstream error: {exc}"})
            return

        try:
            content_type = resp.headers.get("content-type", "").lower()
            resp_headers: list[tuple[bytes, bytes]] = []
            for k, v in resp.headers.raw:
                kl = k.lower()
                if kl in _RESP_DROP_HEADERS:
                    continue
                resp_headers.append((kl, v))

            if "text/event-stream" in content_type:
                resp_headers.append((b"cache-control", b"no-cache"))
                resp_headers.append((b"x-accel-buffering", b"no"))
                await send(
                    {
                        "type": "http.response.start",
                        "status": resp.status_code,
                        "headers": resp_headers,
                    }
                )
                chunk_iter = resp.aiter_bytes().__aiter__()
                pending: asyncio.Task[bytes] | None = None
                try:
                    pending = asyncio.create_task(chunk_iter.__anext__())
                    while True:
                        done, _ = await asyncio.wait({pending}, timeout=keepalive_interval_s)
                        if not done:
                            await send(
                                {
                                    "type": "http.response.body",
                                    "body": b": keepalive\n\n",
                                    "more_body": True,
                                }
                            )
                            continue
                        try:
                            chunk = pending.result()
                        except StopAsyncIteration:
                            pending = None
                            break
                        if chunk:
                            await send(
                                {
                                    "type": "http.response.body",
                                    "body": chunk,
                                    "more_body": True,
                                }
                            )
                        pending = asyncio.create_task(chunk_iter.__anext__())
                finally:
                    if pending is not None and not pending.done():
                        pending.cancel()
                        await asyncio.gather(pending, return_exceptions=True)
                await send({"type": "http.response.body", "body": b"", "more_body": False})
            else:
                raw_resp = await resp.aread()
                resp_headers.append((b"content-length", str(len(raw_resp)).encode("ascii")))
                await send(
                    {
                        "type": "http.response.start",
                        "status": resp.status_code,
                        "headers": resp_headers,
                    }
                )
                await send({"type": "http.response.body", "body": raw_resp, "more_body": False})
        finally:
            await stream_ctx.__aexit__(None, None, None)

    setattr(app, "_cw_close", _close_client)
    return app


class RemoteAuthProxy:
    """Embedded ``uvicorn.Server`` hosting ``build_remote_auth_proxy_app`` on a pre-bound socket."""

    def __init__(
        self,
        upstream_url: str,
        token: str,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        keepalive_interval_s: float = DEFAULT_KEEPALIVE_INTERVAL_S,
        upstream_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.upstream_url = upstream_url
        self.token = token
        self.host = host
        self._requested_port = port
        self.port: int = port
        self.app: ASGIApp = build_remote_auth_proxy_app(
            upstream_url,
            token,
            keepalive_interval_s=keepalive_interval_s,
            upstream_transport=upstream_transport,
        )
        self._sock: socket.socket | None = None
        self._server: uvicorn.Server | None = None
        self._task: asyncio.Task[None] | None = None

    @property
    def url(self) -> str:
        display_host = f"[{self.host}]" if ":" in self.host else self.host
        return f"http://{display_host}:{self.port}"

    async def start(self) -> RemoteAuthProxy:
        if self._task is not None:
            return self
        family = socket.AF_INET6 if ":" in self.host else socket.AF_INET
        sock = socket.socket(family, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.host, self._requested_port))
        sock.listen(128)
        sock.setblocking(False)
        self.port = int(sock.getsockname()[1])
        self._sock = sock

        cfg = uvicorn.Config(
            self.app,
            host=self.host,
            port=self.port,
            log_level="warning",
            access_log=False,
        )
        server = uvicorn.Server(cfg)
        server.install_signal_handlers = False  # type: ignore[method-assign]
        self._server = server
        self._task = asyncio.create_task(server.serve(sockets=[sock]))

        while not server.started:
            if self._task.done():
                exc = self._task.exception()
                sock.close()
                self._sock = None
                self._task = None
                self._server = None
                raise RuntimeError(f"RemoteAuthProxy failed to start: {exc}") from exc
            await asyncio.sleep(0.01)
        return self

    async def close(self) -> None:
        server = self._server
        task = self._task
        sock = self._sock
        self._server = None
        self._task = None
        self._sock = None
        if server is not None:
            server.should_exit = True
        if task is not None:
            try:
                await asyncio.wait_for(task, timeout=10.0)
            except TimeoutError:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        closer = getattr(self.app, "_cw_close", None)
        if closer is not None:
            await closer()

    async def __aenter__(self) -> RemoteAuthProxy:
        return await self.start()

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()


@dataclass(frozen=True)
class TunnelHandle:
    """Running external public tunnel pointing to a local ``RemoteAuthProxy`` URL."""

    public_url: str
    local_url: str
    provider: str
    process: subprocess.Popen[str] | None = None

    def stop(self) -> None:
        if self.process is None:
            return
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass


class TunnelLauncher(Protocol):
    """Decoupled interface for exposing a local proxy URL over a public tunnel."""

    async def launch(self, local_url: str) -> TunnelHandle:
        ...


class CloudflaredTunnelLauncher:
    """Default zero-config ``cloudflared`` Quick Tunnel launcher."""

    def __init__(self, binary: str | None = None, *, startup_timeout_s: float = 30.0) -> None:
        self.binary = binary
        self.startup_timeout_s = startup_timeout_s

    async def launch(self, local_url: str) -> TunnelHandle:
        exe = self.binary or shutil.which("cloudflared")
        if not exe:
            raise FileNotFoundError("'cloudflared' binary not found on PATH.")
        proc = subprocess.Popen(
            [exe, "tunnel", "--url", local_url, "--no-autoupdate"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.startup_timeout_s

        def _read_line() -> str:
            assert proc.stdout is not None
            return proc.stdout.readline()

        while loop.time() < deadline:
            line = await asyncio.to_thread(_read_line)
            if not line:
                if proc.poll() is not None:
                    raise RuntimeError(f"cloudflared exited early with code {proc.returncode}.")
                await asyncio.sleep(0.05)
                continue
            match = _TRYCLOUDFLARE_RE.search(line)
            if match:
                return TunnelHandle(
                    public_url=match.group(0),
                    local_url=local_url,
                    provider="cloudflared",
                    process=proc,
                )

        proc.terminate()
        raise TimeoutError(
            f"Timed out waiting for cloudflared public URL after {self.startup_timeout_s:.1f}s."
        )


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m colab_worker.ops.tunnel",
        description="Run RemoteAuthProxy (Bearer /v1/* + /metrics, gzip inflate, 20s SSE keepalive).",
    )
    parser.add_argument("--upstream", default="http://127.0.0.1:8000")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--token-env", default="CW_TUNNEL_TOKEN")
    parser.add_argument("--keepalive-s", type=float, default=DEFAULT_KEEPALIVE_INTERVAL_S)
    args = parser.parse_args(argv)

    token = os.environ.get(args.token_env, "").strip()
    if not token:
        print(f"error: environment variable {args.token_env!r} is empty or unset.", file=sys.stderr)
        return 2

    app = build_remote_auth_proxy_app(
        args.upstream,
        token,
        keepalive_interval_s=args.keepalive_s,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", access_log=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
