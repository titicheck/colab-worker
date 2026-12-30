"""Pure ASGI Bearer/gzip/SSE-keepalive reverse proxy.

Strictly Layer 1 (zero imports from ``core/``, ``mechanisms/``, or ``interfaces/``).
Only needed for NAT-trapped backends (e.g., Colab); direct local/LAN/cloud endpoints
bypass this module completely.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hmac
import json
import math
import os
import re
import socket
import sys
import threading
import time
import zlib
from collections import deque
from collections.abc import AsyncIterator
from typing import Any, Awaitable, Callable
from urllib.parse import unquote

import httpx

DEFAULT_KEEPALIVE_INTERVAL_S = 20.0
DEFAULT_MAX_REQUEST_BYTES = 32 * 1024 * 1024
DEFAULT_MAX_DECOMPRESSED_BYTES = 64 * 1024 * 1024
DEFAULT_MAX_GZIP_MEMBERS = 64
DEFAULT_MAX_CONCURRENT_DECOMPRESS = 4
DEFAULT_MAX_DECOMPRESS_WAITERS = 32
_MAX_SPURIOUS_DISCONNECT_EVENTS = 16
_DECOMPRESS_CHUNK_BYTES = 65536
_ENCODED_TRAVERSAL_RE = re.compile(r"%(?:2e|2f|5c)", re.IGNORECASE)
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
    {b"authorization", b"host", b"content-length", b"content-encoding", b"accept-encoding"}
)
_RESP_DROP_HEADERS: frozenset[bytes] = _HOP_BY_HOP_HEADERS | frozenset(
    {b"content-length", b"content-encoding"}
)


class _PayloadTooLarge(Exception):
    pass


class _ClientDisconnected(Exception):
    pass


class _BadGzip(Exception):
    pass


class _RequestTimeout(Exception):
    pass


ASGIReceive = Callable[[], Awaitable[dict[str, Any]]]
ASGISend = Callable[[dict[str, Any]], Awaitable[None]]
ASGIApp = Callable[[dict[str, Any], ASGIReceive, ASGISend], Awaitable[None]]


def _validate_and_canonicalize_path(scope: dict[str, Any]) -> str | None:
    raw_path = scope.get("raw_path")
    if isinstance(raw_path, (bytes, bytearray)):
        raw_bytes = bytes(raw_path)
    else:
        path = scope.get("path", "/")
        if not isinstance(path, str):
            return None
        try:
            raw_bytes = path.encode("ascii")
        except UnicodeEncodeError:
            return None

    if not raw_bytes or any(b < 0x20 or b > 0x7E for b in raw_bytes):
        return None
    raw_text = raw_bytes.decode("ascii")
    if not raw_text.startswith("/"):
        return None
    if "?" in raw_text or "#" in raw_text or "\\" in raw_text:
        return None
    if any(seg in (".", "..") for seg in raw_text.split("/")):
        return None

    cur = raw_text
    for _ in range(10):
        if _ENCODED_TRAVERSAL_RE.search(cur):
            return None
        nxt = unquote(cur)
        if nxt == cur:
            break
        if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in nxt):
            return None
        if "?" in nxt or "#" in nxt or "\\" in nxt:
            return None
        if any(seg in (".", "..") for seg in nxt.split("/")):
            return None
        cur = nxt
    else:
        return None

    return raw_text


def _validate_query_string(raw_qs: Any) -> str | None:
    if raw_qs is None or raw_qs == b"":
        return ""
    if not isinstance(raw_qs, (bytes, bytearray)):
        return None
    qs_bytes = bytes(raw_qs)
    if any(b < 0x20 or b > 0x7E for b in qs_bytes):
        return None
    return qs_bytes.decode("ascii")


def _get_all_headers(headers: list[tuple[bytes, bytes]], name_lower: bytes) -> list[bytes]:
    return [val for key, val in headers if key.lower() == name_lower]


def _dynamic_hop_by_hop(headers: list[tuple[bytes, bytes]], base_drop: frozenset[bytes]) -> set[bytes]:
    drop = set(base_drop)
    for raw_conn in _get_all_headers(headers, b"connection"):
        for part in raw_conn.decode("latin-1").split(","):
            tok = part.strip().lower()
            if tok:
                drop.add(tok.encode("latin-1"))
    return drop


class _GzipStreamInflater:
    """Single-pass bounded on-loop gzip stream inflater storing chunks in a deque."""

    def __init__(
        self,
        max_decompressed_bytes: int,
        *,
        max_gzip_members: int = DEFAULT_MAX_GZIP_MEMBERS,
    ) -> None:
        self._max_decompressed_bytes = max_decompressed_bytes
        self._max_gzip_members = max_gzip_members
        self.chunks: deque[bytes] = deque()
        self._buf = bytearray()
        self.total_bytes = 0
        self._members = 0
        self._decompressor: Any | None = None
        self._saw_any_input = False
        self._steps = 0

    def _flush_buf(self, *, force: bool = False) -> None:
        while len(self._buf) >= _DECOMPRESS_CHUNK_BYTES:
            self.chunks.append(bytes(self._buf[:_DECOMPRESS_CHUNK_BYTES]))
            del self._buf[:_DECOMPRESS_CHUNK_BYTES]
        if force and self._buf:
            self.chunks.append(bytes(self._buf))
            self._buf.clear()

    def _append_output(self, data: bytes) -> None:
        if not data:
            return
        self.total_bytes += len(data)
        if self.total_bytes > self._max_decompressed_bytes:
            raise _PayloadTooLarge(
                f"Decompressed body exceeded max_decompressed_bytes={self._max_decompressed_bytes}."
            )
        if not self._buf and len(data) >= _DECOMPRESS_CHUNK_BYTES:
            self.chunks.append(data)
        else:
            self._buf.extend(data)
            self._flush_buf(force=False)

    def _feed_step(self, pending: bytes) -> bytes:
        try:
            if self._decompressor is None:
                self._members += 1
                if self._members > self._max_gzip_members:
                    raise _BadGzip(
                        f"gzip member count exceeded max_gzip_members={self._max_gzip_members}"
                    )
                self._decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
            remaining = self._max_decompressed_bytes - self.total_bytes
            out = self._decompressor.decompress(
                pending, max_length=min(_DECOMPRESS_CHUNK_BYTES, remaining + 1)
            )
            self._append_output(out)
            if self._decompressor.eof:
                # Capture unused_data before flush(): CPython zlib duplicates unconsumed_tail
                # into unused_data if flush() is called after eof under max_length.
                unused = self._decompressor.unused_data
                flushed = self._decompressor.flush(_DECOMPRESS_CHUNK_BYTES)
                self._append_output(flushed)
                self._decompressor = None
                return unused
            return self._decompressor.unconsumed_tail
        except (_PayloadTooLarge, _BadGzip):
            raise
        except (OSError, EOFError, zlib.error) as exc:
            raise _BadGzip(f"invalid gzip body: {exc}") from exc

    def feed(self, data: bytes) -> None:
        if not data:
            return
        self._saw_any_input = True
        pending = data
        while pending:
            pending = self._feed_step(pending)

    async def afeed(self, data: bytes) -> None:
        if not data:
            return
        self._saw_any_input = True
        pending = data
        while pending:
            pending = self._feed_step(pending)
            self._steps += 1
            if self._steps % 4 == 0:
                await asyncio.sleep(0)

    def finish(self) -> None:
        if not self._saw_any_input:
            raise _BadGzip("empty gzip body")
        if self._decompressor is not None:
            raise _BadGzip("truncated gzip body")
        self._flush_buf(force=True)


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


async def _read_request_body(
    receive: ASGIReceive,
    max_request_bytes: int,
    *,
    timeout_s: float,
    on_chunk: Callable[[bytes], Awaitable[None]] | None = None,
) -> bytes:
    chunks: list[bytes] = []
    total = 0
    try:
        async with asyncio.timeout(timeout_s):
            while True:
                event = await receive()
                if event.get("type") == "http.disconnect":
                    raise _ClientDisconnected()
                chunk = event.get("body") or b""
                if chunk:
                    total += len(chunk)
                    if total > max_request_bytes:
                        raise _PayloadTooLarge(
                            f"Request body exceeded max_request_bytes={max_request_bytes}."
                        )
                    if on_chunk is not None:
                        await on_chunk(chunk)
                    else:
                        chunks.append(chunk)
                if not event.get("more_body", False):
                    break
    except TimeoutError as exc:
        raise _RequestTimeout("Request body read timed out.") from exc
    return b"" if on_chunk is not None else b"".join(chunks)


def build_remote_auth_proxy_app(
    upstream_url: str,
    token: str,
    *,
    keepalive_interval_s: float = DEFAULT_KEEPALIVE_INTERVAL_S,
    upstream_transport: httpx.AsyncBaseTransport | None = None,
    connect_timeout_s: float = 15.0,
    read_timeout_s: float = 1800.0,
    body_timeout_s: float | None = None,
    max_request_bytes: int = DEFAULT_MAX_REQUEST_BYTES,
    max_decompressed_bytes: int = DEFAULT_MAX_DECOMPRESSED_BYTES,
) -> ASGIApp:
    """Build a pure ASGI reverse proxy enforcing Bearer auth, gzip inflate, and SSE keepalive.

    Uses a single ``pending = asyncio.create_task(anext(it))`` + ``asyncio.wait`` loop for
    SSE ``: keepalive`` comments so upstream async generators are never cancelled on idle ticks.
    """
    clean_token = token.strip()
    if not clean_token:
        raise ValueError("RemoteAuthProxy requires a non-empty Bearer token.")
    effective_body_timeout_s = connect_timeout_s if body_timeout_s is None else body_timeout_s
    for _tname, _tval in (
        ("keepalive_interval_s", keepalive_interval_s),
        ("connect_timeout_s", connect_timeout_s),
        ("read_timeout_s", read_timeout_s),
        ("body_timeout_s", effective_body_timeout_s),
    ):
        if (
            isinstance(_tval, bool)
            or not isinstance(_tval, (int, float))
            or not math.isfinite(_tval)
            or _tval <= 0
        ):
            raise ValueError(f"{_tname} must be a finite number > 0, got {_tval!r}.")
    if type(max_request_bytes) is not int or max_request_bytes <= 0:
        raise ValueError(f"max_request_bytes must be a positive int, got {max_request_bytes!r}.")
    if type(max_decompressed_bytes) is not int or max_decompressed_bytes <= 0:
        raise ValueError(
            f"max_decompressed_bytes must be a positive int, got {max_decompressed_bytes!r}."
        )

    expected_auth_bytes = f"Bearer {clean_token}".encode("utf-8")
    base_upstream = upstream_url.rstrip("/")
    owner: dict[str, Any] = {
        "loop": None,
        "client": None,
        "sem": None,
        "waiters": 0,
        "active_requests": 0,
    }
    owner_lock = threading.Lock()
    _pending_closes: set[asyncio.Task[Any]] = set()

    def _schedule_close_on_loop(
        target_loop: asyncio.AbstractEventLoop,
        client: httpx.AsyncClient,
    ) -> None:
        def _spawn() -> None:
            t = target_loop.create_task(client.aclose())
            _pending_closes.add(t)
            t.add_done_callback(_pending_closes.discard)

        try:
            target_loop.call_soon_threadsafe(_spawn)
        except RuntimeError:
            pass

    async def _acquire_owner_loop() -> asyncio.AbstractEventLoop:
        cur_loop = asyncio.get_running_loop()
        prev_client: httpx.AsyncClient | None = None
        with owner_lock:
            prev_loop: asyncio.AbstractEventLoop | None = owner["loop"]
            if prev_loop is not None and prev_loop is not cur_loop:
                if (
                    prev_loop.is_running()
                    and not prev_loop.is_closed()
                    and not (owner["client"] is None and owner["active_requests"] == 0)
                ):
                    raise RuntimeError(
                        "Remote auth proxy app is already bound to another running event loop"
                    )
                prev_client = owner["client"]
                owner["client"] = None
                owner["loop"] = cur_loop
                owner["sem"] = None
                owner["waiters"] = 0
                owner["active_requests"] = 0
            elif prev_loop is None:
                owner["loop"] = cur_loop
            owner["active_requests"] += 1
        if prev_client is not None:
            try:
                await prev_client.aclose()
            except RuntimeError:
                pass
        return cur_loop

    def _release_owner_loop(cur_loop: asyncio.AbstractEventLoop) -> None:
        with owner_lock:
            if owner["loop"] is cur_loop and owner["active_requests"] > 0:
                owner["active_requests"] -= 1

    def _get_decompress_gate() -> tuple[asyncio.Semaphore, dict[str, Any]]:
        cur_loop = asyncio.get_running_loop()
        with owner_lock:
            if owner["loop"] is not None and owner["loop"] is not cur_loop:
                raise RuntimeError(
                    "Remote auth proxy app is already bound to another running event loop"
                )
            if owner["loop"] is None:
                owner["loop"] = cur_loop
            sem: asyncio.Semaphore | None = owner["sem"]
            if sem is None:
                sem = asyncio.Semaphore(DEFAULT_MAX_CONCURRENT_DECOMPRESS)
                owner["sem"] = sem
            return sem, owner

    def _get_client() -> httpx.AsyncClient:
        cur_loop = asyncio.get_running_loop()
        with owner_lock:
            owner_loop: asyncio.AbstractEventLoop | None = owner["loop"]
            if owner_loop is not None and owner_loop is not cur_loop:
                raise RuntimeError(
                    "Remote auth proxy app is already bound to another running event loop"
                )
            if owner_loop is None:
                owner["loop"] = cur_loop
            client: httpx.AsyncClient | None = owner["client"]
            if client is None:
                timeout = httpx.Timeout(
                    connect=connect_timeout_s,
                    read=read_timeout_s,
                    write=connect_timeout_s,
                    pool=connect_timeout_s,
                )
                client = httpx.AsyncClient(
                    timeout=timeout,
                    transport=upstream_transport,
                    trust_env=False,
                )
                owner["client"] = client
            return client

    async def _close_client() -> None:
        cur_loop = asyncio.get_running_loop()
        with owner_lock:
            client: httpx.AsyncClient | None = owner["client"]
            prev_loop: asyncio.AbstractEventLoop | None = owner["loop"]
            if prev_loop is not None and prev_loop is not cur_loop:
                if prev_loop.is_running() and not prev_loop.is_closed():
                    if client is not None:
                        owner["client"] = None
                        owner["loop"] = None
                        owner["sem"] = None
                        owner["waiters"] = 0
                        owner["active_requests"] = 0
                        _schedule_close_on_loop(prev_loop, client)
                    elif owner["active_requests"] == 0:
                        owner["loop"] = None
                        owner["sem"] = None
                        owner["waiters"] = 0
                    return
            owner["client"] = None
            owner["loop"] = None
            owner["sem"] = None
            owner["waiters"] = 0
            owner["active_requests"] = 0
        if client is not None:
            if prev_loop is not None and prev_loop.is_closed():
                return
            try:
                await client.aclose()
            except RuntimeError:
                if prev_loop is not cur_loop:
                    return
                raise

    async def app(scope: dict[str, Any], receive: ASGIReceive, send: ASGISend) -> None:
        scope_type = scope.get("type")
        if scope_type == "lifespan":
            while True:
                msg = await receive()
                if msg["type"] == "lifespan.startup":
                    cur_loop = await _acquire_owner_loop()
                    try:
                        _get_client()
                    finally:
                        _release_owner_loop(cur_loop)
                    await send({"type": "lifespan.startup.complete"})
                elif msg["type"] == "lifespan.shutdown":
                    await _close_client()
                    await send({"type": "lifespan.shutdown.complete"})
                    return
        if scope_type != "http":
            return

        cur_loop = await _acquire_owner_loop()
        try:
            await _handle_http(scope, receive, send)
        finally:
            _release_owner_loop(cur_loop)

    async def _handle_http(scope: dict[str, Any], receive: ASGIReceive, send: ASGISend) -> None:

        path = _validate_and_canonicalize_path(scope)
        if path is None:
            await _send_json(send, 400, {"error": "invalid path"})
            return
        qs_text = _validate_query_string(scope.get("query_string") or b"")
        if qs_text is None:
            await _send_json(send, 400, {"error": "invalid query string"})
            return
        if path != "/metrics" and path != "/v1" and not path.startswith("/v1/"):
            await _send_json(send, 404, {"error": "not found"})
            return

        raw_headers: list[tuple[bytes, bytes]] = list(scope.get("headers") or [])
        auth_values = _get_all_headers(raw_headers, b"authorization")
        if len(auth_values) > 1:
            await _send_json(send, 400, {"error": "duplicate Authorization header"})
            return
        if not auth_values or not hmac.compare_digest(auth_values[0].strip(), expected_auth_bytes):
            await _send_json(
                send,
                401,
                {"error": "unauthorized"},
                extra_headers=[(b"www-authenticate", b"Bearer")],
            )
            return

        cl_values = _get_all_headers(raw_headers, b"content-length")
        if cl_values:
            parsed_cls: set[int] = set()
            for raw_cl in cl_values:
                text_cl = raw_cl.decode("latin-1").strip()
                if not text_cl.isascii() or not text_cl.isdigit() or len(text_cl) > 20:
                    await _send_json(send, 400, {"error": "invalid Content-Length header"})
                    return
                parsed_cls.add(int(text_cl))
            if len(parsed_cls) > 1:
                await _send_json(send, 400, {"error": "conflicting Content-Length headers"})
                return
            if next(iter(parsed_cls)) > max_request_bytes:
                await _send_json(send, 413, {"error": "request body too large"})
                return

        enc_values = _get_all_headers(raw_headers, b"content-encoding")
        encodings: list[str] = []
        for raw_enc in enc_values:
            for part in raw_enc.decode("latin-1").split(","):
                tok = part.strip().lower()
                if tok:
                    encodings.append(tok)
        if len(encodings) > 1 or any(tok not in ("identity", "gzip") for tok in encodings):
            await _send_json(send, 415, {"error": "unsupported Content-Encoding"})
            return
        is_gzip = encodings == ["gzip"]

        req_content: bytes | AsyncIterator[bytes] = b""
        decompress_sem: asyncio.Semaphore | None = None
        sem_released = False
        decompressed_chunks: deque[bytes] | None = None

        def _release_decompress() -> None:
            nonlocal sem_released, decompressed_chunks
            if decompressed_chunks is not None:
                decompressed_chunks.clear()
                decompressed_chunks = None
            if decompress_sem is not None and not sem_released:
                sem_released = True
                decompress_sem.release()

        try:
            req_cl_override: int | None = None
            if is_gzip:
                sem, gate = _get_decompress_gate()
                if sem.locked() and gate["waiters"] >= DEFAULT_MAX_DECOMPRESS_WAITERS:
                    await _send_json(
                        send,
                        503,
                        {"error": "decompression queue full"},
                        extra_headers=[(b"retry-after", b"1")],
                    )
                    return
                gate["waiters"] += 1
                try:
                    async with asyncio.timeout(min(connect_timeout_s, 5.0)):
                        await sem.acquire()
                    decompress_sem = sem
                except TimeoutError:
                    await _send_json(
                        send,
                        503,
                        {"error": "decompression queue timed out"},
                        extra_headers=[(b"retry-after", b"1")],
                    )
                    return
                finally:
                    gate["waiters"] -= 1

                inflater = _GzipStreamInflater(max_decompressed_bytes)
                try:
                    await _read_request_body(
                        receive,
                        max_request_bytes,
                        timeout_s=effective_body_timeout_s,
                        on_chunk=inflater.afeed,
                    )
                    inflater.finish()
                except _ClientDisconnected:
                    return
                except _RequestTimeout as exc:
                    await _send_json(send, 408, {"error": str(exc)})
                    return
                except _PayloadTooLarge as exc:
                    await _send_json(send, 413, {"error": str(exc)})
                    return
                except _BadGzip as exc:
                    await _send_json(send, 400, {"error": str(exc)})
                    return

                decompressed_chunks = inflater.chunks
                req_cl_override = inflater.total_bytes

                async def _iter_decompressed() -> AsyncIterator[bytes]:
                    try:
                        while decompressed_chunks:
                            yield decompressed_chunks.popleft()
                    finally:
                        _release_decompress()

                req_content = _iter_decompressed()
            else:
                try:
                    req_content = await _read_request_body(
                        receive,
                        max_request_bytes,
                        timeout_s=effective_body_timeout_s,
                    )
                except _ClientDisconnected:
                    return
                except _RequestTimeout as exc:
                    await _send_json(send, 408, {"error": str(exc)})
                    return
                except _PayloadTooLarge as exc:
                    await _send_json(send, 413, {"error": str(exc)})
                    return

            req_drop = _dynamic_hop_by_hop(raw_headers, _REQ_DROP_HEADERS)
            fwd_headers: list[tuple[bytes, bytes]] = [
                (k.lower(), v) for k, v in raw_headers if k.lower() not in req_drop
            ]
            fwd_headers.append((b"accept-encoding", b"identity"))
            if req_cl_override is not None:
                fwd_headers.append((b"content-length", str(req_cl_override).encode("ascii")))

            target_url = f"{base_upstream}{path}"
            if qs_text:
                target_url = f"{target_url}?{qs_text}"
            method: str = str(scope.get("method") or "GET").upper()

            client = _get_client()
            try:
                stream_ctx = client.stream(
                    method, target_url, content=req_content, headers=fwd_headers
                )
                resp = await stream_ctx.__aenter__()
            except httpx.HTTPError as exc:
                await _send_json(send, 502, {"error": f"upstream error: {exc}"})
                return
        finally:
            _release_decompress()

        try:
            content_type = resp.headers.get("content-type", "").lower()
            raw_resp_headers = [(k.lower(), v) for k, v in resp.headers.raw]
            resp_drop = _dynamic_hop_by_hop(raw_resp_headers, _RESP_DROP_HEADERS)
            resp_headers: list[tuple[bytes, bytes]] = [
                (kl, v) for kl, v in raw_resp_headers if kl not in resp_drop
            ]

            status = resp.status_code
            is_bodyless = 100 <= status < 200 or status in (204, 304) or method == "HEAD"
            if "text/event-stream" in content_type and not is_bodyless:
                resp_headers.append((b"cache-control", b"no-cache"))
                resp_headers.append((b"x-accel-buffering", b"no"))
                await send(
                    {
                        "type": "http.response.start",
                        "status": resp.status_code,
                        "headers": resp_headers,
                    }
                )

                async def _watch_disconnect() -> bool:
                    spurious = 0
                    while True:
                        ev = await receive()
                        if isinstance(ev, dict) and ev.get("type") == "http.disconnect":
                            return True
                        spurious += 1
                        if spurious >= _MAX_SPURIOUS_DISCONNECT_EVENTS:
                            return False

                _MAX_SSE_LINE_BUF_BYTES = 1024 * 1024
                line_buf = bytearray()
                in_oversized_line = False
                last_send_at = time.monotonic()
                chunk_iter = resp.aiter_bytes().__aiter__()
                pending_chunk: asyncio.Task[bytes] | None = None
                pending_disconnect: asyncio.Task[bool] | None = None
                client_disconnected = False
                try:
                    pending_chunk = asyncio.create_task(chunk_iter.__anext__())
                    pending_disconnect = asyncio.create_task(_watch_disconnect())
                    while True:
                        if in_oversized_line:
                            wait_timeout: float | None = None
                        else:
                            wait_timeout = keepalive_interval_s - (time.monotonic() - last_send_at)
                            if wait_timeout <= 0:
                                await send(
                                    {
                                        "type": "http.response.body",
                                        "body": b": keepalive\n",
                                        "more_body": True,
                                    }
                                )
                                last_send_at = time.monotonic()
                                continue
                        wait_set: set[asyncio.Task[Any]] = {pending_chunk}
                        if pending_disconnect is not None:
                            wait_set.add(pending_disconnect)
                        done, _ = await asyncio.wait(
                            wait_set,
                            timeout=wait_timeout,
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        if not done:
                            await send(
                                {
                                    "type": "http.response.body",
                                    "body": b": keepalive\n",
                                    "more_body": True,
                                }
                            )
                            last_send_at = time.monotonic()
                            continue
                        if pending_disconnect is not None and pending_disconnect in done:
                            disc_task = pending_disconnect
                            pending_disconnect = None
                            try:
                                if disc_task.result():
                                    client_disconnected = True
                                    break
                            except Exception:
                                client_disconnected = True
                                break
                            if pending_chunk not in done:
                                continue
                        if pending_chunk in done:
                            try:
                                chunk = pending_chunk.result()
                            except StopAsyncIteration:
                                pending_chunk = None
                                break
                            if chunk:
                                if in_oversized_line:
                                    nl_pos = chunk.rfind(b"\n")
                                    if nl_pos == -1:
                                        await send(
                                            {
                                                "type": "http.response.body",
                                                "body": chunk,
                                                "more_body": True,
                                            }
                                        )
                                        last_send_at = time.monotonic()
                                    else:
                                        tail = chunk[nl_pos + 1 :]
                                        if len(tail) > _MAX_SSE_LINE_BUF_BYTES:
                                            await send(
                                                {
                                                    "type": "http.response.body",
                                                    "body": chunk,
                                                    "more_body": True,
                                                }
                                            )
                                            last_send_at = time.monotonic()
                                        else:
                                            await send(
                                                {
                                                    "type": "http.response.body",
                                                    "body": chunk[: nl_pos + 1],
                                                    "more_body": True,
                                                }
                                            )
                                            last_send_at = time.monotonic()
                                            line_buf[:] = tail
                                            in_oversized_line = False
                                else:
                                    line_buf.extend(chunk)
                                    nl_pos = line_buf.rfind(b"\n")
                                    if nl_pos != -1:
                                        complete = bytes(line_buf[: nl_pos + 1])
                                        del line_buf[: nl_pos + 1]
                                        await send(
                                            {
                                                "type": "http.response.body",
                                                "body": complete,
                                                "more_body": True,
                                            }
                                        )
                                        last_send_at = time.monotonic()
                                    if len(line_buf) > _MAX_SSE_LINE_BUF_BYTES:
                                        await send(
                                            {
                                                "type": "http.response.body",
                                                "body": bytes(line_buf),
                                                "more_body": True,
                                            }
                                        )
                                        line_buf.clear()
                                        last_send_at = time.monotonic()
                                        in_oversized_line = True
                            pending_chunk = asyncio.create_task(chunk_iter.__anext__())
                finally:
                    to_await: list[asyncio.Task[Any]] = []
                    for t in (pending_chunk, pending_disconnect):
                        if t is None:
                            continue
                        if t.done():
                            if not t.cancelled():
                                t.exception()
                        else:
                            t.cancel()
                            to_await.append(t)
                    if to_await:
                        await asyncio.gather(*to_await, return_exceptions=True)
                if not client_disconnected:
                    if line_buf:
                        await send(
                            {
                                "type": "http.response.body",
                                "body": bytes(line_buf),
                                "more_body": True,
                            }
                        )
                    await send({"type": "http.response.body", "body": b"", "more_body": False})
            else:
                if 100 <= status < 200 or status == 204:
                    out_body = b""
                elif method == "HEAD" or status == 304:
                    upstream_encs = [
                        part.strip().lower()
                        for raw_enc in _get_all_headers(raw_resp_headers, b"content-encoding")
                        for part in raw_enc.decode("latin-1").split(",")
                        if part.strip()
                    ]
                    if not any(tok != "identity" for tok in upstream_encs):
                        for cl_val in _get_all_headers(raw_resp_headers, b"content-length"):
                            resp_headers.append((b"content-length", cl_val))
                    out_body = b""
                else:
                    try:
                        out_body = await resp.aread()
                    except httpx.HTTPError as exc:
                        await _send_json(send, 502, {"error": f"upstream error: {exc}"})
                        return
                    resp_headers.append((b"content-length", str(len(out_body)).encode("ascii")))
                await send(
                    {
                        "type": "http.response.start",
                        "status": status,
                        "headers": resp_headers,
                    }
                )
                await send({"type": "http.response.body", "body": out_body, "more_body": False})
        finally:
            await stream_ctx.__aexit__(None, None, None)

    setattr(app, "_cw_close", _close_client)
    setattr(app, "_cw_pending_closes", _pending_closes)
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
        body_timeout_s: float | None = None,
        max_request_bytes: int = DEFAULT_MAX_REQUEST_BYTES,
        max_decompressed_bytes: int = DEFAULT_MAX_DECOMPRESSED_BYTES,
    ) -> None:
        if host.startswith("[") and host.endswith("]"):
            host = host[1:-1]
        self.host = host
        self._requested_port = port
        self.port: int = port
        self.app: ASGIApp = build_remote_auth_proxy_app(
            upstream_url,
            token,
            keepalive_interval_s=keepalive_interval_s,
            upstream_transport=upstream_transport,
            body_timeout_s=body_timeout_s,
            max_request_bytes=max_request_bytes,
            max_decompressed_bytes=max_decompressed_bytes,
        )
        self._sock: socket.socket | None = None
        self._server: Any = None
        self._task: asyncio.Task[None] | None = None
        self._ready: asyncio.Event | None = None

    @property
    def url(self) -> str:
        display_host = f"[{self.host}]" if ":" in self.host else self.host
        return f"http://{display_host}:{self.port}"

    async def start(self) -> RemoteAuthProxy:
        if self._ready is not None:
            ready = self._ready
            await ready.wait()
            if self._task is None:
                raise RuntimeError("RemoteAuthProxy failed to start")
            return self
        import uvicorn

        ready = asyncio.Event()
        self._ready = ready
        started_ok = False
        try:
            family = socket.AF_INET6 if ":" in self.host else socket.AF_INET
            sock = socket.socket(family, socket.SOCK_STREAM)
            try:
                if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                else:
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind((self.host, self._requested_port))
                sock.listen(128)
                sock.setblocking(False)
            except BaseException:
                sock.close()
                raise
            self.port = int(sock.getsockname()[1])
            self._sock = sock

            class _NoSignalServer(uvicorn.Server):
                @contextlib.contextmanager
                def capture_signals(self):  # type: ignore[override]
                    yield

            cfg = uvicorn.Config(
                self.app,
                host=self.host,
                port=self.port,
                log_level="warning",
                access_log=False,
            )
            server = _NoSignalServer(cfg)
            self._server = server
            task = asyncio.create_task(server.serve(sockets=[sock]))
            self._task = task

            while not server.started:
                if task.done():
                    exc = task.exception()
                    raise RuntimeError(f"RemoteAuthProxy failed to start: {exc}") from exc
                await asyncio.sleep(0.01)
            started_ok = True
            return self
        except BaseException:
            try:
                await self.close()
            except Exception:
                pass
            raise
        finally:
            if not started_ok:
                self._ready = None
            ready.set()

    async def close(self) -> None:
        server = self._server
        task = self._task
        sock = self._sock
        self._server = None
        self._task = None
        self._sock = None
        try:
            if server is not None:
                server.should_exit = True
            if task is not None:
                try:
                    await asyncio.wait_for(task, timeout=10.0)
                except TimeoutError:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
        finally:
            try:
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass
            finally:
                closer = getattr(self.app, "_cw_close", None)
                if closer is not None:
                    await closer()

    async def __aenter__(self) -> RemoteAuthProxy:
        return await self.start()

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()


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

    import uvicorn

    app = build_remote_auth_proxy_app(
        args.upstream,
        token,
        keepalive_interval_s=args.keepalive_s,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", access_log=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
