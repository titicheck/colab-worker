"""Offline unit and integration tests for colab_worker.ops.tunnel."""

from __future__ import annotations

import asyncio
import gzip
import json
import math
import socket
import threading
import zlib
from typing import Any

import httpx
import pytest
from conftest import call_asgi, run_async

from colab_worker.ops import RemoteAuthProxy, build_remote_auth_proxy_app
from colab_worker.ops import tunnel as tunnel_mod


def _prom_metrics_text(kv: float = 0.2, waiting: int = 0) -> str:
    return (
        f'vllm:kv_cache_usage_perc{{engine="0"}} {kv}\n'
        f'vllm:num_requests_waiting{{engine="0"}} {waiting}\n'
    )


def _json_chat_response(
    content: str = "",
    *,
    response_id: str = "c",
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
    reasoning_tokens: int = 1,
) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": response_id,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
            },
        },
        headers={"content-type": "application/json"},
    )


def _inflate_all(
    raw: bytes,
    max_bytes: int,
    *,
    max_members: int = tunnel_mod.DEFAULT_MAX_GZIP_MEMBERS,
) -> bytes:
    async def _run() -> bytes:
        inf = tunnel_mod._GzipStreamInflater(max_bytes, max_gzip_members=max_members)
        await inf.afeed(raw)
        inf.finish()
        return b"".join(inf.chunks)

    return run_async(_run())


def _auth(token: str = "secret") -> list[tuple[bytes, bytes]]:
    return [(b"authorization", f"Bearer {token}".encode("utf-8"))]


def _ok_json(_req: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"ok": True})


# ---------------------------------------------------------------------------
# Auth, gzip request forwarding, and live uvicorn SSE keepalive
# ---------------------------------------------------------------------------


def test_proxy_asgi_auth_gzip_and_live_uvicorn_keepalive() -> None:
    received_bodies: list[tuple[str, str, bytes]] = []

    class DelayedSSEStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            await asyncio.sleep(0.16)
            yield b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
            yield b"data: [DONE]\n\n"

    def upstream(req: httpx.Request) -> httpx.Response:
        received_bodies.append((req.method, req.url.path, req.content))
        if req.url.path == "/metrics":
            return httpx.Response(200, text=_prom_metrics_text(0.3, 0))
        if req.url.path == "/v1/chat/completions":
            payload = json.loads(req.content.decode("utf-8"))
            if payload.get("stream"):
                return httpx.Response(
                    200,
                    stream=DelayedSSEStream(),
                    headers={"content-type": "text/event-stream"},
                )
            return _json_chat_response("echo-ok", response_id="c", prompt_tokens=10, completion_tokens=5, reasoning_tokens=1)
        return httpx.Response(404)

    async def _run() -> None:
        app = build_remote_auth_proxy_app(
            "http://upstream.local",
            "proxy-token-123",
            keepalive_interval_s=0.05,
            upstream_transport=httpx.MockTransport(upstream),
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://proxy.local",
        ) as client:
            assert (await client.get("/health")).status_code == 404
            assert (await client.get("/metrics")).status_code == 401
            assert (await client.get("/v1/models", headers={"Authorization": "Bearer wrong"})).status_code == 401
            m_ok = await client.get("/metrics", headers={"Authorization": "Bearer proxy-token-123"})
            assert m_ok.status_code == 200 and "vllm:kv_cache_usage_perc" in m_ok.text

            raw_json = json.dumps({"stream": False, "msg": "hello" * 200}).encode("utf-8")
            gz_body = gzip.compress(raw_json, compresslevel=1)
            r_gz = await client.post(
                "/v1/chat/completions",
                content=gz_body,
                headers={
                    "Authorization": "Bearer proxy-token-123",
                    "Content-Type": "application/json",
                    "Content-Encoding": "gzip",
                },
            )
            assert r_gz.status_code == 200
            assert json.loads(received_bodies[-1][2].decode("utf-8"))["msg"] == "hello" * 200

        async with RemoteAuthProxy(
            "http://upstream.local",
            "proxy-token-123",
            host="127.0.0.1",
            port=0,
            keepalive_interval_s=0.05,
            upstream_transport=httpx.MockTransport(upstream),
        ) as proxy:
            assert proxy.port > 0
            async with httpx.AsyncClient(timeout=5.0) as tcp_client:
                raw_chunks: list[bytes] = []
                async with tcp_client.stream(
                    "POST",
                    f"{proxy.url}/v1/chat/completions",
                    json={"stream": True},
                    headers={"Authorization": "Bearer proxy-token-123"},
                ) as resp:
                    assert resp.status_code == 200
                    async for chunk in resp.aiter_bytes():
                        raw_chunks.append(chunk)
                joined = b"".join(raw_chunks).decode("utf-8")
                assert ": keepalive" in joined
                assert '"content":"hi"' in joined
                assert "[DONE]" in joined

    run_async(_run())


# ---------------------------------------------------------------------------
# Ingress validation: raw_path, query_string, headers, Content-Length, gzip
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "raw_path", "qs", "headers", "events", "expected_status"),
    [
        ("/v1/chat", b"/v1/%2e%2e/metrics", b"", _auth(), None, 400),
        (
            "/v1/chat/completions",
            None,
            b"",
            [(b"authorization", b"Bearer secret"), (b"authorization", b"Bearer evil")],
            None,
            400,
        ),
        (
            "/v1/chat/completions",
            None,
            b"",
            [(b"authorization", "Bearer 秘密".encode("utf-8"))],
            None,
            401,
        ),
        (
            "/v1/chat/completions",
            None,
            b"",
            [(b"authorization", b"Bearer secret"), (b"content-length", b"10"), (b"content-length", b"20")],
            None,
            400,
        ),
        (
            "/v1/chat/completions",
            None,
            b"",
            _auth(),
            [{"type": "http.request", "body": b"x" * 200, "more_body": False}],
            413,
        ),
        (
            "/v1/chat/completions",
            None,
            b"",
            [(b"authorization", b"Bearer secret"), (b"content-encoding", b"gzip, br")],
            None,
            415,
        ),
        (
            "/v1/chat/completions",
            None,
            b"",
            [(b"authorization", b"Bearer secret"), (b"content-encoding", b"gzip")],
            [{"type": "http.request", "body": gzip.compress(b'{"a":1}')[:-4], "more_body": False}],
            400,
        ),
        (
            "/v1/chat/completions",
            None,
            b"",
            [(b"authorization", b"Bearer secret"), (b"content-length", b"\xb2")],
            None,
            400,
        ),
        (
            "/v1/chat/completions",
            None,
            b"",
            [(b"authorization", b"Bearer secret"), (b"content-length", b"9" * 21)],
            None,
            400,
        ),
    ],
)
def test_proxy_ingress_rejections(
    path: str,
    raw_path: bytes | None,
    qs: bytes,
    headers: list[tuple[bytes, bytes]],
    events: list[dict[str, Any]] | None,
    expected_status: int,
) -> None:
    app = build_remote_auth_proxy_app(
        "http://upstream.local",
        "secret",
        upstream_transport=httpx.MockTransport(_ok_json),
        max_request_bytes=128,
        max_decompressed_bytes=256,
    )
    st, _, _ = run_async(
        call_asgi(app, path=path, raw_path=raw_path, query_string=qs, headers=headers, events=events)
    )
    assert st == expected_status


@pytest.mark.parametrize(
    "bad_rp",
    [
        b"/v1/a?b=1",
        b"/v1/a#frag",
        b"/v1/a\x00b",
        b"/v1/a\r\nb",
        b"/v1/a\\b",
        b"/v1/%252e%252e/metrics",
        b"/v1/%252fadmin",
        b"/v1/%255cadmin",
    ],
)
def test_proxy_strict_raw_path_rejection(bad_rp: bytes) -> None:
    app = build_remote_auth_proxy_app(
        "http://upstream.local",
        "secret",
        upstream_transport=httpx.MockTransport(_ok_json),
    )
    st, _, _ = run_async(call_asgi(app, path="/v1/a", raw_path=bad_rp, headers=_auth()))
    assert st == 400


@pytest.mark.parametrize("bad_qs", [b"a=1\r\nX: y", b"a=\x00", b"a=\xff"])
def test_proxy_strict_query_string_rejection(bad_qs: bytes) -> None:
    app = build_remote_auth_proxy_app(
        "http://upstream.local",
        "secret",
        upstream_transport=httpx.MockTransport(_ok_json),
    )
    st, _, _ = run_async(call_asgi(app, path="/v1/chat", query_string=bad_qs, headers=_auth()))
    assert st == 400


def test_proxy_disconnect_fails_closed_and_sse_line_buffer() -> None:
    upstream_hits: list[bytes] = []

    class FragmentedSSEStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"part": '
            await asyncio.sleep(0.08)
            yield b'"ok"}\n'
            yield b"data: trailing-no-nl"

    def upstream(req: httpx.Request) -> httpx.Response:
        upstream_hits.append(req.content)
        if req.url.path == "/v1/sse":
            return httpx.Response(
                200,
                stream=FragmentedSSEStream(),
                headers={"content-type": "text/event-stream"},
            )
        return _ok_json(req)

    async def _run() -> None:
        app = build_remote_auth_proxy_app(
            "http://upstream.local",
            "secret",
            keepalive_interval_s=0.03,
            upstream_transport=httpx.MockTransport(upstream),
            max_request_bytes=128,
            max_decompressed_bytes=256,
        )
        # http.disconnect fails closed without forwarding truncated body upstream.
        before_hits = len(upstream_hits)
        st, _, _ = await call_asgi(
            app,
            headers=_auth(),
            events=[
                {"type": "http.request", "body": b'{"partial":', "more_body": True},
                {"type": "http.disconnect"},
            ],
        )
        assert st == 0
        assert len(upstream_hits) == before_hits

        # Line-buffered SSE emits single-newline keepalive and flushes residual bytes on EOF.
        chunks: list[bytes] = []

        async def _send_sse(msg: dict[str, Any]) -> None:
            if msg["type"] == "http.response.body" and msg.get("body"):
                chunks.append(msg["body"])

        async def _recv_sse() -> dict[str, Any]:
            return {"type": "http.request", "body": b"", "more_body": False}

        await call_asgi(app, path="/v1/sse", headers=_auth(), receive=_recv_sse, send=_send_sse)
        assert b": keepalive\n" in chunks
        assert not any(c == b": keepalive\n\n" for c in chunks)
        assert b'data: {"part": "ok"}\n' in chunks
        assert b"data: trailing-no-nl" in chunks

        # RemoteAuthProxy.start() cleans up on cancellation.
        proxy = RemoteAuthProxy("http://upstream.local", "secret", host="127.0.0.1", port=0)
        start_task = asyncio.create_task(proxy.start())
        await asyncio.sleep(0)
        start_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await start_task
        assert proxy._sock is None and proxy._task is None

    run_async(_run())


# ---------------------------------------------------------------------------
# Raw headers, RFC 9110 framing, SSE error/disconnect, RemoteAuthProxy.close()
# ---------------------------------------------------------------------------


def test_proxy_raw_headers_rfc9110_sse_errors_and_close_propagation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_clients: list[dict[str, Any]] = []
    orig_async_client = httpx.AsyncClient

    def _spy_async_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        seen_clients.append(dict(kwargs))
        return orig_async_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", _spy_async_client)

    captured_reqs: list[httpx.Request] = []

    class MidStreamErrorSSE(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"ok": true}\n'
            raise httpx.ReadError("boom mid-stream")

    class NeverEndingSSE(httpx.AsyncByteStream):
        def __init__(self) -> None:
            self.closed = False

        async def __aiter__(self):
            yield b'data: {"n": 1}\n'
            await asyncio.sleep(10.0)

        async def aclose(self) -> None:
            self.closed = True

    active_never_ending = NeverEndingSSE()

    def upstream(req: httpx.Request) -> httpx.Response:
        captured_reqs.append(req)
        p = req.url.path
        if p == "/v1/204":
            return httpx.Response(204, headers={"content-length": "99", "x-ok": "1"})
        if p == "/v1/304-id":
            return httpx.Response(304, headers={"content-length": "42"})
        if p == "/v1/304-gz":
            return httpx.Response(304, headers={"content-length": "42", "content-encoding": "gzip"})
        if p == "/v1/head-id" and req.method == "HEAD":
            return httpx.Response(200, headers={"content-length": "123"})
        if p == "/v1/head-gz" and req.method == "HEAD":
            return httpx.Response(200, headers={"content-length": "123", "content-encoding": "gzip"})
        if p == "/v1/err-body":
            class ErrBody(httpx.AsyncByteStream):
                async def __aiter__(self):
                    raise httpx.ReadError("upstream read fail")
                    yield b""

            return httpx.Response(200, stream=ErrBody())
        if p == "/v1/sse-err":
            return httpx.Response(200, stream=MidStreamErrorSSE(), headers={"content-type": "text/event-stream"})
        if p == "/v1/sse-disc":
            return httpx.Response(200, stream=active_never_ending, headers={"content-type": "text/event-stream"})
        return httpx.Response(200, content=b'{"echo": true}', headers={"content-type": "application/json"})

    async def _run() -> None:
        app = build_remote_auth_proxy_app(
            "http://upstream.local",
            "secret",
            keepalive_interval_s=0.05,
            upstream_transport=httpx.MockTransport(upstream),
            max_request_bytes=1024 * 1024,
            max_decompressed_bytes=64,
        )

        # Duplicate raw-byte headers + obs-text preserved, Authorization stripped, trust_env=False.
        st, _, _ = await call_asgi(
            app,
            path="/v1/chat",
            query_string=b"a=1&b=two",
            headers=[
                (b"authorization", b"Bearer secret"),
                (b"x-multi", b"one"),
                (b"x-multi", b"two"),
                (b"x-obs", b"a\xe9b"),
            ],
        )
        assert st == 200
        assert seen_clients and seen_clients[0].get("trust_env") is False
        req = captured_reqs[-1]
        assert "authorization" not in {k.lower() for k in req.headers.keys()}
        assert req.headers.get_list("x-multi") == ["one", "two"]
        assert [v for k, v in req.headers.raw if k.lower() == b"x-obs"] == [b"a\xe9b"]
        assert req.url.query == b"a=1&b=two"

        # Multi-member gzip forwarded cleanly through ASGI.
        gz_two = gzip.compress(b'{"k":') + gzip.compress(b"1}")
        st, _, _ = await call_asgi(
            app,
            path="/v1/chat",
            headers=[(b"authorization", b"Bearer secret"), (b"content-encoding", b"gzip")],
            body=gz_two,
        )
        assert st == 200
        assert captured_reqs[-1].content == b'{"k":1}'

        # RFC 9110 §8.6 framing.
        st, hdrs, body = await call_asgi(app, method="GET", path="/v1/204", headers=_auth())
        assert st == 204 and body == b"" and b"content-length" not in {k for k, _ in hdrs}
        st, hdrs, body = await call_asgi(app, method="GET", path="/v1/304-id", headers=_auth())
        assert st == 304 and body == b"" and dict(hdrs).get(b"content-length") == b"42"
        st, hdrs, body = await call_asgi(app, method="GET", path="/v1/304-gz", headers=_auth())
        assert st == 304 and body == b"" and b"content-length" not in {k for k, _ in hdrs}
        st, hdrs, body = await call_asgi(app, method="HEAD", path="/v1/head-id", headers=_auth())
        assert st == 200 and body == b"" and dict(hdrs).get(b"content-length") == b"123"
        st, hdrs, body = await call_asgi(app, method="HEAD", path="/v1/head-gz", headers=_auth())
        assert st == 200 and body == b"" and b"content-length" not in {k for k, _ in hdrs}

        # Non-SSE resp.aread() HTTPError -> 502; SSE mid-stream HTTPError -> re-raised without clean EOF.
        st, _, _ = await call_asgi(app, method="GET", path="/v1/err-body", headers=_auth())
        assert st == 502

        sse_events: list[dict[str, Any]] = []
        sent_noop = False

        async def _recv_noop() -> dict[str, Any]:
            nonlocal sent_noop
            if not sent_noop:
                sent_noop = True
                return {"type": "http.request", "body": b"", "more_body": False}
            await asyncio.sleep(1.0)
            return {"type": "http.disconnect"}

        with pytest.raises(httpx.HTTPError):
            await call_asgi(
                app,
                path="/v1/sse-err",
                headers=_auth(),
                receive=_recv_noop,
                send=lambda msg: asyncio.sleep(0, result=sse_events.append(msg)),
            )
        assert sum(1 for e in sse_events if e["type"] == "http.response.start") == 1
        assert not any(e.get("type") == "http.response.body" and e.get("more_body") is False for e in sse_events)

        # SSE disconnect cancels upstream & skips post-disconnect terminal send().
        disc_events: list[dict[str, Any]] = []
        disc_gate = asyncio.Event()
        sent_disc_req = False

        async def _send_disc(msg: dict[str, Any]) -> None:
            disc_events.append(msg)
            if msg["type"] == "http.response.body" and b'"n": 1' in (msg.get("body") or b""):
                disc_gate.set()

        async def _recv_disc() -> dict[str, Any]:
            nonlocal sent_disc_req
            if not sent_disc_req:
                sent_disc_req = True
                return {"type": "http.request", "body": b"", "more_body": False}
            await disc_gate.wait()
            return {"type": "http.disconnect"}

        await call_asgi(app, path="/v1/sse-disc", headers=_auth(), receive=_recv_disc, send=_send_disc)
        assert active_never_ending.closed is True
        assert not any(e["type"] == "http.response.body" and e.get("more_body") is False for e in disc_events)

        # S3:W-02: RemoteAuthProxy.close() always closes sock & closer even if wait_for raises.
        dummy_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        closed_flag = False

        async def _closer() -> None:
            nonlocal closed_flag
            closed_flag = True

        async def _boom() -> None:
            raise RuntimeError("startup boom")

        proxy = RemoteAuthProxy("http://upstream.local", "secret", host="127.0.0.1", port=0)
        proxy._sock = dummy_sock
        proxy._task = asyncio.create_task(_boom())
        await asyncio.sleep(0)
        setattr(proxy.app, "_cw_close", _closer)
        with pytest.raises(RuntimeError, match="startup boom"):
            await proxy.close()
        assert dummy_sock.fileno() == -1
        assert closed_flag is True

        await app._cw_close()  # type: ignore[attr-defined]

    run_async(_run())


@pytest.mark.parametrize(("method", "expected_status"), [("HEAD", 200), ("GET", 204)])
def test_proxy_bodyless_sse_emits_no_keepalive_or_body(method: str, expected_status: int) -> None:
    async def _upstream_handler(req: httpx.Request) -> httpx.Response:
        if req.method == "HEAD":
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=b"")
        return httpx.Response(204, headers={"content-type": "text/event-stream"})

    app = build_remote_auth_proxy_app(
        "http://upstream.local",
        token="tok",
        keepalive_interval_s=0.05,
        upstream_transport=httpx.MockTransport(_upstream_handler),
    )
    st, _, body = run_async(call_asgi(app, method=method, path="/v1/models", headers=_auth("tok")))
    assert st == expected_status
    assert body == b""


# ---------------------------------------------------------------------------
# _GzipStreamInflater sync feed() invariants, chunked coalescing, and bombs
# ---------------------------------------------------------------------------


def test_gzip_stream_inflater_sync_feed_coalescing_and_limits() -> None:
    # Multi-member boundary, >64 members, trailing garbage, truncated member, exact cap boundary.
    assert _inflate_all(b"".join(gzip.compress(b"") for _ in range(64)), 64) == b""
    with pytest.raises(tunnel_mod._BadGzip):
        _inflate_all(b"".join(gzip.compress(b"") for _ in range(65)), 64)
    with pytest.raises(tunnel_mod._BadGzip):
        _inflate_all(gzip.compress(b"ok") + b"junk", 64)
    with pytest.raises(tunnel_mod._BadGzip):
        _inflate_all(gzip.compress(b"ok") + gzip.compress(b"more")[:-4], 64)
    with pytest.raises(tunnel_mod._PayloadTooLarge):
        _inflate_all(gzip.compress(b"A" * 64) + gzip.compress(b"B"), 64)
    assert _inflate_all(gzip.compress(b"A" * 64) + gzip.compress(b""), 64) == b"A" * 64

    # Large multi-member inflate.
    big_a = b"A" * 70000
    big_b = b"B" * 50000
    gz_multi = gzip.compress(big_a) + gzip.compress(big_b)
    assert _inflate_all(gz_multi, len(big_a) + len(big_b)) == big_a + big_b
    with pytest.raises(tunnel_mod._PayloadTooLarge):
        _inflate_all(gz_multi, len(big_a) + len(big_b) - 1)
    with pytest.raises(tunnel_mod._BadGzip):
        _inflate_all(b"".join(gzip.compress(b"") for _ in range(5)), 64, max_members=4)
    with pytest.raises(tunnel_mod._BadGzip):
        _inflate_all(b"", 64)

    # 1-byte-at-a-time multi-member + trailer split.
    async def _run_incremental() -> None:
        multi_parts = [b"alpha-" * 20, b"", b"beta-" * 30, b"gamma"]
        multi_gz = b"".join(gzip.compress(p) for p in multi_parts)
        inf = tunnel_mod._GzipStreamInflater(max_decompressed_bytes=4096, max_gzip_members=8)
        for i in range(len(multi_gz)):
            await inf.afeed(multi_gz[i : i + 1])
        inf.finish()
        assert b"".join(inf.chunks) == b"".join(multi_parts)

        empty_inf = tunnel_mod._GzipStreamInflater(max_decompressed_bytes=64)
        with pytest.raises(tunnel_mod._BadGzip):
            empty_inf.finish()

        trunc_inf = tunnel_mod._GzipStreamInflater(max_decompressed_bytes=64)
        await trunc_inf.afeed(gzip.compress(b"hello world")[:-3])
        with pytest.raises(tunnel_mod._BadGzip):
            trunc_inf.finish()

        over_inf = tunnel_mod._GzipStreamInflater(max_decompressed_bytes=64, max_gzip_members=2)
        with pytest.raises(tunnel_mod._BadGzip):
            await over_inf.afeed(b"".join(gzip.compress(b"x") for _ in range(3)))

        # 64 KiB bytearray coalescing on 1-byte stored-deflate chunks.
        payload = b"0123456789abcdef" * 6400  # 102,400 bytes
        co = zlib.compressobj(level=0, wbits=16 + zlib.MAX_WBITS)
        gz_raw = co.compress(payload) + co.flush()
        inf_coal = tunnel_mod._GzipStreamInflater(max_decompressed_bytes=200_000)
        for i in range(len(gz_raw)):
            await inf_coal.afeed(gz_raw[i : i + 1])
        inf_coal.finish()
        assert b"".join(inf_coal.chunks) == payload
        assert len(inf_coal.chunks) == 2

    assert not hasattr(tunnel_mod._GzipStreamInflater, "feed")
    run_async(_run_incremental())


# ---------------------------------------------------------------------------
# Strict timeout / cap validation & body_timeout_s cumulative deadline
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kw", ["keepalive_interval_s", "connect_timeout_s", "read_timeout_s", "body_timeout_s"])
@pytest.mark.parametrize("bad_val", [True, False, 0, 0.0, -1.5, math.nan, math.inf, -math.inf])
def test_proxy_rejects_invalid_timeouts(kw: str, bad_val: Any) -> None:
    with pytest.raises(ValueError, match=kw):
        build_remote_auth_proxy_app("http://upstream.local", "secret", **{kw: bad_val})


@pytest.mark.parametrize("kw", ["max_request_bytes", "max_decompressed_bytes"])
@pytest.mark.parametrize("bad_val", [True, False, 0, -1, 1.5, math.nan, math.inf])
def test_proxy_rejects_non_strict_int_caps(kw: str, bad_val: Any) -> None:
    with pytest.raises(ValueError, match=kw):
        build_remote_auth_proxy_app("http://up.local", "tok", **{kw: bad_val})


def test_proxy_body_timeout_drip_feed_and_semaphore_release() -> None:
    async def _run() -> None:
        app = build_remote_auth_proxy_app(
            "http://up.local",
            "tok",
            upstream_transport=httpx.MockTransport(_ok_json),
            body_timeout_s=0.12,
            connect_timeout_s=5.0,
        )

        async def _call(headers: list[tuple[bytes, bytes]], chunks: list[bytes], delay: float) -> int:
            idx = 0

            async def _recv() -> dict[str, Any]:
                nonlocal idx
                if delay:
                    await asyncio.sleep(delay)
                if idx < len(chunks):
                    c = chunks[idx]
                    idx += 1
                    return {"type": "http.request", "body": c, "more_body": idx < len(chunks)}
                return {"type": "http.disconnect"}

            st, _, _ = await call_asgi(app, headers=[*_auth("tok"), *headers], receive=_recv)
            return st

        assert await _call([], [b"a", b"b", b"c", b"d"], delay=0.05) == 408
        gz_part = gzip.compress(b"hello world")
        assert await _call([(b"content-encoding", b"gzip")], [gz_part[:4], gz_part[4:8], gz_part[8:]], delay=0.06) == 408
        # Semaphore must be released after 408 so a valid gzip request returns 200.
        assert await _call([(b"content-encoding", b"gzip")], [gz_part], delay=0.0) == 200

    run_async(_run())


# ---------------------------------------------------------------------------
# Zero-body pre-read gate, stream-release concurrency, client_allocs == 0
# ---------------------------------------------------------------------------


def test_proxy_stream_release_concurrency_and_zero_client_allocs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        in_prefill = 0
        max_in_prefill = 0
        seen_cls: list[str | None] = []
        seen_bodies: list[bytes] = []
        client_allocs = 0
        orig_async_client = httpx.AsyncClient

        def _spy_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
            nonlocal client_allocs
            client_allocs += 1
            return orig_async_client(*args, **kwargs)

        async def _handler(request: httpx.Request) -> httpx.Response:
            nonlocal in_prefill, max_in_prefill
            if request.url.path == "/v1/connect-err":
                await request.aread()
                raise httpx.ConnectError("upstream down", request=request)
            data = await request.aread()
            seen_cls.append(request.headers.get("content-length"))
            seen_bodies.append(data)
            in_prefill += 1
            max_in_prefill = max(max_in_prefill, in_prefill)
            try:
                await asyncio.sleep(0.15)
            finally:
                in_prefill -= 1
            return httpx.Response(200, json={"len": len(data)})

        app = build_remote_auth_proxy_app(
            "http://upstream.local",
            "secret",
            upstream_transport=httpx.MockTransport(_handler),
            max_decompressed_bytes=256 * 1024,
        )

        async def _call_gzip(path: str, payload_gz: bytes) -> int:
            st, _, _ = await call_asgi(
                app,
                path=path,
                headers=[
                    (b"authorization", b"Bearer secret"),
                    (b"content-encoding", b"gzip"),
                    (b"content-length", str(len(payload_gz)).encode("ascii")),
                ],
                body=payload_gz,
            )
            return st

        # Rejected 400/413 gzip bombs must NOT allocate httpx.AsyncClient and must NOT leak permits.
        with monkeypatch.context() as mp:
            mp.setattr(httpx, "AsyncClient", _spy_client)
            bad_gz = b"not-a-gzip"
            bomb_gz = gzip.compress(b"X" * (256 * 1024 + 10))
            for _ in range(5):
                assert await asyncio.wait_for(_call_gzip("/v1/chat", bad_gz), timeout=5.0) == 400
                assert await asyncio.wait_for(_call_gzip("/v1/chat", bomb_gz), timeout=5.0) == 413
            assert client_allocs == 0

        try:
            ok_small = gzip.compress(b'{"ping":1}')
            for _ in range(6):
                assert await asyncio.wait_for(_call_gzip("/v1/connect-err", ok_small), timeout=5.0) == 502

            # Stream-release concurrency before TTFT: 6 > 4 concurrent gzip POSTs overlap in prefill.
            raw_payload = b"Z" * 140000
            gz_payload = gzip.compress(raw_payload)
            results = await asyncio.wait_for(
                asyncio.gather(*(_call_gzip("/v1/chat", gz_payload) for _ in range(6))),
                timeout=5.0,
            )
            assert all(st == 200 for st in results)
            assert max_in_prefill == 6
            assert seen_cls == [str(len(raw_payload))] * 6
            assert seen_bodies == [raw_payload] * 6

            seen_cls.clear()
            seen_bodies.clear()
            assert await asyncio.wait_for(_call_gzip("/v1/chat", gzip.compress(b"")), timeout=5.0) == 200
            assert seen_cls == ["0"]
            assert seen_bodies == [b""]
        finally:
            await app._cw_close()  # type: ignore[attr-defined]

    run_async(_run())


def test_proxy_zero_body_gate_streaming_bomb_disconnect_and_live_sse_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        to_thread_calls = 0
        client_allocs = 0
        orig_to_thread = asyncio.to_thread
        orig_client = httpx.AsyncClient

        async def _spy_to_thread(*args: Any, **kwargs: Any) -> Any:
            nonlocal to_thread_calls
            to_thread_calls += 1
            return await orig_to_thread(*args, **kwargs)

        def _spy_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
            nonlocal client_allocs
            client_allocs += 1
            return orig_client(*args, **kwargs)

        async def _ok_handler(request: httpx.Request) -> httpx.Response:
            data = await request.aread()
            if request.url.path == "/v1/sse-mid-err":
                class _ErrStream(httpx.AsyncByteStream):
                    async def __aiter__(self):
                        yield b'data: {"ok":true}\n\n'
                        raise httpx.ReadError("boom mid-stream", request=request)

                return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_ErrStream())
            return httpx.Response(200, json={"len": len(data)})

        app = build_remote_auth_proxy_app(
            "http://upstream.local",
            "secret",
            connect_timeout_s=0.15,
            keepalive_interval_s=0.5,
            upstream_transport=httpx.MockTransport(_ok_handler),
            max_decompressed_bytes=128 * 1024,
        )

        # Gzip bomb killed on chunk #1 (413) with 0 AsyncClient allocs and 0 to_thread calls.
        bomb_gz = gzip.compress(b"B" * (128 * 1024 + 32))
        bomb_chunks = [bomb_gz, b"tail-should-not-be-read"]
        bomb_reads = 0

        async def _recv_bomb() -> dict[str, Any]:
            nonlocal bomb_reads
            bomb_reads += 1
            idx = bomb_reads - 1
            return {
                "type": "http.request",
                "body": bomb_chunks[idx] if idx < len(bomb_chunks) else b"",
                "more_body": idx + 1 < len(bomb_chunks),
            }

        with monkeypatch.context() as mp:
            mp.setattr(asyncio, "to_thread", _spy_to_thread)
            mp.setattr(httpx, "AsyncClient", _spy_client)
            st, _, _ = await call_asgi(
                app,
                path="/v1/chat",
                headers=[*_auth(), (b"content-encoding", b"gzip")],
                receive=_recv_bomb,
            )
            assert st == 413
            assert bomb_reads == 1
            assert client_allocs == 0
            assert to_thread_calls == 0

        # Slow/stalled receive() triggers HTTP 408 for both gzip and non-gzip.
        async def _recv_stall() -> dict[str, Any]:
            await asyncio.sleep(5.0)
            return {"type": "http.request", "body": b"", "more_body": False}

        st_gz_408, _, _ = await call_asgi(app, path="/v1/chat", headers=[*_auth(), (b"content-encoding", b"gzip")], receive=_recv_stall)
        assert st_gz_408 == 408
        st_plain_408, _, _ = await call_asgi(app, path="/v1/chat", headers=_auth(), receive=_recv_stall)
        assert st_plain_408 == 408

        # Zero-Body Pre-Read gate: waiters >= 32 -> 503 + Retry-After: 1 with 0 body reads.
        hold_evt = asyncio.Event()
        entered = 0
        all_entered = asyncio.Event()

        async def _recv_hold() -> dict[str, Any]:
            nonlocal entered
            entered += 1
            if entered == tunnel_mod.DEFAULT_MAX_CONCURRENT_DECOMPRESS:
                all_entered.set()
            await hold_evt.wait()
            return {"type": "http.request", "body": gzip.compress(b"{}"), "more_body": False}

        app_gate = build_remote_auth_proxy_app(
            "http://upstream.local",
            "secret",
            connect_timeout_s=0.25,
            upstream_transport=httpx.MockTransport(_ok_handler),
        )

        async def _invoke_gate(receive_fn: Any) -> tuple[int, dict[bytes, bytes]]:
            st_g, hdrs_g, _ = await call_asgi(
                app_gate,
                path="/v1/chat",
                headers=[*_auth(), (b"content-encoding", b"gzip")],
                receive=receive_fn,
            )
            return st_g, {k.lower(): v for k, v in hdrs_g}

        holders = [asyncio.create_task(_invoke_gate(_recv_hold)) for _ in range(tunnel_mod.DEFAULT_MAX_CONCURRENT_DECOMPRESS)]
        await asyncio.wait_for(all_entered.wait(), timeout=2.0)

        overflow_reads = 0

        async def _recv_overflow() -> dict[str, Any]:
            nonlocal overflow_reads
            overflow_reads += 1
            return {"type": "http.request", "body": b"boom", "more_body": False}

        waiter_tasks = [asyncio.create_task(_invoke_gate(_recv_overflow)) for _ in range(tunnel_mod.DEFAULT_MAX_DECOMPRESS_WAITERS)]
        await asyncio.sleep(0.02)
        st_503_full, hdrs_full = await _invoke_gate(_recv_overflow)
        assert st_503_full == 503
        assert hdrs_full.get(b"retry-after") == b"1"
        assert overflow_reads == 0

        waiter_results = await asyncio.wait_for(asyncio.gather(*waiter_tasks), timeout=2.0)
        assert all(st == 503 and h.get(b"retry-after") == b"1" for st, h in waiter_results)
        assert overflow_reads == 0

        hold_evt.set()
        await asyncio.wait_for(asyncio.gather(*holders), timeout=2.0)

        cancel_tasks = [asyncio.create_task(_invoke_gate(_recv_stall)) for _ in range(16)]
        await asyncio.sleep(0.01)
        for t in cancel_tasks:
            t.cancel()
        await asyncio.gather(*cancel_tasks, return_exceptions=True)

        ok_body = gzip.compress(b'{"a":1}')

        async def _recv_ok() -> dict[str, Any]:
            return {"type": "http.request", "body": ok_body, "more_body": False}

        post_res = await asyncio.wait_for(asyncio.gather(*(_invoke_gate(_recv_ok) for _ in range(4))), timeout=2.0)
        assert all(st == 200 for st, _ in post_res)

        # _watch_disconnect re-arms across spurious events and caps at _MAX_SPURIOUS_DISCONNECT_EVENTS.
        spurious_seq = [{"type": "http.request", "body": b"", "more_body": False}] * 3 + [{"type": "http.disconnect"}]
        sp_idx = 0
        sse_disc_events: list[dict[str, Any]] = []
        sse_gate = asyncio.Event()

        class _SlowSSEStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b'data: {"n":1}\n\n'
                await asyncio.sleep(10.0)

        app_disc = build_remote_auth_proxy_app(
            "http://upstream.local",
            "secret",
            keepalive_interval_s=0.5,
            upstream_transport=httpx.MockTransport(
                lambda _req: httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_SlowSSEStream())
            ),
        )

        async def _recv_spurious_then_disc() -> dict[str, Any]:
            nonlocal sp_idx
            if sp_idx == 0:
                sp_idx += 1
                return {"type": "http.request", "body": b"", "more_body": False}
            await sse_gate.wait()
            ev = spurious_seq[sp_idx - 1]
            sp_idx += 1
            return ev

        async def _send_disc(msg: dict[str, Any]) -> None:
            sse_disc_events.append(msg)
            if msg["type"] == "http.response.body" and b'"n":1' in (msg.get("body") or b""):
                sse_gate.set()

        await asyncio.wait_for(
            call_asgi(app_disc, path="/v1/sse", headers=_auth(), receive=_recv_spurious_then_disc, send=_send_disc),
            timeout=2.0,
        )
        assert sp_idx == 5
        assert not any(e.get("type") == "http.response.body" and e.get("more_body") is False for e in sse_disc_events)

        sp_flood_count = 0
        sse_flood_gate = asyncio.Event()
        sse_flood_done = asyncio.Event()

        class _TwoChunkSSE(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b'data: {"n":1}\n\n'
                await asyncio.sleep(0.05)
                yield b'data: {"n":2}\n\n'

        app_flood = build_remote_auth_proxy_app(
            "http://upstream.local",
            "secret",
            keepalive_interval_s=0.5,
            upstream_transport=httpx.MockTransport(
                lambda _req: httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_TwoChunkSSE())
            ),
        )

        async def _recv_flood() -> dict[str, Any]:
            nonlocal sp_flood_count
            if sp_flood_count == 0:
                sp_flood_count += 1
                return {"type": "http.request", "body": b"", "more_body": False}
            await sse_flood_gate.wait()
            sp_flood_count += 1
            if sp_flood_count > 30:
                await sse_flood_done.wait()
            return {"type": "http.request", "body": b"", "more_body": False}

        async def _send_flood(msg: dict[str, Any]) -> None:
            if msg["type"] == "http.response.body" and b'"n":1' in (msg.get("body") or b""):
                sse_flood_gate.set()

        await asyncio.wait_for(
            call_asgi(app_flood, path="/v1/sse", headers=_auth(), receive=_recv_flood, send=_send_flood),
            timeout=2.0,
        )
        sse_flood_done.set()
        assert sp_flood_count == 1 + tunnel_mod._MAX_SPURIOUS_DISCONNECT_EVENTS

        # Real loopback RemoteAuthProxy (uvicorn) mid-stream SSE error aborts chunked stream.
        proxy = RemoteAuthProxy(
            "http://upstream.local",
            "secret",
            upstream_transport=httpx.MockTransport(_ok_handler),
            keepalive_interval_s=0.5,
        )
        await proxy.start()
        try:
            async with httpx.AsyncClient(trust_env=False, timeout=5.0) as client:
                with pytest.raises(httpx.HTTPError):
                    async with client.stream(
                        "POST",
                        f"{proxy.url}/v1/sse-mid-err",
                        headers={"Authorization": "Bearer secret"},
                        content=b"{}",
                    ) as resp:
                        assert resp.status_code == 200
                        async for _ in resp.aiter_bytes():
                            pass
        finally:
            await proxy.close()

    run_async(_run())


# ---------------------------------------------------------------------------
# M-04 single-active-loop owner invariants & RemoteAuthProxy lifecycle
# ---------------------------------------------------------------------------


def test_proxy_single_active_loop_owner_and_cross_thread_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orig_async_client = httpx.AsyncClient
    created_clients: list[tuple[int, asyncio.AbstractEventLoop]] = []
    closed_clients: list[tuple[int, asyncio.AbstractEventLoop]] = []
    first_closed = threading.Event()
    client_seq = 0

    class _TrackingAsyncClient(orig_async_client):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            nonlocal client_seq
            super().__init__(*args, **kwargs)
            client_seq += 1
            self._cw_id = client_seq
            self._cw_loop = asyncio.get_running_loop()
            created_clients.append((self._cw_id, self._cw_loop))

        async def aclose(self) -> None:
            closed_clients.append((self._cw_id, asyncio.get_running_loop()))
            if self._cw_id == 1:
                first_closed.set()
            await super().aclose()

    monkeypatch.setattr(tunnel_mod.httpx, "AsyncClient", _TrackingAsyncClient)

    # (a) Sequential asyncio.run loop migration closes prior client without RuntimeError & resets counters.
    seq_proxy = build_remote_auth_proxy_app(
        "http://upstream.local",
        "tok",
        upstream_transport=httpx.MockTransport(_ok_json),
    )
    st1, _, _ = run_async(call_asgi(seq_proxy, method="GET", path="/v1/models", headers=_auth("tok")))
    assert st1 == 200
    st2, _, _ = run_async(call_asgi(seq_proxy, method="GET", path="/v1/models", headers=_auth("tok")))
    assert st2 == 200
    assert closed_clients == [(1, created_clients[1][1])]
    assert len(created_clients) == 2

    # (b) Concurrent second running event loop fails closed with RuntimeError.
    # (c) Cross-thread _cw_close() schedules close on owner loop via _pending_closes.
    created_clients.clear()
    closed_clients.clear()
    first_closed.clear()
    client_seq = 0
    cross_proxy = build_remote_auth_proxy_app(
        "http://upstream.local",
        "tok",
        upstream_transport=httpx.MockTransport(_ok_json),
    )
    loop1 = asyncio.new_event_loop()
    loop1_ready = threading.Event()

    def _run_loop1() -> None:
        asyncio.set_event_loop(loop1)
        loop1.call_soon(loop1_ready.set)
        loop1.run_forever()

    t1 = threading.Thread(target=_run_loop1, daemon=True)
    t1.start()
    try:
        assert loop1_ready.wait(timeout=5.0)
        st_l1, _, _ = asyncio.run_coroutine_threadsafe(
            call_asgi(cross_proxy, method="GET", path="/v1/models", headers=_auth("tok")),
            loop1,
        ).result(timeout=5.0)
        assert st_l1 == 200
        assert created_clients == [(1, loop1)]

        assert not hasattr(cross_proxy, "_cw_pending_closes")

        # Unauthenticated 401 on a second running loop does not bind or trip owner loop check.
        st_unauth, _, _ = run_async(call_asgi(cross_proxy, method="GET", path="/v1/models", headers=[]))
        assert st_unauth == 401

        with pytest.raises(RuntimeError, match="already bound to another running event loop"):
            run_async(call_asgi(cross_proxy, method="GET", path="/v1/models", headers=_auth("tok")))

        with pytest.raises(RuntimeError, match="already bound to another running event loop"):
            run_async(cross_proxy._cw_close())  # type: ignore[attr-defined]

        asyncio.run_coroutine_threadsafe(
            cross_proxy._cw_close(),  # type: ignore[attr-defined]
            loop1,
        ).result(timeout=5.0)
        assert first_closed.wait(timeout=5.0), "Client 1 aclose() was not closed on owner Loop 1"
        assert closed_clients == [(1, loop1)]
    finally:
        loop1.call_soon_threadsafe(loop1.stop)
        t1.join(timeout=5.0)
        loop1.close()

    st3, _, _ = run_async(call_asgi(cross_proxy, method="GET", path="/v1/models", headers=_auth("tok")))
    assert st3 == 200
    assert len(created_clients) == 2

    # Per-generation gate isolation: shutdown while waiter is queued never drives waiters negative.
    async def _run_gate_interleave() -> None:
        gate_app = build_remote_auth_proxy_app(
            "http://upstream.local",
            "tok",
            upstream_transport=httpx.MockTransport(_ok_json),
        )
        release_holders = asyncio.Event()
        holder_started = 0
        holders_ready = asyncio.Event()

        def _make_holder_recv() -> Any:
            sent_first = False

            async def _recv() -> dict[str, Any]:
                nonlocal sent_first, holder_started
                if not sent_first:
                    sent_first = True
                    holder_started += 1
                    if holder_started == tunnel_mod.DEFAULT_MAX_CONCURRENT_DECOMPRESS:
                        holders_ready.set()
                    return {"type": "http.request", "body": gzip.compress(b"{}"), "more_body": True}
                await release_holders.wait()
                return {"type": "http.request", "body": b"", "more_body": False}

            return _recv

        gz_headers = [(b"authorization", b"Bearer tok"), (b"content-encoding", b"gzip")]
        holders = [
            asyncio.create_task(
                call_asgi(gate_app, path="/v1/chat", headers=gz_headers, receive=_make_holder_recv())
            )
            for _ in range(tunnel_mod.DEFAULT_MAX_CONCURRENT_DECOMPRESS)
        ]
        await holders_ready.wait()
        await asyncio.sleep(0.02)

        waiter = asyncio.create_task(
            call_asgi(gate_app, path="/v1/chat", headers=gz_headers, body=gzip.compress(b"{}"))
        )
        await asyncio.sleep(0.02)
        await gate_app._cw_close()  # type: ignore[attr-defined]
        # New generation request runs immediately on fresh gate while old waiter is still queued.
        st_new, _, _ = await call_asgi(
            gate_app, path="/v1/chat", headers=gz_headers, body=gzip.compress(b"{}")
        )
        assert st_new == 200
        release_holders.set()
        results = await asyncio.gather(*holders, waiter)
        assert all(st == 200 for st, _, _ in results)
        await gate_app._cw_close()  # type: ignore[attr-defined]

    run_async(_run_gate_interleave())


def test_sse_oversized_line_r2_f01_and_ipv6_host_strip() -> None:
    proxy = RemoteAuthProxy("http://127.0.0.1:9999", "tok", host="[::1]")
    assert proxy.host == "::1"
    assert proxy.url.startswith("http://[::1]:")

    # R2-F01: oversized SSE line exit with tail > 1 MiB preserves EVERY byte verbatim without keepalive tearing.
    cap = 1024 * 1024
    part1 = b"data: " + (b"A" * (cap + 100))
    tail_big = b"data: " + (b"B" * (cap + 50))
    part2 = b"END\n" + tail_big
    part3 = b"Z\n"

    class _ChunkedSSE(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield part1
            await asyncio.sleep(0.08)
            yield part2
            await asyncio.sleep(0.08)
            yield part3

        async def aclose(self) -> None:
            pass

    app = build_remote_auth_proxy_app(
        "http://127.0.0.1:9999",
        "tok",
        keepalive_interval_s=0.03,
        upstream_transport=httpx.MockTransport(
            lambda _req: httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_ChunkedSSE())
        ),
    )

    async def _run_sse() -> bytes:
        sent_req = False

        async def _receive() -> dict[str, Any]:
            nonlocal sent_req
            if not sent_req:
                sent_req = True
                return {"type": "http.request", "body": b"", "more_body": False}
            await asyncio.sleep(10.0)
            return {"type": "http.disconnect"}

        _, _, body = await call_asgi(app, path="/v1/chat/completions", headers=_auth("tok"), receive=_receive)
        await app._cw_close()  # type: ignore[attr-defined]
        return body

    streamed = run_async(_run_sse())
    assert streamed == part1 + part2 + part3
    assert b": keepalive\n" not in streamed


def test_remote_auth_proxy_deleted_attrs_and_concurrent_start_waiters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import uvicorn as _uvicorn

    proxy = RemoteAuthProxy("http://127.0.0.1:9999", "secret-tok", host="127.0.0.1", port=0)
    assert not hasattr(proxy, "upstream_url")
    assert not hasattr(proxy, "token")

    async def _slow_fail_serve(self: Any, sockets: Any = None) -> None:
        await asyncio.sleep(0.05)
        raise RuntimeError("boom start")

    monkeypatch.setattr(_uvicorn.Server, "serve", _slow_fail_serve)

    async def _run_concurrent_start() -> list[Any]:
        return await asyncio.gather(proxy.start(), proxy.start(), return_exceptions=True)

    start_res = run_async(_run_concurrent_start())
    assert all(isinstance(r, RuntimeError) for r in start_res)


def test_proxy_non_sse_chunked_streaming() -> None:
    class _MultiChunkStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b""
            yield b"alpha-"
            yield b""
            yield b"beta"

    class _EmptyStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b""

    class _PreHeaderErrorStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            raise httpx.ReadError("boom before headers")
            yield b""  # pragma: no cover

    class _MidStreamErrorStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"partial"
            raise httpx.ReadError("boom mid-stream")

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/multi":
            return httpx.Response(200, stream=_MultiChunkStream(), headers={"content-type": "text/plain", "content-length": "999"})
        if req.url.path == "/v1/empty":
            return httpx.Response(200, stream=_EmptyStream(), headers={"content-type": "text/plain"})
        if req.url.path == "/v1/pre-err":
            return httpx.Response(200, stream=_PreHeaderErrorStream(), headers={"content-type": "text/plain"})
        if req.url.path == "/v1/mid-err":
            return httpx.Response(200, stream=_MidStreamErrorStream(), headers={"content-type": "text/plain"})
        return httpx.Response(404)

    async def _run() -> None:
        app = build_remote_auth_proxy_app(
            "http://upstream.local",
            "tok",
            upstream_transport=httpx.MockTransport(_handler),
        )
        # (a) Multi-chunk streams verbatim, skips empty chunks, omits content-length.
        events: list[dict[str, Any]] = []
        sent_req = False

        async def _recv() -> dict[str, Any]:
            nonlocal sent_req
            if not sent_req:
                sent_req = True
                return {"type": "http.request", "body": b"", "more_body": False}
            return {"type": "http.disconnect"}

        async def _send(msg: dict[str, Any]) -> None:
            events.append(msg)

        await call_asgi(app, method="GET", path="/v1/multi", headers=_auth("tok"), receive=_recv, send=_send)
        start = events[0]
        assert start["status"] == 200
        assert b"content-length" not in {k for k, _ in start["headers"]}
        body_events = [e for e in events if e["type"] == "http.response.body"]
        assert [(e["body"], e["more_body"]) for e in body_events] == [
            (b"alpha-", True),
            (b"beta", True),
            (b"", False),
        ]

        # (b) 0-byte body emits single more_body=False without content-length.
        empty_events: list[dict[str, Any]] = []
        sent_req = False
        await call_asgi(
            app,
            method="GET",
            path="/v1/empty",
            headers=_auth("tok"),
            receive=_recv,
            send=lambda m: asyncio.sleep(0, result=empty_events.append(m)),
        )
        assert empty_events[0]["status"] == 200
        assert b"content-length" not in {k for k, _ in empty_events[0]["headers"]}
        assert [(e["body"], e["more_body"]) for e in empty_events[1:]] == [(b"", False)]

        # (c) Pre-header httpx.HTTPError returns 502 JSON.
        st_err, _, body_err = await call_asgi(app, method="GET", path="/v1/pre-err", headers=_auth("tok"))
        assert st_err == 502 and b"upstream error" in body_err

        # (d) Mid-stream httpx.HTTPError after headers aborts without emitting more_body=False.
        mid_events: list[dict[str, Any]] = []
        sent_req = False
        with pytest.raises(httpx.ReadError, match="boom mid-stream"):
            await call_asgi(
                app,
                method="GET",
                path="/v1/mid-err",
                headers=_auth("tok"),
                receive=_recv,
                send=lambda m: asyncio.sleep(0, result=mid_events.append(m)),
            )
        assert mid_events[0]["status"] == 200
        assert not any(e["type"] == "http.response.body" and e.get("more_body") is False for e in mid_events)
        await app._cw_close()  # type: ignore[attr-defined]

    run_async(_run())
