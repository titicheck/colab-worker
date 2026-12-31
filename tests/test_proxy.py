"""Offline unit and integration tests for colab_worker.ops.proxy."""

from __future__ import annotations

import asyncio, gzip, json, math, socket, threading, zlib
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

import httpx, pytest
from conftest import call_asgi, chat_resp, prom_text, run_async

from colab_worker.ops import InferenceProxy, build_inference_proxy_app, validate_private_bind_host
from colab_worker.ops import proxy as proxy_mod


class _FnStream(httpx.AsyncByteStream):
    def __init__(self, factory: Callable[[], AsyncIterator[bytes]], on_close: Callable[[], None] | None = None) -> None:
        self._factory, self._on_close = factory, on_close

    async def __aiter__(self) -> AsyncIterator[bytes]:
        async for chunk in self._factory():
            yield chunk

    async def aclose(self) -> None:
        if self._on_close is not None:
            self._on_close()


def _auth(token: str = "secret") -> list[tuple[bytes, bytes]]:
    return [(b"authorization", f"Bearer {token}".encode("utf-8"))]


def _gz_auth(token: str = "secret") -> list[tuple[bytes, bytes]]:
    return [*_auth(token), (b"content-encoding", b"gzip")]


def _ok_json(_req: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"ok": True})


def _make_app(handler: Callable[[httpx.Request], Any] = _ok_json, token: str = "secret", **kw: Any) -> Any:
    return build_inference_proxy_app("http://upstream.local", token, upstream_transport=httpx.MockTransport(handler), **kw)


@asynccontextmanager
async def _open_app(handler: Callable[[httpx.Request], Any] = _ok_json, token: str = "secret", **kw: Any) -> AsyncIterator[Any]:
    app = _make_app(handler, token, **kw)
    try:
        yield app
    finally:
        await app._cw_close()  # type: ignore[attr-defined]


def _once_recv() -> Callable[[], Any]:
    sent = False

    async def _recv() -> dict[str, Any]:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": b"", "more_body": False}
        await asyncio.sleep(10.0)
        return {"type": "http.disconnect"}

    return _recv


def _collect(events: list[dict[str, Any]]) -> Callable[[dict[str, Any]], Any]:
    return lambda m: asyncio.sleep(0, result=events.append(m))


async def _inflate_all(raw: bytes, max_bytes: int, *, max_members: int = proxy_mod.DEFAULT_MAX_GZIP_MEMBERS) -> bytes:
    inf = proxy_mod._GzipStreamInflater(max_bytes, max_gzip_members=max_members)
    await inf.afeed(raw)
    inf.finish()
    return b"".join(inf.chunks)


async def test_proxy_asgi_auth_gzip_and_live_uvicorn_keepalive() -> None:
    received_bodies: list[tuple[str, str, bytes]] = []

    async def _delayed_sse() -> AsyncIterator[bytes]:
        await asyncio.sleep(0.16)
        yield b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
        yield b"data: [DONE]\n\n"

    def upstream(req: httpx.Request) -> httpx.Response:
        received_bodies.append((req.method, req.url.path, req.content))
        if req.url.path == "/metrics":
            return httpx.Response(200, text=prom_text(0.3, 0))
        if req.url.path == "/v1/chat/completions":
            if json.loads(req.content.decode("utf-8")).get("stream"):
                return httpx.Response(200, stream=_FnStream(_delayed_sse), headers={"content-type": "text/event-stream"})
            return chat_resp("echo-ok", response_id="c", prompt_tokens=10, completion_tokens=5, reasoning_tokens=1)
        return httpx.Response(404)

    async with _open_app(upstream, "proxy-token-123", keepalive_interval_s=0.05) as app:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.local") as client:
            assert (await client.get("/health")).status_code == 404
            assert (await client.get("/metrics")).status_code == 401
            assert (await client.get("/v1/models", headers={"Authorization": "Bearer wrong"})).status_code == 401
            m_ok = await client.get("/metrics", headers={"Authorization": "Bearer proxy-token-123"})
            assert m_ok.status_code == 200 and "vllm:kv_cache_usage_perc" in m_ok.text
            gz_body = gzip.compress(json.dumps({"stream": False, "msg": "hello" * 200}).encode("utf-8"), compresslevel=1)
            r_gz = await client.post("/v1/chat/completions", content=gz_body, headers={"Authorization": "Bearer proxy-token-123", "Content-Type": "application/json", "Content-Encoding": "gzip"})
            assert r_gz.status_code == 200 and json.loads(received_bodies[-1][2].decode("utf-8"))["msg"] == "hello" * 200

    async with InferenceProxy("http://upstream.local", "proxy-token-123", host="127.0.0.1", port=0, keepalive_interval_s=0.05, upstream_transport=httpx.MockTransport(upstream)) as proxy:
        assert proxy.port > 0
        async with httpx.AsyncClient(timeout=5.0) as tcp_client:
            async with tcp_client.stream("POST", f"{proxy.url}/v1/chat/completions", json={"stream": True}, headers={"Authorization": "Bearer proxy-token-123"}) as resp:
                assert resp.status_code == 200
                joined = b"".join([chunk async for chunk in resp.aiter_bytes()]).decode("utf-8")
            assert ": keepalive" in joined and '"content":"hi"' in joined and "[DONE]" in joined


@pytest.mark.parametrize(
    ("path", "raw_path", "qs", "headers", "events", "expected_status"),
    [
        ("/v1/chat", b"/v1/%2e%2e/metrics", b"", _auth(), None, 400),
        ("/v1/chat/completions", None, b"", [(b"authorization", b"Bearer secret"), (b"authorization", b"Bearer evil")], None, 400),
        ("/v1/chat/completions", None, b"", [(b"authorization", "Bearer 秘密".encode("utf-8"))], None, 401),
        ("/v1/chat/completions", None, b"", [(b"authorization", b"Bearer secret"), (b"content-length", b"10"), (b"content-length", b"20")], None, 400),
        ("/v1/chat/completions", None, b"", _auth(), [{"type": "http.request", "body": b"x" * 200, "more_body": False}], 413),
        ("/v1/chat/completions", None, b"", [(b"authorization", b"Bearer secret"), (b"content-encoding", b"gzip, br")], None, 415),
        ("/v1/chat/completions", None, b"", _gz_auth(), [{"type": "http.request", "body": gzip.compress(b'{"a":1}')[:-4], "more_body": False}], 400),
        ("/v1/chat/completions", None, b"", [(b"authorization", b"Bearer secret"), (b"content-length", b"\xb2")], None, 400),
        ("/v1/chat/completions", None, b"", [(b"authorization", b"Bearer secret"), (b"content-length", b"9" * 21)], None, 400),
    ],
)
async def test_proxy_ingress_rejections(path: str, raw_path: bytes | None, qs: bytes, headers: list[tuple[bytes, bytes]], events: list[dict[str, Any]] | None, expected_status: int) -> None:
    async with _open_app(max_request_bytes=128, max_decompressed_bytes=256) as app:
        assert (await call_asgi(app, path=path, raw_path=raw_path, query_string=qs, headers=headers, events=events))[0] == expected_status


@pytest.mark.parametrize("bad_rp", [b"/v1/a?b=1", b"/v1/a#frag", b"/v1/a\x00b", b"/v1/a\r\nb", b"/v1/a\\b", b"/v1/%252e%252e/metrics", b"/v1/%252fadmin", b"/v1/%255cadmin"])
async def test_proxy_strict_raw_path_rejection(bad_rp: bytes) -> None:
    assert (await call_asgi(_make_app(), path="/v1/a", raw_path=bad_rp, headers=_auth()))[0] == 400


@pytest.mark.parametrize("bad_qs", [b"a=1\r\nX: y", b"a=\x00", b"a=\xff"])
async def test_proxy_strict_query_string_rejection(bad_qs: bytes) -> None:
    assert (await call_asgi(_make_app(), path="/v1/chat", query_string=bad_qs, headers=_auth()))[0] == 400


async def test_proxy_disconnect_fails_closed_and_sse_line_buffer() -> None:
    upstream_hits: list[bytes] = []

    async def _frag_sse() -> AsyncIterator[bytes]:
        yield b'data: {"part": '
        await asyncio.sleep(0.08)
        yield b'"ok"}\n'
        yield b"data: trailing-no-nl"

    def upstream(req: httpx.Request) -> httpx.Response:
        upstream_hits.append(req.content)
        return httpx.Response(200, stream=_FnStream(_frag_sse), headers={"content-type": "text/event-stream"}) if req.url.path == "/v1/sse" else _ok_json(req)

    async with _open_app(upstream, keepalive_interval_s=0.03, max_request_bytes=128, max_decompressed_bytes=256) as app:
        before_hits = len(upstream_hits)
        st, _, _ = await call_asgi(app, headers=_auth(), events=[{"type": "http.request", "body": b'{"partial":', "more_body": True}, {"type": "http.disconnect"}])
        assert st == 0 and len(upstream_hits) == before_hits
        events: list[dict[str, Any]] = []
        await call_asgi(app, path="/v1/sse", headers=_auth(), receive=lambda: asyncio.sleep(0, result={"type": "http.request", "body": b"", "more_body": False}), send=_collect(events))
        chunks = [m["body"] for m in events if m["type"] == "http.response.body" and m.get("body")]
        assert b": keepalive\n" in chunks and not any(c == b": keepalive\n\n" for c in chunks)
        assert b'data: {"part": "ok"}\n' in chunks and b"data: trailing-no-nl" in chunks

    proxy = InferenceProxy("http://upstream.local", "secret", host="127.0.0.1", port=0)
    start_task = asyncio.create_task(proxy.start())
    await asyncio.sleep(0)
    start_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await start_task
    assert proxy._sock is None and proxy._task is None


async def test_proxy_raw_headers_gzip_and_rfc9110_framing(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_clients, captured_reqs, orig_async_client = [], [], httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **kw: (seen_clients.append(dict(kw)), orig_async_client(*a, **kw))[1])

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
        return httpx.Response(200, content=b'{"echo": true}', headers={"content-type": "application/json"})

    async with _open_app(upstream, keepalive_interval_s=0.05, max_request_bytes=1024 * 1024, max_decompressed_bytes=64) as app:
        st, _, _ = await call_asgi(app, path="/v1/chat", query_string=b"a=1&b=two", headers=[*_auth(), (b"x-multi", b"one"), (b"x-multi", b"two"), (b"x-obs", b"a\xe9b")])
        assert st == 200 and seen_clients and seen_clients[0].get("trust_env") is False
        req = captured_reqs[-1]
        assert "authorization" not in {k.lower() for k in req.headers.keys()} and req.headers.get_list("x-multi") == ["one", "two"]
        assert [v for k, v in req.headers.raw if k.lower() == b"x-obs"] == [b"a\xe9b"] and req.url.query == b"a=1&b=two"
        st, _, _ = await call_asgi(app, path="/v1/chat", headers=_gz_auth(), body=gzip.compress(b'{"k":') + gzip.compress(b"1}"))
        assert st == 200 and captured_reqs[-1].content == b'{"k":1}'
        for method, path, exp_st, exp_cl in (("GET", "/v1/204", 204, None), ("GET", "/v1/304-id", 304, b"42"), ("GET", "/v1/304-gz", 304, None), ("HEAD", "/v1/head-id", 200, b"123"), ("HEAD", "/v1/head-gz", 200, None)):
            st, hdrs, body = await call_asgi(app, method=method, path=path, headers=_auth())
            assert st == exp_st and body == b"" and (b"content-length" not in {k for k, _ in hdrs} if exp_cl is None else dict(hdrs).get(b"content-length") == exp_cl)


async def test_proxy_upstream_errors_sse_disconnect_and_close_cleanup() -> None:
    closed_flag = {"never_ending": False, "closer": False}

    async def _err_body() -> AsyncIterator[bytes]:
        raise httpx.ReadError("upstream read fail")
        yield b""

    async def _mid_err_sse() -> AsyncIterator[bytes]:
        yield b'data: {"ok": true}\n'
        raise httpx.ReadError("boom mid-stream")

    async def _never_ending() -> AsyncIterator[bytes]:
        yield b'data: {"n": 1}\n'
        await asyncio.sleep(10.0)

    def upstream(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/err-body":
            return httpx.Response(200, stream=_FnStream(_err_body))
        if req.url.path == "/v1/sse-err":
            return httpx.Response(200, stream=_FnStream(_mid_err_sse), headers={"content-type": "text/event-stream"})
        if req.url.path == "/v1/sse-disc":
            return httpx.Response(200, stream=_FnStream(_never_ending, lambda: closed_flag.__setitem__("never_ending", True)), headers={"content-type": "text/event-stream"})
        return _ok_json(req)

    async with _open_app(upstream, keepalive_interval_s=0.05) as app:
        assert (await call_asgi(app, method="GET", path="/v1/err-body", headers=_auth()))[0] == 502
        sse_events: list[dict[str, Any]] = []
        with pytest.raises(httpx.HTTPError):
            await call_asgi(app, path="/v1/sse-err", headers=_auth(), receive=_once_recv(), send=_collect(sse_events))
        assert sum(1 for e in sse_events if e["type"] == "http.response.start") == 1
        assert not any(e.get("type") == "http.response.body" and e.get("more_body") is False for e in sse_events)

        disc_events, disc_gate, sent_disc = [], asyncio.Event(), False

        async def _send_disc(msg: dict[str, Any]) -> None:
            disc_events.append(msg)
            if msg["type"] == "http.response.body" and b'"n": 1' in (msg.get("body") or b""):
                disc_gate.set()

        async def _recv_disc() -> dict[str, Any]:
            nonlocal sent_disc
            if not sent_disc:
                sent_disc = True
                return {"type": "http.request", "body": b"", "more_body": False}
            await disc_gate.wait()
            return {"type": "http.disconnect"}

        await call_asgi(app, path="/v1/sse-disc", headers=_auth(), receive=_recv_disc, send=_send_disc)
        assert closed_flag["never_ending"] is True and not any(e["type"] == "http.response.body" and e.get("more_body") is False for e in disc_events)

    dummy_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

    async def _closer() -> None:
        closed_flag["closer"] = True

    async def _boom() -> None:
        raise RuntimeError("startup boom")

    proxy = InferenceProxy("http://upstream.local", "secret", host="127.0.0.1", port=0)
    proxy._sock, proxy._task = dummy_sock, asyncio.create_task(_boom())
    await asyncio.sleep(0)
    setattr(proxy.app, "_cw_close", _closer)
    with pytest.raises(RuntimeError, match="startup boom"):
        await proxy.close()
    assert dummy_sock.fileno() == -1 and closed_flag["closer"] is True


@pytest.mark.parametrize(("method", "expected_status"), [("HEAD", 200), ("GET", 204)])
async def test_proxy_bodyless_sse_emits_no_keepalive_or_body(method: str, expected_status: int) -> None:
    handler = lambda r: httpx.Response(200, headers={"content-type": "text/event-stream"}, content=b"") if r.method == "HEAD" else httpx.Response(204, headers={"content-type": "text/event-stream"})
    async with _open_app(handler, token="tok", keepalive_interval_s=0.05) as app:
        st, _, body = await call_asgi(app, method=method, path="/v1/models", headers=_auth("tok"))
        assert st == expected_status and body == b""


# ---------------------------------------------------------------------------
# _GzipStreamInflater limits & 64 KiB coalescing
# ---------------------------------------------------------------------------


async def test_gzip_stream_inflater_limits_and_coalescing() -> None:
    assert not hasattr(proxy_mod._GzipStreamInflater, "feed")
    assert await _inflate_all(b"".join(gzip.compress(b"") for _ in range(64)), 64) == b""
    for bad_raw, cap, max_m in (
        (b"".join(gzip.compress(b"") for _ in range(65)), 64, proxy_mod.DEFAULT_MAX_GZIP_MEMBERS),
        (gzip.compress(b"ok") + b"junk", 64, proxy_mod.DEFAULT_MAX_GZIP_MEMBERS),
        (gzip.compress(b"ok") + gzip.compress(b"more")[:-4], 64, proxy_mod.DEFAULT_MAX_GZIP_MEMBERS),
        (b"".join(gzip.compress(b"") for _ in range(5)), 64, 4),
        (b"", 64, proxy_mod.DEFAULT_MAX_GZIP_MEMBERS),
    ):
        with pytest.raises(proxy_mod._BadGzip):
            await _inflate_all(bad_raw, cap, max_members=max_m)

    with pytest.raises(proxy_mod._PayloadTooLarge):
        await _inflate_all(gzip.compress(b"A" * 64) + gzip.compress(b"B"), 64)
    assert await _inflate_all(gzip.compress(b"A" * 64) + gzip.compress(b""), 64) == b"A" * 64

    big_a, big_b = b"A" * 70000, b"B" * 50000
    gz_multi = gzip.compress(big_a) + gzip.compress(big_b)
    assert await _inflate_all(gz_multi, len(big_a) + len(big_b)) == big_a + big_b
    with pytest.raises(proxy_mod._PayloadTooLarge):
        await _inflate_all(gz_multi, len(big_a) + len(big_b) - 1)

    multi_parts = [b"alpha-" * 20, b"", b"beta-" * 30, b"gamma"]
    multi_gz = b"".join(gzip.compress(p) for p in multi_parts)
    inf = proxy_mod._GzipStreamInflater(max_decompressed_bytes=4096, max_gzip_members=8)
    for i in range(len(multi_gz)):
        await inf.afeed(multi_gz[i : i + 1])
    inf.finish()
    assert b"".join(inf.chunks) == b"".join(multi_parts)

    empty_inf = proxy_mod._GzipStreamInflater(max_decompressed_bytes=64)
    with pytest.raises(proxy_mod._BadGzip):
        empty_inf.finish()
    trunc_inf = proxy_mod._GzipStreamInflater(max_decompressed_bytes=64)
    await trunc_inf.afeed(gzip.compress(b"hello world")[:-3])
    with pytest.raises(proxy_mod._BadGzip):
        trunc_inf.finish()
    over_inf = proxy_mod._GzipStreamInflater(max_decompressed_bytes=64, max_gzip_members=2)
    with pytest.raises(proxy_mod._BadGzip):
        await over_inf.afeed(b"".join(gzip.compress(b"x") for _ in range(3)))

    payload = b"0123456789abcdef" * 6400
    co = zlib.compressobj(level=0, wbits=16 + zlib.MAX_WBITS)
    gz_raw = co.compress(payload) + co.flush()
    inf_coal = proxy_mod._GzipStreamInflater(max_decompressed_bytes=200_000)
    for i in range(len(gz_raw)):
        await inf_coal.afeed(gz_raw[i : i + 1])
    inf_coal.finish()
    assert b"".join(inf_coal.chunks) == payload and len(inf_coal.chunks) == 2


# ---------------------------------------------------------------------------
# Strict timeout / cap validation & body_timeout_s cumulative deadline
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kw", ["keepalive_interval_s", "connect_timeout_s", "read_timeout_s", "body_timeout_s"])
@pytest.mark.parametrize("bad_val", [True, False, 0, 0.0, -1.5, math.nan, math.inf, -math.inf])
def test_proxy_rejects_invalid_timeouts(kw: str, bad_val: Any) -> None:
    with pytest.raises(ValueError, match=kw):
        build_inference_proxy_app("http://upstream.local", "secret", **{kw: bad_val})


@pytest.mark.parametrize("kw", ["max_request_bytes", "max_decompressed_bytes"])
@pytest.mark.parametrize("bad_val", [True, False, 0, -1, 1.5, math.nan, math.inf])
def test_proxy_rejects_non_strict_int_caps(kw: str, bad_val: Any) -> None:
    with pytest.raises(ValueError, match=kw):
        build_inference_proxy_app("http://up.local", "tok", **{kw: bad_val})


async def test_proxy_body_timeout_drip_feed_and_semaphore_release() -> None:
    async with _open_app(token="tok", body_timeout_s=0.12, connect_timeout_s=5.0) as app:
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

            return (await call_asgi(app, headers=[*_auth("tok"), *headers], receive=_recv))[0]

        assert await _call([], [b"a", b"b", b"c", b"d"], delay=0.05) == 408
        gz_part = gzip.compress(b"hello world")
        assert await _call([(b"content-encoding", b"gzip")], [gz_part[:4], gz_part[4:8], gz_part[8:]], delay=0.06) == 408
        assert await _call([(b"content-encoding", b"gzip")], [gz_part], delay=0.0) == 200


async def test_proxy_stream_release_concurrency_and_zero_client_allocs(monkeypatch: pytest.MonkeyPatch) -> None:
    in_prefill = max_in_prefill = client_allocs = 0
    seen_cls, seen_bodies, orig_async_client = [], [], httpx.AsyncClient

    def _spy_client(*a: Any, **kw: Any) -> httpx.AsyncClient:
        nonlocal client_allocs
        client_allocs += 1
        return orig_async_client(*a, **kw)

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

    async with _open_app(_handler, max_decompressed_bytes=256 * 1024) as app:
        async def _call_gzip(path: str, payload_gz: bytes) -> int:
            return (await call_asgi(app, path=path, headers=[*_gz_auth(), (b"content-length", str(len(payload_gz)).encode("ascii"))], body=payload_gz))[0]

        with monkeypatch.context() as mp:
            mp.setattr(httpx, "AsyncClient", _spy_client)
            bad_gz, bomb_gz = b"not-a-gzip", gzip.compress(b"X" * (256 * 1024 + 10))
            for _ in range(5):
                assert await asyncio.wait_for(_call_gzip("/v1/chat", bad_gz), timeout=5.0) == 400
                assert await asyncio.wait_for(_call_gzip("/v1/chat", bomb_gz), timeout=5.0) == 413
            assert client_allocs == 0
        ok_small = gzip.compress(b'{"ping":1}')
        for _ in range(6):
            assert await asyncio.wait_for(_call_gzip("/v1/connect-err", ok_small), timeout=5.0) == 502
        raw_payload = b"Z" * 140000
        gz_payload = gzip.compress(raw_payload)
        results = await asyncio.wait_for(asyncio.gather(*(_call_gzip("/v1/chat", gz_payload) for _ in range(6))), timeout=5.0)
        assert all(st == 200 for st in results) and max_in_prefill == 6 and seen_cls == [str(len(raw_payload))] * 6 and seen_bodies == [raw_payload] * 6
        seen_cls.clear()
        seen_bodies.clear()
        assert await asyncio.wait_for(_call_gzip("/v1/chat", gzip.compress(b"")), timeout=5.0) == 200
        assert seen_cls == ["0"] and seen_bodies == [b""]


async def test_proxy_streaming_bomb_cap_and_slow_body_408(monkeypatch: pytest.MonkeyPatch) -> None:
    to_thread_calls = client_allocs = bomb_reads = 0
    orig_to_thread, orig_client = asyncio.to_thread, httpx.AsyncClient

    async def _spy_to_thread(*a: Any, **kw: Any) -> Any:
        nonlocal to_thread_calls
        to_thread_calls += 1
        return await orig_to_thread(*a, **kw)

    def _spy_client(*a: Any, **kw: Any) -> httpx.AsyncClient:
        nonlocal client_allocs
        client_allocs += 1
        return orig_client(*a, **kw)

    async def _ok_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"len": len(await request.aread())})

    bomb_chunks = [gzip.compress(b"B" * (128 * 1024 + 32)), b"tail-should-not-be-read"]

    async def _recv_bomb() -> dict[str, Any]:
        nonlocal bomb_reads
        idx = bomb_reads
        bomb_reads += 1
        return {"type": "http.request", "body": bomb_chunks[idx] if idx < len(bomb_chunks) else b"", "more_body": idx + 1 < len(bomb_chunks)}

    async def _recv_stall() -> dict[str, Any]:
        await asyncio.sleep(5.0)
        return {"type": "http.request", "body": b"", "more_body": False}

    async with _open_app(_ok_handler, connect_timeout_s=0.15, keepalive_interval_s=0.5, max_decompressed_bytes=128 * 1024) as app:
        with monkeypatch.context() as mp:
            mp.setattr(asyncio, "to_thread", _spy_to_thread)
            mp.setattr(httpx, "AsyncClient", _spy_client)
            st, _, _ = await call_asgi(app, path="/v1/chat", headers=_gz_auth(), receive=_recv_bomb)
            assert st == 413 and bomb_reads == 1 and client_allocs == 0 and to_thread_calls == 0
        assert (await call_asgi(app, path="/v1/chat", headers=_gz_auth(), receive=_recv_stall))[0] == 408
        assert (await call_asgi(app, path="/v1/chat", headers=_auth(), receive=_recv_stall))[0] == 408


async def test_proxy_zero_body_pre_read_gate_and_cancel_recovery() -> None:
    async def _ok_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"len": len(await request.aread())})

    hold_evt, all_entered, entered, overflow_reads = asyncio.Event(), asyncio.Event(), 0, 0

    async def _recv_hold() -> dict[str, Any]:
        nonlocal entered
        entered += 1
        if entered == proxy_mod.DEFAULT_MAX_CONCURRENT_DECOMPRESS:
            all_entered.set()
        await hold_evt.wait()
        return {"type": "http.request", "body": gzip.compress(b"{}"), "more_body": False}

    async def _recv_overflow() -> dict[str, Any]:
        nonlocal overflow_reads
        overflow_reads += 1
        return {"type": "http.request", "body": b"boom", "more_body": False}

    async def _recv_stall() -> dict[str, Any]:
        await asyncio.sleep(5.0)
        return {"type": "http.request", "body": b"", "more_body": False}

    async with _open_app(_ok_handler, connect_timeout_s=0.25) as app_gate:
        async def _invoke_gate(receive_fn: Any) -> tuple[int, dict[bytes, bytes]]:
            st_g, hdrs_g, _ = await call_asgi(app_gate, path="/v1/chat", headers=_gz_auth(), receive=receive_fn)
            return st_g, {k.lower(): v for k, v in hdrs_g}

        holders = [asyncio.create_task(_invoke_gate(_recv_hold)) for _ in range(proxy_mod.DEFAULT_MAX_CONCURRENT_DECOMPRESS)]
        await asyncio.wait_for(all_entered.wait(), timeout=2.0)
        waiter_tasks = [asyncio.create_task(_invoke_gate(_recv_overflow)) for _ in range(proxy_mod.DEFAULT_MAX_DECOMPRESS_WAITERS)]
        await asyncio.sleep(0.02)
        st_503_full, hdrs_full = await _invoke_gate(_recv_overflow)
        assert st_503_full == 503 and hdrs_full.get(b"retry-after") == b"1" and overflow_reads == 0
        waiter_results = await asyncio.wait_for(asyncio.gather(*waiter_tasks), timeout=2.0)
        assert all(st == 503 and h.get(b"retry-after") == b"1" for st, h in waiter_results) and overflow_reads == 0
        hold_evt.set()
        await asyncio.wait_for(asyncio.gather(*holders), timeout=2.0)
        cancel_tasks = [asyncio.create_task(_invoke_gate(_recv_stall)) for _ in range(16)]
        await asyncio.sleep(0.01)
        for t in cancel_tasks:
            t.cancel()
        await asyncio.gather(*cancel_tasks, return_exceptions=True)
        ok_body = gzip.compress(b'{"a":1}')
        post_res = await asyncio.wait_for(asyncio.gather(*(_invoke_gate(lambda: asyncio.sleep(0, result={"type": "http.request", "body": ok_body, "more_body": False})) for _ in range(4))), timeout=2.0)
        assert all(st == 200 for st, _ in post_res)


async def test_proxy_watch_disconnect_spurious_events_and_live_sse_error() -> None:
    spurious_seq = [{"type": "http.request", "body": b"", "more_body": False}] * 3 + [{"type": "http.disconnect"}]
    sp_idx, sse_disc_events, sse_gate = 0, [], asyncio.Event()

    async def _slow_sse() -> AsyncIterator[bytes]:
        yield b'data: {"n":1}\n\n'
        await asyncio.sleep(10.0)

    async def _recv_spurious() -> dict[str, Any]:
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

    async with _open_app(lambda _r: httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_FnStream(_slow_sse)), keepalive_interval_s=0.5) as app_disc:
        await asyncio.wait_for(call_asgi(app_disc, path="/v1/sse", headers=_auth(), receive=_recv_spurious, send=_send_disc), timeout=2.0)
        assert sp_idx == 5 and not any(e.get("type") == "http.response.body" and e.get("more_body") is False for e in sse_disc_events)

    sp_flood_count, sse_flood_gate, sse_flood_done = 0, asyncio.Event(), asyncio.Event()

    async def _two_chunk() -> AsyncIterator[bytes]:
        yield b'data: {"n":1}\n\n'
        await asyncio.sleep(0.05)
        yield b'data: {"n":2}\n\n'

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

    async with _open_app(lambda _r: httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_FnStream(_two_chunk)), keepalive_interval_s=0.5) as app_flood:
        await asyncio.wait_for(call_asgi(app_flood, path="/v1/sse", headers=_auth(), receive=_recv_flood, send=_send_flood), timeout=2.0)
        sse_flood_done.set()
        assert sp_flood_count == 1 + proxy_mod._MAX_SPURIOUS_DISCONNECT_EVENTS

    async def _mid_err() -> AsyncIterator[bytes]:
        yield b'data: {"ok":true}\n\n'
        raise httpx.ReadError("boom mid-stream")

    async def _live_handler(request: httpx.Request) -> httpx.Response:
        await request.aread()
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_FnStream(_mid_err))

    async with InferenceProxy("http://upstream.local", "secret", upstream_transport=httpx.MockTransport(_live_handler), keepalive_interval_s=0.5) as proxy:
        async with httpx.AsyncClient(trust_env=False, timeout=5.0) as client:
            with pytest.raises(httpx.HTTPError):
                async with client.stream("POST", f"{proxy.url}/v1/sse-mid-err", headers={"Authorization": "Bearer secret"}, content=b"{}") as resp:
                    assert resp.status_code == 200
                    async for _ in resp.aiter_bytes():
                        pass


# ---------------------------------------------------------------------------
# Single-active-loop owner invariants & InferenceProxy lifecycle
# ---------------------------------------------------------------------------


def _install_tracking_client(monkeypatch: pytest.MonkeyPatch) -> tuple[list[tuple[int, asyncio.AbstractEventLoop]], list[tuple[int, asyncio.AbstractEventLoop]], threading.Event]:
    orig_async_client = httpx.AsyncClient
    created: list[tuple[int, asyncio.AbstractEventLoop]] = []
    closed: list[tuple[int, asyncio.AbstractEventLoop]] = []
    first_closed = threading.Event()
    seq = 0

    class _TrackingAsyncClient(orig_async_client):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            nonlocal seq
            super().__init__(*args, **kwargs)
            seq += 1
            self._cw_id = seq
            created.append((self._cw_id, asyncio.get_running_loop()))

        async def aclose(self) -> None:
            closed.append((self._cw_id, asyncio.get_running_loop()))
            if self._cw_id == 1:
                first_closed.set()
            await super().aclose()

    monkeypatch.setattr(proxy_mod.httpx, "AsyncClient", _TrackingAsyncClient)
    return created, closed, first_closed


def test_proxy_single_active_loop_owner_and_sequential_reuse(monkeypatch: pytest.MonkeyPatch) -> None:
    created, closed, _ = _install_tracking_client(monkeypatch)
    seq_proxy = _make_app(token="tok")
    assert run_async(call_asgi(seq_proxy, method="GET", path="/v1/models", headers=_auth("tok")))[0] == 200
    assert run_async(call_asgi(seq_proxy, method="GET", path="/v1/models", headers=_auth("tok")))[0] == 200
    assert closed == [(1, created[1][1])] and len(created) == 2
    run_async(seq_proxy._cw_close())  # type: ignore[attr-defined]


def test_proxy_cross_thread_close_and_rejection(monkeypatch: pytest.MonkeyPatch) -> None:
    created, closed, first_closed = _install_tracking_client(monkeypatch)
    cross_proxy = _make_app(token="tok")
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
        st_l1, _, _ = asyncio.run_coroutine_threadsafe(call_asgi(cross_proxy, method="GET", path="/v1/models", headers=_auth("tok")), loop1).result(timeout=5.0)
        assert st_l1 == 200 and created == [(1, loop1)] and not hasattr(cross_proxy, "_cw_pending_closes")
        assert run_async(call_asgi(cross_proxy, method="GET", path="/v1/models", headers=[]))[0] == 401
        with pytest.raises(RuntimeError, match="already bound to another running event loop"):
            run_async(call_asgi(cross_proxy, method="GET", path="/v1/models", headers=_auth("tok")))
        with pytest.raises(RuntimeError, match="already bound to another running event loop"):
            run_async(cross_proxy._cw_close())  # type: ignore[attr-defined]
        asyncio.run_coroutine_threadsafe(cross_proxy._cw_close(), loop1).result(timeout=5.0)  # type: ignore[attr-defined]
        assert first_closed.wait(timeout=5.0), "Client 1 aclose() was not closed on owner Loop 1"
        assert closed == [(1, loop1)]
    finally:
        loop1.call_soon_threadsafe(loop1.stop)
        t1.join(timeout=5.0)
        loop1.close()

    assert run_async(call_asgi(cross_proxy, method="GET", path="/v1/models", headers=_auth("tok")))[0] == 200
    assert len(created) == 2
    run_async(cross_proxy._cw_close())  # type: ignore[attr-defined]


async def test_proxy_per_generation_gate_isolation() -> None:
    gate_app = _make_app(token="tok")
    release_holders, holders_ready = asyncio.Event(), asyncio.Event()
    holder_started = 0

    def _make_holder_recv() -> Any:
        sent_first = False

        async def _recv() -> dict[str, Any]:
            nonlocal sent_first, holder_started
            if not sent_first:
                sent_first = True
                holder_started += 1
                if holder_started == proxy_mod.DEFAULT_MAX_CONCURRENT_DECOMPRESS:
                    holders_ready.set()
                return {"type": "http.request", "body": gzip.compress(b"{}"), "more_body": True}
            await release_holders.wait()
            return {"type": "http.request", "body": b"", "more_body": False}

        return _recv

    holders = [asyncio.create_task(call_asgi(gate_app, path="/v1/chat", headers=_gz_auth("tok"), receive=_make_holder_recv())) for _ in range(proxy_mod.DEFAULT_MAX_CONCURRENT_DECOMPRESS)]
    await holders_ready.wait()
    await asyncio.sleep(0.02)
    waiter = asyncio.create_task(call_asgi(gate_app, path="/v1/chat", headers=_gz_auth("tok"), body=gzip.compress(b"{}")))
    await asyncio.sleep(0.02)
    await gate_app._cw_close()  # type: ignore[attr-defined]
    st_new, _, _ = await call_asgi(gate_app, path="/v1/chat", headers=_gz_auth("tok"), body=gzip.compress(b"{}"))
    assert st_new == 200
    release_holders.set()
    results = await asyncio.gather(*holders, waiter)
    assert all(st == 200 for st, _, _ in results)
    await gate_app._cw_close()  # type: ignore[attr-defined]


async def test_sse_oversized_line_and_ipv6_host_strip() -> None:
    proxy = InferenceProxy("http://127.0.0.1:9999", "tok", host="[::1]")
    assert proxy.host == "::1" and proxy.url.startswith("http://[::1]:")

    cap = 1024 * 1024
    part1, part2, part3 = b"data: " + (b"A" * (cap + 100)), b"END\n" + b"data: " + (b"B" * (cap + 50)), b"Z\n"

    async def _chunked() -> AsyncIterator[bytes]:
        yield part1
        await asyncio.sleep(0.08)
        yield part2
        await asyncio.sleep(0.08)
        yield part3

    app = build_inference_proxy_app("http://127.0.0.1:9999", "tok", keepalive_interval_s=0.03, upstream_transport=httpx.MockTransport(lambda _r: httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_FnStream(_chunked))))
    try:
        _, _, streamed = await call_asgi(app, path="/v1/chat/completions", headers=_auth("tok"), receive=_once_recv())
        assert streamed == part1 + part2 + part3 and b": keepalive\n" not in streamed
    finally:
        await app._cw_close()  # type: ignore[attr-defined]


async def test_remote_auth_proxy_deleted_attrs_and_concurrent_start_waiters(monkeypatch: pytest.MonkeyPatch) -> None:
    import uvicorn as _uvicorn

    proxy = InferenceProxy("http://127.0.0.1:9999", "secret-tok", host="127.0.0.1", port=0)
    assert not hasattr(proxy, "upstream_url") and not hasattr(proxy, "token")

    async def _slow_fail_serve(self: Any, sockets: Any = None) -> None:
        await asyncio.sleep(0.05)
        raise RuntimeError("boom start")

    monkeypatch.setattr(_uvicorn.Server, "serve", _slow_fail_serve)
    start_res = await asyncio.gather(proxy.start(), proxy.start(), return_exceptions=True)
    assert all(isinstance(r, RuntimeError) for r in start_res)


async def test_proxy_no_auth_strips_authorization_and_rejects_contradictory_config() -> None:
    for bad_token in (None, "", "   "):
        with pytest.raises(ValueError, match="non-empty Bearer token"):
            build_inference_proxy_app("http://upstream.local", bad_token, allow_no_auth=False)
        with pytest.raises(ValueError, match="non-empty Bearer token"):
            InferenceProxy("http://upstream.local", bad_token, allow_no_auth=False)

    with pytest.raises(ValueError, match="allow_no_auth"):
        build_inference_proxy_app("http://upstream.local", "secret", allow_no_auth=True)
    with pytest.raises(ValueError, match="allow_no_auth"):
        InferenceProxy("http://upstream.local", "secret", allow_no_auth=True)

    captured_auth: list[list[bytes]] = []

    def upstream(req: httpx.Request) -> httpx.Response:
        captured_auth.append([v for k, v in req.headers.raw if k.lower() == b"authorization"])
        return httpx.Response(200, json={"ok": True})

    app = build_inference_proxy_app(
        "http://upstream.local",
        None,
        allow_no_auth=True,
        upstream_transport=httpx.MockTransport(upstream),
    )
    try:
        # Missing Authorization succeeds (no 401).
        st_none, _, _ = await call_asgi(app, method="GET", path="/v1/models", headers=[])
        # Duplicate Authorization succeeds (no 400) and is stripped upstream.
        st_dup, _, _ = await call_asgi(
            app,
            method="GET",
            path="/v1/models",
            headers=[
                (b"authorization", b"Bearer EMPTY"),
                (b"authorization", b"Bearer stray"),
            ],
        )
        assert st_none == 200 and st_dup == 200
        assert captured_auth == [[], []]
    finally:
        await app._cw_close()  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("127.0.0.1", "127.0.0.1"),
        ("127.0.0.2", "127.0.0.2"),
        ("::1", "::1"),
        ("[::1]", "::1"),
        ("localhost", "localhost"),
        ("LOCALHOST", "localhost"),
        ("  localhost  ", "localhost"),
        ("10.0.0.5", "10.0.0.5"),
        ("172.16.0.1", "172.16.0.1"),
        ("172.31.255.254", "172.31.255.254"),
        ("192.168.1.42", "192.168.1.42"),
        ("100.64.0.1", "100.64.0.1"),
        ("100.127.255.254", "100.127.255.254"),
        ("fd7a:115c:a1e0::1", "fd7a:115c:a1e0::1"),
        ("[fd7a:115c:a1e0::1]", "fd7a:115c:a1e0::1"),
        ("fc00::1", "fc00::1"),
        ("::ffff:127.0.0.1", "::ffff:127.0.0.1"),
        ("::ffff:100.64.0.1", "::ffff:100.64.0.1"),
        ("::ffff:192.168.1.10", "::ffff:192.168.1.10"),
    ],
)
def test_proxy_no_auth_bind_guard_allows_private_mesh_hosts(host: str, expected: str) -> None:
    assert validate_private_bind_host(host) == expected
    proxy = InferenceProxy("http://127.0.0.1:8000", allow_no_auth=True, host=host)
    assert proxy.host == expected


@pytest.mark.parametrize(
    "bad_host",
    [
        "",
        "   ",
        "0.0.0.0",
        "::",
        "::ffff:0.0.0.0",
        "8.8.8.8",
        "::ffff:8.8.8.8",
        "100.63.255.255",
        "100.128.0.0",
        "172.15.255.255",
        "172.32.0.0",
        "2001:db8::1",
        "fe80::1",
        "example.com",
        "myhost.local",
    ],
)
def test_proxy_no_auth_bind_guard_rejects_public_and_wildcard_hosts(
    bad_host: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(ValueError):
        validate_private_bind_host(bad_host)
    with pytest.raises(ValueError):
        InferenceProxy("http://127.0.0.1:8000", allow_no_auth=True, host=bad_host)
    assert proxy_mod._main(["--no-auth", "--host", bad_host]) == 2
    assert "error:" in capsys.readouterr().err


def test_proxy_cli_default_token_env_and_no_auth_uvicorn_args(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import uvicorn as _uvicorn

    calls: list[tuple[str, int]] = []
    monkeypatch.setattr(_uvicorn, "run", lambda _app, host, port, **_kw: calls.append((host, port)))
    monkeypatch.delenv("CW_PROXY_TOKEN", raising=False)
    assert proxy_mod._main(["--host", "127.0.0.1", "--port", "8080"]) == 2
    assert "CW_PROXY_TOKEN" in capsys.readouterr().err

    monkeypatch.setenv("CW_PROXY_TOKEN", "tok-123")
    assert proxy_mod._main(["--host", "[::1]", "--port", "8081"]) == 0
    assert proxy_mod._main(["--no-auth", "--host", "100.64.0.10", "--port", "8082"]) == 0
    assert calls == [("::1", 8081), ("100.64.0.10", 8082)]


async def test_proxy_non_sse_chunked_streaming() -> None:
    async def _multi() -> AsyncIterator[bytes]:
        for c in (b"", b"alpha-", b"", b"beta"):
            yield c

    async def _empty() -> AsyncIterator[bytes]:
        yield b""

    async def _pre_err() -> AsyncIterator[bytes]:
        raise httpx.ReadError("boom before headers")
        yield b""  # pragma: no cover

    async def _mid_err() -> AsyncIterator[bytes]:
        yield b"partial"
        raise httpx.ReadError("boom mid-stream")

    routes = {
        "/v1/multi": (_multi, {"content-type": "text/plain", "content-length": "999"}),
        "/v1/empty": (_empty, {"content-type": "text/plain"}),
        "/v1/pre-err": (_pre_err, {"content-type": "text/plain"}),
        "/v1/mid-err": (_mid_err, {"content-type": "text/plain"}),
    }

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.path in routes:
            fn, hdrs = routes[req.url.path]
            return httpx.Response(200, stream=_FnStream(fn), headers=hdrs)
        return httpx.Response(404)

    async with _open_app(_handler, token="tok") as app:
        events: list[dict[str, Any]] = []
        await call_asgi(app, method="GET", path="/v1/multi", headers=_auth("tok"), receive=_once_recv(), send=_collect(events))
        assert events[0]["status"] == 200 and b"content-length" not in {k for k, _ in events[0]["headers"]}
        assert [(e["body"], e["more_body"]) for e in events[1:]] == [(b"alpha-", True), (b"beta", True), (b"", False)]
        empty_events: list[dict[str, Any]] = []
        await call_asgi(app, method="GET", path="/v1/empty", headers=_auth("tok"), receive=_once_recv(), send=_collect(empty_events))
        assert empty_events[0]["status"] == 200 and b"content-length" not in {k for k, _ in empty_events[0]["headers"]}
        assert [(e["body"], e["more_body"]) for e in empty_events[1:]] == [(b"", False)]
        st_err, _, body_err = await call_asgi(app, method="GET", path="/v1/pre-err", headers=_auth("tok"))
        assert st_err == 502 and b"upstream error" in body_err
        mid_events: list[dict[str, Any]] = []
        with pytest.raises(httpx.ReadError, match="boom mid-stream"):
            await call_asgi(app, method="GET", path="/v1/mid-err", headers=_auth("tok"), receive=_once_recv(), send=_collect(mid_events))
        assert mid_events[0]["status"] == 200 and not any(e["type"] == "http.response.body" and e.get("more_body") is False for e in mid_events)
