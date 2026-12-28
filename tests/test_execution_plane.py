"""100% offline unit + integration tests for Phase 2A Execution Plane (Ticket 06)."""

from __future__ import annotations

import ast
import asyncio
import gzip
import inspect
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from colab_worker.core.client import (
    DEFAULT_GZIP_COMPRESSLEVEL,
    DEFAULT_GZIP_MIN_BYTES,
    ClientConfig,
    ClientTimeoutError,
    InferenceClient,
    PresetSpec,
    ProfileRegistry,
)
from colab_worker.core.tools import (
    ALL_PERMISSION_MODES,
    ProcessTracker,
    ToolRegistry,
    register_builtin_tools,
)
from colab_worker.core.worker import (
    AdaptiveConcurrencyController,
    ConcurrencyPolicy,
    RuntimeHooks,
    WorkerExecutionError,
    WorkerPolicy,
    get_concurrency_controller,
    load_workspace_instructions,
    reset_concurrency_controllers,
    run_worker,
    sanitize_messages_for_resume,
)
from colab_worker.interfaces import cli
from colab_worker.mechanisms import (
    JobContext,
    JobRuntime,
    MechanismOutcome,
    MechanismSpec,
    dispatch_many,
    is_pid_alive,
    run_workflow,
)
from colab_worker.ops import (
    CallbackRemoteTransport,
    RemoteAuthProxy,
    RemoteJobRunner,
    build_remote_auth_proxy_app,
    extract_archive_safely,
    pack_workspace_snapshot,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _init_git_repo(repo_dir: Path) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.email", "test@local"], cwd=repo_dir, check=True)
    (repo_dir / "app.txt").write_text("alpha\nbeta\n", encoding="utf-8", newline="\n")
    subprocess.run(["git", "add", "."], cwd=repo_dir, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo_dir, check=True)
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo_dir, check=True, capture_output=True, text=True
    ).stdout.strip()
    return sha


def _make_reg() -> ProfileRegistry:
    reg = ProfileRegistry(auto_discover=False)
    reg.register_preset(
        PresetSpec(name="p-test", thinking_token_budget=1024, max_tokens=2048)
    )
    return reg


def _models_resp() -> httpx.Response:
    return httpx.Response(
        200, json={"object": "list", "data": [{"id": "mock", "max_model_len": 131072}]}
    )


def _chat_resp(
    content: str = "ok",
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
    reasoning_tokens: int = 1,
) -> httpx.Response:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    return httpx.Response(
        200,
        json={
            "id": "c",
            "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if tool_calls else "stop"}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
            },
        },
        headers={"content-type": "application/json"},
    )


def _tc(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def _prom(kv: float = 0.2, waiting: int = 0) -> str:
    return (
        f'vllm:kv_cache_usage_perc{{engine="0"}} {kv}\n'
        f'vllm:num_requests_waiting{{engine="0"}} {waiting}\n'
    )


# ---------------------------------------------------------------------------
# 1. Layering boundary & 2-tier PermissionMode
# ---------------------------------------------------------------------------


def test_unidirectional_import_boundaries_and_two_tier_permission_mode() -> None:
    assert ALL_PERMISSION_MODES == frozenset({"read_only", "coding"})
    with pytest.raises(ValueError, match="verify"):
        ToolRegistry(permission_mode="verify")  # type: ignore[arg-type]

    ops_dir = REPO_ROOT / "src" / "colab_worker" / "ops"
    for py_file in ops_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("colab_worker.core"), py_file
                assert not node.module.startswith("colab_worker.mechanisms"), py_file
                assert not node.module.startswith("colab_worker.interfaces"), py_file
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("colab_worker.core"), py_file
                    assert not alias.name.startswith("colab_worker.mechanisms"), py_file
                    assert not alias.name.startswith("colab_worker.interfaces"), py_file

    core_dir = REPO_ROOT / "src" / "colab_worker" / "core"
    for py_file in core_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("colab_worker.mechanisms"), py_file
                assert not node.module.startswith("colab_worker.interfaces"), py_file
                assert not node.module.startswith("colab_worker.ops"), py_file
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("colab_worker.mechanisms"), py_file
                    assert not alias.name.startswith("colab_worker.interfaces"), py_file
                    assert not alias.name.startswith("colab_worker.ops"), py_file


# ---------------------------------------------------------------------------
# 2. core/client.py: gzip compress_requests & SSE last_data_at keepalive fix
# ---------------------------------------------------------------------------


def test_client_compress_requests_threshold_and_skip_get() -> None:
    seen: list[tuple[str, str, str | None, bytes]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append((req.method, req.url.path, req.headers.get("content-encoding"), req.content))
        if req.url.path.endswith("/models"):
            return _models_resp()
        return _chat_resp("ok")

    async def _run() -> None:
        assert DEFAULT_GZIP_COMPRESSLEVEL == 1
        assert DEFAULT_GZIP_MIN_BYTES == 4096
        async with InferenceClient(
            ClientConfig(base_url="http://mock/v1", stream=False, compress_requests=True),
            registry=_make_reg(),
            transport=httpx.MockTransport(handler),
        ) as client:
            await client.chat([{"role": "user", "content": "short"}], preset="p-test")
            await client.chat([{"role": "user", "content": "X" * 8000}], preset="p-test")

        async with InferenceClient(
            ClientConfig(base_url="http://mock/v1", stream=False, compress_requests=False),
            registry=_make_reg(),
            transport=httpx.MockTransport(handler),
        ) as client_off:
            await client_off.chat([{"role": "user", "content": "X" * 8000}], preset="p-test")

    asyncio.run(_run())
    # GET /models never compressed.
    assert seen[0][0] == "GET" and seen[0][2] is None
    # Short JSON <= 4096 not compressed.
    assert seen[1][1].endswith("/chat/completions") and seen[1][2] is None
    # Large JSON > 4096 compressed with gzip level 1.
    assert seen[2][2] == "gzip"
    decoded = json.loads(gzip.decompress(seen[2][3]).decode("utf-8"))
    assert decoded["messages"][0]["content"] == "X" * 8000
    # compress_requests=False leaves large JSON uncompressed.
    assert seen[4][2] is None


def test_client_sse_keepalive_comments_do_not_reset_data_timeout() -> None:
    class KeepaliveOnlyStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            for _ in range(20):
                yield b": keepalive\n\n"
                await asyncio.sleep(0.03)

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/models"):
            return _models_resp()
        return httpx.Response(
            200,
            stream=KeepaliveOnlyStream(),
            headers={"content-type": "text/event-stream"},
        )

    async def _run() -> None:
        async with InferenceClient(
            ClientConfig(
                base_url="http://mock/v1",
                stream=True,
                first_token_timeout_s=0.12,
                stream_idle_timeout_s=0.12,
                transport_max_retries=0,
            ),
            registry=_make_reg(),
            transport=httpx.MockTransport(handler),
        ) as client:
            with pytest.raises(ClientTimeoutError) as exc_info:
                await client.chat([{"role": "user", "content": "wait"}], preset="p-test")
            assert exc_info.value.stage == "first_token"

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 3. AdaptiveConcurrencyController: Bearer, persistent client, transient retry, singleton update
# ---------------------------------------------------------------------------


def test_concurrency_controller_bearer_transient_retry_and_singleton_update() -> None:
    reset_concurrency_controllers()
    assert ConcurrencyPolicy().metrics_timeout_s == pytest.approx(5.0)

    seen_auth: list[str | None] = []
    mode = {"state": "transient_err"}
    now = 0.0

    def handler(req: httpx.Request) -> httpx.Response:
        seen_auth.append(req.headers.get("authorization"))
        if mode["state"] == "transient_err":
            return httpx.Response(502, text="bad gateway")
        if mode["state"] == "ok":
            return httpx.Response(200, text=_prom(0.25, 0))
        return httpx.Response(404)

    async def _run() -> None:
        nonlocal now
        ctrl = AdaptiveConcurrencyController(
            "http://127.0.0.1:8777/v1",
            ConcurrencyPolicy(refresh_interval_s=1.0, min_concurrency=0),
            api_key="tok-secret",
            transport=httpx.MockTransport(handler),
            clock_fn=lambda: now,
        )
        # First probe hits transient 502 -> must NOT permanently disable metrics!
        await ctrl._maybe_refresh_metrics()
        assert ctrl.metrics_available is None
        assert seen_auth == ["Bearer tok-secret"]

        # Advance past cooldown and succeed -> recovers to metrics_available=True!
        mode["state"] = "ok"
        now += 6.0
        await ctrl._maybe_refresh_metrics()
        assert ctrl.metrics_available is True
        assert ctrl.last_snapshot is not None and ctrl.last_snapshot.kv_cache_usage == pytest.approx(0.25)

        # Permanent 404 transitions to metrics_available=False.
        mode["state"] = "404"
        now += 2.0
        await ctrl._maybe_refresh_metrics()
        assert ctrl.metrics_available is False
        await ctrl.aclose()

    asyncio.run(_run())

    # Singleton updates policy and api_key when explicitly passed later.
    reset_concurrency_controllers()
    c1 = get_concurrency_controller("http://127.0.0.1:8778/v1")
    assert c1.policy.kv_pause_threshold == pytest.approx(0.80)
    custom_pol = ConcurrencyPolicy(kv_pause_threshold=0.88, kv_resume_threshold=0.82, waiting_kv_gate=0.75, max_admit_per_window=4)
    c2 = get_concurrency_controller("http://127.0.0.1:8778/v1", policy=custom_pol, api_key="k2")
    assert c2 is c1
    assert c2.policy.kv_pause_threshold == pytest.approx(0.88)
    assert c2.policy.max_admit_per_window == 4
    assert c2._api_key == "k2"
    reset_concurrency_controllers()


# ---------------------------------------------------------------------------
# 4. ops/tunnel.py: pure ASGI RemoteAuthProxy + live uvicorn + non-cancelling SSE keepalive
# ---------------------------------------------------------------------------


def test_remote_auth_proxy_asgi_and_live_uvicorn_keepalive() -> None:
    received_bodies: list[tuple[str, str, bytes]] = []

    class DelayedSSEStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            await asyncio.sleep(0.16)
            yield b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
            yield b"data: [DONE]\n\n"

    def upstream(req: httpx.Request) -> httpx.Response:
        received_bodies.append((req.method, req.url.path, req.content))
        if req.url.path == "/metrics":
            return httpx.Response(200, text=_prom(0.3, 0))
        if req.url.path == "/v1/chat/completions":
            payload = json.loads(req.content.decode("utf-8"))
            if payload.get("stream"):
                return httpx.Response(
                    200,
                    stream=DelayedSSEStream(),
                    headers={"content-type": "text/event-stream"},
                )
            return _chat_resp("echo-ok")
        return httpx.Response(404)

    async def _run() -> None:
        app = build_remote_auth_proxy_app(
            "http://upstream.local",
            "proxy-token-123",
            keepalive_interval_s=0.05,
            upstream_transport=httpx.MockTransport(upstream),
        )
        # Test via httpx.ASGITransport (zero TCP overhead).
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

        # Live embedded uvicorn Server on ephemeral port=0 with non-cancelling SSE keepalive.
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

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 5. read_jail/write_jail split, edit_file(replace_all), ProcessTracker
# ---------------------------------------------------------------------------


def test_read_write_jail_split_edit_replace_all_and_process_tracker(tmp_path: Path) -> None:
    ws = tmp_path / "workspace"
    ref = tmp_path / "reference"
    ws.mkdir()
    ref.mkdir()
    (ws / "a.txt").write_text("foo 1\nfoo 2\n", encoding="utf-8", newline="\n")
    (ref / "doc.txt").write_text("reference data\n", encoding="utf-8", newline="\n")

    reg = ToolRegistry(permission_mode="coding")
    register_builtin_tools(reg, [ws, ref])

    # Extra reference root is readable...
    r_read = asyncio.run(reg.call("read_file", {"path": "doc.txt"}))
    assert not r_read.is_error and "reference data" in r_read.output

    # ...but NEVER writable via edit_file or write_file!
    r_edit_ref = asyncio.run(
        reg.call("edit_file", {"path": str(ref / "doc.txt"), "target": "data", "replacement": "hacked"})
    )
    assert r_edit_ref.is_error and "outside allowed roots" in r_edit_ref.output.lower()
    r_write_ref = asyncio.run(
        reg.call("write_file", {"path": str(ref / "new.txt"), "content": "nope"})
    )
    assert r_write_ref.is_error and "outside allowed roots" in r_write_ref.output.lower()
    assert (ref / "doc.txt").read_text(encoding="utf-8") == "reference data\n"

    # edit_file replace_all=False fails on duplicate, replace_all=True updates all.
    r_dup = asyncio.run(reg.call("edit_file", {"path": "a.txt", "target": "foo", "replacement": "bar"}))
    assert r_dup.is_error and "replace_all" in r_dup.output
    r_all = asyncio.run(
        reg.call("edit_file", {"path": "a.txt", "target": "foo", "replacement": "bar", "replace_all": True})
    )
    assert not r_all.is_error and "2 replacements" in r_all.output
    assert (ws / "a.txt").read_text(encoding="utf-8") == "bar 1\nbar 2\n"

    # ProcessTracker kills active subprocess promptly on kill_all().
    tracker = ProcessTracker()
    reg_t = ToolRegistry(permission_mode="coding")
    register_builtin_tools(reg_t, [ws], process_tracker=tracker)

    async def _run_cancel() -> float:
        started = time.monotonic()
        task = asyncio.create_task(
            reg_t.call("bash", {"command": f'"{sys.executable}" -c "import time; time.sleep(30)"', "timeout_s": 30})
        )
        while tracker.active_count == 0 and (time.monotonic() - started) < 2.0:
            await asyncio.sleep(0.02)
        tracker.kill_all()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return time.monotonic() - started

    elapsed = asyncio.run(_run_cancel())
    assert elapsed < 5.0
    assert tracker.active_count == 0


# ---------------------------------------------------------------------------
# 6. Project instructions auto-load, sanitize_messages_for_resume, finish closure, frozen prefix
# ---------------------------------------------------------------------------


def test_instructions_sanitize_finish_closure_and_frozen_resume_prefix(tmp_path: Path) -> None:
    ws = tmp_path / "repo"
    ws.mkdir()
    (ws / "AGENTS.md").write_text("RULE_A " + ("x" * 40000), encoding="utf-8", newline="\n")
    (ws / "CLAUDE.md").write_text("RULE_CLAUDE", encoding="utf-8", newline="\n")
    (ws / "GEMINI.md").write_text("RULE_GEMINI", encoding="utf-8", newline="\n")

    loaded = load_workspace_instructions(ws)
    assert "AGENTS.md" in loaded and "CLAUDE.md" in loaded and "GEMINI.md" in loaded
    assert loaded.index("AGENTS.md") < loaded.index("CLAUDE.md") < loaded.index("GEMINI.md")
    assert "truncated at 32768 bytes" in loaded

    # sanitize_messages_for_resume closes ALL missing tool_call_ids.
    dirty = [
        {"role": "system", "content": "sys"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_tc("id1", "read_file", {}), _tc("id2", "grep", {}), _tc("id3", "glob", {})],
        },
        {"role": "tool", "tool_call_id": "id1", "content": "ok1"},
        {"role": "user", "content": "continue"},
    ]
    cleaned = sanitize_messages_for_resume(dirty)
    tool_ids = [m["tool_call_id"] for m in cleaned if m.get("role") == "tool"]
    assert tool_ids == ["id1", "id2", "id3"]

    # run_worker: validated finish closes finish + trailing calls; resume freezes prefix byte-for-byte.
    seen_reqs: list[dict[str, Any]] = []
    traj_path = tmp_path / "t.jsonl"
    hook_events: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/models"):
            return _models_resp()
        if req.url.path.endswith("/metrics"):
            return httpx.Response(404)
        payload = json.loads(req.content.decode("utf-8"))
        seen_reqs.append(payload)
        if len(seen_reqs) == 1:
            return _chat_resp(
                "",
                tool_calls=[
                    _tc("f1", "finish", {"result": {"ok": True}}),
                    _tc("t_after", "read_file", {"path": "AGENTS.md"}),
                ],
            )
        return _chat_resp("follow-up-ok")

    async def _run() -> None:
        from colab_worker.core.trajectory import TrajectoryWriter

        ctrl = AdaptiveConcurrencyController("http://127.0.0.1:8781/v1", transport=httpx.MockTransport(handler))
        async with InferenceClient(
            ClientConfig(base_url="http://127.0.0.1:8781/v1", stream=False),
            registry=_make_reg(),
            transport=httpx.MockTransport(handler),
        ) as client:
            with TrajectoryWriter(traj_path) as writer:
                r1 = await run_worker(
                    "http://127.0.0.1:8781/v1",
                    ws,
                    "p-test",
                    "initial",
                    json_schema={"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]},
                    client=client,
                    controller=ctrl,
                    trajectory_writer=writer,
                    hooks=RuntimeHooks(on_event=hook_events.append, load_project_instructions=True),
                )
            assert any("RULE_A" in seen_reqs[0]["messages"][0]["content"] for _ in [0])
            msg_ids = [m.get("tool_call_id") for m in r1.messages if m.get("role") == "tool"]
            assert msg_ids == ["f1", "t_after"]
            # Modify AGENTS.md before resume -> prefix MUST remain frozen!
            (ws / "AGENTS.md").write_text("MUTATED_RULE", encoding="utf-8", newline="\n")
            r2 = await run_worker(
                "http://127.0.0.1:8781/v1",
                ws,
                "p-test",
                "follow-up",
                client=client,
                controller=ctrl,
                hooks=RuntimeHooks(load_project_instructions=True),
                initial_messages=r1.messages,
            )
            assert r2.text == "follow-up-ok"
            assert seen_reqs[1]["messages"][0]["content"] == seen_reqs[0]["messages"][0]["content"]
            assert "MUTATED_RULE" not in seen_reqs[1]["messages"][0]["content"]

    asyncio.run(_run())
    # Trajectory JSONL must NEVER contain 'messages' snapshots!
    for line in traj_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            assert "messages" not in json.loads(line)
    # on_event DID receive messages snapshot.
    assert any("messages" in ev for ev in hook_events)


# ---------------------------------------------------------------------------
# 7. JobRuntime: 1+2 surface, 6+3 submit sig, custom plugin, 4-file flat layout,
#    worktree base_commit dirty/clean/self-commit, cumulative resume, dead PID interrupted
# ---------------------------------------------------------------------------


def test_job_runtime_surface_worktree_self_commit_resume_and_dead_pid(tmp_path: Path) -> None:
    # 6 core + 3 optional params ONLY on JobRuntime.submit.
    sig = inspect.signature(JobRuntime.submit)
    assert list(sig.parameters) == [
        "self",
        "prompt",
        "preset",
        "target_root",
        "permission_mode",
        "workspace",
        "run_root",
        "plane",
        "role",
        "allowed_roots",
    ]

    # Current PID is alive, invalid/huge PID is dead.
    assert is_pid_alive(os.getpid()) is True
    assert is_pid_alive(-1) is False
    assert is_pid_alive(99999999) is False

    repo = tmp_path / "repo"
    base_sha = _init_git_repo(repo)
    run_root = tmp_path / "runs"
    step = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/models"):
            return _models_resp()
        if req.url.path.endswith("/metrics"):
            return httpx.Response(404)
        step["n"] += 1
        if step["n"] == 1:
            return _chat_resp("first done", prompt_tokens=100, completion_tokens=20, reasoning_tokens=5)
        if step["n"] == 2:
            return _chat_resp("second done", prompt_tokens=150, completion_tokens=25, reasoning_tokens=7)
        if step["n"] == 3:
            return _chat_resp(
                "",
                tool_calls=[
                    _tc("w1", "write_file", {"path": "added.txt", "content": "new file\n"}),
                    _tc(
                        "b1",
                        "bash",
                        {"command": 'git add added.txt && git commit -q -m "subagent commit"'},
                    ),
                ],
                prompt_tokens=200,
                completion_tokens=30,
                reasoning_tokens=10,
            )
        return _chat_resp("committed", prompt_tokens=50, completion_tokens=5, reasoning_tokens=2)

    async def _run() -> None:
        ctrl = AdaptiveConcurrencyController("http://127.0.0.1:8782/v1", transport=httpx.MockTransport(handler))
        async with InferenceClient(
            ClientConfig(base_url="http://127.0.0.1:8782/v1", stream=False),
            registry=_make_reg(),
            transport=httpx.MockTransport(handler),
        ) as client:
            rt = JobRuntime(
                base_url="http://127.0.0.1:8782/v1",
                client=client,
                controller=ctrl,
                default_run_root_path=run_root,
                shell_mode="bash" if os.name == "nt" else "auto",
            )

            # Custom pluggable dummy mechanism (OCP check).
            async def dummy_runner(ctx: JobContext) -> MechanismOutcome:
                return MechanismOutcome(status="ok", result={"echo": ctx.payload["x"]}, text="dummy")

            rt.register_mechanism(MechanismSpec(name="dummy", resumable=False, runner=dummy_runner))
            dh = await rt.start("dummy", payload={"x": 7}, preset="p-test", target_root=repo)
            dres = await rt.wait(dh.job_id)
            assert dres["result"] == {"echo": 7}
            with pytest.raises(ValueError, match="not resumable"):
                await rt.resume(dh.job_id, "nope")

            # Clean read_only worktree auto-removes worktree/ and recreates on resume; cumulative counts!
            h_clean = await rt.submit("q1", "p-test", repo, "read_only", "worktree", run_root)
            r_clean = await rt.wait(h_clean.job_id, run_root=run_root)
            assert r_clean["status"] == "ok"
            assert not (h_clean.run_dir / "worktree").exists()
            assert {p.name for p in h_clean.run_dir.iterdir()} == {
                "meta.json",
                "trajectory.jsonl",
                "messages.json",
                "result.json",
            }
            m1 = rt.status(h_clean.job_id, run_root=run_root)
            assert m1["current_turn"] == 1 and m1["resume_count"] == 0 and m1["tokens"]["prompt_tokens"] == 100

            await rt.resume(h_clean.job_id, "q2", run_root=run_root)
            await rt.wait(h_clean.job_id, run_root=run_root)
            m2 = rt.status(h_clean.job_id, run_root=run_root)
            assert m2["current_turn"] == 2
            assert m2["resume_count"] == 1
            assert m2["tokens"]["prompt_tokens"] == 250
            assert not (h_clean.run_dir / "worktree").exists()

            # Coding worktree where subagent runs git commit -> MUST detect dirty vs base_commit & preserve!
            h_wt = await rt.submit("commit a file", "p-test", repo, "coding", "worktree", run_root)
            r_wt = await rt.wait(h_wt.job_id, run_root=run_root)
            assert r_wt["status"] == "ok"
            assert (h_wt.run_dir / "worktree").exists()
            assert r_wt["patch_path"] == "artifacts/worktree.patch"
            assert "added.txt" in r_wt["changed_files"]
            patch_text = (h_wt.run_dir / "artifacts" / "worktree.patch").read_text(encoding="utf-8")
            assert "new file" in patch_text
            # Original repo stays completely untouched at base_sha!
            cur_repo_sha = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
            ).stdout.strip()
            assert cur_repo_sha == base_sha
            assert not (repo / "added.txt").exists()

            # Cleanup removes preserved worktree cleanly.
            rt.cleanup(h_wt.job_id, run_root=run_root)
            assert not (h_wt.run_dir / "worktree").exists()

            # Dead local PID transitions running -> interrupted.
            dead_dir = run_root / "deadjob"
            dead_dir.mkdir(parents=True)
            (dead_dir / "meta.json").write_text(
                json.dumps(
                    {
                        "job_id": "deadjob",
                        "mechanism": "subagent",
                        "plane": "local",
                        "state": "running",
                        "pid": 99999999,
                    }
                ),
                encoding="utf-8",
            )
            assert rt.status("deadjob", run_root=run_root)["state"] == "interrupted"

    asyncio.run(_run())
    # No global index.jsonl anywhere!
    assert not (Path(os.environ["COLAB_WORKER_HOME"]) / "index.jsonl").exists()


# ---------------------------------------------------------------------------
# 8. ops/remote_jobs.py: snapshot exclusions, symlink containment, tar-slip, Plan A resume
# ---------------------------------------------------------------------------


def test_remote_jobs_snapshot_tar_slip_and_plan_a_resume(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    _init_git_repo(ws)
    (ws / ".venv").mkdir()
    (ws / ".venv" / "junk.py").write_text("x", encoding="utf-8")
    (ws / ".scratch").mkdir()
    (ws / ".scratch" / "note.md").write_text("x", encoding="utf-8")
    (ws / "node_modules").mkdir()
    (ws / "node_modules" / "pkg.js").write_text("x", encoding="utf-8")

    # Pack archive & confirm force-excludes and zero default cap.
    snap = tmp_path / "snap.tar.gz"
    manifest = pack_workspace_snapshot(ws, snap, max_snapshot_bytes=None)
    assert manifest["file_count"] == 1
    with tarfile.open(snap, "r:gz") as tf:
        assert tf.getnames() == ["app.txt"]

    # Optional caller fuse rejects oversized archive.
    with pytest.raises(ValueError, match="max_snapshot_bytes"):
        pack_workspace_snapshot(ws, tmp_path / "too_big.tar.gz", max_snapshot_bytes=1)

    # Tar-slip archive is rejected cleanly.
    evil = tmp_path / "evil.tar.gz"
    with tarfile.open(evil, "w:gz") as tf:
        import io

        data = b"pwn"
        ti = tarfile.TarInfo(name="../escape.txt")
        ti.size = len(data)
        tf.addfile(ti, io.BytesIO(data))
    with pytest.raises(ValueError, match="traversal|Unsafe"):
        extract_archive_safely(evil, tmp_path / "out")

    # Simulated RemoteTransport verifying launch, PID-file cancel, and Plan A resume.
    commands: list[str] = []
    uploads: list[str] = []
    remote_alive = {"dir": False}
    refreshed = {"count": 0}

    def exec_fn(cmd: str) -> tuple[int, str, str]:
        commands.append(cmd)
        if "test -d" in cmd:
            return 0, ("EXISTS\n" if remote_alive["dir"] else "MISSING\n"), ""
        if cmd.startswith("cat ") and cmd.endswith("job.pid"):
            return 0, "4242\n", ""
        return 0, "", ""

    def upload_fn(_local: Path, remote_path: str) -> None:
        uploads.append(remote_path)

    def download_fn(_remote: str, local_path: Path) -> None:
        local_path.write_bytes(snap.read_bytes())

    now = [0.0]

    async def _run_remote() -> None:
        transport = CallbackRemoteTransport(exec_fn=exec_fn, upload_fn=upload_fn, download_fn=download_fn)
        runner = RemoteJobRunner(
            transport,
            remote_run_root="/tmp/cw_remote",
            token_refresh_interval_s=2400.0,
            refresh_token_fn=lambda: refreshed.__setitem__("count", refreshed["count"] + 1),
            clock_fn=lambda: now[0],
        )
        # Verify token refresh fires only after 2400s.
        assert await runner.maybe_refresh_token() is False
        now[0] = 2401.0
        assert await runner.maybe_refresh_token() is True and refreshed["count"] == 1

        jdir = await runner.launch_job(
            job_id="rj1",
            job_spec={"job_id": "rj1", "prompt": "with 'quotes' & 中文"},
            target_root=ws,
            upload_snapshot=True,
        )
        assert jdir == "/tmp/cw_remote/rj1"
        assert any(u.endswith("/job_spec.json") for u in uploads)
        assert any(u.endswith("/remote_entry.py") for u in uploads)
        assert any(u.endswith("/snapshot.tar.gz") for u in uploads)
        # Quote-free nohup command (zero business prompt on shell line!).
        nohup_cmd = [c for c in commands if "nohup " in c][0]
        assert "中文" not in nohup_cmd and "quotes" not in nohup_cmd

        # Cancel uses PID file, never pkill -f.
        assert await runner.cancel_job("rj1") is True
        assert any("kill -TERM -4242" in c for c in commands)
        assert not any("pkill" in c for c in commands)

        # Plan A resume: lost dirty coding patch -> fail-fast!
        local_job = tmp_path / "local_rj1"
        (local_job / "artifacts").mkdir(parents=True)
        (local_job / "messages.json").write_text("[]", encoding="utf-8")
        (local_job / "artifacts" / "remote.patch").write_text("diff", encoding="utf-8")
        with pytest.raises(RuntimeError, match="dirty patch"):
            await runner.prepare_resume(
                job_id="rj1",
                job_spec={"job_id": "rj1"},
                target_root=ws,
                local_job_dir=local_job,
                permission_mode="coding",
            )

        # Lost read_only -> re-packs snapshot cleanly.
        uploads.clear()
        await runner.prepare_resume(
            job_id="rj1",
            job_spec={"job_id": "rj1"},
            target_root=ws,
            local_job_dir=local_job,
            permission_mode="read_only",
        )
        assert any(u.endswith("/snapshot.tar.gz") for u in uploads)

        # Alive remote dir -> skips snapshot upload, uploads messages.json only.
        remote_alive["dir"] = True
        uploads.clear()
        await runner.prepare_resume(
            job_id="rj1",
            job_spec={"job_id": "rj1"},
            target_root=ws,
            local_job_dir=local_job,
            permission_mode="coding",
        )
        assert not any(u.endswith("/snapshot.tar.gz") for u in uploads)
        assert any(u.endswith("/messages.json") for u in uploads)

    asyncio.run(_run_remote())


# ---------------------------------------------------------------------------
# 9. CLI: --no-persist rejects worktree, persistent cw jobs list/status/result/cleanup
# ---------------------------------------------------------------------------


def test_cli_no_persist_rejects_worktree_and_jobs_lifecycle(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = cli.main(
        [
            "run",
            "--base-url",
            "http://127.0.0.1:8000/v1",
            "--target-root",
            str(tmp_path),
            "--preset",
            "qwen4-low",
            "--prompt",
            "hi",
            "--workspace",
            "worktree",
            "--no-persist",
        ]
    )
    assert rc == 2
    assert "cannot be combined" in capsys.readouterr().err

    # Seed a completed job dir and verify cw jobs list / status / result / cleanup.
    run_root = tmp_path / "runs"
    jdir = run_root / "j123"
    jdir.mkdir(parents=True)
    (jdir / "meta.json").write_text(
        json.dumps({"job_id": "j123", "mechanism": "subagent", "state": "ok", "preset": "qwen4-low"}),
        encoding="utf-8",
    )
    (jdir / "result.json").write_text(
        json.dumps({"job_id": "j123", "status": "ok", "result": "hello"}),
        encoding="utf-8",
    )

    assert cli.main(["jobs", "list", "--run-root", str(run_root), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["job_id"] == "j123"
    assert cli.main(["jobs", "status", "j123", "--run-root", str(run_root), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["state"] == "ok"
    assert cli.main(["jobs", "result", "j123", "--run-root", str(run_root), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["result"] == "hello"
    assert cli.main(["jobs", "cleanup", "j123", "--run-root", str(run_root), "--remove-dir", "--json"]) == 0
    assert not jdir.exists()


# ---------------------------------------------------------------------------
# 10. RuntimeHooks pass-through in dispatch_many and workflow
# ---------------------------------------------------------------------------


def test_runtime_hooks_passthrough_dispatch_and_workflow(tmp_path: Path) -> None:
    events: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/models"):
            return _models_resp()
        if req.url.path.endswith("/metrics"):
            return httpx.Response(404)
        return _chat_resp("done")

    async def _run() -> None:
        from colab_worker.mechanisms import TaskSpec

        ctrl = AdaptiveConcurrencyController("http://127.0.0.1:8783/v1", transport=httpx.MockTransport(handler))
        hooks = RuntimeHooks(on_event=events.append, load_project_instructions=False)
        async with InferenceClient(
            ClientConfig(base_url="http://127.0.0.1:8783/v1", stream=False),
            registry=_make_reg(),
            transport=httpx.MockTransport(handler),
        ) as client:
            dr = await dispatch_many(
                "http://127.0.0.1:8783/v1",
                tmp_path,
                [TaskSpec(prompt="t1"), TaskSpec(prompt="t2")],
                default_preset="p-test",
                client=client,
                controller=ctrl,
                hooks=hooks,
            )
            assert len(dr.results) == 2

            wr = await run_workflow(
                base_url="http://127.0.0.1:8783/v1",
                target_root=tmp_path,
                default_preset="p-test",
                script="result = await agent('wf-task')",
                client=client,
                controller=ctrl,
                hooks=hooks,
            )
            assert wr.value == "done"

    asyncio.run(_run())
    assert sum(1 for e in events if e.get("event") == "turn") == 3
