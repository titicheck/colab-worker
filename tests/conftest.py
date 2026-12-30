"""Shared stdlib/httpx pytest fixtures and helpers (zero colab_worker imports)."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable
import inspect
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from typing import Any, Callable, TypeVar

import httpx
import pytest

_T = TypeVar("_T")


def pytest_pyfunc_call(pyfuncitem: pytest.Function) -> bool | None:
    if inspect.iscoroutinefunction(pyfuncitem.obj):
        funcargs = pyfuncitem.funcargs
        testargs = {arg: funcargs[arg] for arg in pyfuncitem._fixtureinfo.argnames}
        asyncio.run(pyfuncitem.obj(**testargs))
        return True
    return None


def run_async(coro: Awaitable[_T]) -> _T:
    """Run a coroutine synchronously on a fresh event loop."""
    return asyncio.run(coro)


async def call_asgi(
    app: Any,
    *,
    method: str = "POST",
    path: str = "/v1/chat/completions",
    raw_path: bytes | None = None,
    query_string: bytes = b"",
    headers: list[tuple[bytes, bytes]] | None = None,
    body: bytes = b"{}",
    events: list[dict[str, Any]] | None = None,
    receive: Callable[[], Awaitable[dict[str, Any]]] | None = None,
    send: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
) -> tuple[int, list[tuple[bytes, bytes]], bytes]:
    """Invoke an ASGI HTTP app using standard scope/receive/send dicts."""
    scope: dict[str, Any] = {
        "type": "http",
        "method": method,
        "path": path,
        "raw_path": raw_path if raw_path is not None else path.encode("ascii"),
        "query_string": query_string,
        "headers": list(headers) if headers is not None else [],
    }
    if receive is None:
        ev_list = (
            list(events)
            if events is not None
            else [{"type": "http.request", "body": body, "more_body": False}]
        )
        idx = 0

        async def _recv() -> dict[str, Any]:
            nonlocal idx
            if idx < len(ev_list):
                ev = ev_list[idx]
                idx += 1
                return ev
            return {"type": "http.disconnect"}

        recv_fn = _recv
    else:
        recv_fn = receive

    status = 0
    resp_headers: list[tuple[bytes, bytes]] = []
    resp_body = bytearray()

    async def _send(msg: dict[str, Any]) -> None:
        nonlocal status, resp_headers
        if msg["type"] == "http.response.start":
            status = int(msg["status"])
            resp_headers = list(msg.get("headers") or [])
        elif msg["type"] == "http.response.body":
            resp_body.extend(msg.get("body") or b"")
        if send is not None:
            await send(msg)

    await app(scope, recv_fn, _send)
    return status, resp_headers, bytes(resp_body)


@pytest.fixture(autouse=True)
def _isolate_colab_worker_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COLAB_WORKER_HOME", str(tmp_path / ".colab-worker-test"))


def write_json(path: Path, data: Any) -> Path:
    """Write JSON data as UTF-8 LF, creating parent directories if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8", newline="\n")
    return path


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read non-empty UTF-8 JSONL lines into dicts."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_tar_gz(
    path: Path,
    entries: list[tuple[str | tarfile.TarInfo, bytes | None]],
) -> Path:
    """Write a gzipped tar archive from (name_or_tarinfo, payload_or_None) tuples."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as tf:
        for entry, data in entries:
            if isinstance(entry, tarfile.TarInfo):
                ti = entry
            else:
                ti = tarfile.TarInfo(name=entry)
                if data is None:
                    ti.type = tarfile.DIRTYPE
            if data is None:
                tf.addfile(ti)
            else:
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
    return path


def run_git(cwd: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    """Run a git command with UTF-8 captured output."""
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=check,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def init_git_repo(
    repo_dir: Path,
    *,
    initial_file: str = "app.txt",
    content: str = "alpha\nbeta\n",
    user_name: str = "Test",
    user_email: str = "test@local",
    commit_message: str = "init",
) -> str:
    repo_dir.mkdir(parents=True, exist_ok=True)
    run_git(repo_dir, "init", "-q")
    run_git(repo_dir, "config", "user.name", user_name)
    run_git(repo_dir, "config", "user.email", user_email)
    file_path = repo_dir / initial_file
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(content, encoding="utf-8", newline="\n")
    run_git(repo_dir, "add", initial_file)
    run_git(repo_dir, "commit", "-q", "-m", commit_message)
    return run_git(repo_dir, "rev-parse", "HEAD").stdout.strip()


def models_resp(max_model_len: int = 131072, model_id: str = "mock-model") -> httpx.Response:
    """Build a mock OpenAI /v1/models JSON response."""
    return httpx.Response(
        200,
        json={"object": "list", "data": [{"id": model_id, "max_model_len": max_model_len}]},
    )


def chat_resp(
    content: str = "ok",
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    reasoning: str = "",
    response_id: str = "cmpl-test",
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
    reasoning_tokens: int = 1,
    finish_reason: str | None = None,
) -> httpx.Response:
    """Build a mock OpenAI /v1/chat/completions JSON response."""
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    if reasoning:
        msg["reasoning"] = reasoning
    resolved_finish = finish_reason if finish_reason is not None else ("tool_calls" if tool_calls else "stop")
    return httpx.Response(
        200,
        json={
            "id": response_id,
            "choices": [{"index": 0, "message": msg, "finish_reason": resolved_finish}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
            },
        },
        headers={"content-type": "application/json"},
    )


def prom_text(kv: float = 0.2, waiting: int = 0, running: int | None = 1) -> str:
    """Build a minimal vLLM Prometheus /metrics payload."""
    labels = 'engine="0",model_name="mock"'
    lines = [
        "# HELP vllm:kv_cache_usage_perc KV-cache usage.",
        "# TYPE vllm:kv_cache_usage_perc gauge",
        f"vllm:kv_cache_usage_perc{{{labels}}} {kv}",
        f"vllm:num_requests_waiting{{{labels}}} {waiting}",
    ]
    if running is not None:
        lines.append(f"vllm:num_requests_running{{{labels}}} {running}")
    return "\n".join(lines) + "\n"


def tool_call(call_id: str, name: str, args: dict[str, Any] | str) -> dict[str, Any]:
    """Build an OpenAI assistant tool_call payload dict."""
    arg_str = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arg_str}}


def scripted_transport(
    chat: Any = None,
    *,
    models: Any = None,
    metrics: Any = None,
    on_request: Callable[[httpx.Request], Any] | None = None,
    recorded: list[dict[str, Any]] | None = None,
) -> httpx.MockTransport:
    """Build an httpx.MockTransport routing /models, /metrics, and /chat/completions."""
    cursors = {"chat": 0, "models": 0, "metrics": 0}

    def _resolve(key: str, spec: Any, req: httpx.Request) -> httpx.Response:
        if isinstance(spec, BaseException):
            raise spec
        if isinstance(spec, (list, tuple)):
            idx = cursors[key]
            cursors[key] += 1
            item = spec[min(idx, len(spec) - 1)] if spec else None
        else:
            item = spec
        if isinstance(item, BaseException):
            raise item
        out = item(req) if callable(item) else item
        if isinstance(out, BaseException):
            raise out
        if isinstance(out, httpx.Response):
            return out
        if isinstance(out, str):
            return httpx.Response(200, text=out)
        if isinstance(out, dict):
            return httpx.Response(200, json=out)
        if key == "models":
            return models_resp()
        if key == "metrics":
            return httpx.Response(200, text=prom_text())
        return chat_resp()

    def _handler(req: httpx.Request) -> httpx.Response:
        if recorded is not None:
            payload: Any = None
            if req.content:
                try:
                    payload = json.loads(req.content.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    payload = req.content.decode("utf-8", errors="replace")
            recorded.append({"method": req.method, "url": str(req.url), "path": req.url.path, "json": payload})
        if on_request is not None:
            override = on_request(req)
            if isinstance(override, httpx.Response):
                return override
        path = req.url.path
        if path.endswith("/models"):
            return _resolve("models", models_resp() if models is None else models, req)
        if path.endswith("/metrics"):
            return _resolve("metrics", prom_text() if metrics is None else metrics, req)
        if path.endswith("/chat/completions"):
            return _resolve("chat", chat_resp() if chat is None else chat, req)
        return httpx.Response(404, json={"error": f"unmocked path: {path}"})

    return httpx.MockTransport(_handler)


def _is_usable_windows_bash(candidate: str | None) -> str | None:
    if not candidate:
        return None
    norm = candidate.lower().replace("/", "\\")
    if norm.endswith("\\system32\\bash.exe") or "\\windowsapps\\bash.exe" in norm:
        return None
    return candidate if Path(candidate).is_file() else None


def require_bash() -> str:
    """Locate a non-WSL bash binary (Git Bash on Windows, PATH bash on POSIX)."""
    if os.name == "nt":
        found = _is_usable_windows_bash(shutil.which("bash"))
        if found:
            return found
        git_bin = shutil.which("git")
        if git_bin:
            git_path = Path(git_bin).resolve()
            for ancestor in git_path.parents[:3]:
                for rel in (("bin", "bash.exe"), ("usr", "bin", "bash.exe")):
                    cand = _is_usable_windows_bash(str(ancestor.joinpath(*rel)))
                    if cand:
                        return cand
        for env_key in ("ProgramFiles", "ProgramFiles(x86)", "LocalAppData"):
            base = os.environ.get(env_key)
            if not base:
                continue
            for prefix in (Path(base) / "Git", Path(base) / "Programs" / "Git"):
                for rel in (("bin", "bash.exe"), ("usr", "bin", "bash.exe")):
                    cand = _is_usable_windows_bash(str(prefix.joinpath(*rel)))
                    if cand:
                        return cand
        pytest.skip("Git Bash not available")
    found = shutil.which("bash")
    if not found:
        pytest.skip("bash not available")
    return found


def bash_env(**extra: str) -> dict[str, str]:
    """Build cross-platform bash subprocess env pinning CW_PYTHON to the active interpreter."""
    env = {
        **os.environ,
        "CW_PYTHON": sys.executable,
        "MSYS_NO_PATHCONV": "1",
        "MSYS2_ARG_CONV_EXCL": "*",
    }
    env.update(extra)
    return env


def run_bash(
    bash_bin: str,
    script: str,
    *args: str,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute a bash snippet with optional positional args and UTF-8 capture."""
    cmd = [bash_bin, "-c", script, "_", *args] if args else [bash_bin, "-c", script]
    return subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def _create_win_junction(link: Path, target: Path) -> None:
    proc = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(target)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"mklink /J failed: {proc.stdout} {proc.stderr}"


def _remove_win_junction(link: Path) -> None:
    if os.path.lexists(link):
        try:
            os.rmdir(link)
        except OSError:
            pass
