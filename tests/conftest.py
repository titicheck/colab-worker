"""Shared stdlib-only pytest fixtures and helpers (zero colab_worker imports)."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Awaitable
from pathlib import Path
import subprocess
from typing import Any, Callable, TypeVar

import pytest

_T = TypeVar("_T")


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
    subprocess.run(["git", "init", "-q"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", user_name], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", user_email], cwd=repo_dir, check=True, capture_output=True)
    file_path = repo_dir / initial_file
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(content, encoding="utf-8", newline="\n")
    subprocess.run(["git", "add", initial_file], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-q", "-m", commit_message], cwd=repo_dir, check=True, capture_output=True)
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo_dir, check=True, capture_output=True, text=True
    ).stdout.strip()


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
