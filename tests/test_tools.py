"""Offline unit and local stdio MCP integration tests for colab_worker.core.tools."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import os
import shutil
import sys
import threading
import time
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from conftest import init_git_repo, run_async

from colab_worker.core.tools import (
    MCPBridge,
    MCPServerConfig,
    PathJail,
    ProcessTracker,
    ToolRegistry,
    ToolSpec,
    register_builtin_tools,
)
from colab_worker.core.tools import builtins as builtins_mod
from colab_worker.core.tools.builtins import (
    MAX_BASH_OUTPUT_BYTES,
    MAX_READ_BYTES,
    MAX_READ_LINES,
    MAX_SEARCH_BYTES,
    _StreamSnapshot,
    _WindowsJobHandle,
    _atomic_write_text,
    _build_bash_env,
    _format_process_output,
    _is_windowsapps_dir,
    _is_wsl_bash_shim,
    _kill_process_tree,
    _resolve_windows_bash,
    _run_subprocess_sync,
    _truncate_search_text,
    build_sanitized_git_env,
    resolve_search_target,
    validate_readonly_git_argv,
)
from colab_worker.core.tools.mcp_bridge import _make_mcp_invoker


def _init_temp_git_repo(repo_dir: Path) -> None:
    init_git_repo(
        repo_dir,
        initial_file="hello.txt",
        user_name="Test User",
        user_email="test@example.invalid",
        commit_message="initial commit",
    )


def _install_fake_mcp(monkeypatch: pytest.MonkeyPatch, stdio_cm: Any, session_cls: type[Any]) -> None:
    fake_mcp = types.ModuleType("mcp")
    fake_mcp.ClientSession = session_cls  # type: ignore[attr-defined]
    fake_mcp.StdioServerParameters = lambda **kw: kw  # type: ignore[attr-defined]
    fake_client = types.ModuleType("mcp.client")
    fake_stdio = types.ModuleType("mcp.client.stdio")
    fake_stdio.stdio_client = stdio_cm  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mcp", fake_mcp)
    monkeypatch.setitem(sys.modules, "mcp.client", fake_client)
    monkeypatch.setitem(sys.modules, "mcp.client.stdio", fake_stdio)


def _win_is_pid_running(pid: int) -> bool:
    """Local stdlib Windows PID liveness check (avoids importing mechanisms.jobs)."""
    import ctypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = k32.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
    if not handle:
        return ctypes.get_last_error() == 5  # ERROR_ACCESS_DENIED
    try:
        return int(k32.WaitForSingleObject(handle, 0)) == 0x00000102  # WAIT_TIMEOUT
    finally:
        k32.CloseHandle(handle)


def test_path_jail_relative_multiroot_and_rejections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root1, root2 = tmp_path / "ws1", tmp_path / "ws2"
    root1.mkdir()
    root2.mkdir()
    (root1 / "a.txt").write_text("one\n", encoding="utf-8", newline="\n")
    (root2 / "b.txt").write_text("two\n", encoding="utf-8", newline="\n")
    jail = PathJail([root1, root2])

    assert jail.resolve("a.txt") == (root1 / "a.txt").resolve()
    assert jail.resolve("b.txt") == (root2 / "b.txt").resolve()
    assert jail.resolve("new_file.txt", prefer_existing=False) == (root1 / "new_file.txt").resolve()

    with pytest.raises(PermissionError, match="outside allowed roots"):
        jail.resolve("../outside.txt")

    for probe in ("/AGENTS.md", "/", "/workspace"):
        with pytest.raises(PermissionError) as exc_info:
            jail.resolve(probe)
        msg = str(exc_info.value).lower()
        assert "relative path" in msg and "without a leading '/'" in msg

    outside_target = str((tmp_path / "secret.txt").resolve())
    real_realpath = os.path.realpath
    monkeypatch.setattr(os.path, "realpath", lambda p: outside_target if p.endswith("escape_link") else real_realpath(p))
    with pytest.raises(PermissionError, match="outside allowed roots"):
        jail.resolve("escape_link")


def test_read_file_normalization_caps_and_invalid_json(tmp_path: Path) -> None:
    (tmp_path / "sample.txt").write_text("line1\nline2\nline3\nline4\n", encoding="utf-8", newline="\n")
    (tmp_path / "big_lines.txt").write_text("\n".join(f"row_{i}" for i in range(1, MAX_READ_LINES + 50)) + "\n", encoding="utf-8", newline="\n")
    (tmp_path / "big_bytes.txt").write_text("\n".join("x" * 200 for _ in range(400)) + "\n", encoding="utf-8", newline="\n")
    reg = ToolRegistry(permission_mode="read_only")
    register_builtin_tools(reg, [tmp_path])

    res = run_async(reg.call("read_file", {"Path": "sample.txt", "StartLine": "2", "EndLine": "3"}))
    assert not res.is_error and res.norm_count == 5
    assert "2: line2" in res.output and "3: line3" in res.output and "1: line1" not in res.output

    res_lines = run_async(reg.call("read_file", {"path": "big_lines.txt"}))
    assert not res_lines.is_error and "800: row_800" in res_lines.output and "801: row_801" not in res_lines.output
    assert "truncated" in res_lines.output.lower()

    res_bytes = run_async(reg.call("read_file", {"path": "big_bytes.txt"}))
    assert not res_bytes.is_error and "truncated" in res_bytes.output.lower()
    assert len(res_bytes.output.split("\n[Showing lines", 1)[0].encode("utf-8")) <= MAX_READ_BYTES

    res_probe = run_async(reg.call("read_file", {"path": "/AGENTS.md"}))
    assert res_probe.is_error and "without a leading '/'" in res_probe.output.lower()

    res_nan = run_async(reg.call("read_file", '{"path": "a.py", "extra": NaN}'))
    assert res_nan.is_error and "Invalid JSON" in (res_nan.error_message or "")


def test_grep_glob_and_batch_search_alias(tmp_path: Path) -> None:
    _init_temp_git_repo(tmp_path)
    src = tmp_path / "src"
    src.mkdir()
    (src / "app.py").write_text("def   foo_bar():\n    return 'a.b[0]'\n# match foo.bar literal\n", encoding="utf-8", newline="\n")
    (src / "notes.md").write_text("value = 42\n", encoding="utf-8", newline="\n")
    (src / "huge.txt").write_text("\n".join(f"NEEDLE_{i:04d} " + ("z" * 120) for i in range(150)) + "\n", encoding="utf-8", newline="\n")

    reg_default = ToolRegistry(permission_mode="read_only")
    register_builtin_tools(reg_default, [tmp_path])
    assert "batch_search" not in reg_default.eager_tool_names()

    reg = ToolRegistry(permission_mode="read_only")
    register_builtin_tools(reg, [tmp_path], include_batch_search_alias=True)
    assert "batch_search" in reg.eager_tool_names()

    assert "app.py:1:def   foo_bar():" in run_async(reg.call("grep", {"pattern": r"def\s+foo_bar", "path": "src"})).output
    dot_out = run_async(reg.call("grep", {"pattern": r"foo\.bar", "path": "src"})).output
    assert "app.py:3:" in dot_out and "app.py:1:" not in dot_out
    assert "app.py:2:" in run_async(reg.call("grep", {"pattern": "a.b[0]", "path": "src", "fixed_strings": True})).output

    glob_out = run_async(reg.call("glob", {"pattern": "*.py", "path": "."})).output
    assert "app.py" in glob_out and "notes.md" not in glob_out

    trunc_out = run_async(reg.call("grep", {"pattern": "NEEDLE_", "path": "src"})).output
    assert "truncated output" in trunc_out.lower()
    assert len(trunc_out.split("\n... [truncated output:", 1)[0].encode("utf-8")) <= MAX_SEARCH_BYTES

    batch = run_async(
        reg.call(
            "batch_search",
            {"queries": [r"re:value\s*=\s*\d+ in:src glob:*.md", "text:A.B[0] in:src -i", "glob:*.md in:src", "git:status --short"]},
        )
    )
    assert not batch.is_error and "notes.md:1:value = 42" in batch.output and "app.py:2:" in batch.output
    assert "=== Query: git:status --short ===" in batch.output

    bad_git = run_async(reg.call("batch_search", {"queries": ["git:branch -D main"]}))
    assert bad_git.is_error and "disallowed" in bad_git.output.lower()


@pytest.mark.parametrize(
    "bad_argv",
    [
        ["git", "branch", "-D", "main"],
        ["git", "branch", "-Df", "main"],
        ["git", "branch", "--delete=1", "main"],
        ["git", "-c", "core.sshCommand=evil", "status"],
        ["git", "-C", "sub", "status"],
        ["git", "diff", "--output=out.txt"],
        ["git", "diff", "--ext-diff"],
        ["git", "show", "--textconv"],
        ["git", "status", "--exec=evil"],
        ["git", "checkout", "HEAD"],
        ["git", "grep", "-O", "alpha"],
        ["git", "grep", "--open-files-in-pager=cat", "alpha"],
        ["git", "grep", "--no-index", "alpha"],
        ["git", "grep", "-f", "secret.txt"],
        ["git", "grep", "--file=secret.txt"],
        ["git", "status", "--sho"],
        ["git", "branch", "newbranch"],
        ["git", "branch", "-u", "origin/main"],
        ["git", "branch", "--track", "feat"],
        ["git", "diff", "--no-index", "a.txt", "b.txt"],
        ["git", "diff", "--", "a.txt", "../outside_secret.txt"],
        ["git", "diff", "../outside_secret.txt"],
        ["git", "show", "HEAD:../outside_secret.txt"],
        ["git", "log", "--", "/etc/passwd"],
        ["git", "ls-files", "--", "C:\\Windows\\win.ini"],
    ],
)
def test_readonly_git_argv_rejections(bad_argv: list[str]) -> None:
    with pytest.raises(PermissionError):
        validate_readonly_git_argv(bad_argv)


def test_permission_modes_bash_git_and_coding_tools(tmp_path: Path) -> None:
    _init_temp_git_repo(tmp_path)
    sanitized = build_sanitized_git_env(
        {"PATH": os.environ.get("PATH", ""), "GIT_DIR": "/escape", "GIT_WORK_TREE": "/escape", "GIT_CONFIG_PARAMETERS": "'core.sshCommand=evil'", "GIT_CONFIG_COUNT": "1"}
    )
    for var in ("GIT_DIR", "GIT_WORK_TREE", "GIT_CONFIG_PARAMETERS", "GIT_CONFIG_COUNT"):
        assert var not in sanitized
    assert sanitized["GIT_TERMINAL_PROMPT"] == "0"
    assert sanitized["GIT_OPTIONAL_LOCKS"] == "0"

    reg_ro = ToolRegistry(permission_mode="read_only")
    register_builtin_tools(reg_ro, [tmp_path])
    ro_tools = {t["function"]["name"]: t["function"] for t in reg_ro.openai_tools()}
    assert set(ro_tools) == {"read_file", "grep", "glob", "bash"}
    assert "Execute a command" not in ro_tools["bash"]["description"] and "NOT a shell" in ro_tools["bash"]["description"]
    assert "glob, grep, or read_file" in ro_tools["bash"]["description"] and "bare 'git <subcommand>'" in ro_tools["bash"]["description"]
    assert "'-C'" in ro_tools["bash"]["description"]
    assert "read-only git" in ro_tools["bash"]["parameters"]["properties"]["command"]["description"].lower()

    assert run_async(reg_ro.call("edit_file", {"path": "hello.txt", "target": "alpha", "replacement": "x"})).is_error
    assert not run_async(reg_ro.call("bash", {"command": "git status"})).is_error
    assert "initial commit" in run_async(reg_ro.call("bash", {"command": "git log --oneline -n 1"})).output
    assert "grep, glob, or read_file" in run_async(reg_ro.call("bash", {"command": "git status | cat"})).output
    assert "grep, glob, or read_file" in run_async(reg_ro.call("bash", {"command": "ls -la"})).output
    assert "cwd" in run_async(reg_ro.call("bash", {"command": f"git -C {tmp_path} status"})).output.lower()
    for bad_cmd in ("git branch -D foo", "git -c core.sshCommand=evil status", "git status; echo pwned", f'"{sys.executable}" -c "print(1)"'):
        assert run_async(reg_ro.call("bash", {"command": bad_cmd})).is_error, bad_cmd

    reg_c = ToolRegistry(permission_mode="coding")
    register_builtin_tools(reg_c, [tmp_path])
    c_tools = {t["function"]["name"]: t["function"] for t in reg_c.openai_tools()}
    assert set(c_tools) == {"read_file", "grep", "glob", "bash", "edit_file", "write_file"}
    assert "Execute a shell command" in c_tools["bash"]["description"]
    assert "coding_ok" in run_async(reg_c.call("bash", {"command": f'"{sys.executable}" -c "print(\'coding_ok\')"'})).output

    res_big = run_async(reg_c.call("bash", {"command": f'"{sys.executable}" -c "print(\'HEAD_MARK\'); print(\'A\' * 25000); print(\'TAIL_MARK\')"'}))
    assert "HEAD_MARK" in res_big.output and "TAIL_MARK" in res_big.output and "truncated" in res_big.output.lower()
    assert len(res_big.output.encode("utf-8")) < MAX_BASH_OUTPUT_BYTES + 256

    res_to = run_async(reg_c.call("bash", {"command": f'"{sys.executable}" -c "import time; time.sleep(30)"', "timeout_s": 1}))
    assert not res_to.is_error and "timed out" in res_to.output.lower()

    assert not run_async(reg_c.call("write_file", {"path": "sub/new.txt", "content": "one\ntwo\n"})).is_error
    assert (tmp_path / "sub" / "new.txt").read_bytes() == b"one\ntwo\n"
    assert run_async(reg_c.call("write_file", {"path": "sub/new.txt", "content": "replace\n"})).is_error
    assert not run_async(reg_c.call("edit_file", {"path": "sub/new.txt", "target": "two\n", "replacement": "THREE\n"})).is_error
    assert (tmp_path / "sub" / "new.txt").read_bytes() == b"one\nTHREE\n"
    assert run_async(reg_c.call("edit_file", {"path": "sub/new.txt", "target": "missing", "replacement": "x"})).is_error
    assert run_async(reg_c.call("write_file", {"path": "../escape.txt", "content": "nope"})).is_error


def test_eager_lazy_threshold_and_batch_discovery(tmp_path: Path) -> None:
    reg = ToolRegistry(permission_mode="coding", lazy_threshold=16)
    register_builtin_tools(reg, [tmp_path])
    schema = {"type": "object", "properties": {"value": {"type": "string"}}, "additionalProperties": False}
    for i in range(1, 11):
        reg.register(ToolSpec(name=f"ext_{i}", description=f"External helper tool {i}", parameters=schema, handler=lambda value="", n=i: f"ext_{n}:{value}", allowed_modes=frozenset({"read_only", "coding"}), is_builtin=False, loading="auto"))
    names_16 = [t["function"]["name"] for t in reg.openai_tools()]
    assert len(names_16) == 16 and "search_tools" not in names_16 and "enable_tools" not in names_16

    for i in (11, 12):
        reg.register(ToolSpec(name=f"ext_{i}", description=f"Special analytics tool {i}", parameters=schema, handler=lambda value="", n=i: f"ext_{n}:{value}", allowed_modes=frozenset({"read_only", "coding"}), is_builtin=False, loading="auto"))
    names_18 = [t["function"]["name"] for t in reg.openai_tools()]
    assert "ext_11" not in names_18 and "search_tools" in names_18 and "enable_tools" in names_18

    assert "enable_tools" in run_async(reg.call("ext_11", {"value": "hi"})).output
    res_search = run_async(reg.call("search_tools", {"Query": "analytics", "Limit": "5"}))
    assert not res_search.is_error and res_search.norm_count == 3
    assert [m["name"] for m in json.loads(res_search.output)["matches"]] == ["ext_11", "ext_12"]

    res_enable = run_async(reg.call("enable_tools", {"names": ["ext_11", "ext_12"]}))
    assert json.loads(res_enable.output)["enabled"] == ["ext_11", "ext_12"]
    assert json.loads(res_enable.output)["total_lazy_remaining"] == 0
    names_after = [t["function"]["name"] for t in reg.openai_tools()]
    assert "ext_11" in names_after and "search_tools" not in names_after
    assert run_async(reg.call("ext_11", {"value": "ok"})).output == "ext_11:ok"


def test_mcp_bridge_stdio_roundtrip_and_collision_rollback(tmp_path: Path) -> None:
    server_script = tmp_path / "mock_mcp_server.py"
    server_script.write_text(
        'from mcp.server import MCPServer\nmcp = MCPServer("mock-local-tools")\n'
        '@mcp.tool()\ndef repeat_text(text: str, count: int) -> str:\n    """Repeat."""\n    return "|".join([text] * count)\n'
        '@mcp.tool()\ndef fail_tool(reason: str) -> str:\n    """Fail."""\n    raise RuntimeError(f"boom: {reason}")\n'
        'if __name__ == "__main__":\n    mcp.run(transport="stdio")\n',
        encoding="utf-8",
        newline="\n",
    )
    dup_script = tmp_path / "dup_mcp_server.py"
    dup_script.write_text(
        'from mcp.server import MCPServer\nmcp = MCPServer("dup-tools")\n'
        '@mcp.tool()\ndef read_file(path: str) -> str:\n    """Collides."""\n    return path\n'
        'if __name__ == "__main__":\n    mcp.run(transport="stdio")\n',
        encoding="utf-8",
        newline="\n",
    )

    async def _run() -> None:
        reg = ToolRegistry(permission_mode="read_only")
        register_builtin_tools(reg, [tmp_path])
        async with MCPBridge() as bridge:
            discovered = await bridge.connect_server(MCPServerConfig(name="mock", command=sys.executable, args=["-u", str(server_script)], cwd=tmp_path, loading="auto"), reg)
            assert "repeat_text" in discovered and "fail_tool" in discovered
            res = await reg.call("repeat_text", {"Count": "3", "Text": "hello"})
            assert not res.is_error and res.norm_count == 3 and res.output == "hello|hello|hello"
            err_res = await reg.call("fail_tool", {"reason": "bad_input"})
            assert err_res.is_error and "fail_tool" in err_res.output

        before = set(reg.active_tool_names())
        async with MCPBridge() as bridge2:
            with pytest.raises(ValueError, match="already registered"):
                await bridge2.connect_server(MCPServerConfig(name="dup", command=sys.executable, args=["-u", str(dup_script)], cwd=tmp_path), reg)
            assert "dup" not in bridge2._session_tools and set(reg.active_tool_names()) == before
        assert bridge2._session_tools == {}

    run_async(_run())


def test_windows_git_bash_resolution_and_bash_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    windir = os.environ.get("WINDIR") or r"C:\Windows"
    for sub in ("System32", "Sysnative", "SysWOW64"):
        assert _is_wsl_bash_shim(os.path.join(windir, sub, "bash.exe")) is True
    assert _is_wsl_bash_shim(r"C:\Program Files\Git\bin\bash.exe") is False

    wsl_path = os.path.join(windir, "System32", "bash.exe")
    monkeypatch.setattr(builtins_mod.shutil, "which", lambda cmd: wsl_path if cmd == "bash" else None)
    monkeypatch.setattr(builtins_mod.os.path, "isfile", lambda _p: False)
    monkeypatch.setattr(Path, "is_file", lambda _self: False)
    assert _resolve_windows_bash() is None

    monkeypatch.setattr(builtins_mod.os, "name", "nt")
    reg_no_bash = ToolRegistry(permission_mode="coding")
    register_builtin_tools(reg_no_bash, [tmp_path])
    desc_no_bash = next(t["function"]["description"] for t in reg_no_bash.openai_tools() if t["function"]["name"] == "bash")
    assert "PowerShell 5.1" in desc_no_bash and "cmd.exe" not in desc_no_bash

    monkeypatch.undo()
    if os.name == "nt":
        resolved = _resolve_windows_bash()
        assert resolved is not None and not _is_wsl_bash_shim(resolved)
        reg_v = ToolRegistry(permission_mode="coding")
        register_builtin_tools(reg_v, [tmp_path])
        assert "Git Bash" in next(t["function"]["description"] for t in reg_v.openai_tools() if t["function"]["name"] == "bash")
        assert "HI_POSIX" in run_async(reg_v.call("bash", {"command": "printf 'hi_posix\\n' | tr a-z A-Z"})).output
        assert run_async(reg_v.call("bash", {"command": "python -c \"print('/v1/models')\""})).output.strip() == "/v1/models"

        reg_ps = ToolRegistry(permission_mode="coding")
        register_builtin_tools(reg_ps, [tmp_path], shell_mode="powershell")
        assert "PowerShell 5.1" in next(t["function"]["description"] for t in reg_ps.openai_tools() if t["function"]["name"] == "bash")
        assert "中文UTF8测试" in run_async(reg_ps.call("bash", {"command": "Write-Output '中文UTF8测试'"})).output
        assert "你好世界" in run_async(reg_ps.call("bash", {"command": "python -c \"print('你好世界')\""})).output

    # _build_bash_env Windows Python fallback & MSYS guard.
    real_py_dir = tmp_path / "target_venv" / "Scripts"
    wa_dir = tmp_path / "Users" / "demo" / "AppData" / "Local" / "Microsoft" / "WindowsApps"
    sys_py_dir = tmp_path / "worker_venv" / "Scripts"
    for d in (real_py_dir, wa_dir, sys_py_dir):
        d.mkdir(parents=True)
        (d / "python.exe").write_bytes(b"")
    sys_py_exe = sys_py_dir / "python.exe"
    assert _is_windowsapps_dir(str(wa_dir)) is True and _is_windowsapps_dir(str(real_py_dir)) is False

    env_a = _build_bash_env(using_git_bash=False, base_env={"Path": f"{real_py_dir};{wa_dir}"}, sys_executable=str(sys_py_exe), is_windows=True)
    assert env_a["Path"] == f"{real_py_dir};{wa_dir}" and "PATH" not in env_a and "MSYS_NO_PATHCONV" not in env_a
    env_b = _build_bash_env(using_git_bash=True, base_env={"Path": f"{tmp_path};{wa_dir};C:\\Other"}, sys_executable=str(sys_py_exe), is_windows=True)
    parts_b = env_b["Path"].split(";")
    assert parts_b.index(str(sys_py_dir.resolve())) == parts_b.index(str(wa_dir)) - 1
    assert env_b["MSYS_NO_PATHCONV"] == "1" and env_b["MSYS2_ARG_CONV_EXCL"] == "*"
    env_c = _build_bash_env(using_git_bash=False, base_env={"PATH": f"{tmp_path};C:\\Other"}, sys_executable=str(sys_py_exe), is_windows=True)
    assert env_c["PATH"].split(";")[-1] == str(sys_py_dir.resolve())
    env_d = _build_bash_env(using_git_bash=True, base_env={"Path": f"{wa_dir};{real_py_dir};C:\\Other"}, sys_executable=str(sys_py_exe), is_windows=True)
    parts_d = env_d["Path"].split(";")
    assert parts_d.index(str(real_py_dir)) == parts_d.index(str(wa_dir)) - 1 and str(sys_py_dir.resolve()) not in parts_d


def test_git_ceiling_registry_containment_and_invoker_isolation(tmp_path: Path) -> None:
    parent_repo = tmp_path / "parent"
    _init_temp_git_repo(parent_repo)
    ws = parent_repo / "sub_ws"
    ws.mkdir()
    (tmp_path / "outside_secret.txt").write_text("TOP_SECRET\n", encoding="utf-8", newline="\n")

    sanitized = build_sanitized_git_env(
        {"PATH": os.environ.get("PATH", ""), "SECRET_API_KEY": "drop", "GIT_EXTERNAL_DIFF": "evil.sh", "GIT_PAGER": "evil", "GIT_CONFIG_GLOBAL": "/evil"},
        ceiling_dir=parent_repo,
    )
    assert "SECRET_API_KEY" not in sanitized and "GIT_EXTERNAL_DIFF" not in sanitized
    assert sanitized["GIT_CONFIG_NOSYSTEM"] == "1" and sanitized["GIT_ATTR_NOSYSTEM"] == "1" and sanitized["GIT_CONFIG_GLOBAL"] == os.devnull
    assert sanitized["GIT_NO_REPLACE_OBJECTS"] == "1" and sanitized["GIT_CEILING_DIRECTORIES"] == str(parent_repo)

    for ok_argv in (
        ["git", "branch", "--list"],
        ["git", "branch", "-l", "feat/*"],
        ["git", "grep", "/v1/chat/completions"],
        ["git", "grep", "-e", "/v1/models", "--", "app.py"],
        ["git", "show", "HEAD:hello.txt"],
        ["git", "diff", "HEAD~1..HEAD"],
    ):
        assert validate_readonly_git_argv(ok_argv) == ok_argv

    reg_sub = ToolRegistry(permission_mode="read_only")
    register_builtin_tools(reg_sub, [ws], include_batch_search_alias=True)
    assert "alpha" not in run_async(reg_sub.call("bash", {"command": "git show HEAD:hello.txt"})).output
    assert "work tree" in run_async(reg_sub.call("bash", {"command": "git diff"})).output.lower()
    assert "outside allowed roots" in run_async(reg_sub.call("batch_search", {"queries": ["glob:*.py in:../outside"]})).output.lower()

    reg_sub.register(ToolSpec(name="bad_json", description="x", parameters={"type": "object", "properties": {}}, handler=lambda: object(), allowed_modes=frozenset({"read_only"})))
    res_bad = run_async(reg_sub.call("bad_json", {}))
    assert res_bad.is_error and "TypeError" in res_bad.output

    reg_repo = ToolRegistry(permission_mode="read_only")
    register_builtin_tools(reg_repo, [parent_repo])
    assert "TOP_SECRET" not in run_async(reg_repo.call("bash", {"command": "git diff -- hello.txt ../outside_secret.txt"})).output

    captured: list[tuple[str, dict[str, Any]]] = []

    class _FakeSession:
        async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
            captured.append((name, arguments))
            return SimpleNamespace(is_error=False, content=[SimpleNamespace(text="ok")])

    invoker = _make_mcp_invoker(_FakeSession(), "echo", 5.0)
    assert not run_async(invoker(_session="s1", _remote_name="r1", _timeout_s=999)).is_error
    assert captured == [("echo", {"_session": "s1", "_remote_name": "r1", "_timeout_s": 999})]


def test_read_file_streaming_capture_caps_and_builtins_hardening(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    f = tmp_path / "stream.txt"
    f.write_text("\n".join(f"L{i}" for i in range(1, 51)) + "\n", encoding="utf-8", newline="\n")
    big = tmp_path / "minified.txt"
    big.write_bytes(b"X" * 100_000 + b"\nLINE2\nLINE3\nLINE4\nLINE5\n")
    tracker = ProcessTracker()
    reg = ToolRegistry(permission_mode="read_only")
    register_builtin_tools(reg, [tmp_path], include_batch_search_alias=True, process_tracker=tracker)

    out_slice = run_async(reg.call("read_file", {"path": "stream.txt", "start_line": 5, "end_line": 8})).output
    assert "5: L5" in out_slice and "8: L8" in out_slice and "4: L4" not in out_slice
    assert "1-1+" in run_async(reg.call("read_file", {"path": "minified.txt", "start_line": 1, "end_line": 1})).output
    assert run_async(reg.call("read_file", {"path": "minified.txt", "start_line": 5, "end_line": 5})).output.strip() == "5: LINE5"

    rc, out, _, timed_out = _run_subprocess_sync([sys.executable, "-c", "print('H'*20 + 'M'*5000 + 'T'*20)"], cwd=tmp_path, timeout_s=10.0, max_capture_bytes=512, capture_mode="head_tail")
    assert rc == 0 and not timed_out and out.truncated and out.raw_total > 5040 and len(out.data) == 512 and out.data.startswith(b"H" * 20) and b"T" * 20 in out.data
    rc2, out2, _, timed_out2 = _run_subprocess_sync([sys.executable, "-c", "print('A'*5000)"], cwd=tmp_path, timeout_s=10.0, max_capture_bytes=200, capture_mode="head")
    assert rc2 == 0 and not timed_out2 and out2.truncated and len(out2.data) == 200

    # Git pathspec magic, rev-parse, .. / ... traversal, Windows PathJail.
    jail = PathJail([tmp_path])
    for tok in (":(top)/etc/passwd", ":(literal)foo", ":(glob)*.py", ":!secret", ":../x", ":0:file", "HEAD:C:/Windows/win.ini", "HEAD:/etc/passwd"):
        with pytest.raises(PermissionError):
            builtins_mod._guard_git_path_token(tok, cwd=tmp_path, read_jail=jail)
    validate_readonly_git_argv(["git", "rev-parse", "HEAD~1..HEAD"], cwd=tmp_path, read_jail=jail)
    for bad_argv in (["git", "rev-parse", "../outside"], ["git", "rev-parse", "HEAD:../secret"], ["git", "diff", "main...HEAD:../secret"], ["git", "diff", "foo.../etc/passwd"]):
        with pytest.raises(PermissionError):
            validate_readonly_git_argv(bad_argv, cwd=tmp_path, read_jail=jail)
    if os.name == "nt":
        assert jail.resolve(".") == Path(os.path.realpath(str(tmp_path)))
        for bad_path in ("C:rel.txt", "file.txt:stream", "CONIN$", "CONOUT$.txt", "trail.", "trail "):
            with pytest.raises(PermissionError):
                jail.resolve(bad_path)

    # S1:W-11 & S1:DEF-11: max_bytes & batch_search maxItems=32.
    assert reg._tools["grep"].parameters["properties"]["max_bytes"]["maximum"] == MAX_SEARCH_BYTES
    assert reg._tools["glob"].parameters["properties"]["max_bytes"]["maximum"] == MAX_SEARCH_BYTES
    assert reg._tools["batch_search"].parameters["properties"]["maxBytes"]["maximum"] == MAX_SEARCH_BYTES
    assert reg._tools["batch_search"].parameters["properties"]["queries"]["maxItems"] == 32
    assert run_async(reg.call("grep", {"pattern": "x", "max_bytes": MAX_SEARCH_BYTES + 1})).is_error
    assert run_async(reg.call("batch_search", {"queries": [f"text:q{i}" for i in range(33)]})).is_error

    # Pre-exit capture with pipe-holding grandchild.
    gc_script = "import subprocess, sys; sys.stdout.write('hi\\n'); sys.stdout.flush(); p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(2.5)']); print(p.pid, file=sys.stderr, flush=True)"
    t0 = time.monotonic()
    rc_g, out_g, err_g, to_g = _run_subprocess_sync([sys.executable, "-c", gc_script], cwd=tmp_path, timeout_s=5.0, max_capture_bytes=4096)
    elapsed = time.monotonic() - t0
    try:
        os.kill(int(err_g.data.decode("utf-8", errors="replace").strip().splitlines()[-1]), 9)
    except Exception:
        pass
    assert rc_g == 0 and not to_g and b"hi" in out_g.data and elapsed < 3.5

    # Thread.start() failure cleanup (S1:DEF-24 / L3-F04).
    killed = {"called": False}
    monkeypatch.setattr(builtins_mod, "_kill_process_tree", lambda _p, _j: killed.__setitem__("called", True))
    orig_start = threading.Thread.start
    calls = {"n": 0}

    def _fail_second_start(self: threading.Thread) -> None:
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("thread limit")
        orig_start(self)

    monkeypatch.setattr(threading.Thread, "start", _fail_second_start)
    with pytest.raises(RuntimeError, match="thread limit"):
        builtins_mod._run_subprocess_sync([sys.executable, "-c", "import time; time.sleep(5)"], cwd=tmp_path, timeout_s=5.0)
    assert killed["called"] is True
    monkeypatch.setattr(threading.Thread, "start", orig_start)

    # _run_rg rc < 0 & cancelled batch_search.
    (tmp_path / "sample.txt").write_text("alpha\n", encoding="utf-8", newline="\n")

    async def _fake_subproc_neg(*_a: Any, **_kw: Any) -> tuple[int, _StreamSnapshot, _StreamSnapshot, bool]:
        return (-9, _StreamSnapshot(b"", 0, False), _StreamSnapshot(b"killed", 6, False), False)

    monkeypatch.setattr(builtins_mod, "_run_subprocess_async", _fake_subproc_neg)
    r_neg = run_async(reg.call("grep", {"pattern": "alpha"}))
    assert r_neg.is_error and "-9" in r_neg.output
    tracker.kill_all()
    r_cancel = run_async(reg.call("batch_search", {"queries": ["text:alpha", "text:beta"]}))
    assert r_cancel.is_error and "cancel" in r_cancel.output.lower()


def test_mcp_bridge_close_races_draining_and_empty_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert "asyncio.timeout(" in inspect.getsource(MCPBridge.connect_server)
    assert "asyncio.wait_for(" not in inspect.getsource(MCPBridge.connect_server)

    # Lazy tool identity-guarded unregister on __aexit__.
    lazy_script = tmp_path / "lazy_mcp_server.py"
    lazy_script.write_text(
        'from mcp.server import MCPServer\nmcp = MCPServer("lazy-tools")\n'
        '@mcp.tool()\ndef ping_one(x: str) -> str:\n    """1."""\n    return x\n'
        '@mcp.tool()\ndef ping_two(x: str) -> str:\n    """2."""\n    return x\n'
        'if __name__ == "__main__":\n    mcp.run(transport="stdio")\n',
        encoding="utf-8",
        newline="\n",
    )

    async def _run_lazy_exit() -> None:
        mcp_reg = ToolRegistry(permission_mode="read_only")
        bridge = MCPBridge()
        await bridge.__aenter__()
        replacement = ToolSpec(name="ping_two", description="r", parameters={"type": "object", "properties": {}}, handler=lambda: "ok", allowed_modes=frozenset({"read_only"}), loading="lazy")
        try:
            assert set(await bridge.connect_server(MCPServerConfig(name="lazysrv", command=sys.executable, args=["-u", str(lazy_script)], cwd=tmp_path, loading="lazy"), mcp_reg)) == {"ping_one", "ping_two"}
            await mcp_reg.call("enable_tools", {"names": ["ping_one"]})
            mcp_reg._tools["ping_two"] = replacement
            mcp_reg._enabled_lazy.add("ping_two")
        finally:
            await bridge.__aexit__(None, None, None)
        assert "ping_one" not in mcp_reg._tools and "ping_one" not in mcp_reg._enabled_lazy
        assert mcp_reg._tools.get("ping_two") is replacement and bridge._session_tools == {}

    run_async(_run_lazy_exit())

    # Fake MCP tests: concurrent connect_server race, close() drain & phase-2 rollback, _draining_tasks, empty remote_name.
    class _BaseSession:
        def __init__(self, _r: Any, _w: Any) -> None:
            pass

        async def __aenter__(self) -> _BaseSession:
            return self

        async def __aexit__(self, *_a: Any) -> None:
            return None

        async def initialize(self) -> None:
            return None

        async def list_tools(self) -> Any:
            return SimpleNamespace(tools=[])

    entered, release = asyncio.Event(), asyncio.Event()

    @contextlib.asynccontextmanager
    async def _wait_stdio(_params: Any) -> Any:
        entered.set()
        await release.wait()
        yield (None, None)

    class _FailInitSession(_BaseSession):
        async def initialize(self) -> None:
            raise RuntimeError("init boom")

    _install_fake_mcp(monkeypatch, _wait_stdio, _FailInitSession)

    async def _run_dup_race() -> None:
        async with MCPBridge() as bridge:
            cfg = MCPServerConfig(name="dup_srv", command="noop", startup_timeout_s=5.0)
            t1 = asyncio.create_task(bridge.connect_server(cfg, ToolRegistry(permission_mode="read_only")))
            await asyncio.wait_for(entered.wait(), timeout=2.0)
            with pytest.raises(ValueError, match="already connected or connecting"):
                await bridge.connect_server(cfg, ToolRegistry(permission_mode="read_only"))
            assert "dup_srv" in bridge._connecting
            release.set()
            with pytest.raises(RuntimeError, match="init boom"):
                await t1
            assert "dup_srv" not in bridge._connecting and "dup_srv" not in bridge._session_tools

    run_async(_run_dup_race())

    events: list[str] = []
    entered2, phase1_done, allow_phase2 = asyncio.Event(), asyncio.Event(), asyncio.Event()

    @contextlib.asynccontextmanager
    async def _blocking_stdio(_params: Any) -> Any:
        entered2.set()
        try:
            await asyncio.sleep(30.0)
            yield (None, None)
        except asyncio.CancelledError:
            events.append("connect_cancelled")
            raise

    @contextlib.asynccontextmanager
    async def _racing_stdio(_params: Any) -> Any:
        try:
            yield (None, None)
        finally:
            events.append("server_stack_closed")

    class _RacingSession(_BaseSession):
        async def list_tools(self) -> Any:
            phase1_done.set()
            await allow_phase2.wait()
            return SimpleNamespace(tools=[SimpleNamespace(name="race_tool", description="d", inputSchema={"type": "object", "properties": {}})])

    async def _run_close_races() -> None:
        _install_fake_mcp(monkeypatch, _blocking_stdio, _BaseSession)
        bridge = MCPBridge()
        await bridge.__aenter__()

        async def _cb() -> None:
            events.append("bridge_stack_closed")

        bridge._stack.push_async_callback(_cb)
        t = asyncio.create_task(bridge.connect_server(MCPServerConfig(name="slow_srv", command="noop", startup_timeout_s=30.0), ToolRegistry(permission_mode="read_only")))
        await asyncio.wait_for(entered2.wait(), timeout=2.0)
        await bridge.close()
        assert t.done() and t.cancelled() and events == ["connect_cancelled", "bridge_stack_closed"]
        with pytest.raises(RuntimeError, match="closed"):
            await bridge.connect_server(MCPServerConfig(name="slow_srv", command="noop"), ToolRegistry(permission_mode="read_only"))

        events.clear()
        _install_fake_mcp(monkeypatch, _racing_stdio, _RacingSession)
        reg = ToolRegistry(permission_mode="read_only")
        bridge2 = MCPBridge()
        await bridge2.__aenter__()

        async def _flip() -> None:
            await phase1_done.wait()
            bridge2._closed = True
            allow_phase2.set()

        closer = asyncio.create_task(_flip())
        with pytest.raises(RuntimeError, match="closed while connecting"):
            await bridge2.connect_server(MCPServerConfig(name="race_srv", command="noop", startup_timeout_s=5.0), reg)
        await closer
        assert "race_tool" not in reg._tools and "server_stack_closed" in events
        cur = asyncio.current_task()
        assert cur is not None
        bridge2._connecting_tasks.add(cur)
        try:
            await bridge2.close()
        finally:
            bridge2._connecting_tasks.discard(cur)

        # S2:D-S2-10: _draining_tasks awaited without shield.
        bridge3 = MCPBridge()
        done_drain = asyncio.Event()

        async def _drainer() -> None:
            await asyncio.sleep(0.05)
            done_drain.set()

        bridge3._draining_tasks.add(asyncio.create_task(_drainer()))
        await bridge3.close()
        assert done_drain.is_set()

    run_async(_run_close_races())

    class _EmptyToolSession(_BaseSession):
        async def list_tools(self) -> Any:
            return SimpleNamespace(tools=[SimpleNamespace(name="   ", description="", input_schema={"type": "object"})])

    _install_fake_mcp(monkeypatch, _racing_stdio, _EmptyToolSession)

    async def _run_empty_name() -> None:
        async with MCPBridge() as bridge:
            with pytest.raises(ValueError, match="Invalid MCP tool name"):
                await bridge.connect_server(MCPServerConfig(name="srv", command="dummy", namespace_prefix=True), ToolRegistry())

    run_async(_run_empty_name())


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Object containment test")
def test_windows_job_object_grandchild_and_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    grand_pid_file = tmp_path / "pipe_grand.pid"
    rc, stdout, _, timed_out = _run_subprocess_sync(
        [
            sys.executable, "-c",
            "import subprocess, sys, pathlib\n"
            "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            f"pathlib.Path({str(grand_pid_file)!r}).write_text(str(p.pid), encoding='utf-8')\n"
            "print('child-ok', flush=True)\n",
        ],
        cwd=tmp_path, timeout_s=10.0,
    )
    assert rc == 0 and not timed_out and b"child-ok" in stdout.data
    assert _win_is_pid_running(int(grand_pid_file.read_text(encoding="utf-8"))) is False

    work_cwd = tmp_path / "cwd_dir"
    work_cwd.mkdir()
    cwd_grand_pid_file = tmp_path / "cwd_grand.pid"
    rc2, stdout2, _, timed_out2 = _run_subprocess_sync(
        [
            sys.executable, "-c",
            "import subprocess, sys, pathlib\n"
            f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd={str(work_cwd)!r})\n"
            f"pathlib.Path({str(cwd_grand_pid_file)!r}).write_text(str(p.pid), encoding='utf-8')\n"
            "print('cwd-child-ok', flush=True)\n",
        ],
        cwd=work_cwd, timeout_s=10.0,
    )
    assert rc2 == 0 and not timed_out2 and b"cwd-child-ok" in stdout2.data
    assert _win_is_pid_running(int(cwd_grand_pid_file.read_text(encoding="utf-8"))) is False
    shutil.rmtree(work_cwd)
    assert not work_cwd.exists()

    called_taskkill: list[list[str]] = []

    class _FakeProc:
        pid = 12345

        def kill(self) -> None:
            pass

    fake_job = _WindowsJobHandle()
    fake_job.close()
    monkeypatch.setattr(builtins_mod.subprocess, "run", lambda cmd, **_kw: called_taskkill.append(cmd))
    _kill_process_tree(_FakeProc(), job_handle=fake_job)  # type: ignore[arg-type]
    assert called_taskkill and called_taskkill[0][0] == "taskkill"


def test_structured_stream_snapshot_and_combined_truncation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # S1:W-05: _format_process_output unconditional marker & overlap-proof slicing.
    spoof = b"A" * 100 + b"\n... [truncated 999 bytes -> kept head 1 + tail 1 bytes] ...\n" + b"Z" * 100
    out = _format_process_output(0, _StreamSnapshot(spoof, len(spoof), False), _StreamSnapshot(b"", 0, False), False, 10.0, max_bytes=60)
    assert out.startswith("A" * 30) and out.endswith("Z" * 30)
    assert f"truncated {len(spoof)} bytes -> kept head 30 + tail 30 bytes" in out

    combined = _format_process_output(0, _StreamSnapshot(b"O" * 100, 1000, True), _StreamSnapshot(b"E" * 100, 2000, True), False, 10.0, max_bytes=500)
    assert combined.count("... [truncated ") == 1
    expected_raw = 1000 + len(b"\n[stderr]\n") + 2000
    assert f"truncated {expected_raw} bytes" in combined
    assert "kept head 105 + tail 105 bytes" in combined
    assert "9999 bytes exceeded cap 100 bytes" in _truncate_search_text("hit1\nhit2", 100, truncated=True, raw_bytes=9999)

    (tmp_path / "f.txt").write_text("x\n", encoding="utf-8", newline="\n")
    reg = ToolRegistry(permission_mode="read_only")
    register_builtin_tools(reg, [tmp_path])

    async def _fake_rg(*_a: Any, **_kw: Any) -> tuple[int, _StreamSnapshot, _StreamSnapshot, bool]:
        return (0, _StreamSnapshot(b"f.txt:1:x\n", 12345, True), _StreamSnapshot(b"", 0, False), False)

    monkeypatch.setattr(builtins_mod, "_run_subprocess_async", _fake_rg)
    assert "12345 bytes exceeded cap 200 bytes" in run_async(reg.call("grep", {"pattern": "x", "max_bytes": 200})).output


def test_read_write_jail_split_edit_replace_all_and_process_tracker(tmp_path: Path) -> None:
    ws, ref = tmp_path / "workspace", tmp_path / "reference"
    ws.mkdir()
    ref.mkdir()
    (ws / "a.txt").write_text("foo 1\nfoo 2\n", encoding="utf-8", newline="\n")
    (ref / "doc.txt").write_text("reference data\n", encoding="utf-8", newline="\n")

    reg = ToolRegistry(permission_mode="coding")
    register_builtin_tools(reg, [ws, ref])
    assert "reference data" in run_async(reg.call("read_file", {"path": "doc.txt"})).output
    assert "outside allowed roots" in run_async(reg.call("edit_file", {"path": str(ref / "doc.txt"), "target": "data", "replacement": "hacked"})).output.lower()
    assert "outside allowed roots" in run_async(reg.call("write_file", {"path": str(ref / "new.txt"), "content": "nope"})).output.lower()
    assert (ref / "doc.txt").read_text(encoding="utf-8") == "reference data\n"

    assert "replace_all" in run_async(reg.call("edit_file", {"path": "a.txt", "target": "foo", "replacement": "bar"})).output
    assert "2 replacements" in run_async(reg.call("edit_file", {"path": "a.txt", "target": "foo", "replacement": "bar", "replace_all": True})).output
    assert (ws / "a.txt").read_text(encoding="utf-8") == "bar 1\nbar 2\n"

    tracker = ProcessTracker()
    reg_t = ToolRegistry(permission_mode="coding")
    register_builtin_tools(reg_t, [ws], process_tracker=tracker)

    async def _run_cancel() -> float:
        started = time.monotonic()
        task = asyncio.create_task(reg_t.call("bash", {"command": f'"{sys.executable}" -c "import time; time.sleep(30)"', "timeout_s": 30}))
        while tracker.active_count == 0 and (time.monotonic() - started) < 2.0:
            await asyncio.sleep(0.02)
        tracker.kill_all()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return time.monotonic() - started

    assert run_async(_run_cancel()) < 5.0 and tracker.active_count == 0


def test_resolve_search_target_and_atomic_write_text_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = tmp_path / "ws"
    sub = ws / "sub"
    sub.mkdir(parents=True)
    target_file = sub / "item.py"
    target_file.write_text("line1\n", encoding="utf-8", newline="")
    jail = PathJail([ws])

    resolved, root, rel = resolve_search_target(jail, sub, "item.py")
    assert resolved == target_file.resolve() and root == ws.resolve() and Path(rel) == Path("sub/item.py")

    if os.name == "nt":
        for bad in ("item.py:stream", "CON.txt", "trail."):
            with pytest.raises(PermissionError):
                resolve_search_target(jail, sub, bad)

    # Atomic write creates brand-new file cleanly without copymode failure.
    brand_new = sub / "brand_new.txt"
    _atomic_write_text(brand_new, "hello\r\n")
    assert brand_new.read_bytes() == b"hello\r\n"

    # Existing file permissions are preserved on atomic replace.
    existing = sub / "existing.txt"
    existing.write_text("before\n", encoding="utf-8", newline="")
    orig_mode = existing.stat().st_mode
    _atomic_write_text(existing, "after\n")
    assert existing.read_text(encoding="utf-8") == "after\n"
    assert existing.stat().st_mode == orig_mode

    # Temp file is cleaned up and original file untouched when os.replace fails.
    def _boom_replace(_src: Any, _dst: Any) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(builtins_mod.os, "replace", _boom_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        _atomic_write_text(existing, "corrupted\n")
    assert existing.read_text(encoding="utf-8") == "after\n"
    assert list(sub.glob("*.tmp")) == []
