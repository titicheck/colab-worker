"""Offline unit and local stdio MCP integration tests for colab_worker.core.tools."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from colab_worker.core.tools import (
    MCPBridge,
    MCPServerConfig,
    PathJail,
    ToolRegistry,
    ToolSpec,
    register_builtin_tools,
)
from colab_worker.core.tools.builtins import (
    MAX_BASH_OUTPUT_BYTES,
    MAX_READ_BYTES,
    MAX_READ_LINES,
    MAX_SEARCH_BYTES,
    _build_bash_env,
    _is_windowsapps_dir,
    _is_wsl_bash_shim,
    _resolve_windows_bash,
    build_sanitized_git_env,
    validate_readonly_git_argv,
)


def _init_temp_git_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.invalid"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test User"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    (repo_dir / "hello.txt").write_text("alpha\nbeta\n", encoding="utf-8", newline="\n")
    subprocess.run(["git", "add", "hello.txt"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "initial commit"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )


def test_path_jail_relative_multiroot_and_rejections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root1 = tmp_path / "ws1"
    root2 = tmp_path / "ws2"
    root1.mkdir()
    root2.mkdir()
    (root1 / "a.txt").write_text("one\n", encoding="utf-8", newline="\n")
    (root2 / "b.txt").write_text("two\n", encoding="utf-8", newline="\n")

    jail = PathJail([root1, root2])

    assert jail.resolve("a.txt") == (root1 / "a.txt").resolve()
    assert jail.resolve("b.txt") == (root2 / "b.txt").resolve()
    # Writes resolve against allowed_roots[0].
    assert jail.resolve("new_file.txt", prefer_existing=False) == (root1 / "new_file.txt").resolve()

    # Traversal outside allowed roots fails closed.
    with pytest.raises(PermissionError, match="outside allowed roots"):
        jail.resolve("../outside.txt")

    # Leading-'/' pseudo-root probes fail closed with actionable relative-path hint.
    for probe in ("/AGENTS.md", "/", "/workspace"):
        with pytest.raises(PermissionError) as exc_info:
            jail.resolve(probe)
        msg = str(exc_info.value)
        assert "relative path" in msg.lower()
        assert "without a leading '/'" in msg.lower()

    # Simulated symlink escape outside allowed roots is rejected via realpath check.
    outside_target = str((tmp_path / "secret.txt").resolve())
    real_realpath = os.path.realpath

    def _fake_realpath(path: str) -> str:
        if path.endswith("escape_link"):
            return outside_target
        return real_realpath(path)

    monkeypatch.setattr(os.path, "realpath", _fake_realpath)
    with pytest.raises(PermissionError, match="outside allowed roots"):
        jail.resolve("escape_link")


def test_read_file_normalization_and_caps(tmp_path: Path) -> None:
    sample = tmp_path / "sample.txt"
    sample.write_text("line1\nline2\nline3\nline4\n", encoding="utf-8", newline="\n")

    big_lines = tmp_path / "big_lines.txt"
    big_lines.write_text(
        "\n".join(f"row_{i}" for i in range(1, MAX_READ_LINES + 50)) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    big_bytes = tmp_path / "big_bytes.txt"
    big_bytes.write_text(
        "\n".join("x" * 200 for _ in range(400)) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    reg = ToolRegistry(permission_mode="read_only")
    register_builtin_tools(reg, [tmp_path])

    # Pre-call normalization: mismatched key casing + digit strings coerced to ints.
    res = asyncio.run(
        reg.call("read_file", {"Path": "sample.txt", "StartLine": "2", "EndLine": "3"})
    )
    assert not res.is_error
    assert res.norm_count == 5  # 3 key renames + 2 int coercions
    assert "2: line2" in res.output
    assert "3: line3" in res.output
    assert "1: line1" not in res.output
    assert "4: line4" not in res.output

    # Line cap (800 lines).
    res_lines = asyncio.run(reg.call("read_file", {"path": "big_lines.txt"}))
    assert not res_lines.is_error
    assert f"800: row_800" in res_lines.output
    assert "801: row_801" not in res_lines.output
    assert "truncated" in res_lines.output.lower()

    # Byte cap (46,080 bytes).
    res_bytes = asyncio.run(reg.call("read_file", {"path": "big_bytes.txt"}))
    assert not res_bytes.is_error
    assert "truncated" in res_bytes.output.lower()
    body_only = res_bytes.output.split("\n[Showing lines", 1)[0]
    assert len(body_only.encode("utf-8")) <= MAX_READ_BYTES

    # Leading-'/' probe via tool returns structured error with hint.
    res_probe = asyncio.run(reg.call("read_file", {"path": "/AGENTS.md"}))
    assert res_probe.is_error
    assert "without a leading '/'" in res_probe.output.lower()


def test_grep_glob_and_batch_search_alias(tmp_path: Path) -> None:
    _init_temp_git_repo(tmp_path)
    src = tmp_path / "src"
    src.mkdir()
    (src / "app.py").write_text(
        "def   foo_bar():\n    return 'a.b[0]'\n# match foo.bar literal\n",
        encoding="utf-8",
        newline="\n",
    )
    (src / "notes.md").write_text("value = 42\n", encoding="utf-8", newline="\n")
    # Large file for 8,800-byte truncation test.
    (src / "huge.txt").write_text(
        "\n".join(f"NEEDLE_{i:04d} " + ("z" * 120) for i in range(150)) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    # Default registration excludes batch_search alias.
    reg_default = ToolRegistry(permission_mode="read_only")
    register_builtin_tools(reg_default, [tmp_path])
    assert "batch_search" not in reg_default.eager_tool_names()

    reg = ToolRegistry(permission_mode="read_only")
    register_builtin_tools(reg, [tmp_path], include_batch_search_alias=True)
    assert "batch_search" in reg.eager_tool_names()

    # Regex backslash preservation (\s+ and \.).
    res_re = asyncio.run(reg.call("grep", {"pattern": r"def\s+foo_bar", "path": "src"}))
    assert not res_re.is_error
    assert "app.py:1:def   foo_bar():" in res_re.output

    res_dot = asyncio.run(reg.call("grep", {"pattern": r"foo\.bar", "path": "src"}))
    assert not res_dot.is_error
    assert "app.py:3:" in res_dot.output
    assert "app.py:1:" not in res_dot.output

    # Fixed strings matches literal regex metacharacters.
    res_fixed = asyncio.run(
        reg.call("grep", {"pattern": "a.b[0]", "path": "src", "fixed_strings": True})
    )
    assert not res_fixed.is_error
    assert "app.py:2:" in res_fixed.output

    # Glob listing.
    res_glob = asyncio.run(reg.call("glob", {"pattern": "*.py", "path": "."}))
    assert not res_glob.is_error
    assert "app.py" in res_glob.output
    assert "notes.md" not in res_glob.output

    # Truncation at 8,800 bytes.
    res_trunc = asyncio.run(reg.call("grep", {"pattern": "NEEDLE_", "path": "src"}))
    assert not res_trunc.is_error
    assert "truncated output" in res_trunc.output.lower()
    head_part = res_trunc.output.split("\n... [truncated output:", 1)[0]
    assert len(head_part.encode("utf-8")) <= MAX_SEARCH_BYTES

    # batch_search alias preserves raw regex backslashes & enforces read-only git.
    res_batch = asyncio.run(
        reg.call(
            "batch_search",
            {
                "queries": [
                    r"re:value\s*=\s*\d+ in:src glob:*.md",
                    "text:A.B[0] in:src -i",
                    "glob:*.md in:src",
                    "git:status --short",
                ]
            },
        )
    )
    assert not res_batch.is_error
    assert "notes.md:1:value = 42" in res_batch.output
    assert "app.py:2:" in res_batch.output
    assert "notes.md" in res_batch.output
    assert "=== Query: git:status --short ===" in res_batch.output

    # batch_search rejects mutating git commands.
    res_bad_git = asyncio.run(
        reg.call("batch_search", {"queries": ["git:branch -D main"]})
    )
    assert res_bad_git.is_error
    assert "disallowed" in res_bad_git.output.lower()


def test_permission_modes_bash_git_and_coding_tools(tmp_path: Path) -> None:
    _init_temp_git_repo(tmp_path)

    # Git env sanitizer strips repo-escaping variables and disables prompts.
    sanitized = build_sanitized_git_env(
        {
            "PATH": os.environ.get("PATH", ""),
            "GIT_DIR": "/escape",
            "GIT_WORK_TREE": "/escape",
            "GIT_CONFIG_PARAMETERS": "'core.sshCommand=evil'",
            "GIT_CONFIG_COUNT": "1",
        }
    )
    for var in ("GIT_DIR", "GIT_WORK_TREE", "GIT_CONFIG_PARAMETERS", "GIT_CONFIG_COUNT"):
        assert var not in sanitized
    assert sanitized["GIT_TERMINAL_PROMPT"] == "0"

    # Unit checks for disallowed git flags and subcommands.
    for bad_argv in (
        ["git", "branch", "-D", "main"],
        ["git", "branch", "-Df", "main"],
        ["git", "branch", "--delete=1", "main"],
        ["git", "-c", "core.sshCommand=evil", "status"],
        ["git", "-C", str(tmp_path), "status"],
        ["git", "diff", "--output=out.txt"],
        ["git", "diff", "--ext-diff"],
        ["git", "show", "--textconv"],
        ["git", "status", "--exec=evil"],
        ["git", "checkout", "HEAD"],
    ):
        with pytest.raises(PermissionError):
            validate_readonly_git_argv(bad_argv)

    # read_only mode: hides write tools, allows read-only git, blocks shell/mutating cmds.
    reg_ro = ToolRegistry(permission_mode="read_only")
    register_builtin_tools(reg_ro, [tmp_path])
    ro_tools = {t["function"]["name"]: t["function"] for t in reg_ro.openai_tools()}
    assert set(ro_tools) == {"read_file", "grep", "glob", "bash"}
    bash_desc = ro_tools["bash"]["description"]
    assert "Execute a command" not in bash_desc
    assert "NOT a shell" in bash_desc
    assert "glob, grep, or read_file" in bash_desc
    assert "bare 'git <subcommand>'" in bash_desc
    assert "'-C'" in bash_desc
    cmd_param_desc = ro_tools["bash"]["parameters"]["properties"]["command"]["description"]
    assert "read-only git" in cmd_param_desc.lower()

    res_edit_denied = asyncio.run(
        reg_ro.call("edit_file", {"path": "hello.txt", "target": "alpha", "replacement": "x"})
    )
    assert res_edit_denied.is_error
    assert "not permitted" in res_edit_denied.output.lower()

    res_status = asyncio.run(reg_ro.call("bash", {"command": "git status"}))
    assert not res_status.is_error

    res_log = asyncio.run(reg_ro.call("bash", {"command": "git log --oneline -n 1"}))
    assert not res_log.is_error
    assert "initial commit" in res_log.output

    res_pipe = asyncio.run(reg_ro.call("bash", {"command": "git status | cat"}))
    assert res_pipe.is_error
    assert "grep, glob, or read_file" in res_pipe.output
    assert "bare read-only git" in res_pipe.output.lower()

    res_non_git = asyncio.run(reg_ro.call("bash", {"command": "ls -la"}))
    assert res_non_git.is_error
    assert "grep, glob, or read_file" in res_non_git.output
    assert "bare read-only 'git'" in res_non_git.output.lower()

    res_git_c = asyncio.run(reg_ro.call("bash", {"command": f"git -C {tmp_path} status"}))
    assert res_git_c.is_error
    assert "cwd" in res_git_c.output.lower()

    for bad_cmd in (
        "git branch -D foo",
        "git -c core.sshCommand=evil status",
        "git status; echo pwned",
        f'"{sys.executable}" -c "print(1)"',
    ):
        res_bad = asyncio.run(reg_ro.call("bash", {"command": bad_cmd}))
        assert res_bad.is_error, f"expected rejection for: {bad_cmd}"

    # coding mode: exposes bash execution, edit_file, write_file with 16KB head+tail, timeout, LF & jail enforcement.
    reg_v = ToolRegistry(permission_mode="coding")
    register_builtin_tools(reg_v, [tmp_path])
    v_tools = {t["function"]["name"]: t["function"] for t in reg_v.openai_tools()}
    assert set(v_tools) == {"read_file", "grep", "glob", "bash", "edit_file", "write_file"}
    assert "Execute a shell command" in v_tools["bash"]["description"]

    res_ok = asyncio.run(
        reg_v.call("bash", {"command": f'"{sys.executable}" -c "print(\'coding_ok\')"'})
    )
    assert not res_ok.is_error
    assert "coding_ok" in res_ok.output

    res_big = asyncio.run(
        reg_v.call(
            "bash",
            {
                "command": (
                    f'"{sys.executable}" -c '
                    '"print(\'HEAD_MARK\'); print(\'A\' * 25000); print(\'TAIL_MARK\')"'
                )
            },
        )
    )
    assert not res_big.is_error
    assert "HEAD_MARK" in res_big.output
    assert "TAIL_MARK" in res_big.output
    assert f"truncated" in res_big.output.lower()
    assert len(res_big.output.encode("utf-8")) < MAX_BASH_OUTPUT_BYTES + 256

    res_to = asyncio.run(
        reg_v.call(
            "bash",
            {"command": f'"{sys.executable}" -c "import time; time.sleep(30)"', "timeout_s": 1},
        )
    )
    assert not res_to.is_error  # structured timeout message returned cleanly
    assert "timed out" in res_to.output.lower()

    # coding mode: exposes edit_file and write_file with strict LF & jail enforcement.
    reg_c = ToolRegistry(permission_mode="coding")
    register_builtin_tools(reg_c, [tmp_path])
    c_names = {t["function"]["name"] for t in reg_c.openai_tools()}
    assert c_names == {"read_file", "grep", "glob", "bash", "edit_file", "write_file"}

    res_write = asyncio.run(
        reg_c.call("write_file", {"path": "sub/new.txt", "content": "one\ntwo\n"})
    )
    assert not res_write.is_error
    assert (tmp_path / "sub" / "new.txt").read_bytes() == b"one\ntwo\n"

    # Rejects overwrite=False on existing file.
    res_dup = asyncio.run(
        reg_c.call("write_file", {"path": "sub/new.txt", "content": "replace\n"})
    )
    assert res_dup.is_error

    # Exact-match edit preserves LF endings.
    res_edit = asyncio.run(
        reg_c.call("edit_file", {"path": "sub/new.txt", "target": "two\n", "replacement": "THREE\n"})
    )
    assert not res_edit.is_error
    assert (tmp_path / "sub" / "new.txt").read_bytes() == b"one\nTHREE\n"

    # Fails closed when target snippet is missing.
    res_miss = asyncio.run(
        reg_c.call("edit_file", {"path": "sub/new.txt", "target": "missing", "replacement": "x"})
    )
    assert res_miss.is_error

    # Rejects traversal outside jail.
    res_esc = asyncio.run(
        reg_c.call("write_file", {"path": "../escape.txt", "content": "nope"})
    )
    assert res_esc.is_error


def test_eager_lazy_threshold_and_batch_discovery(tmp_path: Path) -> None:
    reg = ToolRegistry(permission_mode="coding", lazy_threshold=16)
    register_builtin_tools(reg, [tmp_path])  # 6 built-ins (always eager)

    def _make_handler(label: str) -> Any:
        def _fn(value: str = "") -> str:
            return f"{label}:{value}"
        return _fn

    schema = {
        "type": "object",
        "properties": {"value": {"type": "string"}},
        "additionalProperties": False,
    }

    # Add 10 auto tools -> total 16 (at threshold): all eager, zero discovery tools.
    for i in range(1, 11):
        reg.register(
            ToolSpec(
                name=f"ext_{i}",
                description=f"External helper tool {i}",
                parameters=schema,
                handler=_make_handler(f"ext_{i}"),
                allowed_modes=frozenset({"read_only", "coding"}),
                is_builtin=False,
                loading="auto",
            )
        )
    names_at_16 = [t["function"]["name"] for t in reg.openai_tools()]
    assert len(names_at_16) == 16
    assert "search_tools" not in names_at_16
    assert "enable_tools" not in names_at_16

    # Add 2 more auto tools -> total 18 (>16): extras stay in lazy pool, discovery exposed.
    for i in (11, 12):
        reg.register(
            ToolSpec(
                name=f"ext_{i}",
                description=f"Special analytics tool {i}",
                parameters=schema,
                handler=_make_handler(f"ext_{i}"),
                allowed_modes=frozenset({"read_only", "coding"}),
                is_builtin=False,
                loading="auto",
            )
        )
    names_at_18 = [t["function"]["name"] for t in reg.openai_tools()]
    assert "ext_11" not in names_at_18
    assert "ext_12" not in names_at_18
    assert "search_tools" in names_at_18
    assert "enable_tools" in names_at_18

    # Calling disabled lazy tool returns actionable error mentioning enable_tools.
    res_blocked = asyncio.run(reg.call("ext_11", {"value": "hi"}))
    assert res_blocked.is_error
    assert "enable_tools" in res_blocked.output

    # search_tools finds lazy tools (also verifying digit-string Limit normalization).
    res_search = asyncio.run(reg.call("search_tools", {"Query": "analytics", "Limit": "5"}))
    assert not res_search.is_error
    assert res_search.norm_count == 3  # Query, Limit, "5"
    payload = json.loads(res_search.output)
    assert [m["name"] for m in payload["matches"]] == ["ext_11", "ext_12"]

    # Batch-enable both tools at once.
    res_enable = asyncio.run(reg.call("enable_tools", {"names": ["ext_11", "ext_12"]}))
    assert not res_enable.is_error
    en_payload = json.loads(res_enable.output)
    assert en_payload["enabled"] == ["ext_11", "ext_12"]
    assert en_payload["total_lazy_remaining"] == 0

    # Discovery tools disappear once lazy pool is fully enabled.
    names_after = [t["function"]["name"] for t in reg.openai_tools()]
    assert "ext_11" in names_after
    assert "ext_12" in names_after
    assert "search_tools" not in names_after
    assert "enable_tools" not in names_after

    res_call = asyncio.run(reg.call("ext_11", {"value": "ok"}))
    assert not res_call.is_error
    assert res_call.output == "ext_11:ok"


def test_mcp_bridge_stdio_roundtrip_and_normalization(tmp_path: Path) -> None:
    server_script = tmp_path / "mock_mcp_server.py"
    server_script.write_text(
        """from mcp.server import MCPServer

mcp = MCPServer("mock-local-tools")


@mcp.tool()
def repeat_text(text: str, count: int) -> str:
    \"\"\"Repeat text count times separated by pipe.\"\"\"
    return "|".join([text] * count)


@mcp.tool()
def fail_tool(reason: str) -> str:
    \"\"\"Always raise an error for error-propagation testing.\"\"\"
    raise RuntimeError(f"boom: {reason}")


if __name__ == "__main__":
    mcp.run(transport="stdio")
""",
        encoding="utf-8",
        newline="\n",
    )

    async def _run() -> None:
        reg = ToolRegistry(permission_mode="read_only")
        register_builtin_tools(reg, [tmp_path])

        async with MCPBridge() as bridge:
            discovered = await bridge.connect_server(
                MCPServerConfig(
                    name="mock",
                    command=sys.executable,
                    args=["-u", str(server_script)],
                    cwd=tmp_path,
                    loading="auto",
                ),
                reg,
            )
            assert "repeat_text" in discovered
            assert "fail_tool" in discovered

            # Verify pre-call schema normalization applies to external MCP tools too!
            res = await reg.call("repeat_text", {"Count": "3", "Text": "hello"})
            assert not res.is_error
            assert res.norm_count == 3  # Count->count, Text->text, "3"->3
            assert res.output == "hello|hello|hello"

            # Verify remote tool failure surfaces as structured is_error=True.
            err_res = await reg.call("fail_tool", {"reason": "bad_input"})
            assert err_res.is_error
            assert "fail_tool" in err_res.output

    asyncio.run(_run())


def test_windows_git_bash_resolution_and_powershell_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import colab_worker.core.tools.builtins as builtins_mod

    windir = os.environ.get("WINDIR") or r"C:\Windows"
    assert _is_wsl_bash_shim(os.path.join(windir, "System32", "bash.exe")) is True
    assert _is_wsl_bash_shim(os.path.join(windir, "Sysnative", "bash.exe")) is True
    assert _is_wsl_bash_shim(os.path.join(windir, "SysWOW64", "bash.exe")) is True
    assert _is_wsl_bash_shim(r"C:\Program Files\Git\bin\bash.exe") is False

    # Mocked resolution skips WSL System32 shim and falls back to PowerShell 5.1 (never cmd.exe).
    wsl_path = os.path.join(windir, "System32", "bash.exe")
    monkeypatch.setattr(builtins_mod.shutil, "which", lambda cmd: wsl_path if cmd == "bash" else None)
    monkeypatch.setattr(builtins_mod.os.path, "isfile", lambda p: False)
    monkeypatch.setattr(Path, "is_file", lambda self: False)
    assert _resolve_windows_bash() is None

    monkeypatch.setattr(builtins_mod.os, "name", "nt")
    reg_no_bash = ToolRegistry(permission_mode="coding")
    register_builtin_tools(reg_no_bash, [tmp_path])
    desc_no_bash = next(
        t["function"]["description"] for t in reg_no_bash.openai_tools() if t["function"]["name"] == "bash"
    )
    assert "PowerShell 5.1" in desc_no_bash
    assert "cmd.exe" not in desc_no_bash

    # Undo mocks for live Windows Git Bash + PowerShell 5.1 UTF-8 verification.
    monkeypatch.undo()
    if os.name == "nt":
        resolved = _resolve_windows_bash()
        assert resolved is not None and not _is_wsl_bash_shim(resolved)
        reg_v = ToolRegistry(permission_mode="coding")
        register_builtin_tools(reg_v, [tmp_path])
        desc_bash = next(
            t["function"]["description"] for t in reg_v.openai_tools() if t["function"]["name"] == "bash"
        )
        assert "Git Bash" in desc_bash
        res = asyncio.run(reg_v.call("bash", {"command": "printf 'hi_posix\\n' | tr a-z A-Z"}))
        assert not res.is_error
        assert "HI_POSIX" in res.output

        # End-to-end check: real python resolution + MSYS_NO_PATHCONV=1 preserves '/v1/models' verbatim.
        res_py = asyncio.run(reg_v.call("bash", {"command": "python -c \"print('/v1/models')\""}))
        assert not res_py.is_error
        assert res_py.output.strip() == "/v1/models"

        # Explicit PowerShell 5.1 mode preserves Chinese UTF-8 output without mojibake.
        reg_ps = ToolRegistry(permission_mode="coding")
        register_builtin_tools(reg_ps, [tmp_path], shell_mode="powershell")
        desc_ps = next(
            t["function"]["description"] for t in reg_ps.openai_tools() if t["function"]["name"] == "bash"
        )
        assert "PowerShell 5.1" in desc_ps
        res_ps = asyncio.run(reg_ps.call("bash", {"command": "Write-Output '中文UTF8测试'"}))
        assert not res_ps.is_error
        assert "中文UTF8测试" in res_ps.output
        res_ps_py = asyncio.run(
            reg_ps.call("bash", {"command": "python -c \"print('你好世界')\""})
        )
        assert not res_ps_py.is_error
        assert "你好世界" in res_ps_py.output


def test_build_bash_env_windows_python_fallback_and_msys_guard(tmp_path: Path) -> None:
    real_py_dir = tmp_path / "target_venv" / "Scripts"
    real_py_dir.mkdir(parents=True)
    (real_py_dir / "python.exe").write_bytes(b"")

    wa_dir = tmp_path / "Users" / "demo" / "AppData" / "Local" / "Microsoft" / "WindowsApps"
    wa_dir.mkdir(parents=True)
    (wa_dir / "python.exe").write_bytes(b"")  # Simulated Microsoft Store 0-byte stub.

    sys_py_dir = tmp_path / "worker_venv" / "Scripts"
    sys_py_dir.mkdir(parents=True)
    sys_py_exe = sys_py_dir / "python.exe"
    sys_py_exe.write_bytes(b"")

    assert _is_windowsapps_dir(str(wa_dir)) is True
    assert _is_windowsapps_dir(str(real_py_dir)) is False

    # (a) Untouched PATH when a real non-WindowsApps python.exe already exists.
    existing_path = f"{real_py_dir};{wa_dir}"
    env_a = _build_bash_env(
        using_git_bash=False,
        base_env={"Path": existing_path},
        sys_executable=str(sys_py_exe),
        is_windows=True,
    )
    assert env_a["Path"] == existing_path
    assert "PATH" not in env_a  # Preserves original key casing without duplicates.
    assert "MSYS_NO_PATHCONV" not in env_a

    # (b) Inserts sys.executable dir immediately BEFORE WindowsApps when only stub exists.
    stub_path = f"{tmp_path};{wa_dir};C:\\Other"
    env_b = _build_bash_env(
        using_git_bash=True,
        base_env={"Path": stub_path},
        sys_executable=str(sys_py_exe),
        is_windows=True,
    )
    parts_b = env_b["Path"].split(";")
    assert parts_b.index(str(sys_py_dir.resolve())) == parts_b.index(str(wa_dir)) - 1
    assert "PATH" not in env_b
    assert env_b["MSYS_NO_PATHCONV"] == "1"
    assert env_b["MSYS2_ARG_CONV_EXCL"] == "*"

    # (c) Appends when no WindowsApps entry exists and no real python.exe is present.
    no_wa_path = f"{tmp_path};C:\\Other"
    env_c = _build_bash_env(
        using_git_bash=False,
        base_env={"PATH": no_wa_path},
        sys_executable=str(sys_py_exe),
        is_windows=True,
    )
    assert env_c["PATH"].split(";")[-1] == str(sys_py_dir.resolve())

    # (d) Promotes existing real python.exe ahead of a shadowing WindowsApps stub (without injecting sys_py_dir).
    shadowed_path = f"{wa_dir};{real_py_dir};C:\\Other"
    env_d = _build_bash_env(
        using_git_bash=True,
        base_env={"Path": shadowed_path},
        sys_executable=str(sys_py_exe),
        is_windows=True,
    )
    parts_d = env_d["Path"].split(";")
    assert parts_d.index(str(real_py_dir)) == parts_d.index(str(wa_dir)) - 1
    assert str(sys_py_dir.resolve()) not in parts_d
