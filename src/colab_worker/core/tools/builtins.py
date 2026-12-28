"""Built-in Claude/Codex standard primitives backed by ripgrep and strict path/git jails."""

from __future__ import annotations

import asyncio
import os
import shutil
import signal
import subprocess
import sys
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal, NoReturn

from colab_worker.core.tools.registry import (
    ALL_PERMISSION_MODES,
    PermissionMode,
    ToolRegistry,
    ToolSpec,
)

ShellMode = Literal["auto", "bash", "powershell"]
ALL_SHELL_MODES: frozenset[ShellMode] = frozenset({"auto", "bash", "powershell"})
DEFAULT_SHELL_MODE: ShellMode = "auto"
_PS_UTF8_PREFIX = (
    "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false); "
    "$OutputEncoding = [System.Text.UTF8Encoding]::new($false); "
)

MAX_READ_LINES = 800  # [VERIFIED]
MAX_READ_BYTES = 46080  # [VERIFIED]
MAX_SEARCH_BYTES = 8800  # [VERIFIED]
DEFAULT_BASH_TIMEOUT_S = 60.0  # [VERIFIED] — see docs/research/02-live-calibration-and-qwen38-27b.md §2
MAX_BASH_TIMEOUT_S = 300.0  # [VERIFIED] — see docs/research/02-live-calibration-and-qwen38-27b.md §2
MAX_BASH_OUTPUT_BYTES = 16384  # [VERIFIED] — see docs/research/02-live-calibration-and-qwen38-27b.md §2

ALLOWED_GIT_SUBCOMMANDS: frozenset[str] = frozenset(
    {"status", "log", "diff", "show", "ls-files", "rev-parse", "branch", "grep"}
)
DISALLOWED_GIT_FLAGS: frozenset[str] = frozenset(
    {"-c", "--output", "--ext-diff", "--textconv", "--upload-pack", "--exec"}
)
DISALLOWED_GIT_BRANCH_FLAGS: frozenset[str] = frozenset(
    {
        "-d",
        "-D",
        "-m",
        "-M",
        "-c",
        "-C",
        "-f",
        "--delete",
        "--move",
        "--copy",
        "--force",
        "--set-upstream-to",
        "--unset-upstream",
        "--edit-description",
        "--create-reflog",
    }
)
_DISALLOWED_GIT_GLOBAL_FLAGS: frozenset[str] = frozenset(
    {"-C", "--git-dir", "--work-tree", "--exec-path", "--namespace", "--config-env"}
)
_STRIPPED_GIT_ENV_VARS: tuple[str, ...] = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_COMMON_DIR",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_CONFIG_PARAMETERS",
    "GIT_CONFIG_COUNT",
)
_SHELL_METACHAR_TOKENS: tuple[str, ...] = (";", "|", "&", ">", "<", "`", "$(", "\n", "\r")
_BRANCH_DISALLOWED_SHORT_CHARS: frozenset[str] = frozenset({"d", "D", "m", "M", "c", "C", "f"})


def _is_within_root(target_real: str, root_real: str) -> bool:
    try:
        target_cmp = os.path.normcase(target_real)
        root_cmp = os.path.normcase(root_real)
        return os.path.commonpath([root_cmp, target_cmp]) == root_cmp
    except ValueError:
        return False


class PathJail:
    """Enforces strict realpath containment within one or more allowed workspace roots."""

    def __init__(self, allowed_roots: Sequence[str | Path]) -> None:
        if not allowed_roots:
            raise ValueError("PathJail requires at least one allowed root.")
        self.allowed_roots: tuple[str, ...] = tuple(
            os.path.realpath(str(root)) for root in allowed_roots
        )

    def _is_allowed(self, target_real: str) -> bool:
        return any(_is_within_root(target_real, root) for root in self.allowed_roots)

    def _reject(self, raw_path: str) -> NoReturn:
        if raw_path.startswith("/") or raw_path.startswith("\\"):
            # [VERIFIED] — see docs/research/02-live-calibration-and-qwen38-27b.md §2
            raise PermissionError(
                f"Path outside allowed roots: '{raw_path}'. "
                "Use a relative path inside the workspace root (without a leading '/')."
            )
        raise PermissionError(f"Path outside allowed roots: '{raw_path}'.")

    def resolve(self, raw_path: str | Path, *, prefer_existing: bool = True) -> Path:
        """Resolve a relative or absolute path strictly inside ``allowed_roots``."""
        raw_str = str(raw_path)

        # Explicitly check leading '/' / '\\' before Path.is_absolute(), because on Windows
        # paths like '/AGENTS.md' report is_absolute() == False (drive-relative).
        if raw_str.startswith("/") or raw_str.startswith("\\") or Path(raw_str).is_absolute():
            candidate_real = os.path.realpath(raw_str)
            if self._is_allowed(candidate_real):
                return Path(candidate_real)
            self._reject(raw_str)

        if prefer_existing:
            for root in self.allowed_roots:
                candidate_real = os.path.realpath(os.path.join(root, raw_str))
                if self._is_allowed(candidate_real) and os.path.exists(candidate_real):
                    return Path(candidate_real)

        fallback_real = os.path.realpath(os.path.join(self.allowed_roots[0], raw_str))
        if not self._is_allowed(fallback_real):
            self._reject(raw_str)
        return Path(fallback_real)

    def root_for(self, target: Path) -> Path:
        """Return the first allowed root containing ``target``."""
        target_real = os.path.realpath(str(target))
        for root in self.allowed_roots:
            if _is_within_root(target_real, root):
                return Path(root)
        return Path(self.allowed_roots[0])


def build_sanitized_git_env(base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a copy of the environment stripped of repo-escaping git variables."""
    source = os.environ if base_env is None else base_env
    stripped_upper = {name.upper() for name in _STRIPPED_GIT_ENV_VARS}
    env = {k: v for k, v in source.items() if k.upper() not in stripped_upper}
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def _split_raw_tokens(text: str) -> list[str]:
    """Split tokens respecting quotes while keeping backslashes strictly verbatim."""
    tokens: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    in_token = False

    for ch in text:
        if quote is not None:
            if ch == quote:
                quote = None
            else:
                buf.append(ch)
            continue

        if ch in ("'", '"'):
            quote = ch
            in_token = True
        elif ch.isspace():
            if in_token:
                tokens.append("".join(buf))
                buf.clear()
                in_token = False
        else:
            buf.append(ch)
            in_token = True

    if quote is not None:
        raise ValueError(f"Unclosed {quote} quote in input.")
    if in_token:
        tokens.append("".join(buf))
    return tokens


def _check_disallowed_git_flag(token: str) -> None:
    if token in DISALLOWED_GIT_FLAGS or token in _DISALLOWED_GIT_GLOBAL_FLAGS:
        hint = " Pass 'cwd' instead of 'git -C'." if token == "-C" else ""
        raise PermissionError(f"Disallowed git flag: '{token}'.{hint}")
    if token.startswith("-c") and len(token) > 2:
        raise PermissionError(f"Disallowed git flag: '{token}'.")
    if token.startswith("-C") and len(token) > 2:
        raise PermissionError(f"Disallowed git flag: '{token}'.")
    for flag in DISALLOWED_GIT_FLAGS | _DISALLOWED_GIT_GLOBAL_FLAGS:
        if flag.startswith("--") and token.startswith(flag + "="):
            raise PermissionError(f"Disallowed git flag: '{token}'.")


def validate_readonly_git_argv(argv: list[str]) -> list[str]:
    """Validate that ``argv`` is a safe read-only git invocation."""
    if not argv or argv[0] != "git":
        raise PermissionError(
            "Only bare read-only 'git' commands are permitted in read_only mode "
            f"(allowed: {sorted(ALLOWED_GIT_SUBCOMMANDS)}; no pipes, chaining, redirection, or 'git -C'). "
            "Use grep, glob, or read_file for file inspection and searching."
        )

    idx = 1
    while idx < len(argv) and argv[idx].startswith("-"):
        tok = argv[idx]
        _check_disallowed_git_flag(tok)
        if tok == "--no-pager":
            idx += 1
            continue
        raise PermissionError(f"Disallowed global git option before subcommand: '{tok}'.")

    if idx >= len(argv):
        raise PermissionError("Missing git subcommand.")

    subcmd = argv[idx]
    if subcmd not in ALLOWED_GIT_SUBCOMMANDS:
        raise PermissionError(
            f"Git subcommand '{subcmd}' is not permitted in read_only mode. "
            f"Allowed: {sorted(ALLOWED_GIT_SUBCOMMANDS)}."
        )

    after_double_dash = False
    for tok in argv[idx + 1 :]:
        if after_double_dash:
            continue
        if tok == "--":
            after_double_dash = True
            continue
        if tok.startswith("-"):
            _check_disallowed_git_flag(tok)
            if subcmd == "branch":
                if tok in DISALLOWED_GIT_BRANCH_FLAGS:
                    raise PermissionError(f"Disallowed mutating git branch flag: '{tok}'.")
                for flag in DISALLOWED_GIT_BRANCH_FLAGS:
                    if flag.startswith("--") and tok.startswith(flag + "="):
                        raise PermissionError(f"Disallowed mutating git branch flag: '{tok}'.")
                if not tok.startswith("--") and len(tok) > 1:
                    if any(ch in _BRANCH_DISALLOWED_SHORT_CHARS for ch in tok[1:]):
                        raise PermissionError(f"Disallowed mutating git branch flag: '{tok}'.")

    return list(argv)


def _truncate_head_tail_bytes(data: bytes, max_bytes: int) -> str:
    if len(data) <= max_bytes:
        return data.decode("utf-8", errors="replace")
    head_len = max_bytes // 2
    tail_len = max_bytes - head_len
    head_text = data[:head_len].decode("utf-8", errors="replace")
    tail_text = data[-tail_len:].decode("utf-8", errors="replace") if tail_len > 0 else ""
    marker = (
        f"\n... [truncated {len(data)} bytes -> kept head {head_len} + tail {tail_len} bytes] ...\n"
    )
    return head_text + marker + tail_text


def _truncate_search_text(text: str, max_bytes: int) -> str:
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return text
    lines = text.splitlines()
    kept: list[str] = []
    used = 0
    for line in lines:
        line_bytes = len((line + "\n").encode("utf-8", errors="replace"))
        if kept and used + line_bytes > max_bytes:
            break
        if not kept and line_bytes > max_bytes:
            kept.append(encoded[:max_bytes].decode("utf-8", errors="replace"))
            break
        kept.append(line)
        used += line_bytes
    footer = f"\n... [truncated output: {len(encoded)} bytes exceeded cap {max_bytes} bytes]"
    return "\n".join(kept) + footer


def _kill_process_tree(proc: subprocess.Popen[bytes]) -> None:
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=10,
                check=False,
            )
        except Exception:
            pass
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except Exception:
            pass
    try:
        proc.kill()
    except Exception:
        pass


class ProcessTracker:
    """Thread-safe job-scoped tracker enabling immediate subprocess-tree cancellation."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cancelled = False
        self._active: set[subprocess.Popen[bytes]] = set()

    @property
    def is_cancelled(self) -> bool:
        with self._lock:
            return self._cancelled

    @property
    def active_count(self) -> int:
        with self._lock:
            return len(self._active)

    def register(self, proc: subprocess.Popen[bytes]) -> bool:
        with self._lock:
            if self._cancelled:
                should_kill = True
            else:
                self._active.add(proc)
                should_kill = False
        if should_kill:
            _kill_process_tree(proc)
            return False
        return True

    def unregister(self, proc: subprocess.Popen[bytes]) -> None:
        with self._lock:
            self._active.discard(proc)

    def kill_all(self) -> int:
        with self._lock:
            self._cancelled = True
            procs = list(self._active)
            self._active.clear()
        for proc in procs:
            _kill_process_tree(proc)
        return len(procs)


def _run_subprocess_sync(
    args: list[str] | str,
    *,
    cwd: Path,
    timeout_s: float,
    env: Mapping[str, str] | None = None,
    shell: bool = False,
    tracker: ProcessTracker | None = None,
) -> tuple[int, bytes, bytes, bool]:
    if tracker is not None and tracker.is_cancelled:
        return -1, b"", b"Process cancelled.", False

    popen_kwargs: dict[str, object] = {
        "cwd": str(cwd),
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "env": dict(env) if env is not None else None,
        "shell": shell,
        "stdin": subprocess.DEVNULL,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        popen_kwargs["start_new_session"] = True

    proc = subprocess.Popen(args, **popen_kwargs)  # type: ignore[arg-type,call-overload]
    if tracker is not None and not tracker.register(proc):
        try:
            proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        return -1, b"", b"Process cancelled.", False

    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
        if tracker is not None and tracker.is_cancelled:
            return -1, stdout or b"", stderr or b"Process cancelled.", False
        return proc.returncode, stdout or b"", stderr or b"", False
    except subprocess.TimeoutExpired:
        _kill_process_tree(proc)
        try:
            stdout, stderr = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            stdout, stderr = b"", b""
        return -1, stdout or b"", stderr or b"", True
    finally:
        if tracker is not None:
            tracker.unregister(proc)


def _format_process_output(
    returncode: int,
    stdout: bytes,
    stderr: bytes,
    timed_out: bool,
    timeout_s: float,
    max_bytes: int,
) -> str:
    combined = stdout
    if stderr:
        if combined:
            combined = combined + (b"" if combined.endswith(b"\n") else b"\n") + b"[stderr]\n" + stderr
        else:
            combined = b"[stderr]\n" + stderr
    text = _truncate_head_tail_bytes(combined, max_bytes)
    if timed_out:
        prefix = f"Command timed out after {timeout_s:.1f}s (process tree terminated)."
        return f"{prefix}\n{text}" if text else prefix
    if returncode != 0:
        footer = f"[exit code: {returncode}]"
        return f"{text}\n{footer}" if text else footer
    return text if text else "(no output)"


def _require_rg(rg_binary: str | None) -> str:
    resolved = rg_binary or shutil.which("rg")
    if not resolved:
        raise FileNotFoundError("ripgrep ('rg') binary not found on PATH.")
    return resolved


def _require_git() -> str:
    resolved = shutil.which("git")
    if not resolved:
        raise FileNotFoundError("'git' binary not found on PATH.")
    return resolved


def _is_wsl_bash_shim(path: str) -> bool:
    """Return True when ``path`` points to the Windows WSL bash shim."""
    norm = os.path.normcase(os.path.normpath(path))
    windir = os.environ.get("WINDIR") or os.environ.get("SystemRoot") or r"C:\Windows"
    windir_norm = os.path.normcase(os.path.normpath(windir))
    wsl_shims = {
        os.path.join(windir_norm, "system32", "bash.exe"),
        os.path.join(windir_norm, "sysnative", "bash.exe"),
        os.path.join(windir_norm, "syswow64", "bash.exe"),
    }
    return norm in wsl_shims


def _resolve_windows_bash() -> str | None:
    """Locate native Git Bash on Windows while avoiding the WSL System32 shim."""
    which_bash = shutil.which("bash")
    if which_bash and not _is_wsl_bash_shim(which_bash) and os.path.isfile(which_bash):
        return which_bash

    which_git = shutil.which("git")
    if which_git:
        git_path = Path(which_git).resolve()
        # Typically <git_root>/cmd/git.exe, <git_root>/bin/git.exe, or <git_root>/mingw64/bin/git.exe.
        for ancestor in (git_path.parent.parent, git_path.parent.parent.parent):
            for rel in (("bin", "bash.exe"), ("usr", "bin", "bash.exe")):
                cand = ancestor.joinpath(*rel)
                if cand.is_file() and not _is_wsl_bash_shim(str(cand)):
                    return str(cand)

    candidates: list[Path] = []
    program_files = os.environ.get("ProgramFiles")
    if program_files:
        pf = Path(program_files)
        candidates.extend([pf / "Git" / "bin" / "bash.exe", pf / "Git" / "usr" / "bin" / "bash.exe"])
    program_files_x86 = os.environ.get("ProgramFiles(x86)")
    if program_files_x86:
        pf86 = Path(program_files_x86)
        candidates.extend([pf86 / "Git" / "bin" / "bash.exe", pf86 / "Git" / "usr" / "bin" / "bash.exe"])
    local_app_data = os.environ.get("LocalAppData")
    if local_app_data:
        lad = Path(local_app_data)
        candidates.extend([lad / "Programs" / "Git" / "bin" / "bash.exe", lad / "Programs" / "Git" / "usr" / "bin" / "bash.exe"])

    for cand in candidates:
        if cand.is_file() and not _is_wsl_bash_shim(str(cand)):
            return str(cand)
    return None


def _resolve_windows_powershell() -> str | None:
    """Locate Windows PowerShell 5.1 (never cmd.exe)."""
    which_ps = shutil.which("powershell.exe") or shutil.which("powershell")
    if which_ps and os.path.isfile(which_ps):
        return which_ps
    windir = os.environ.get("WINDIR") or os.environ.get("SystemRoot") or r"C:\Windows"
    candidate = Path(windir) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    if candidate.is_file():
        return str(candidate)
    return None


def _resolve_shell_mode(shell_mode: ShellMode | None) -> ShellMode:
    if shell_mode is None:
        raw = os.environ.get("COLAB_WORKER_SHELL", "").strip().lower()
        if not raw:
            return DEFAULT_SHELL_MODE
        candidate = raw
    else:
        candidate = str(shell_mode).strip().lower()
    if candidate not in ALL_SHELL_MODES:
        raise ValueError(
            f"Invalid shell_mode {candidate!r}; expected one of {sorted(ALL_SHELL_MODES)}."
        )
    return candidate  # type: ignore[return-value]


def _is_windowsapps_dir(entry: str) -> bool:
    """Return True when ``entry`` refers to the Microsoft Store WindowsApps alias directory."""
    norm = entry.strip().strip('"').replace("/", "\\").lower()
    return "microsoft\\windowsapps" in norm


def _build_bash_env(
    *,
    using_git_bash: bool,
    base_env: Mapping[str, str] | None = None,
    sys_executable: str | None = None,
    is_windows: bool | None = None,
) -> dict[str, str]:
    """Build the child environment for non-``read_only`` ``bash`` execution."""
    env = dict(os.environ if base_env is None else base_env)
    on_windows = (os.name == "nt") if is_windows is None else is_windows
    if on_windows:
        path_key = next((k for k in env if k.upper() == "PATH"), "PATH")
        raw_path = env.get(path_key, "")
        entries = [e for e in raw_path.split(";") if e != ""]
        first_wa_py = next(
            (
                i
                for i, e in enumerate(entries)
                if _is_windowsapps_dir(e)
                and os.path.isfile(os.path.join(e.strip().strip('"'), "python.exe"))
            ),
            None,
        )
        first_wa = (
            first_wa_py
            if first_wa_py is not None
            else next((i for i, e in enumerate(entries) if _is_windowsapps_dir(e)), None)
        )
        first_real = next(
            (
                i
                for i, e in enumerate(entries)
                if not _is_windowsapps_dir(e)
                and os.path.isfile(os.path.join(e.strip().strip('"'), "python.exe"))
            ),
            None,
        )
        if first_real is not None:
            # Leave PATH untouched unless a WindowsApps python.exe stub shadows the real Python.
            if first_wa_py is not None and first_wa_py < first_real:
                real_entry = entries.pop(first_real)
                entries.insert(first_wa_py, real_entry)
                env[path_key] = ";".join(entries)
        else:
            py_dir = str(Path(sys_executable or sys.executable).resolve().parent)
            py_dir_cmp = os.path.normcase(os.path.normpath(py_dir))
            already_present = any(
                os.path.normcase(os.path.normpath(e.strip().strip('"'))) == py_dir_cmp
                for e in entries
            )
            if not already_present:
                if first_wa is not None:
                    entries.insert(first_wa, py_dir)
                else:
                    entries.append(py_dir)
                env[path_key] = ";".join(entries)
        if using_git_bash:
            env["MSYS_NO_PATHCONV"] = "1"
            env["MSYS2_ARG_CONV_EXCL"] = "*"
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
    return env


def _parse_batch_query(raw_query: str) -> tuple[str, str, str | None, str | None, bool, bool]:
    """Parse a ``batch_search`` query without mangling regex backslashes.

    Returns ``(mode, body, in_path, glob_pattern, ignore_case, no_ignore)``.
    """
    stripped = raw_query.strip()
    mode = "text"
    rest = stripped
    for prefix in ("re:", "text:", "glob:", "git:"):
        if stripped.startswith(prefix):
            mode = prefix[:-1]
            rest = stripped[len(prefix) :].strip()
            break

    if mode == "git":
        return mode, rest, None, None, False, False

    tokens = _split_raw_tokens(rest)
    in_path: str | None = None
    glob_pattern: str | None = None
    ignore_case = False
    no_ignore = False
    body_tokens: list[str] = []

    for tok in tokens:
        if tok == "-i":
            ignore_case = True
        elif tok == "-u":
            no_ignore = True
        elif tok.startswith("in:") and len(tok) > 3:
            in_path = tok[3:]
        elif tok.startswith("glob:") and len(tok) > 5:
            glob_pattern = tok[5:]
        else:
            body_tokens.append(tok)

    return mode, " ".join(body_tokens), in_path, glob_pattern, ignore_case, no_ignore


def register_builtin_tools(
    registry: ToolRegistry,
    allowed_roots: Sequence[str | Path],
    *,
    include_batch_search_alias: bool = False,
    rg_binary: str | None = None,
    shell_mode: ShellMode | None = None,
    process_tracker: ProcessTracker | None = None,
) -> PathJail:
    """Register Claude/Codex standard built-in tools into ``registry``.

    Splits ``read_jail`` (primary + extra reference roots) from ``write_jail``
    (strictly ``allowed_roots[0]``) so extra cross-directory reference roots
    cannot be mutated. Returns ``read_jail``.
    """
    read_jail = PathJail(allowed_roots)
    write_jail = PathJail([allowed_roots[0]])
    effective_shell_mode = _resolve_shell_mode(shell_mode)

    def read_file(
        path: str,
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> str:
        target = read_jail.resolve(path, prefer_existing=True)
        if not target.exists():
            raise FileNotFoundError(f"File not found: '{path}'.")
        if target.is_dir():
            raise IsADirectoryError(f"Path is a directory, not a file: '{path}'.")

        raw_bytes = target.read_bytes()
        text = raw_bytes.decode("utf-8", errors="replace")
        lines = text.splitlines()
        total = len(lines)
        if total == 0:
            return "(empty file)"

        start = 1 if start_line is None else max(1, start_line)
        end = total if end_line is None else min(total, end_line)
        if start > total:
            return f"(start_line {start} exceeds file length of {total} lines)"
        if end < start:
            return f"(invalid line range: start_line={start} > end_line={end})"

        out_lines: list[str] = []
        used_bytes = 0
        truncated = False
        shown_end = start - 1
        for lineno in range(start, end + 1):
            formatted = f"{lineno}: {lines[lineno - 1]}"
            line_bytes = len((formatted + "\n").encode("utf-8", errors="replace"))
            if len(out_lines) >= MAX_READ_LINES or (out_lines and used_bytes + line_bytes > MAX_READ_BYTES):
                truncated = True
                break
            if not out_lines and line_bytes > MAX_READ_BYTES:
                formatted = formatted.encode("utf-8", errors="replace")[:MAX_READ_BYTES].decode(
                    "utf-8", errors="replace"
                )
                out_lines.append(formatted)
                shown_end = lineno
                truncated = True
                break
            out_lines.append(formatted)
            used_bytes += line_bytes
            shown_end = lineno

        body = "\n".join(out_lines)
        if truncated or shown_end < total:
            reason = (
                f" (truncated at limit {MAX_READ_LINES} lines / {MAX_READ_BYTES} bytes)"
                if truncated
                else ""
            )
            body += f"\n[Showing lines {start}-{shown_end} of {total}{reason}]"
        return body

    async def grep(
        pattern: str,
        path: str = ".",
        glob: str | None = None,
        fixed_strings: bool = False,
        ignore_case: bool = False,
        max_bytes: int = MAX_SEARCH_BYTES,
    ) -> str:
        rg_bin = _require_rg(rg_binary)
        target = read_jail.resolve(path, prefer_existing=True)
        if not target.exists():
            raise FileNotFoundError(f"Search path not found: '{path}'.")
        root = read_jail.root_for(target)
        rel_target = os.path.relpath(str(target), str(root))

        argv = [rg_bin, "--line-number", "--no-heading", "--color", "never"]
        if fixed_strings:
            argv.append("--fixed-strings")
        if ignore_case:
            argv.append("--ignore-case")
        if glob:
            argv.extend(["--glob", glob])
        argv.extend(["--", pattern, rel_target])

        rc, stdout, stderr, timed_out = await asyncio.to_thread(
            _run_subprocess_sync,
            argv,
            cwd=root,
            timeout_s=DEFAULT_BASH_TIMEOUT_S,
            shell=False,
            tracker=process_tracker,
        )
        if timed_out:
            return f"grep timed out after {DEFAULT_BASH_TIMEOUT_S:.1f}s."
        if rc == 1:
            return "(no matches)"
        if rc >= 2:
            err = stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"rg failed (exit {rc}): {err}")
        text = stdout.decode("utf-8", errors="replace").strip()
        cap = max(1, max_bytes)
        return _truncate_search_text(text, cap) if text else "(no matches)"

    async def glob_files(
        pattern: str | None = None,
        path: str = ".",
        max_bytes: int = MAX_SEARCH_BYTES,
    ) -> str:
        rg_bin = _require_rg(rg_binary)
        target = read_jail.resolve(path, prefer_existing=True)
        if not target.exists():
            raise FileNotFoundError(f"Glob path not found: '{path}'.")
        root = read_jail.root_for(target)
        rel_target = os.path.relpath(str(target), str(root))

        argv = [rg_bin, "--files", "--color", "never"]
        if pattern:
            argv.extend(["--glob", pattern])
        argv.append(rel_target)

        rc, stdout, stderr, timed_out = await asyncio.to_thread(
            _run_subprocess_sync,
            argv,
            cwd=root,
            timeout_s=DEFAULT_BASH_TIMEOUT_S,
            shell=False,
            tracker=process_tracker,
        )
        if timed_out:
            return f"glob timed out after {DEFAULT_BASH_TIMEOUT_S:.1f}s."
        if rc == 1:
            return "(no matching files)"
        if rc >= 2:
            err = stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"rg --files failed (exit {rc}): {err}")
        text = stdout.decode("utf-8", errors="replace").strip()
        cap = max(1, max_bytes)
        return _truncate_search_text(text, cap) if text else "(no matching files)"

    async def run_readonly_git(argv: list[str], cwd: Path, timeout_s: float) -> str:
        validated = validate_readonly_git_argv(argv)
        git_bin = _require_git()
        exec_argv = [git_bin, *validated[1:]]
        rc, stdout, stderr, timed_out = await asyncio.to_thread(
            _run_subprocess_sync,
            exec_argv,
            cwd=cwd,
            timeout_s=timeout_s,
            env=build_sanitized_git_env(),
            shell=False,
            tracker=process_tracker,
        )
        return _format_process_output(rc, stdout, stderr, timed_out, timeout_s, MAX_BASH_OUTPUT_BYTES)

    async def bash(
        command: str,
        cwd: str | None = None,
        timeout_s: float = DEFAULT_BASH_TIMEOUT_S,
    ) -> str:
        clamped_timeout = max(1.0, min(float(timeout_s), MAX_BASH_TIMEOUT_S))
        target_cwd = read_jail.resolve(cwd if cwd is not None else ".", prefer_existing=True)
        if not target_cwd.exists() or not target_cwd.is_dir():
            raise NotADirectoryError(f"Working directory does not exist or is not a directory: '{cwd}'.")

        if registry.permission_mode == "read_only":
            for meta in _SHELL_METACHAR_TOKENS:
                if meta in command:
                    raise PermissionError(
                        f"Shell metacharacter {meta!r} is not permitted in read_only mode. "
                        "Use grep, glob, or read_file for file inspection and searching; "
                        "read_only bash allows ONLY bare read-only git subcommands "
                        f"({', '.join(sorted(ALLOWED_GIT_SUBCOMMANDS))}) with NO pipes (|), "
                        "chaining (;, &&), redirection (>), or 'git -C'."
                    )
            argv = _split_raw_tokens(command)
            return await run_readonly_git(argv, target_cwd, clamped_timeout)

        if os.name == "nt":
            if effective_shell_mode == "bash":
                win_bash = _resolve_windows_bash()
                if not win_bash:
                    raise FileNotFoundError("Git Bash not found on host (shell_mode='bash').")
                rc, stdout, stderr, timed_out = await asyncio.to_thread(
                    _run_subprocess_sync,
                    [win_bash, "-c", command],
                    cwd=target_cwd,
                    timeout_s=clamped_timeout,
                    env=_build_bash_env(using_git_bash=True),
                    shell=False,
                    tracker=process_tracker,
                )
            elif effective_shell_mode == "powershell":
                ps_bin = _resolve_windows_powershell()
                if not ps_bin:
                    raise FileNotFoundError("Windows PowerShell not found on host (shell_mode='powershell').")
                rc, stdout, stderr, timed_out = await asyncio.to_thread(
                    _run_subprocess_sync,
                    [ps_bin, "-NoProfile", "-NonInteractive", "-Command", _PS_UTF8_PREFIX + command],
                    cwd=target_cwd,
                    timeout_s=clamped_timeout,
                    env=_build_bash_env(using_git_bash=False),
                    shell=False,
                    tracker=process_tracker,
                )
            else:
                win_bash = _resolve_windows_bash()
                if win_bash:
                    rc, stdout, stderr, timed_out = await asyncio.to_thread(
                        _run_subprocess_sync,
                        [win_bash, "-c", command],
                        cwd=target_cwd,
                        timeout_s=clamped_timeout,
                        env=_build_bash_env(using_git_bash=True),
                        shell=False,
                        tracker=process_tracker,
                    )
                else:
                    ps_bin = _resolve_windows_powershell()
                    if not ps_bin:
                        raise FileNotFoundError(
                            "Neither Git Bash nor Windows PowerShell was found on host."
                        )
                    rc, stdout, stderr, timed_out = await asyncio.to_thread(
                        _run_subprocess_sync,
                        [ps_bin, "-NoProfile", "-NonInteractive", "-Command", _PS_UTF8_PREFIX + command],
                        cwd=target_cwd,
                        timeout_s=clamped_timeout,
                        env=_build_bash_env(using_git_bash=False),
                        shell=False,
                        tracker=process_tracker,
                    )
            return _format_process_output(
                rc, stdout, stderr, timed_out, clamped_timeout, MAX_BASH_OUTPUT_BYTES
            )

        if effective_shell_mode == "powershell":
            pwsh_bin = shutil.which("pwsh") or shutil.which("powershell")
            if not pwsh_bin:
                raise FileNotFoundError("PowerShell ('pwsh') not found on host (shell_mode='powershell').")
            rc, stdout, stderr, timed_out = await asyncio.to_thread(
                _run_subprocess_sync,
                [pwsh_bin, "-NoProfile", "-NonInteractive", "-Command", command],
                cwd=target_cwd,
                timeout_s=clamped_timeout,
                shell=False,
                tracker=process_tracker,
            )
        else:
            bash_bin = shutil.which("bash")
            if bash_bin:
                rc, stdout, stderr, timed_out = await asyncio.to_thread(
                    _run_subprocess_sync,
                    [bash_bin, "-c", command],
                    cwd=target_cwd,
                    timeout_s=clamped_timeout,
                    shell=False,
                    tracker=process_tracker,
                )
            else:
                rc, stdout, stderr, timed_out = await asyncio.to_thread(
                    _run_subprocess_sync,
                    command,
                    cwd=target_cwd,
                    timeout_s=clamped_timeout,
                    shell=True,
                    tracker=process_tracker,
                )
        return _format_process_output(rc, stdout, stderr, timed_out, clamped_timeout, MAX_BASH_OUTPUT_BYTES)

    def edit_file(
        path: str,
        target: str,
        replacement: str,
        replace_all: bool = False,
    ) -> str:
        if not target:
            raise ValueError("edit_file target must be a non-empty string.")
        file_path = write_jail.resolve(path, prefer_existing=True)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: '{path}'.")
        if file_path.is_dir():
            raise IsADirectoryError(f"Path is a directory, not a file: '{path}'.")
        with file_path.open("r", encoding="utf-8", newline="") as handle:
            content = handle.read()
        count = content.count(target)
        if count == 0:
            raise ValueError(f"Target snippet not found in '{path}'.")
        if replace_all:
            updated = content.replace(target, replacement)
            applied = count
        else:
            if count > 1:
                raise ValueError(
                    f"Target snippet matched {count} locations in '{path}'; "
                    "provide more surrounding context or set replace_all=true."
                )
            updated = content.replace(target, replacement, 1)
            applied = 1
        with file_path.open("w", encoding="utf-8", newline="") as handle:
            handle.write(updated)
        return f"Updated '{path}' ({applied} replacement{'s' if applied != 1 else ''})."

    def write_file(path: str, content: str, overwrite: bool = False) -> str:
        file_path = write_jail.resolve(path, prefer_existing=False)
        if file_path.exists() and not overwrite:
            raise FileExistsError(f"File already exists: '{path}' (set overwrite=true to replace).")
        if file_path.exists() and file_path.is_dir():
            raise IsADirectoryError(f"Path is a directory, not a file: '{path}'.")
        file_path.parent.mkdir(parents=True, exist_ok=True)
        with file_path.open("w", encoding="utf-8", newline="") as handle:
            handle.write(content)
        return f"Wrote '{path}' ({len(content.encode('utf-8'))} bytes)."

    async def batch_search(
        queries: list[str],
        cwd: str | None = None,
        maxBytes: int = MAX_SEARCH_BYTES,
    ) -> str:
        base_cwd = read_jail.resolve(cwd if cwd is not None else ".", prefer_existing=True)
        if not base_cwd.exists() or not base_cwd.is_dir():
            raise NotADirectoryError(f"Search cwd not found or not a directory: '{cwd}'.")
        base_root = read_jail.root_for(base_cwd)
        base_rel = os.path.relpath(str(base_cwd), str(base_root))
        cap = max(1, maxBytes)

        sections: list[str] = []
        for raw_q in queries:
            mode, body, in_path, glob_pat, ignore_case, no_ignore = _parse_batch_query(raw_q)
            header = f"=== Query: {raw_q} ==="
            if mode == "git":
                for meta in _SHELL_METACHAR_TOKENS:
                    if meta in body:
                        raise PermissionError(
                            f"Shell metacharacter {meta!r} is not permitted in batch_search git query."
                        )
                git_tokens = _split_raw_tokens(body)
                if not git_tokens or git_tokens[0] != "git":
                    git_tokens = ["git", *git_tokens]
                result = await run_readonly_git(git_tokens, base_cwd, DEFAULT_BASH_TIMEOUT_S)
                sections.append(f"{header}\n{result}")
                continue

            if in_path is not None:
                target_path = in_path
            else:
                target_path = base_rel

            if mode == "glob":
                result = await glob_files(pattern=body or glob_pat, path=target_path, max_bytes=cap)
                sections.append(f"{header}\n{result}")
                continue

            rg_bin = _require_rg(rg_binary)
            target = read_jail.resolve(target_path, prefer_existing=True)
            if not target.exists():
                sections.append(f"{header}\n(path not found: {target_path})")
                continue
            root = read_jail.root_for(target)
            rel_target = os.path.relpath(str(target), str(root))
            argv = [rg_bin, "--line-number", "--no-heading", "--color", "never"]
            if mode == "text":
                argv.append("--fixed-strings")
            if ignore_case:
                argv.append("--ignore-case")
            if no_ignore:
                argv.append("--no-ignore")
            if glob_pat:
                argv.extend(["--glob", glob_pat])
            argv.extend(["--", body, rel_target])

            rc, stdout, stderr, timed_out = await asyncio.to_thread(
                _run_subprocess_sync,
                argv,
                cwd=root,
                timeout_s=DEFAULT_BASH_TIMEOUT_S,
                shell=False,
                tracker=process_tracker,
            )
            if timed_out:
                result = f"(timed out after {DEFAULT_BASH_TIMEOUT_S:.1f}s)"
            elif rc == 1:
                result = "(no matches)"
            elif rc >= 2:
                err = stderr.decode("utf-8", errors="replace").strip()
                result = f"(rg error exit {rc}: {err})"
            else:
                out_text = stdout.decode("utf-8", errors="replace").strip()
                result = out_text if out_text else "(no matches)"
            sections.append(f"{header}\n{result}")

        combined = "\n\n".join(sections)
        return _truncate_search_text(combined, cap)

    coding_only: frozenset[PermissionMode] = frozenset({"coding"})

    registry.register(
        ToolSpec(
            name="read_file",
            description=(
                "Read a UTF-8 file inside the workspace with 1-indexed line numbers "
                f"(capped at {MAX_READ_LINES} lines / {MAX_READ_BYTES} bytes)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path inside the workspace root."},
                    "start_line": {"type": "integer", "minimum": 1},
                    "end_line": {"type": "integer", "minimum": 1},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
            handler=read_file,
            allowed_modes=ALL_PERMISSION_MODES,
            is_builtin=True,
            loading="eager",
        )
    )
    registry.register(
        ToolSpec(
            name="grep",
            description=(
                "Search file contents using ripgrep (rg). Preserves regex backslashes verbatim "
                f"(output capped at {MAX_SEARCH_BYTES} bytes by default)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex or literal search pattern."},
                    "path": {"type": "string", "default": "."},
                    "glob": {"type": "string"},
                    "fixed_strings": {"type": "boolean", "default": False},
                    "ignore_case": {"type": "boolean", "default": False},
                    "max_bytes": {"type": "integer", "minimum": 1, "default": MAX_SEARCH_BYTES},
                },
                "required": ["pattern"],
                "additionalProperties": False,
            },
            handler=grep,
            allowed_modes=ALL_PERMISSION_MODES,
            is_builtin=True,
            loading="eager",
        )
    )
    registry.register(
        ToolSpec(
            name="glob",
            description="List files inside the workspace using ripgrep (rg --files).",
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Optional glob pattern filter."},
                    "path": {"type": "string", "default": "."},
                    "max_bytes": {"type": "integer", "minimum": 1, "default": MAX_SEARCH_BYTES},
                },
                "additionalProperties": False,
            },
            handler=glob_files,
            allowed_modes=ALL_PERMISSION_MODES,
            is_builtin=True,
            loading="eager",
        )
    )
    if registry.permission_mode == "read_only":
        bash_description = (
            "Read-only git query ONLY (NOT a shell). Accepts ONLY a single bare "
            "'git <subcommand>' where subcommand is one of: status, log, diff, show, "
            "ls-files, rev-parse, branch, grep. Forbidden: non-git commands, pipes (|), "
            "chaining (&&, ;), redirection (>), '-C'. Use glob, grep, or read_file for "
            "file inspection."
        )
        bash_command_description = (
            "Single bare read-only git command, e.g. 'git status' or 'git log -n 5'."
        )
    else:
        shell_hint = ""
        if effective_shell_mode == "powershell":
            shell_hint = (
                " Uses PowerShell 5.1 (PowerShell syntax; UTF-8 output; use 'python' or 'py -3')."
                if os.name == "nt"
                else " Uses PowerShell (pwsh syntax)."
            )
        elif os.name == "nt":
            if _resolve_windows_bash():
                shell_hint = (
                    " Uses Git Bash (POSIX shell syntax; use 'python' or 'py -3', not 'python3')."
                )
            elif effective_shell_mode == "bash":
                shell_hint = " Requires Git Bash (shell_mode='bash'; not found on host)."
            else:
                shell_hint = (
                    " Uses PowerShell 5.1 (bash not found on host; PowerShell syntax; UTF-8 output; use 'python' or 'py -3')."
                )
        bash_description = f"Execute a shell command inside the jailed workspace cwd.{shell_hint}"
        bash_command_description = "Shell command to execute inside cwd."

    registry.register(
        ToolSpec(
            name="bash",
            description=bash_description,
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": bash_command_description},
                    "cwd": {"type": "string"},
                    "timeout_s": {
                        "type": "number",
                        "minimum": 1,
                        "maximum": MAX_BASH_TIMEOUT_S,
                        "default": DEFAULT_BASH_TIMEOUT_S,
                    },
                },
                "required": ["command"],
                "additionalProperties": False,
            },
            handler=bash,
            allowed_modes=ALL_PERMISSION_MODES,
            is_builtin=True,
            loading="eager",
        )
    )
    registry.register(
        ToolSpec(
            name="edit_file",
            description="Replace a unique exact-match text snippet inside a workspace file (coding mode only).",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "target": {"type": "string"},
                    "replacement": {"type": "string"},
                    "replace_all": {"type": "boolean", "default": False},
                },
                "required": ["path", "target", "replacement"],
                "additionalProperties": False,
            },
            handler=edit_file,
            allowed_modes=coding_only,
            is_builtin=True,
            loading="eager",
        )
    )
    registry.register(
        ToolSpec(
            name="write_file",
            description="Write UTF-8 text to a file inside the workspace (coding mode only).",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "overwrite": {"type": "boolean", "default": False},
                },
                "required": ["path", "content"],
                "additionalProperties": False,
            },
            handler=write_file,
            allowed_modes=coding_only,
            is_builtin=True,
            loading="eager",
        )
    )

    if include_batch_search_alias:
        registry.register(
            ToolSpec(
                name="batch_search",
                description=(
                    "Compatibility alias executing batched text:/re:/glob:/git: queries "
                    f"(capped at {MAX_SEARCH_BYTES} bytes)."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "queries": {
                            "type": "array",
                            "items": {"type": "string"},
                            "minItems": 1,
                        },
                        "cwd": {"type": "string"},
                        "maxBytes": {"type": "integer", "minimum": 1, "default": MAX_SEARCH_BYTES},
                    },
                    "required": ["queries"],
                    "additionalProperties": False,
                },
                handler=batch_search,
                allowed_modes=ALL_PERMISSION_MODES,
                is_builtin=True,
                loading="eager",
            )
        )

    return read_jail
