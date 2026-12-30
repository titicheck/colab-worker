"""Built-in Claude/Codex standard primitives backed by ripgrep and strict path/git jails."""

from __future__ import annotations

import asyncio
import contextvars
import ctypes
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, NamedTuple, NoReturn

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
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        "CONIN$",
        "CONOUT$",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
_MAX_BATCH_SEARCH_QUERIES = 32
_READONLY_GIT_FLAGS: dict[str, tuple[frozenset[str], frozenset[str], frozenset[str]]] = {
    # subcommand -> (boolean_flags, value_flags, eq_value_flags)
    "status": (
        frozenset(
            {
                "-s", "--short", "-b", "--branch", "--porcelain", "-z",
                "-v", "--verbose", "--long", "--show-stash", "--ignored",
                "--ahead-behind", "--no-ahead-behind", "--renames", "--no-renames",
                "--no-optional-locks",
            }
        ),
        frozenset(),
        frozenset({"--porcelain", "--untracked-files", "--ignored", "--ignore-submodules"}),
    ),
    "diff": (
        frozenset(
            {
                "--cached", "--staged", "--stat", "--numstat", "--shortstat", "--summary",
                "--name-only", "--name-status", "--check", "--patch", "-p", "--no-patch",
                "-s", "--raw", "--binary", "--minimal", "--patience", "--histogram",
                "--ignore-all-space", "-w", "--ignore-space-change", "-b",
                "--ignore-space-at-eol", "--ignore-blank-lines", "--no-color",
                "--no-ext-diff", "--no-textconv", "--no-renames", "-M", "--find-renames",
                "-C", "--find-copies", "--compact-summary", "--dirstat", "--exit-code",
                "--quiet", "-q", "-R", "--full-index", "--abbrev",
            }
        ),
        frozenset({"-U", "--unified", "-S", "-G"}),
        frozenset(
            {
                "--stat", "--unified", "--diff-filter", "--word-diff", "--color",
                "--find-renames", "--find-copies", "--dirstat", "--abbrev",
                "--src-prefix", "--dst-prefix", "--inter-hunk-context",
            }
        ),
    ),
    "log": (
        frozenset(
            {
                "--oneline", "--stat", "--numstat", "--shortstat", "--summary",
                "--name-only", "--name-status", "--patch", "-p", "--no-patch", "-s",
                "--graph", "--decorate", "--no-decorate", "--all", "--branches",
                "--tags", "--remotes", "--first-parent", "--merges", "--no-merges",
                "--reverse", "--date-order", "--topo-order", "--author-date-order",
                "--abbrev-commit", "--no-abbrev-commit", "--follow", "--no-color",
                "--no-ext-diff", "--no-textconv", "--full-history",
                "--simplify-by-decoration", "--left-right", "--cherry-pick",
                "--cherry-mark", "--boundary", "--relative-date", "-v", "--verbose", "--raw",
            }
        ),
        frozenset(
            {
                "-n", "--max-count", "--skip", "--since", "--after", "--until", "--before",
                "--author", "--committer", "--grep", "--format", "--pretty", "--date",
                "-U", "--unified", "-S", "-G", "--encoding",
            }
        ),
        frozenset(
            {
                "--max-count", "--skip", "--since", "--after", "--until", "--before",
                "--author", "--committer", "--grep", "--format", "--pretty", "--date",
                "--decorate", "--color", "--diff-filter", "--unified", "--abbrev", "--encoding",
            }
        ),
    ),
    "show": (
        frozenset(
            {
                "--stat", "--numstat", "--shortstat", "--summary", "--name-only",
                "--name-status", "--patch", "-p", "--no-patch", "-s", "--oneline",
                "--no-color", "--no-ext-diff", "--no-textconv", "--abbrev-commit",
                "--binary", "--raw", "--compact-summary", "--ignore-all-space", "-w",
                "--ignore-space-change", "-b", "--quiet", "-q",
            }
        ),
        frozenset({"--format", "--pretty", "--date", "-U", "--unified", "--encoding"}),
        frozenset({"--format", "--pretty", "--date", "--color", "--unified", "--abbrev", "--encoding"}),
    ),
    "rev-parse": (
        frozenset(
            {
                "--short", "--abbrev-ref", "--symbolic", "--symbolic-full-name",
                "--show-toplevel", "--show-superproject-working-tree", "--show-prefix",
                "--is-inside-work-tree", "--is-inside-git-dir", "--is-bare-repository",
                "--verify", "--quiet", "-q", "--all", "--branches", "--tags",
                "--remotes", "--heads",
            }
        ),
        frozenset(),
        frozenset({"--short", "--abbrev-ref"}),
    ),
    "branch": (
        frozenset(
            {
                "-l", "--list", "-a", "--all", "-r", "--remotes",
                "-v", "-vv", "--verbose", "--show-current", "--no-color",
                "--abbrev", "--no-abbrev", "--column", "--no-column",
            }
        ),
        frozenset({"--sort", "--format", "--contains", "--no-contains", "--merged", "--no-merged", "--points-at"}),
        frozenset(
            {
                "--sort", "--format", "--color", "--abbrev",
                "--contains", "--no-contains", "--merged", "--no-merged", "--points-at",
            }
        ),
    ),
    "ls-files": (
        frozenset(
            {
                "-c", "--cached", "-d", "--deleted", "-m", "--modified", "-o", "--others",
                "-i", "--ignored", "-s", "--stage", "-u", "--unmerged", "-k", "--killed",
                "-z", "-t", "-v", "--exclude-standard", "--full-name", "--error-unmatch",
                "--directory", "--no-empty-directory", "--deduplicate",
            }
        ),
        frozenset(),
        frozenset({"--exclude"}),
    ),
    "grep": (
        frozenset(
            {
                "-n", "--line-number", "-i", "--ignore-case", "-w", "--word-regexp",
                "-v", "--invert-match", "-l", "--files-with-matches",
                "-L", "--files-without-match", "-c", "--count",
                "-E", "--extended-regexp", "-F", "--fixed-strings",
                "-G", "--basic-regexp", "-P", "--perl-regexp", "-I", "-h", "-H",
                "--no-filename", "--with-filename", "--heading", "--no-heading",
                "--full-name", "--only-matching", "-o", "--untracked", "--cached",
                "--break", "--no-color", "--quiet", "-q", "-z", "--null",
                "--show-function", "-p", "--function-context", "-W",
            }
        ),
        frozenset({"-e", "--regexp", "-m", "--max-count", "-A", "--after-context", "-B", "--before-context", "-C", "--context"}),
        frozenset({"--regexp", "--max-count", "--after-context", "--before-context", "--context", "--color"}),
    ),
}
_ALLOWED_GIT_ENV_VARS: frozenset[str] = frozenset(
    {
        "PATH",
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "PATHEXT",
        "TEMP",
        "TMP",
        "TMPDIR",
        "HOME",
        "USERPROFILE",
        "HOMEDRIVE",
        "HOMEPATH",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TERM",
        "TZ",
    }
)
_SHELL_METACHAR_TOKENS: tuple[str, ...] = (";", "|", "&", ">", "<", "`", "$(", "\n", "\r")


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

    def _validate_windows_segments(self, raw_path: str, segments: Sequence[str]) -> None:
        for seg in segments:
            if seg in ("", ".", ".."):
                continue
            if seg.endswith(".") or seg.endswith(" "):
                raise PermissionError(
                    f"Invalid Windows path segment (trailing dot or space): '{raw_path}'."
                )
            stem = seg.split(".", 1)[0].rstrip(" ").upper()
            if stem in _WINDOWS_RESERVED_NAMES:
                raise PermissionError(f"Reserved Windows device name disallowed: '{raw_path}'.")

    def _validate_windows_post_resolve(self, raw_path: str, target_real: str) -> None:
        for root in self.allowed_roots:
            if _is_within_root(target_real, root):
                if os.path.normcase(target_real) != os.path.normcase(root):
                    rel = os.path.relpath(target_real, root)
                    self._validate_windows_segments(raw_path, re.split(r"[/\\]", rel))
                return

    def resolve(
        self,
        raw_path: str | Path,
        *,
        prefer_existing: bool = True,
        base_dir: Path | None = None,
    ) -> Path:
        """Resolve a relative or absolute path strictly inside ``allowed_roots``."""
        raw_str = str(raw_path)

        if os.name == "nt":
            drv, tail = os.path.splitdrive(raw_str)
            if drv and not tail.startswith(("\\", "/")):
                raise PermissionError(f"Drive-relative path disallowed: '{raw_str}'.")
            if ":" in tail:
                raise PermissionError(f"NTFS alternate data stream path disallowed: '{raw_str}'.")
            self._validate_windows_segments(raw_str, re.split(r"[/\\]", tail))

        # Explicitly check leading '/' / '\\' before Path.is_absolute(), because on Windows
        # paths like '/AGENTS.md' report is_absolute() == False (drive-relative).
        if raw_str.startswith("/") or raw_str.startswith("\\") or Path(raw_str).is_absolute():
            candidate_real = os.path.realpath(raw_str)
            if self._is_allowed(candidate_real):
                if os.name == "nt":
                    self._validate_windows_post_resolve(raw_str, candidate_real)
                return Path(candidate_real)
            self._reject(raw_str)

        if prefer_existing:
            search_roots: Sequence[str] = (
                [str(base_dir)] + list(self.allowed_roots)
                if base_dir is not None
                else self.allowed_roots
            )
            for root in search_roots:
                candidate_real = os.path.realpath(os.path.join(root, raw_str))
                if self._is_allowed(candidate_real) and os.path.exists(candidate_real):
                    if os.name == "nt":
                        self._validate_windows_post_resolve(raw_str, candidate_real)
                    return Path(candidate_real)

        fallback_real = os.path.realpath(os.path.join(self.allowed_roots[0], raw_str))
        if not self._is_allowed(fallback_real):
            self._reject(raw_str)
        if os.name == "nt":
            self._validate_windows_post_resolve(raw_str, fallback_real)
        return Path(fallback_real)

    def root_for(self, target: Path) -> Path:
        """Return the first allowed root containing ``target``."""
        target_real = os.path.realpath(str(target))
        for root in self.allowed_roots:
            if _is_within_root(target_real, root):
                return Path(root)
        return Path(self.allowed_roots[0])


def build_sanitized_git_env(
    base_env: Mapping[str, str] | None = None,
    *,
    ceiling_dir: str | Path | None = None,
) -> dict[str, str]:
    """Return a minimal positive-allowlist environment sealed for read-only git."""
    source = os.environ if base_env is None else base_env
    env = {k: v for k, v in source.items() if k.upper() in _ALLOWED_GIT_ENV_VARS}
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_ATTR_NOSYSTEM"] = "1"
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_OPTIONAL_LOCKS"] = "0"
    env["GIT_PAGER"] = "cat"
    env["PAGER"] = "cat"
    env["GIT_EDITOR"] = ":"
    env["GIT_SEQUENCE_EDITOR"] = ":"
    env["GIT_NO_REPLACE_OBJECTS"] = "1"
    if ceiling_dir is not None:
        env["GIT_CEILING_DIRECTORIES"] = str(ceiling_dir)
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


def _guard_git_path_token(
    tok: str,
    *,
    cwd: Path | None = None,
    read_jail: PathJail | None = None,
) -> None:
    if not tok:
        return
    if re.search(r"(?:^|[:/\\])\.\.(?:$|[/\\])", tok):
        raise PermissionError(f"Parent traversal path segment disallowed in read_only git: '{tok}'.")
    if ".." in tok:
        for operand in re.split(r"\.\.\.|\.\.", tok):
            if operand:
                _guard_git_path_token(operand, cwd=cwd, read_jail=read_jail)
        return
    if tok.startswith(":"):
        raise PermissionError(f"Git pathspec magic/prefix disallowed in read_only git: '{tok}'.")
    if tok.startswith("/") or tok.startswith("\\"):
        raise PermissionError(f"Absolute path outside workspace disallowed in read_only git: '{tok}'.")
    if _WINDOWS_DRIVE_RE.match(tok):
        raise PermissionError(f"Drive-prefixed path disallowed in read_only git: '{tok}'.")
    if ":" in tok:
        colon_idx = tok.find(":")
        path_part = tok[colon_idx + 1 :]
        if (
            path_part.startswith("/")
            or path_part.startswith("\\")
            or _WINDOWS_DRIVE_RE.match(path_part)
            or ".." in re.split(r"[/\\]", path_part)
        ):
            raise PermissionError(
                f"Traversal or absolute path inside revision spec disallowed in read_only git: '{tok}'."
            )
        if path_part and cwd is not None and read_jail is not None:
            candidate_real = os.path.realpath(os.path.join(str(cwd), path_part))
            if not read_jail._is_allowed(candidate_real):
                raise PermissionError(
                    f"Path inside revision spec escapes allowed roots in read_only git: '{tok}'."
                )
        return
    if cwd is not None and read_jail is not None:
        candidate_real = os.path.realpath(os.path.join(str(cwd), tok))
        if not read_jail._is_allowed(candidate_real):
            raise PermissionError(f"Path escapes allowed roots in read_only git: '{tok}'.")


def validate_readonly_git_argv(
    argv: list[str],
    *,
    cwd: Path | None = None,
    read_jail: PathJail | None = None,
) -> list[str]:
    """Validate that ``argv`` is a safe read-only git invocation against closed-world allowlists."""
    if not argv or argv[0] != "git":
        raise PermissionError(
            "Only bare read-only 'git' commands are permitted in read_only mode "
            f"(allowed: {sorted(ALLOWED_GIT_SUBCOMMANDS)}; no pipes, chaining, redirection, or 'git -C'). "
            "Use grep, glob, or read_file for file inspection and searching."
        )

    idx = 1
    while idx < len(argv) and argv[idx].startswith("-"):
        tok = argv[idx]
        if tok == "--no-pager":
            idx += 1
            continue
        hint = " Pass 'cwd' instead of 'git -C'." if tok == "-C" or tok.startswith("-C") else ""
        raise PermissionError(f"Disallowed global git option before subcommand: '{tok}'.{hint}")

    if idx >= len(argv):
        raise PermissionError("Missing git subcommand.")

    subcmd = argv[idx]
    if subcmd not in ALLOWED_GIT_SUBCOMMANDS:
        raise PermissionError(
            f"Git subcommand '{subcmd}' is not permitted in read_only mode. "
            f"Allowed: {sorted(ALLOWED_GIT_SUBCOMMANDS)}."
        )

    bool_flags, value_flags, eq_value_flags = _READONLY_GIT_FLAGS[subcmd]
    after_double_dash = False
    has_branch_list = False
    has_branch_positional = False
    has_grep_pattern = False
    guarded_pre_dd = subcmd in ("diff", "status", "ls-files", "log", "show", "rev-parse")

    pos = idx + 1
    while pos < len(argv):
        tok = argv[pos]
        pos += 1
        if after_double_dash:
            _guard_git_path_token(tok, cwd=cwd, read_jail=read_jail)
            continue
        if tok == "--":
            after_double_dash = True
            continue
        if tok.startswith("-") and tok != "-":
            if tok.startswith("--"):
                if "=" in tok:
                    flag_name = tok.split("=", 1)[0]
                    if flag_name not in value_flags and flag_name not in eq_value_flags:
                        raise PermissionError(f"Disallowed git flag: '{tok}'.")
                    if subcmd == "grep" and flag_name == "--regexp":
                        has_grep_pattern = True
                elif tok in bool_flags or tok in eq_value_flags:
                    if subcmd == "branch" and tok == "--list":
                        has_branch_list = True
                elif tok in value_flags:
                    if pos >= len(argv):
                        raise PermissionError(f"Missing value for git flag '{tok}'.")
                    pos += 1
                    if subcmd == "grep" and tok == "--regexp":
                        has_grep_pattern = True
                else:
                    raise PermissionError(f"Disallowed git flag: '{tok}'.")
            else:
                if tok in bool_flags:
                    if subcmd == "branch" and tok == "-l":
                        has_branch_list = True
                elif tok in value_flags:
                    if pos >= len(argv):
                        raise PermissionError(f"Missing value for git flag '{tok}'.")
                    pos += 1
                    if subcmd == "grep" and tok == "-e":
                        has_grep_pattern = True
                elif len(tok) > 2 and tok[:2] in value_flags:
                    if subcmd == "grep" and tok[:2] == "-e":
                        has_grep_pattern = True
                elif len(tok) > 2 and all(f"-{ch}" in bool_flags for ch in tok[1:]):
                    if subcmd == "branch" and "l" in tok[1:]:
                        has_branch_list = True
                else:
                    raise PermissionError(f"Disallowed git flag: '{tok}'.")
            continue

        # Positional argument before '--'.
        if subcmd == "branch":
            has_branch_positional = True
        elif subcmd == "grep":
            if not has_grep_pattern:
                has_grep_pattern = True  # Exempt regex pattern argument from path guard.
            else:
                _guard_git_path_token(tok, cwd=cwd, read_jail=read_jail)
        elif guarded_pre_dd:
            _guard_git_path_token(tok, cwd=cwd, read_jail=read_jail)

    if subcmd == "branch" and has_branch_positional and not has_branch_list:
        raise PermissionError(
            "Positional arguments to 'git branch' are disallowed without --list/-l in read_only mode."
        )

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


def _truncate_search_text(
    text: str,
    max_bytes: int,
    *,
    truncated: bool = False,
    raw_bytes: int | None = None,
) -> str:
    encoded = text.encode("utf-8", errors="replace")
    total_bytes = max(raw_bytes, len(encoded)) if raw_bytes is not None else len(encoded)
    if not truncated and len(encoded) <= max_bytes:
        return text
    if len(encoded) <= max_bytes:
        footer = f"\n... [truncated output: {total_bytes} bytes exceeded cap {max_bytes} bytes]"
        return text + footer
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
    footer = f"\n... [truncated output: {total_bytes} bytes exceeded cap {max_bytes} bytes]"
    return "\n".join(kept) + footer


_JOB_OBJECT_BASIC_ACCOUNTING_INFORMATION_CLASS = 1
_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
_JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
_PROCESS_SET_QUOTA = 0x0100
_PROCESS_TERMINATE = 0x0001

if os.name == "nt":
    from ctypes import wintypes

    class _JOBOBJECT_BASIC_ACCOUNTING_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("TotalUserTime", ctypes.c_int64),
            ("TotalKernelTime", ctypes.c_int64),
            ("ThisPeriodTotalUserTime", ctypes.c_int64),
            ("ThisPeriodTotalKernelTime", ctypes.c_int64),
            ("TotalPageFaultCount", wintypes.DWORD),
            ("TotalProcesses", wintypes.DWORD),
            ("ActiveProcesses", wintypes.DWORD),
            ("TotalTerminatedProcesses", wintypes.DWORD),
        ]

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    _KERNEL32: Any = ctypes.WinDLL("kernel32", use_last_error=True)
    _KERNEL32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    _KERNEL32.CreateJobObjectW.restype = wintypes.HANDLE
    _KERNEL32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    _KERNEL32.SetInformationJobObject.restype = wintypes.BOOL
    _KERNEL32.QueryInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    _KERNEL32.QueryInformationJobObject.restype = wintypes.BOOL
    _KERNEL32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _KERNEL32.TerminateJobObject.restype = wintypes.BOOL
    _KERNEL32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _KERNEL32.AssignProcessToJobObject.restype = wintypes.BOOL
    _KERNEL32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _KERNEL32.OpenProcess.restype = wintypes.HANDLE
    _KERNEL32.CloseHandle.argtypes = [wintypes.HANDLE]
    _KERNEL32.CloseHandle.restype = wintypes.BOOL
else:
    _KERNEL32 = None


class _WindowsJobHandle:
    """Lock-protected idempotent Win32 Job Object handle with KILL_ON_JOB_CLOSE."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._handle: int | None = None
        self._assigned = False
        if os.name != "nt" or _KERNEL32 is None:
            return
        handle = _KERNEL32.CreateJobObjectW(None, None)
        if not handle:
            return
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = _KERNEL32.SetInformationJobObject(
            handle,
            _JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            try:
                _KERNEL32.CloseHandle(handle)
            except Exception:
                pass
            return
        self._handle = handle

    def assign(self, pid: int) -> bool:
        if os.name != "nt" or _KERNEL32 is None:
            return False
        with self._lock:
            handle = self._handle
            if handle is None:
                return False
            proc_handle = _KERNEL32.OpenProcess(
                _PROCESS_SET_QUOTA | _PROCESS_TERMINATE,
                False,
                int(pid),
            )
            if not proc_handle:
                self._handle = None
                try:
                    _KERNEL32.CloseHandle(handle)
                except Exception:
                    pass
                return False
            try:
                ok = bool(_KERNEL32.AssignProcessToJobObject(handle, proc_handle))
            finally:
                try:
                    _KERNEL32.CloseHandle(proc_handle)
                except Exception:
                    pass
            if not ok:
                self._handle = None
                try:
                    _KERNEL32.CloseHandle(handle)
                except Exception:
                    pass
                return False
            self._assigned = True
            return True

    def close(self) -> bool:
        """Close the Job Object handle once (thread-safe). Returns True if assigned."""
        with self._lock:
            handle = self._handle
            assigned = self._assigned
            self._handle = None
        if handle is not None and _KERNEL32 is not None:
            try:
                if assigned:
                    _KERNEL32.TerminateJobObject(handle, 1)
                    acct = _JOBOBJECT_BASIC_ACCOUNTING_INFORMATION()
                    deadline = time.monotonic() + 0.5
                    while True:
                        ok = bool(
                            _KERNEL32.QueryInformationJobObject(
                                handle,
                                _JOB_OBJECT_BASIC_ACCOUNTING_INFORMATION_CLASS,
                                ctypes.byref(acct),
                                ctypes.sizeof(acct),
                                None,
                            )
                        )
                        if not ok or acct.ActiveProcesses == 0:
                            break
                        if time.monotonic() >= deadline:
                            break
                        time.sleep(0.005)
            except Exception:
                pass
            finally:
                try:
                    _KERNEL32.CloseHandle(handle)
                except Exception:
                    pass
        return assigned


def _kill_process_tree(
    proc: subprocess.Popen[bytes],
    job_handle: _WindowsJobHandle | None = None,
) -> None:
    if os.name == "nt":
        if job_handle is not None and job_handle.close():
            pass
        else:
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
        self._jobs: dict[subprocess.Popen[bytes], _WindowsJobHandle] = {}
        self._children: set[ProcessTracker] = set()
        self._parent: ProcessTracker | None = None

    @property
    def is_cancelled(self) -> bool:
        with self._lock:
            return self._cancelled

    @property
    def active_count(self) -> int:
        with self._lock:
            count = len(self._active)
            children = list(self._children)
        return count + sum(child.active_count for child in children)

    def child(self) -> ProcessTracker:
        sub = ProcessTracker()
        with self._lock:
            if self._cancelled:
                sub._cancelled = True
                return sub
            sub._parent = self
            self._children.add(sub)
        return sub

    def detach(self) -> None:
        with self._lock:
            parent = self._parent
            self._parent = None
        if parent is not None:
            with parent._lock:
                parent._children.discard(self)

    def register(
        self,
        proc: subprocess.Popen[bytes],
        *,
        job_handle: _WindowsJobHandle | None = None,
    ) -> bool:
        with self._lock:
            if self._cancelled:
                should_kill = True
            else:
                self._active.add(proc)
                if job_handle is not None:
                    self._jobs[proc] = job_handle
                should_kill = False
        if should_kill:
            _kill_process_tree(proc, job_handle)
            return False
        return True

    def unregister(self, proc: subprocess.Popen[bytes]) -> None:
        with self._lock:
            self._active.discard(proc)
            self._jobs.pop(proc, None)

    def kill_all(self) -> int:
        with self._lock:
            self._cancelled = True
            procs = list(self._active)
            self._active.clear()
            jobs = {p: self._jobs.pop(p, None) for p in procs}
            children = list(self._children)
            self._children.clear()
        total = len(procs)
        for child in children:
            total += child.kill_all()
        for proc in procs:
            _kill_process_tree(proc, jobs.get(proc))
        return total


_ACTIVE_PROCESS_TRACKER: contextvars.ContextVar[ProcessTracker | None] = contextvars.ContextVar(
    "_ACTIVE_PROCESS_TRACKER",
    default=None,
)


class _StreamSnapshot(NamedTuple):
    data: bytes
    raw_total: int
    truncated: bool


async def _run_subprocess_async(
    args: list[str] | str,
    *,
    cwd: Path,
    timeout_s: float,
    env: Mapping[str, str] | None = None,
    shell: bool = False,
    tracker: ProcessTracker | None = None,
    max_capture_bytes: int = MAX_BASH_OUTPUT_BYTES,
    capture_mode: Literal["head_tail", "head"] = "head_tail",
) -> tuple[int, _StreamSnapshot, _StreamSnapshot, bool]:
    parent = _ACTIVE_PROCESS_TRACKER.get() or tracker
    call_tracker = parent.child() if parent is not None else ProcessTracker()
    try:
        return await asyncio.to_thread(
            _run_subprocess_sync,
            args,
            cwd=cwd,
            timeout_s=timeout_s,
            env=env,
            shell=shell,
            tracker=call_tracker,
            max_capture_bytes=max_capture_bytes,
            capture_mode=capture_mode,
        )
    except BaseException:
        call_tracker.kill_all()
        raise
    finally:
        call_tracker.detach()


class _StreamCapture:
    """Thread-safe incremental bounded stream capture (head or head_tail)."""

    def __init__(self, max_bytes: int, capture_mode: Literal["head_tail", "head"]) -> None:
        self._cap = max(1, max_bytes)
        self._mode = capture_mode
        self._lock = threading.Lock()
        self._head = bytearray()
        self._tail = bytearray()
        self._total = 0
        self._head_cap = self._cap // 2
        self._tail_cap = self._cap - self._head_cap

    def feed(self, chunk: bytes) -> None:
        if not chunk:
            return
        with self._lock:
            if self._mode == "head":
                limit = self._cap
                if len(self._head) < limit:
                    need = limit - len(self._head)
                    self._head.extend(chunk[:need])
                self._total += len(chunk)
                return
            self._total += len(chunk)
            if len(self._head) < self._head_cap:
                take = min(len(chunk), self._head_cap - len(self._head))
                self._head.extend(chunk[:take])
                rest = chunk[take:]
            else:
                rest = chunk
            if rest and self._tail_cap > 0:
                if len(rest) >= self._tail_cap:
                    self._tail = bytearray(rest[-self._tail_cap:])
                else:
                    overflow = len(self._tail) + len(rest) - self._tail_cap
                    if overflow > 0:
                        del self._tail[:overflow]
                    self._tail.extend(rest)

    def snapshot(self) -> _StreamSnapshot:
        with self._lock:
            if self._mode == "head":
                return _StreamSnapshot(
                    data=bytes(self._head),
                    raw_total=self._total,
                    truncated=self._total > self._cap,
                )
            return _StreamSnapshot(
                data=bytes(self._head) + bytes(self._tail),
                raw_total=self._total,
                truncated=self._total > self._cap,
            )


def _drain_stream_bounded(stream: Any, capture: _StreamCapture) -> None:
    read_fn = getattr(stream, "read1", stream.read)
    try:
        while True:
            chunk = read_fn(8192)
            if not chunk:
                break
            capture.feed(chunk)
    except Exception:
        pass
    finally:
        try:
            stream.close()
        except Exception:
            pass


def _run_subprocess_sync(
    args: list[str] | str,
    *,
    cwd: Path,
    timeout_s: float,
    env: Mapping[str, str] | None = None,
    shell: bool = False,
    tracker: ProcessTracker | None = None,
    max_capture_bytes: int = MAX_BASH_OUTPUT_BYTES,
    capture_mode: Literal["head_tail", "head"] = "head_tail",
) -> tuple[int, _StreamSnapshot, _StreamSnapshot, bool]:
    if tracker is not None and tracker.is_cancelled:
        return (
            -1,
            _StreamSnapshot(b"", 0, False),
            _StreamSnapshot(b"Process cancelled.", len(b"Process cancelled."), False),
            False,
        )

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
    job_handle: _WindowsJobHandle | None = None
    if os.name == "nt":
        candidate = _WindowsJobHandle()
        if candidate.assign(proc.pid):
            job_handle = candidate
        else:
            candidate.close()

    t_out: threading.Thread | None = None
    t_err: threading.Thread | None = None
    try:
        if tracker is not None and not tracker.register(proc, job_handle=job_handle):
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            return (
                -1,
                _StreamSnapshot(b"", 0, False),
                _StreamSnapshot(b"Process cancelled.", len(b"Process cancelled."), False),
                False,
            )

        out_cap = _StreamCapture(max_capture_bytes, capture_mode)
        err_cap = _StreamCapture(max_capture_bytes, capture_mode)
        t_out = threading.Thread(
            target=_drain_stream_bounded,
            kwargs={"stream": proc.stdout, "capture": out_cap},
            daemon=True,
        )
        t_err = threading.Thread(
            target=_drain_stream_bounded,
            kwargs={"stream": proc.stderr, "capture": err_cap},
            daemon=True,
        )
        t_out_started = False
        t_err_started = False
        try:
            t_out.start()
            t_out_started = True
            t_err.start()
            t_err_started = True
        except RuntimeError:
            _kill_process_tree(proc, job_handle)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            if t_out_started:
                t_out.join(timeout=1.0)
            if t_err_started:
                t_err.join(timeout=1.0)
            if not t_out_started or not t_out.is_alive():
                if proc.stdout is not None:
                    try:
                        proc.stdout.close()
                    except Exception:
                        pass
            if not t_err_started or not t_err.is_alive():
                if proc.stderr is not None:
                    try:
                        proc.stderr.close()
                    except Exception:
                        pass
            raise

        try:
            rc = proc.wait(timeout=timeout_s)
            t_out.join(timeout=1.0)
            t_err.join(timeout=1.0)
            if t_out.is_alive() or t_err.is_alive():
                # Never call proc.stdout/stderr.close() from main thread (deadlocks CPython BufferedReader lock).
                _kill_process_tree(proc, job_handle)
                t_out.join(timeout=1.0)
                t_err.join(timeout=1.0)
            stdout = out_cap.snapshot()
            stderr = err_cap.snapshot()
            if tracker is not None and tracker.is_cancelled:
                return (
                    -1,
                    stdout,
                    stderr
                    if stderr.data
                    else _StreamSnapshot(b"Process cancelled.", len(b"Process cancelled."), False),
                    False,
                )
            return rc, stdout, stderr, False
        except subprocess.TimeoutExpired:
            _kill_process_tree(proc, job_handle)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            t_out.join(timeout=1.0)
            t_err.join(timeout=1.0)
            stdout = out_cap.snapshot()
            stderr = err_cap.snapshot()
            return -1, stdout, stderr, True
    finally:
        if tracker is not None:
            tracker.unregister(proc)
        if job_handle is not None:
            job_handle.close()


def _format_process_output(
    returncode: int,
    stdout: _StreamSnapshot,
    stderr: _StreamSnapshot,
    timed_out: bool,
    timeout_s: float,
    max_bytes: int,
) -> str:
    if stdout.data and stderr.data:
        sep = (b"" if stdout.data.endswith(b"\n") else b"\n") + b"[stderr]\n"
        combined = stdout.data + sep + stderr.data
        total_raw = stdout.raw_total + len(sep) + stderr.raw_total
    elif stderr.data:
        prefix_b = b"[stderr]\n"
        combined = prefix_b + stderr.data
        total_raw = len(prefix_b) + stderr.raw_total
    else:
        combined = stdout.data
        total_raw = stdout.raw_total

    if not (stdout.truncated or stderr.truncated):
        text = _truncate_head_tail_bytes(combined, max_bytes)
    else:
        head_b = min(max_bytes // 2, len(combined) // 2)
        tail_b = min(max_bytes - head_b, len(combined) - head_b)
        head_text = combined[:head_b].decode("utf-8", errors="replace")
        tail_text = combined[-tail_b:].decode("utf-8", errors="replace") if tail_b > 0 else ""
        marker = (
            f"\n... [truncated {total_raw} bytes -> kept head {head_b} + tail {tail_b} bytes] ...\n"
        )
        text = head_text + marker + tail_text

    if timed_out:
        prefix = f"Command timed out after {timeout_s:.1f}s (process tree terminated)."
        return f"{prefix}\n{text}" if text else prefix
    if returncode != 0:
        footer = f"[exit code: {returncode}]"
        return f"{text}\n{footer}" if text else footer
    return text if text else "(no output)"


def _require_rg() -> str:
    resolved = shutil.which("rg")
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


def resolve_search_target(
    read_jail: PathJail,
    base_cwd: Path,
    in_path: str | None,
) -> tuple[Path, Path, str]:
    """Resolve a search path (relative ``in_path`` anchored at ``base_cwd``) within ``read_jail``.

    Returns ``(target_abs, root_cwd, rel_target)``.
    """
    if in_path is None or in_path == "":
        target = base_cwd
    else:
        target = read_jail.resolve(in_path, prefer_existing=True, base_dir=base_cwd)
    root = read_jail.root_for(target)
    rel_target = os.path.relpath(str(target), str(root))
    return target, root, rel_target


def _atomic_write_text(file_path: Path, content: str) -> None:
    """Write UTF-8 text verbatim via a same-directory temp file and atomic replace."""
    fd, tmp_name = tempfile.mkstemp(
        dir=str(file_path.parent),
        prefix=f".{file_path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        try:
            handle = os.fdopen(fd, "w", encoding="utf-8", newline="")
        except BaseException:
            os.close(fd)
            raise
        with handle:
            handle.write(content)
        if file_path.exists():
            shutil.copymode(file_path, tmp_path)
        os.replace(tmp_path, file_path)
    except BaseException:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


def _read_line_bounded(handle: Any, max_bytes: int) -> tuple[bytes, bool, bool]:
    """Read one physical line retaining at most ``max_bytes`` content bytes.

    Drains oversized remainders in 64 KB chunks so peak memory stays bounded
    while preserving exact physical line numbers. Returns ``(kept, got_any, clipped)``.
    """
    kept = bytearray()
    got_any = False
    clipped = False
    while True:
        chunk = handle.readline(65536)
        if not chunk:
            break
        got_any = True
        has_nl = chunk.endswith(b"\n")
        payload = chunk[:-1] if has_nl else chunk
        if has_nl and payload.endswith(b"\r"):
            payload = payload[:-1]
        if len(kept) < max_bytes:
            need = max_bytes - len(kept)
            kept.extend(payload[:need])
            if len(payload) > need:
                clipped = True
        elif payload:
            clipped = True
        if has_nl:
            break
    return bytes(kept), got_any, clipped


def register_builtin_tools(
    registry: ToolRegistry,
    allowed_roots: Sequence[str | Path],
    *,
    include_batch_search_alias: bool = False,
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

        start = 1 if start_line is None else max(1, start_line)
        if end_line is not None and end_line < start:
            return f"(invalid line range: start_line={start} > end_line={end_line})"

        out_lines: list[str] = []
        used_bytes = 0
        truncated = False
        has_more = False
        shown_end = start - 1
        lineno = 0

        with target.open("rb") as handle:
            while True:
                if lineno + 1 < start:
                    _, got_any, _ = _read_line_bounded(handle, 0)
                    if not got_any:
                        break
                    lineno += 1
                    continue
                if end_line is not None and lineno + 1 > end_line:
                    if handle.peek(1):
                        has_more = True
                    break
                raw_line, got_any, line_clipped = _read_line_bounded(handle, MAX_READ_BYTES)
                if not got_any:
                    break
                lineno += 1
                line_text = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                formatted = f"{lineno}: {line_text}"
                line_bytes = len((formatted + "\n").encode("utf-8", errors="replace"))
                if len(out_lines) >= MAX_READ_LINES or (out_lines and used_bytes + line_bytes > MAX_READ_BYTES):
                    truncated = True
                    has_more = True
                    break
                if not out_lines and (line_clipped or line_bytes > MAX_READ_BYTES):
                    formatted = formatted.encode("utf-8", errors="replace")[:MAX_READ_BYTES].decode(
                        "utf-8", errors="replace"
                    )
                    out_lines.append(formatted)
                    shown_end = lineno
                    truncated = True
                    if handle.peek(1):
                        has_more = True
                    break
                out_lines.append(formatted)
                used_bytes += line_bytes
                shown_end = lineno

        if lineno == 0:
            return "(empty file)"
        if start > lineno:
            return f"(start_line {start} exceeds file length of {lineno} lines)"

        body = "\n".join(out_lines)
        if truncated or has_more:
            reason = (
                f" (truncated at limit {MAX_READ_LINES} lines / {MAX_READ_BYTES} bytes)"
                if truncated
                else ""
            )
            suffix = "+" if has_more else ""
            body += f"\n[Showing lines {start}-{shown_end}{suffix}{reason}]"
        return body

    def _reject_readonly_metachars(text: str, message_fmt: str) -> None:
        for meta in _SHELL_METACHAR_TOKENS:
            if meta in text:
                raise PermissionError(message_fmt.format(meta=repr(meta)))

    def _build_rg_argv(
        rg_bin: str,
        *,
        files_only: bool,
        rel_target: str,
        pattern: str | None = None,
        glob_pat: str | None = None,
        fixed_strings: bool = False,
        ignore_case: bool = False,
        no_ignore: bool = False,
    ) -> list[str]:
        if files_only:
            argv = [rg_bin, "--files", "--color", "never"]
        else:
            argv = [rg_bin, "--line-number", "--no-heading", "--color", "never"]
            if fixed_strings:
                argv.append("--fixed-strings")
            if ignore_case:
                argv.append("--ignore-case")
        if no_ignore:
            argv.append("--no-ignore")
        if glob_pat:
            argv.extend(["--glob", glob_pat])
        if files_only:
            argv.extend(["--", rel_target])
        else:
            argv.extend(["--", pattern or "", rel_target])
        return argv

    async def _run_rg(
        argv: list[str],
        *,
        cwd: Path,
        capture_cap: int,
        empty_label: str,
        timeout_label: str,
        error_label: str,
        timeout_s: float = DEFAULT_BASH_TIMEOUT_S,
    ) -> str:
        cap = min(max(1, capture_cap), MAX_SEARCH_BYTES)
        eff_timeout = max(0.05, float(timeout_s))
        rc, stdout, stderr, timed_out = await _run_subprocess_async(
            argv,
            cwd=cwd,
            timeout_s=eff_timeout,
            shell=False,
            tracker=process_tracker,
            max_capture_bytes=cap,
            capture_mode="head",
        )
        if timed_out:
            return f"{timeout_label} timed out after {eff_timeout:.1f}s."
        if rc == 1:
            return empty_label
        if rc < 0:
            err = stderr.data.decode("utf-8", errors="replace").strip()
            detail = f": {err}" if err else ""
            raise RuntimeError(f"{error_label} terminated/cancelled (exit {rc}){detail}")
        if rc >= 2:
            err = stderr.data.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"{error_label} failed (exit {rc}): {err}")
        text = stdout.data.decode("utf-8", errors="replace").strip()
        return (
            _truncate_search_text(text, cap, truncated=stdout.truncated, raw_bytes=stdout.raw_total)
            if (text or stdout.truncated)
            else empty_label
        )

    async def grep(
        pattern: str,
        path: str = ".",
        glob: str | None = None,
        fixed_strings: bool = False,
        ignore_case: bool = False,
        max_bytes: int = MAX_SEARCH_BYTES,
    ) -> str:
        rg_bin = _require_rg()
        base_cwd = Path(read_jail.allowed_roots[0])
        target, root, rel_target = resolve_search_target(read_jail, base_cwd, path)
        if not target.exists():
            raise FileNotFoundError(f"Search path not found: '{path}'.")

        argv = _build_rg_argv(
            rg_bin,
            files_only=False,
            rel_target=rel_target,
            pattern=pattern,
            glob_pat=glob,
            fixed_strings=fixed_strings,
            ignore_case=ignore_case,
        )
        return await _run_rg(
            argv,
            cwd=root,
            capture_cap=max_bytes,
            empty_label="(no matches)",
            timeout_label="grep",
            error_label="rg",
        )

    async def glob_files(
        pattern: str | None = None,
        path: str = ".",
        max_bytes: int = MAX_SEARCH_BYTES,
    ) -> str:
        rg_bin = _require_rg()
        base_cwd = Path(read_jail.allowed_roots[0])
        target, root, rel_target = resolve_search_target(read_jail, base_cwd, path)
        if not target.exists():
            raise FileNotFoundError(f"Glob path not found: '{path}'.")

        argv = _build_rg_argv(
            rg_bin,
            files_only=True,
            rel_target=rel_target,
            glob_pat=pattern,
        )
        return await _run_rg(
            argv,
            cwd=root,
            capture_cap=max_bytes,
            empty_label="(no matching files)",
            timeout_label="glob",
            error_label="rg --files",
        )

    async def run_readonly_git(argv: list[str], cwd: Path, timeout_s: float) -> str:
        validated = validate_readonly_git_argv(argv, cwd=cwd, read_jail=read_jail)
        git_bin = _require_git()
        ceiling_dir = read_jail.root_for(cwd).parent
        git_env = build_sanitized_git_env(ceiling_dir=ceiling_dir)

        sub_args = validated[1:]
        subcmd_idx = 0
        while subcmd_idx < len(sub_args) and sub_args[subcmd_idx] == "--no-pager":
            subcmd_idx += 1
        subcmd = sub_args[subcmd_idx]

        if subcmd == "diff":
            wt_rc, wt_out, _, wt_to = await _run_subprocess_async(
                [git_bin, "--no-pager", "rev-parse", "--is-inside-work-tree"],
                cwd=cwd,
                timeout_s=min(timeout_s, 10.0),
                env=git_env,
                shell=False,
                tracker=process_tracker,
                max_capture_bytes=256,
            )
            if wt_to or wt_rc != 0 or wt_out.data.strip() != b"true":
                raise PermissionError(
                    "'git diff' is only permitted inside a git work tree in read_only mode."
                )

        if sub_args and sub_args[0] == "--no-pager":
            exec_argv = [git_bin, *sub_args]
        else:
            exec_argv = [git_bin, "--no-pager", *sub_args]
        rc, stdout, stderr, timed_out = await _run_subprocess_async(
            exec_argv,
            cwd=cwd,
            timeout_s=timeout_s,
            env=git_env,
            shell=False,
            tracker=process_tracker,
            max_capture_bytes=MAX_BASH_OUTPUT_BYTES,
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
            _reject_readonly_metachars(
                command,
                "Shell metacharacter {meta} is not permitted in read_only mode. "
                "Use grep, glob, or read_file for file inspection and searching; "
                "read_only bash allows ONLY bare read-only git subcommands "
                f"({', '.join(sorted(ALLOWED_GIT_SUBCOMMANDS))}) with NO pipes (|), "
                "chaining (;, &&), redirection (>), or 'git -C'.",
            )
            argv = _split_raw_tokens(command)
            return await run_readonly_git(argv, target_cwd, clamped_timeout)

        if os.name == "nt":
            win_bash = _resolve_windows_bash() if effective_shell_mode in ("bash", "auto") else None
            if win_bash:
                shell_argv = [win_bash, "-c", command]
                shell_env = _build_bash_env(using_git_bash=True)
            else:
                if effective_shell_mode == "bash":
                    raise FileNotFoundError("Git Bash not found on host (shell_mode='bash').")
                ps_bin = _resolve_windows_powershell()
                if not ps_bin:
                    raise FileNotFoundError(
                        "Windows PowerShell not found on host (shell_mode='powershell')."
                        if effective_shell_mode == "powershell"
                        else "Neither Git Bash nor Windows PowerShell was found on host."
                    )
                shell_argv = [ps_bin, "-NoProfile", "-NonInteractive", "-Command", _PS_UTF8_PREFIX + command]
                shell_env = _build_bash_env(using_git_bash=False)
            rc, stdout, stderr, timed_out = await _run_subprocess_async(
                shell_argv,
                cwd=target_cwd,
                timeout_s=clamped_timeout,
                env=shell_env,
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
            rc, stdout, stderr, timed_out = await _run_subprocess_async(
                [pwsh_bin, "-NoProfile", "-NonInteractive", "-Command", command],
                cwd=target_cwd,
                timeout_s=clamped_timeout,
                shell=False,
                tracker=process_tracker,
            )
        else:
            bash_bin = shutil.which("bash")
            if bash_bin:
                rc, stdout, stderr, timed_out = await _run_subprocess_async(
                    [bash_bin, "-c", command],
                    cwd=target_cwd,
                    timeout_s=clamped_timeout,
                    shell=False,
                    tracker=process_tracker,
                )
            else:
                rc, stdout, stderr, timed_out = await _run_subprocess_async(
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
        _atomic_write_text(file_path, updated)
        return f"Updated '{path}' ({applied} replacement{'s' if applied != 1 else ''})."

    def write_file(path: str, content: str, overwrite: bool = False) -> str:
        file_path = write_jail.resolve(path, prefer_existing=False)
        if file_path.exists() and not overwrite:
            raise FileExistsError(f"File already exists: '{path}' (set overwrite=true to replace).")
        if file_path.exists() and file_path.is_dir():
            raise IsADirectoryError(f"Path is a directory, not a file: '{path}'.")
        file_path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(file_path, content)
        return f"Wrote '{path}' ({len(content.encode('utf-8'))} bytes)."

    async def batch_search(
        queries: list[str],
        cwd: str | None = None,
        maxBytes: int = MAX_SEARCH_BYTES,
    ) -> str:
        if len(queries) > _MAX_BATCH_SEARCH_QUERIES:
            raise ValueError(
                f"batch_search supports at most {_MAX_BATCH_SEARCH_QUERIES} queries (got {len(queries)})."
            )
        base_cwd = read_jail.resolve(cwd if cwd is not None else ".", prefer_existing=True)
        if not base_cwd.exists() or not base_cwd.is_dir():
            raise NotADirectoryError(f"Search cwd not found or not a directory: '{cwd}'.")
        cap = min(max(1, maxBytes), MAX_SEARCH_BYTES)
        active_tracker = _ACTIVE_PROCESS_TRACKER.get() or process_tracker
        deadline = time.monotonic() + DEFAULT_BASH_TIMEOUT_S

        async def _run_batch_rg(
            argv: list[str],
            *,
            cwd: Path,
            empty_label: str,
            timeout_label: str,
            error_label: str,
            timeout_s: float,
        ) -> str:
            try:
                return await _run_rg(
                    argv,
                    cwd=cwd,
                    capture_cap=cap,
                    empty_label=empty_label,
                    timeout_label=timeout_label,
                    error_label=error_label,
                    timeout_s=timeout_s,
                )
            except RuntimeError as exc:
                if active_tracker is not None and active_tracker.is_cancelled:
                    raise
                return f"({exc})"

        sections: list[str] = []
        for raw_q in queries:
            if active_tracker is not None and active_tracker.is_cancelled:
                raise RuntimeError("batch_search cancelled.")
            remaining = deadline - time.monotonic()
            header = f"=== Query: {raw_q} ==="
            if remaining <= 0:
                sections.append(
                    f"{header}\n(batch_search aggregate timeout of {DEFAULT_BASH_TIMEOUT_S:.1f}s exhausted; remaining queries skipped)"
                )
                break
            mode, body, in_path, glob_pat, ignore_case, no_ignore = _parse_batch_query(raw_q)
            if mode == "git":
                _reject_readonly_metachars(
                    body,
                    "Shell metacharacter {meta} is not permitted in batch_search git query.",
                )
                git_tokens = _split_raw_tokens(body)
                if not git_tokens or git_tokens[0] != "git":
                    git_tokens = ["git", *git_tokens]
                result = await run_readonly_git(git_tokens, base_cwd, remaining)
                sections.append(f"{header}\n{result}")
                continue

            rg_bin = _require_rg()
            target, root, rel_target = resolve_search_target(read_jail, base_cwd, in_path)
            if not target.exists():
                sections.append(f"{header}\n(path not found: {in_path or '.'})")
                continue

            if mode == "glob":
                argv = _build_rg_argv(
                    rg_bin,
                    files_only=True,
                    rel_target=rel_target,
                    glob_pat=body or glob_pat,
                    no_ignore=no_ignore,
                )
                result = await _run_batch_rg(
                    argv,
                    cwd=root,
                    empty_label="(no matching files)",
                    timeout_label="glob",
                    error_label="rg --files",
                    timeout_s=remaining,
                )
            else:
                argv = _build_rg_argv(
                    rg_bin,
                    files_only=False,
                    rel_target=rel_target,
                    pattern=body,
                    glob_pat=glob_pat,
                    fixed_strings=mode == "text",
                    ignore_case=ignore_case,
                    no_ignore=no_ignore,
                )
                result = await _run_batch_rg(
                    argv,
                    cwd=root,
                    empty_label="(no matches)",
                    timeout_label="rg",
                    error_label="rg",
                    timeout_s=remaining,
                )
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
                    "max_bytes": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_SEARCH_BYTES,
                        "default": MAX_SEARCH_BYTES,
                    },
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
                    "max_bytes": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_SEARCH_BYTES,
                        "default": MAX_SEARCH_BYTES,
                    },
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
                            "maxItems": _MAX_BATCH_SEARCH_QUERIES,
                        },
                        "cwd": {"type": "string"},
                        "maxBytes": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": MAX_SEARCH_BYTES,
                            "default": MAX_SEARCH_BYTES,
                        },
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
