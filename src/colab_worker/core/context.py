"""Prefix-cache-safe two-stage hybrid context compaction and dynamic token estimation."""

from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Sequence

from colab_worker.core.schema import _canon_key, parse_json_strict

SummaryCallback = Callable[[Sequence[dict[str, Any]], int], Awaitable[str]]

_COMPACTION_SUMMARY_SYSTEM_PROMPT = (
    "You are an engineering context compactor. Produce a strictly factual, concise, "
    "high-signal handoff summary of the earlier conversation history so work can continue "
    "without repeating verified steps or losing concrete evidence.\n"
    "Preserve exact file paths, line numbers, symbols, commands, exit codes, error messages, "
    "and numeric measurements verbatim. Do not invent facts or speculate.\n"
    "Use EXACTLY these five Markdown section headings:\n"
    "## Goal & Constraints\n"
    "## Verified Facts & Evidence (file:line)\n"
    "## Eliminated Branches / Checked & Clean\n"
    "## Open Clues & Anomalies\n"
    "## Immediate Next Steps"
)

_HANDOFF_BRIDGE_USER_MESSAGE = (
    "Context handoff recorded. Continue from the preserved recent turns without repeating verified steps."
)


@dataclass(frozen=True)
class ContextPolicy:
    """Two-stage hybrid watermark and compaction defaults (eff_input_cap monotonic)."""

    stage1_eff_ratio: float = 0.85
    stage1_relief_ratio: float = 0.80
    stage2_eff_ratio: float = 0.92
    reserve_safety_margin: int = 2048
    keep_recent_turns: int = 4
    middle_head_chars: int = 2000
    middle_tail_chars: int = 2000
    stage2_keep_recent_turns: int = 2
    stage2_summary_max_tokens: int = 8192
    stage2_summary_thinking_cap: int = 4096
    stage2_goal_max_bytes: int = 8192
    stage2_fallback_head_chars: int = 750
    stage2_fallback_tail_chars: int = 750
    initial_bytes_per_token: float = 2.4


class TokenEstimator:
    """Byte-based token estimator calibrated dynamically against server prompt_tokens."""

    _MIN_RATIO = 1.0
    _MAX_RATIO = 8.0

    def __init__(self, bytes_per_token: float = 2.4) -> None:
        self.bytes_per_token = self._clamp(bytes_per_token)
        self._calibrated = False

    @classmethod
    def _clamp(cls, ratio: float) -> float:
        return max(cls._MIN_RATIO, min(cls._MAX_RATIO, ratio))

    def measure_bytes(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> int:
        total = 0
        for msg in messages:
            total += len(json.dumps(msg, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        if tools:
            for tool in tools:
                total += len(
                    json.dumps(tool, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                )
        return total

    def tokens_for_bytes(self, raw_bytes: int) -> int:
        if raw_bytes <= 0:
            return 0
        return max(1, int(round(raw_bytes / self.bytes_per_token)))

    def estimate_messages(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> int:
        return self.tokens_for_bytes(self.measure_bytes(messages, tools=tools))

    def calibrate(self, measured_bytes: int, actual_prompt_tokens: int) -> float:
        if measured_bytes <= 0 or actual_prompt_tokens <= 0:
            return self.bytes_per_token
        observed = self._clamp(measured_bytes / actual_prompt_tokens)
        if not self._calibrated:
            self.bytes_per_token = observed
            self._calibrated = True
        else:
            self.bytes_per_token = self._clamp(0.5 * self.bytes_per_token + 0.5 * observed)
        return self.bytes_per_token


@dataclass(frozen=True)
class CompactionResult:
    """Outcome of a single watermark check / compaction pass."""

    messages: list[dict[str, Any]]
    edited: bool
    stage: int
    est_tokens_before: int
    est_tokens_after: int
    reasoning_stripped: int = 0
    deduped_reads: int = 0
    trimmed_tool_outputs: int = 0
    summarized: bool = False
    summary_fallback: bool = False
    summarized_message_count: int = 0
    summary_error: str | None = None
    bytes_after: int = 0


def compute_watermarks(
    max_model_len: int,
    max_tokens: int,
    policy: ContextPolicy | None = None,
) -> tuple[int, int]:
    """Compute monotonic ``(stage1, stage2)`` token watermarks from ``eff_input_cap``."""
    pol = policy or ContextPolicy()
    eff_input_cap = max(1024, max_model_len - max_tokens - pol.reserve_safety_margin)
    stage1 = max(1, int(pol.stage1_eff_ratio * eff_input_cap))
    stage2 = max(stage1, int(pol.stage2_eff_ratio * eff_input_cap))
    return stage1, stage2


def _extract_read_file_key(args_raw: Any) -> tuple[str, Any, Any] | None:
    if isinstance(args_raw, str):
        try:
            args = parse_json_strict(args_raw)
        except json.JSONDecodeError:
            return None
    elif isinstance(args_raw, dict):
        args = args_raw
    else:
        return None

    if not isinstance(args, dict):
        return None

    canon = {_canon_key(k): v for k, v in args.items() if isinstance(k, str)}
    path = canon.get("path")
    if not isinstance(path, str) or not path:
        return None
    start_line = canon.get("startline")
    end_line = canon.get("endline")
    if start_line is not None and (isinstance(start_line, bool) or not isinstance(start_line, int)):
        return None
    if end_line is not None and (isinstance(end_line, bool) or not isinstance(end_line, int)):
        return None
    return (path, start_line, end_line)


def _index_tool_calls(messages: Sequence[dict[str, Any]]) -> dict[int, tuple[str, tuple[str, Any, Any] | None]]:
    index: dict[int, tuple[str, tuple[str, Any, Any] | None]] = {}
    current_calls: dict[str, tuple[str, tuple[str, Any, Any] | None]] = {}
    for pos, msg in enumerate(messages):
        role = msg.get("role")
        if role == "assistant":
            current_calls = {}
            tool_calls = msg.get("tool_calls")
            if not isinstance(tool_calls, list):
                continue
            for call in tool_calls:
                if not isinstance(call, dict):
                    continue
                call_id = call.get("id")
                fn = call.get("function")
                if not isinstance(call_id, str) or not isinstance(fn, dict):
                    continue
                name = str(fn.get("name") or "")
                read_key = _extract_read_file_key(fn.get("arguments")) if name == "read_file" else None
                current_calls[call_id] = (name, read_key)
        elif role == "tool":
            call_id = msg.get("tool_call_id")
            if isinstance(call_id, str) and call_id in current_calls:
                index[pos] = current_calls[call_id]
        else:
            current_calls = {}
    return index


def _head_tail_trim(text: str, head_chars: int, tail_chars: int) -> tuple[str, bool]:
    if len(text) <= head_chars + tail_chars:
        return text, False
    omitted = len(text) - head_chars - tail_chars
    marker = f"\n...[truncated {omitted} chars]...\n"
    if len(marker) >= omitted:
        return text, False
    head = text[:head_chars]
    tail = text[-tail_chars:] if tail_chars > 0 else ""
    return f"{head}{marker}{tail}", True


def _turn_bounds(messages: Sequence[dict[str, Any]], keep_recent_turns: int) -> tuple[int, int]:
    """Return ``(middle_start, middle_end)`` preserving system, Turn 0 user, and recent turns."""
    idx = 0
    n = len(messages)
    while idx < n and messages[idx].get("role") == "system":
        idx += 1
    if idx < n and messages[idx].get("role") == "user":
        idx += 1
    middle_start = idx

    turn_starts: list[int] = []
    pos = middle_start
    while pos < n:
        role = messages[pos].get("role")
        if role == "assistant":
            turn_starts.append(pos)
            pos += 1
            while pos < n and messages[pos].get("role") == "tool":
                pos += 1
        elif role == "user":
            turn_starts.append(pos)
            pos += 1
        else:
            pos += 1

    if keep_recent_turns <= 0:
        middle_end = n
    elif len(turn_starts) <= keep_recent_turns:
        middle_end = middle_start
    else:
        middle_end = turn_starts[-keep_recent_turns]

    return middle_start, max(middle_start, middle_end)


_TOOL_ERROR_PREFIXES = (
    "error:",
    "[error]",
    "schema validation failed",
    "invalid json arguments",
    "unknown tool",
    "tool '",
    "(invalid line range:",
    "(start_line ",
)
_EXCEPTION_ERROR_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:Error|Exception):")
_READ_FILE_SUCCESS_PREFIX_RE = re.compile(r"^\d+: ")


def _is_read_file_error_msg(msg: dict[str, Any]) -> bool:
    if msg.get("is_error") or msg.get("error"):
        return True
    content = msg.get("content")
    if not isinstance(content, str):
        return True
    stripped = content.lstrip()
    if not stripped:
        return True
    if _READ_FILE_SUCCESS_PREFIX_RE.match(stripped) or stripped.startswith("(empty file)"):
        return False
    lower = stripped.lower()
    if lower.startswith(_TOOL_ERROR_PREFIXES):
        return True
    return bool(_EXCEPTION_ERROR_RE.match(stripped))


def _compute_last_read_pos(
    messages: Sequence[dict[str, Any]],
    tool_index: dict[int, tuple[str, tuple[str, Any, Any] | None]],
) -> dict[tuple[str, Any, Any], int]:
    last_read_pos: dict[tuple[str, Any, Any], int] = {}
    for idx, msg in enumerate(messages):
        if msg.get("role") != "tool":
            continue
        info = tool_index.get(idx)
        if info is not None and info[0] == "read_file" and info[1] is not None:
            if not _is_read_file_error_msg(msg):
                last_read_pos[info[1]] = idx
    return last_read_pos


def _trim_assistant_tool_call_args(msg: dict[str, Any], max_chars: int) -> tuple[dict[str, Any], int]:
    tool_calls = msg.get("tool_calls")
    if not isinstance(tool_calls, list):
        return msg, 0
    new_calls: list[Any] | None = None
    trimmed = 0
    for i, tc in enumerate(tool_calls):
        if not isinstance(tc, dict):
            if new_calls is not None:
                new_calls.append(tc)
            continue
        fn = tc.get("function")
        if isinstance(fn, dict):
            args_str = fn.get("arguments")
            if isinstance(args_str, str) and len(args_str) > max_chars:
                stub = json.dumps(
                    {"_truncated": True, "original_chars": len(args_str)},
                    separators=(",", ":"),
                )
                if len(stub) < len(args_str):
                    if new_calls is None:
                        new_calls = list(tool_calls[:i])
                    new_fn = dict(fn)
                    new_fn["arguments"] = stub
                    new_tc = dict(tc)
                    new_tc["function"] = new_fn
                    new_calls.append(new_tc)
                    trimmed += 1
                    continue
        if new_calls is not None:
            new_calls.append(tc)
    if new_calls is None:
        return msg, 0
    updated = dict(msg)
    updated["tool_calls"] = new_calls
    return updated, trimmed


def _apply_compaction_pass(
    messages: Sequence[dict[str, Any]],
    keep_recent_turns: int,
    head_chars: int,
    tail_chars: int,
    tool_index: dict[int, tuple[str, tuple[str, Any, Any] | None]],
    last_read_pos: dict[tuple[str, Any, Any], int],
    *,
    trim_non_tool: bool = False,
) -> tuple[list[dict[str, Any]], int, int, int]:
    middle_start, middle_end = _turn_bounds(messages, keep_recent_turns)
    reasoning_stripped = 0
    deduped_reads = 0
    trimmed_outputs = 0

    compacted: list[dict[str, Any]] = []
    for idx, msg in enumerate(messages):
        if idx < middle_start or idx >= middle_end:
            compacted.append(msg)
            continue

        role = msg.get("role")
        if role == "assistant":
            has_reasoning = "reasoning" in msg or "reasoning_content" in msg
            content = msg.get("content")
            trimmed_text: str | None = None
            did_trim = False
            if trim_non_tool and isinstance(content, str):
                trimmed_text, did_trim = _head_tail_trim(content, head_chars, tail_chars)
            updated = msg
            if has_reasoning or did_trim:
                updated = (
                    {k: v for k, v in msg.items() if k not in ("reasoning", "reasoning_content")}
                    if has_reasoning
                    else dict(msg)
                )
                if did_trim and trimmed_text is not None:
                    updated["content"] = trimmed_text
                    trimmed_outputs += 1
                if has_reasoning:
                    reasoning_stripped += 1
            if trim_non_tool:
                updated, arg_trimmed = _trim_assistant_tool_call_args(updated, head_chars + tail_chars)
                trimmed_outputs += arg_trimmed
            compacted.append(updated)
            continue

        if role == "tool":
            info = tool_index.get(idx)
            content = msg.get("content")
            if info is not None and info[0] == "read_file" and info[1] is not None:
                read_key = info[1]
                if last_read_pos.get(read_key, idx) > idx:
                    updated = dict(msg)
                    updated["content"] = (
                        f"[DEDUPLICATED read_file: {read_key[0]} "
                        "(superseded by later read)]"
                    )
                    compacted.append(updated)
                    deduped_reads += 1
                    continue
            if isinstance(content, str):
                trimmed, did_trim = _head_tail_trim(content, head_chars, tail_chars)
                if did_trim:
                    updated = dict(msg)
                    updated["content"] = trimmed
                    compacted.append(updated)
                    trimmed_outputs += 1
                    continue
            compacted.append(msg)
            continue

        if trim_non_tool and isinstance(msg.get("content"), str):
            trimmed, did_trim = _head_tail_trim(msg["content"], head_chars, tail_chars)
            if did_trim:
                updated = dict(msg)
                updated["content"] = trimmed
                compacted.append(updated)
                trimmed_outputs += 1
                continue

        compacted.append(msg)

    return compacted, reasoning_stripped, deduped_reads, trimmed_outputs


def _format_summary_entry(
    idx: int,
    msg: dict[str, Any],
    tool_info: tuple[str, tuple[str, Any, Any] | None] | None,
) -> str:
    role = str(msg.get("role") or "unknown").upper()
    parts: list[str] = [f"[{idx}] {role}"]

    if role == "TOOL":
        call_id = msg.get("tool_call_id")
        if isinstance(call_id, str):
            tool_name = tool_info[0] if tool_info is not None else str(msg.get("name") or "")
            if tool_name:
                parts[0] += f" ({tool_name}, id={call_id})"
            else:
                parts[0] += f" (id={call_id})"
        content = msg.get("content")
        if isinstance(content, str) and content:
            parts.append(content)
        elif content is not None:
            parts.append(json.dumps(content, ensure_ascii=False))
        return "\n".join(parts)

    content = msg.get("content")
    if isinstance(content, str) and content.strip():
        parts.append(content)
    elif content not in (None, ""):
        parts.append(json.dumps(content, ensure_ascii=False))

    tool_calls = msg.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            name = str(fn.get("name") or "")
            args = fn.get("arguments")
            if isinstance(args, str):
                args_str = args
            else:
                args_str = json.dumps(args, ensure_ascii=False)
            cid = tc.get("id")
            prefix = f"tool_call({name}" + (f", id={cid}" if cid else "") + "): "
            parts.append(prefix + args_str)

    return "\n".join(parts)


_HANDOFF_MARKER = "[CONTEXT COMPACTION HANDOFF"


def _json_wire_len(text: str) -> int:
    return len(json.dumps(text, ensure_ascii=False).encode("utf-8")) - 2


def _char_json_wire_len(ch: str) -> int:
    code = ord(ch)
    if code < 0x20:
        return 2 if ch in ("\b", "\f", "\n", "\r", "\t") else 6
    if ch in ('"', "\\"):
        return 2
    if code < 0x80:
        return 1
    return len(ch.encode("utf-8"))


def _truncate_json_wire_bytes(text: str, max_bytes: int) -> str:
    if max_bytes <= 0:
        return ""
    if _json_wire_len(text) <= max_bytes:
        return text
    used = 0
    cut = 0
    for idx, ch in enumerate(text):
        w = _char_json_wire_len(ch)
        if used + w > max_bytes:
            break
        used += w
        cut = idx + 1
    return text[:cut]


def _head_tail_trim_json_wire_bytes(text: str, head_bytes: int, tail_bytes: int) -> str:
    total_wire = _json_wire_len(text)
    head_b = max(0, head_bytes)
    tail_b = max(0, tail_bytes)
    if total_wire <= head_b + tail_b:
        return text
    head_used = 0
    h_end = 0
    for idx, ch in enumerate(text):
        w = _char_json_wire_len(ch)
        if head_used + w > head_b:
            break
        head_used += w
        h_end = idx + 1
    tail_used = 0
    t_start = len(text)
    for idx in range(len(text) - 1, h_end - 1, -1):
        w = _char_json_wire_len(text[idx])
        if tail_used + w > tail_b:
            break
        tail_used += w
        t_start = idx
    omitted = max(0, total_wire - head_used - tail_used)
    return f"{text[:h_end]}\n...[truncated {omitted} bytes]...\n{text[t_start:]}"


def _fit_text_to_json_wire_bytes(text: str, max_bytes: int) -> str:
    if max_bytes <= 0:
        return ""
    raw_wire = _json_wire_len(text)
    if raw_wire <= max_bytes:
        return text
    # Reserve enough wire bytes for the marker itself so the result never exceeds max_bytes.
    sample_marker = f"\n...[truncated {raw_wire} bytes]...\n"
    marker_budget = _json_wire_len(sample_marker)
    if max_bytes <= marker_budget + 16:
        return _truncate_json_wire_bytes(text, max_bytes)
    content_budget = max_bytes - marker_budget
    head_b = content_budget // 2
    tail_b = content_budget - head_b
    trimmed = _head_tail_trim_json_wire_bytes(text, head_b, tail_b)
    if _json_wire_len(trimmed) > max_bytes:
        return _truncate_json_wire_bytes(trimmed, max_bytes)
    return trimmed


def _is_prior_handoff_message(msg: dict[str, Any]) -> bool:
    content = msg.get("content")
    return (
        msg.get("role") == "assistant"
        and isinstance(content, str)
        and content.startswith(_HANDOFF_MARKER)
    )


def _fit_entry_group(entries: list[str], idxs: list[int], budget: int) -> None:
    if not idxs:
        return
    total = sum(_json_wire_len(entries[i]) for i in idxs)
    if total <= budget:
        return
    if budget <= 0:
        for i in idxs:
            entries[i] = ""
        return

    # Water-filling: keep entries shorter than the current fair share intact.
    sorted_idxs = sorted(idxs, key=lambda i: _json_wire_len(entries[i]))
    remaining_budget = budget
    remaining_count = len(sorted_idxs)
    for pos, idx in enumerate(sorted_idxs):
        entry_bytes = _json_wire_len(entries[idx])
        fair_share = remaining_budget // remaining_count
        if entry_bytes <= fair_share:
            remaining_budget -= entry_bytes
            remaining_count -= 1
            continue
        for rem_idx in sorted_idxs[pos:]:
            cap = remaining_budget // remaining_count
            entries[rem_idx] = _fit_text_to_json_wire_bytes(entries[rem_idx], cap)
            remaining_budget -= _json_wire_len(entries[rem_idx])
            remaining_count -= 1
        break


def _cap_summary_entries(
    entries: list[str],
    max_input_bytes: int,
    *,
    handoff_flags: Sequence[bool] | None = None,
) -> str:
    joined = "\n\n".join(entries)
    if _json_wire_len(joined) <= max_input_bytes:
        return joined

    count = len(entries)
    # "\n\n" serializes as "\\n\\n" (4 JSON wire bytes).
    sep_overhead = max(0, (count - 1) * 4)
    available = max(0, max_input_bytes - sep_overhead)

    working = list(entries)
    flags = (
        list(handoff_flags)
        if handoff_flags is not None and len(handoff_flags) == count
        else [False] * count
    )
    ordinary_idxs = [i for i in range(count) if not flags[i]]
    handoff_idxs = [i for i in range(count) if flags[i]]

    # Upgrade B: shrink ordinary non-handoff entries first before touching prior handoff blocks.
    handoff_bytes = sum(_json_wire_len(working[i]) for i in handoff_idxs)
    if ordinary_idxs and handoff_bytes <= available:
        _fit_entry_group(working, ordinary_idxs, available - handoff_bytes)
        result = "\n\n".join(working)
        if _json_wire_len(result) <= max_input_bytes:
            return result

    # Fall back to shrinking ordinary entries to empty and then trimming handoff entries.
    if ordinary_idxs:
        _fit_entry_group(working, ordinary_idxs, 0)
    ordinary_bytes = sum(_json_wire_len(working[i]) for i in ordinary_idxs)
    _fit_entry_group(working, handoff_idxs, max(0, available - ordinary_bytes))

    result = "\n\n".join(working)
    if _json_wire_len(result) > max_input_bytes:
        result = _fit_text_to_json_wire_bytes(result, max_input_bytes)
    return result


def _extract_turn0_goal_prompt(
    messages: Sequence[dict[str, Any]],
    middle_start: int,
    max_bytes: int,
) -> str | None:
    for msg in messages[:middle_start]:
        if msg.get("role") == "user":
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                return _truncate_json_wire_bytes(content.strip(), max_bytes)
    return None


def build_compaction_summary_messages(
    middle_messages: Sequence[dict[str, Any]],
    *,
    goal_prompt: str | None = None,
    max_input_bytes: int | None = None,
    goal_max_bytes: int | None = None,
) -> list[dict[str, Any]]:
    """Serialize ``middle_messages`` into a structured summarization request.

    Raw ``reasoning`` / ``reasoning_content`` fields are omitted. When
    ``goal_prompt`` is provided, a capped read-only ``<task_goal>`` section is
    prepended before ``<history>``. When ``max_input_bytes`` is set, entries are
    trimmed strictly on UTF-8 byte boundaries while protecting prior handoff
    blocks.
    """
    tool_index = _index_tool_calls(middle_messages)
    handoff_flags = [_is_prior_handoff_message(msg) for msg in middle_messages]
    entries = [
        _format_summary_entry(pos + 1, msg, tool_index.get(pos))
        for pos, msg in enumerate(middle_messages)
    ]
    user_header = (
        f"Summarize the following {len(middle_messages)} earlier conversation message(s) "
        "into the 5-section handoff template.\n\n"
    )
    history_open = "<history>\n"
    user_footer = "\n</history>"

    goal_block = ""
    raw_goal = goal_prompt.strip() if isinstance(goal_prompt, str) else ""
    if raw_goal:
        goal_open = "<task_goal>\n"
        goal_close = "\n</task_goal>\n\n"
        goal_cap = (
            goal_max_bytes
            if goal_max_bytes is not None
            else ContextPolicy.stage2_goal_max_bytes
        )
        if max_input_bytes is not None:
            fixed_overhead = (
                _json_wire_len(user_header)
                + _json_wire_len(goal_open)
                + _json_wire_len(goal_close)
                + _json_wire_len(history_open)
                + _json_wire_len(user_footer)
            )
            reserve_for_history = min(256, max(0, (max_input_bytes - fixed_overhead) // 4))
            goal_cap = max(0, min(goal_cap, max_input_bytes - fixed_overhead - reserve_for_history))
        if goal_cap > 0:
            capped_goal = _truncate_json_wire_bytes(raw_goal, goal_cap)
            goal_block = f"{goal_open}{capped_goal}{goal_close}"

    prefix = f"{user_header}{goal_block}{history_open}"
    if max_input_bytes is not None:
        body_budget = max(0, max_input_bytes - _json_wire_len(prefix) - _json_wire_len(user_footer))
        transcript = _cap_summary_entries(entries, body_budget, handoff_flags=handoff_flags)
    else:
        transcript = "\n\n".join(entries)

    content = f"{prefix}{transcript}{user_footer}"
    if max_input_bytes is not None and _json_wire_len(content) > max_input_bytes:
        content = _truncate_json_wire_bytes(content, max_input_bytes)

    return [
        {"role": "system", "content": _COMPACTION_SUMMARY_SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def _trim_tail_tool_outputs(
    tail: Sequence[dict[str, Any]],
    head_chars: int,
    tail_chars: int,
) -> tuple[list[dict[str, Any]], int]:
    trimmed_tail: list[dict[str, Any]] = []
    trimmed_count = 0
    for msg in tail:
        role = msg.get("role")
        if role == "tool" and isinstance(msg.get("content"), str):
            trimmed, did_trim = _head_tail_trim(msg["content"], head_chars, tail_chars)
            if did_trim:
                updated = dict(msg)
                updated["content"] = trimmed
                trimmed_tail.append(updated)
                trimmed_count += 1
                continue
        elif role == "assistant":
            updated, arg_trimmed = _trim_assistant_tool_call_args(msg, head_chars + tail_chars)
            if arg_trimmed > 0:
                trimmed_tail.append(updated)
                trimmed_count += arg_trimmed
                continue
        trimmed_tail.append(msg)
    return trimmed_tail, trimmed_count


async def compact_messages_async(
    messages: list[dict[str, Any]],
    max_model_len: int,
    max_tokens: int,
    estimator: TokenEstimator,
    policy: ContextPolicy | None = None,
    *,
    summarizer: SummaryCallback | None = None,
    summary_output_reserve: int | None = None,
    tools: Sequence[dict[str, Any]] | None = None,
) -> CompactionResult:
    """Two-stage hybrid compaction: Stage-1 micro-compaction + Stage-2 LLM handoff summary.

    Strictly byte-for-byte append-only (zero mutation) when ``est_tokens < stage1``.
    Escalates directly to Stage-2 if Stage-1 leaves ``est_after >= stage1_relief``
    (anti-thrash runway guard) or ``>= stage2``. Falls back fail-closed to
    deterministic head+tail trimming (with kept-tail safety trim parity) if the
    Stage-2 summarizer is absent, raises, returns empty text, or has no middle slice.
    """
    pol = policy or ContextPolicy()
    eff_input_cap = max(1024, max_model_len - max_tokens - pol.reserve_safety_margin)
    stage1, stage2 = compute_watermarks(max_model_len, max_tokens, pol)
    stage1_relief = max(1, min(stage1, int(pol.stage1_relief_ratio * eff_input_cap)))
    bytes_before = estimator.measure_bytes(messages, tools=tools)
    est_before = estimator.tokens_for_bytes(bytes_before)

    if est_before < stage1:
        return CompactionResult(
            messages=messages,
            edited=False,
            stage=0,
            est_tokens_before=est_before,
            est_tokens_after=est_before,
            bytes_after=bytes_before,
        )

    tool_index = _index_tool_calls(messages)
    last_read_pos = _compute_last_read_pos(messages, tool_index)

    compacted_s1, r_stripped, deduped, trimmed = _apply_compaction_pass(
        messages,
        pol.keep_recent_turns,
        pol.middle_head_chars,
        pol.middle_tail_chars,
        tool_index,
        last_read_pos,
    )
    bytes_after_s1 = estimator.measure_bytes(compacted_s1, tools=tools)
    est_after = estimator.tokens_for_bytes(bytes_after_s1)

    # Upgrade D: return Stage-1 only when it reclaims runway below stage1_relief (<= stage2).
    if est_after < stage1_relief:
        edited = (r_stripped + deduped + trimmed) > 0
        return CompactionResult(
            messages=compacted_s1,
            edited=edited,
            stage=1 if edited else 0,
            est_tokens_before=est_before,
            est_tokens_after=est_after,
            reasoning_stripped=r_stripped,
            deduped_reads=deduped,
            trimmed_tool_outputs=trimmed,
            bytes_after=bytes_after_s1,
        )

    middle_start, middle_end = _turn_bounds(compacted_s1, pol.stage2_keep_recent_turns)
    middle_count = middle_end - middle_start
    summary_error: str | None = None

    if summarizer is not None and middle_count > 0:
        goal_prompt = _extract_turn0_goal_prompt(messages, middle_start, pol.stage2_goal_max_bytes)
        effective_reserve = (
            summary_output_reserve
            if summary_output_reserve is not None
            else pol.stage2_summary_max_tokens
        )
        envelope_wire_bytes = estimator.measure_bytes(
            [
                {"role": "system", "content": _COMPACTION_SUMMARY_SYSTEM_PROMPT},
                {"role": "user", "content": ""},
            ]
        )
        max_input_bytes = (
            int(
                (max_model_len - effective_reserve - pol.reserve_safety_margin)
                * estimator.bytes_per_token
                * 0.85
            )
            - envelope_wire_bytes
        )
        if max_input_bytes < 512:
            summary_error = f"insufficient_headroom:{max_input_bytes}"
        else:
            summary_msgs = build_compaction_summary_messages(
                compacted_s1[middle_start:middle_end],
                goal_prompt=goal_prompt,
                max_input_bytes=max_input_bytes,
                goal_max_bytes=pol.stage2_goal_max_bytes,
            )
            raw_summary: Any = None
            try:
                raw_summary = await summarizer(summary_msgs, pol.stage2_summary_max_tokens)
            except Exception as exc:
                summary_error = f"{type(exc).__name__}: {exc}"
                raw_summary = None

            if isinstance(raw_summary, str) and raw_summary.strip():
                handoff_msg = {
                    "role": "assistant",
                    "content": (
                        f"{_HANDOFF_MARKER} — {middle_count} earlier messages summarized]\n\n"
                        f"{raw_summary.strip()}"
                    ),
                }
                tail = list(compacted_s1[middle_end:])
                bridge = (
                    [{"role": "user", "content": _HANDOFF_BRIDGE_USER_MESSAGE}]
                    if (not tail or tail[0].get("role") == "assistant")
                    else []
                )
                assembled = list(compacted_s1[:middle_start]) + [handoff_msg] + bridge + tail
                tail_trimmed = 0
                bytes_assembled = estimator.measure_bytes(assembled, tools=tools)
                est_assembled = estimator.tokens_for_bytes(bytes_assembled)
                if est_assembled >= stage2:
                    trimmed_tail, tail_trimmed = _trim_tail_tool_outputs(
                        tail,
                        pol.stage2_fallback_head_chars,
                        pol.stage2_fallback_tail_chars,
                    )
                    if tail_trimmed > 0:
                        assembled = list(compacted_s1[:middle_start]) + [handoff_msg] + bridge + trimmed_tail
                        bytes_assembled = estimator.measure_bytes(assembled, tools=tools)
                        est_assembled = estimator.tokens_for_bytes(bytes_assembled)

                if est_assembled < est_after:
                    return CompactionResult(
                        messages=assembled,
                        edited=True,
                        stage=2,
                        est_tokens_before=est_before,
                        est_tokens_after=est_assembled,
                        reasoning_stripped=r_stripped,
                        deduped_reads=deduped,
                        trimmed_tool_outputs=trimmed + tail_trimmed,
                        summarized=True,
                        summary_fallback=False,
                        summarized_message_count=middle_count,
                        summary_error=None,
                        bytes_after=bytes_assembled,
                    )
                summary_error = f"non_reduction:{est_assembled}>={est_after}"
            elif summary_error is None:
                summary_error = "empty_summary"

    compacted_s2, r2, d2, t2 = _apply_compaction_pass(
        messages,
        pol.stage2_keep_recent_turns,
        pol.stage2_fallback_head_chars,
        pol.stage2_fallback_tail_chars,
        tool_index,
        last_read_pos,
        trim_non_tool=True,
    )
    bytes_s2 = estimator.measure_bytes(compacted_s2, tools=tools)
    est_s2 = estimator.tokens_for_bytes(bytes_s2)
    # Pass-3 Guard #2: keep fallback-branch tail trimming symmetric with summary happy path.
    if est_s2 >= stage2:
        _, fb_middle_end = _turn_bounds(compacted_s2, pol.stage2_keep_recent_turns)
        trimmed_tail, tail_trimmed = _trim_tail_tool_outputs(
            compacted_s2[fb_middle_end:],
            pol.stage2_fallback_head_chars,
            pol.stage2_fallback_tail_chars,
        )
        if tail_trimmed > 0:
            compacted_s2 = list(compacted_s2[:fb_middle_end]) + trimmed_tail
            t2 += tail_trimmed
            bytes_s2 = estimator.measure_bytes(compacted_s2, tools=tools)
            est_s2 = estimator.tokens_for_bytes(bytes_s2)
    edited_s2 = (r2 + d2 + t2) > 0
    return CompactionResult(
        messages=compacted_s2,
        edited=edited_s2,
        stage=2,
        est_tokens_before=est_before,
        est_tokens_after=est_s2,
        reasoning_stripped=r2,
        deduped_reads=d2,
        trimmed_tool_outputs=t2,
        summarized=False,
        summary_fallback=True,
        summarized_message_count=0,
        summary_error=summary_error,
        bytes_after=bytes_s2,
    )
