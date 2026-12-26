"""Prefix-cache-safe context compaction and dynamic token estimation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Sequence


@dataclass(frozen=True)
class ContextPolicy:
    """Watermark and compaction defaults calibrated against docs/research/01-qwen4-multiturn-benchmark.md §8."""

    stage1_ratio: float = 0.70  # [VERIFIED] at 262K
    stage2_ratio: float = 0.85  # [VERIFIED] at 262K
    stage1_eff_ratio: float = 0.80  # [UNVERIFIED] — see docs/research/01-qwen4-multiturn-benchmark.md §8
    stage2_eff_ratio: float = 0.92  # [UNVERIFIED] — see docs/research/01-qwen4-multiturn-benchmark.md §8
    reserve_safety_margin: int = 2048  # [UNVERIFIED] — see docs/research/01-qwen4-multiturn-benchmark.md §8
    keep_recent_turns: int = 4  # [VERIFIED] at 262K
    middle_head_chars: int = 2000  # [UNVERIFIED] — see docs/research/01-qwen4-multiturn-benchmark.md §8
    middle_tail_chars: int = 2000  # [UNVERIFIED] — see docs/research/01-qwen4-multiturn-benchmark.md §8
    stage2_keep_recent_turns: int = 2  # [UNVERIFIED] — see docs/research/01-qwen4-multiturn-benchmark.md §8
    stage2_head_chars: int = 750  # [UNVERIFIED] — see docs/research/01-qwen4-multiturn-benchmark.md §8
    stage2_tail_chars: int = 750  # [UNVERIFIED] — see docs/research/01-qwen4-multiturn-benchmark.md §8
    initial_bytes_per_token: float = 3.2  # [UNVERIFIED] — see docs/research/01-qwen4-multiturn-benchmark.md §8


class TokenEstimator:
    """Byte-based token estimator calibrated dynamically against server prompt_tokens."""

    _MIN_RATIO = 1.0
    _MAX_RATIO = 8.0

    def __init__(self, bytes_per_token: float = 3.2) -> None:
        self.bytes_per_token = self._clamp(bytes_per_token)
        self._calibrated = False

    @classmethod
    def _clamp(cls, ratio: float) -> float:
        return max(cls._MIN_RATIO, min(cls._MAX_RATIO, ratio))

    def measure_bytes(self, messages: Sequence[dict[str, Any]]) -> int:
        total = 0
        for msg in messages:
            total += len(json.dumps(msg, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        return total

    def estimate_messages(self, messages: Sequence[dict[str, Any]]) -> int:
        raw_bytes = self.measure_bytes(messages)
        if raw_bytes == 0:
            return 0
        return max(1, int(round(raw_bytes / self.bytes_per_token)))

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
    stage1_watermark: int
    stage2_watermark: int
    reasoning_stripped: int = 0
    deduped_reads: int = 0
    trimmed_tool_outputs: int = 0


def compute_watermarks(
    max_model_len: int,
    max_tokens: int,
    policy: ContextPolicy | None = None,
) -> tuple[int, int]:
    """Compute output-reserve-aware ``(stage1, stage2)`` token watermarks."""
    pol = policy or ContextPolicy()
    eff_input_cap = max(1024, max_model_len - max_tokens - pol.reserve_safety_margin)
    stage1 = min(int(pol.stage1_ratio * max_model_len), int(pol.stage1_eff_ratio * eff_input_cap))
    stage2 = min(int(pol.stage2_ratio * max_model_len), int(pol.stage2_eff_ratio * eff_input_cap))
    stage1 = max(1, min(stage1, stage2))
    stage2 = max(stage1, stage2)
    return stage1, stage2


def _extract_read_file_key(args_raw: Any) -> tuple[str, Any, Any] | None:
    if isinstance(args_raw, str):
        try:
            args = json.loads(args_raw)
        except json.JSONDecodeError:
            return None
    elif isinstance(args_raw, dict):
        args = args_raw
    else:
        return None

    if not isinstance(args, dict):
        return None

    canon = {k.replace("_", "").lower(): v for k, v in args.items() if isinstance(k, str)}
    path = canon.get("path")
    if not isinstance(path, str) or not path:
        return None
    start_line = canon.get("startline")
    end_line = canon.get("endline")
    return (path, start_line, end_line)


def _index_tool_calls(messages: Sequence[dict[str, Any]]) -> dict[str, tuple[str, tuple[str, Any, Any] | None]]:
    index: dict[str, tuple[str, tuple[str, Any, Any] | None]] = {}
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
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
            index[call_id] = (name, read_key)
    return index


def _head_tail_trim(text: str, head_chars: int, tail_chars: int) -> tuple[str, bool]:
    if len(text) <= head_chars + tail_chars:
        return text, False
    omitted = len(text) - head_chars - tail_chars
    head = text[:head_chars]
    tail = text[-tail_chars:] if tail_chars > 0 else ""
    return f"{head}\n...[truncated {omitted} chars]...\n{tail}", True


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


def _apply_compaction_pass(
    messages: Sequence[dict[str, Any]],
    keep_recent_turns: int,
    head_chars: int,
    tail_chars: int,
    tool_index: dict[str, tuple[str, tuple[str, Any, Any] | None]],
    last_read_pos: dict[tuple[str, Any, Any], int],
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
            if has_reasoning:
                updated = {k: v for k, v in msg.items() if k not in ("reasoning", "reasoning_content")}
                compacted.append(updated)
                reasoning_stripped += 1
            else:
                compacted.append(msg)
            continue

        if role == "tool":
            call_id = msg.get("tool_call_id")
            info = tool_index.get(call_id) if isinstance(call_id, str) else None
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

        compacted.append(msg)

    return compacted, reasoning_stripped, deduped_reads, trimmed_outputs


def compact_messages(
    messages: list[dict[str, Any]],
    max_model_len: int,
    max_tokens: int,
    estimator: TokenEstimator,
    policy: ContextPolicy | None = None,
) -> CompactionResult:
    """Compact conversation history only when estimated tokens cross Stage-1 watermark.

    Strictly byte-for-byte append-only (zero mutation) when ``est_tokens < stage1``.
    """
    pol = policy or ContextPolicy()
    stage1, stage2 = compute_watermarks(max_model_len, max_tokens, pol)
    est_before = estimator.estimate_messages(messages)

    if est_before < stage1:
        return CompactionResult(
            messages=messages,
            edited=False,
            stage=0,
            est_tokens_before=est_before,
            est_tokens_after=est_before,
            stage1_watermark=stage1,
            stage2_watermark=stage2,
        )

    tool_index = _index_tool_calls(messages)
    last_read_pos: dict[tuple[str, Any, Any], int] = {}
    for idx, msg in enumerate(messages):
        if msg.get("role") != "tool":
            continue
        call_id = msg.get("tool_call_id")
        info = tool_index.get(call_id) if isinstance(call_id, str) else None
        if info is not None and info[0] == "read_file" and info[1] is not None:
            last_read_pos[info[1]] = idx

    compacted, r_stripped, deduped, trimmed = _apply_compaction_pass(
        messages,
        pol.keep_recent_turns,
        pol.middle_head_chars,
        pol.middle_tail_chars,
        tool_index,
        last_read_pos,
    )
    est_after = estimator.estimate_messages(compacted)
    stage = 1

    if est_after >= stage2:
        compacted_s2, r2, d2, t2 = _apply_compaction_pass(
            messages,
            pol.stage2_keep_recent_turns,
            pol.stage2_head_chars,
            pol.stage2_tail_chars,
            tool_index,
            last_read_pos,
        )
        compacted = compacted_s2
        r_stripped, deduped, trimmed = r2, d2, t2
        est_after = estimator.estimate_messages(compacted)
        stage = 2

    edited = (r_stripped + deduped + trimmed) > 0
    if not edited and stage == 1:
        stage = 0

    return CompactionResult(
        messages=compacted,
        edited=edited,
        stage=stage,
        est_tokens_before=est_before,
        est_tokens_after=est_after,
        stage1_watermark=stage1,
        stage2_watermark=stage2,
        reasoning_stripped=r_stripped,
        deduped_reads=deduped,
        trimmed_tool_outputs=trimmed,
    )
