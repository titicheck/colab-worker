"""Append-only JSONL Trajectory writer and per-operator Pareto summary aggregator."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

_MAX_SAMPLE_ERRORS = 5
_MAX_ERROR_CHARS = 200


@dataclass
class TurnMetrics:
    """Structured telemetry captured for a single model turn."""

    operator: str = "default"
    reasoning_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    budget_saturated: bool = False
    context_edited: bool = False
    arg_norm_count: int = 0
    schema_retry: bool = False
    tool_errors: list[str] = field(default_factory=list)


@dataclass
class WorkerSummary:
    """Aggregated telemetry produced by a single worker execution."""

    operator: str = "default"
    turns: list[TurnMetrics] = field(default_factory=list)
    arg_norm_count: int = 0
    schema_retries: int = 0
    context_edits_count: int = 0
    budget_saturation_count: int = 0
    tool_error_count: int = 0
    sample_tool_errors: list[str] = field(default_factory=list)
    compaction_prompt_tokens: int = 0
    compaction_completion_tokens: int = 0
    compaction_reasoning_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TrajectoryWriter:
    """Append-only UTF-8 LF JSONL Trajectory event writer."""

    def __init__(
        self,
        path: str | Path,
        *,
        flush_each_turn: bool = True,  # [UNVERIFIED] — see docs/research/01-qwen4-multiturn-benchmark.md §8
    ) -> None:
        self.path = Path(path)
        self.flush_each_turn = flush_each_turn
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8", newline="\n")

    def __enter__(self) -> TrajectoryWriter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def record(self, event: dict[str, Any], *, flush: bool | None = None) -> None:
        payload = dict(event)
        payload.setdefault("ts", datetime.now(timezone.utc).isoformat())
        line = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str)
        self._fh.write(f"{line}\n")
        if self.flush_each_turn if flush is None else bool(flush):
            self._fh.flush()

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()


def percentile(values: Sequence[float | int], q: float) -> float | None:
    """Compute linear-interpolated percentile ``q`` in ``[0, 100]``."""
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (max(0.0, min(100.0, q)) / 100.0) * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    weight = pos - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def _empty_bucket() -> dict[str, Any]:
    return {
        "calls": 0,
        "turns": 0,
        "reasoning_tokens": [],
        "budget_saturation_count": 0,
        "context_edits_count": 0,
        "arg_norm_count": 0,
        "schema_retries": 0,
        "tool_error_count": 0,
        "sample_tool_errors": [],
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "compaction_prompt_tokens": 0,
        "compaction_completion_tokens": 0,
        "compaction_reasoning_tokens": 0,
        "_seen_errors": set(),
    }


def _record_error(target: dict[str, Any] | WorkerSummary, raw_err: Any) -> None:
    text = str(raw_err).strip()
    if not text:
        return
    truncated = text[:_MAX_ERROR_CHARS]
    if isinstance(target, WorkerSummary):
        errors = target.sample_tool_errors
        if truncated not in errors and len(errors) < _MAX_SAMPLE_ERRORS:
            errors.append(truncated)
        return
    seen: set[str] = target["_seen_errors"]
    if truncated not in seen and len(target["sample_tool_errors"]) < _MAX_SAMPLE_ERRORS:
        seen.add(truncated)
        target["sample_tool_errors"].append(truncated)


def _ingest_worker(bucket: dict[str, Any], worker: dict[str, Any]) -> None:
    bucket["calls"] += 1
    turns = worker.get("turns") or []

    if isinstance(turns, int):
        bucket["turns"] += turns
        turn_list: list[dict[str, Any]] = []
    elif isinstance(turns, list):
        bucket["turns"] += len(turns)
        turn_list = turns
    else:
        turn_list = []

    raw_rt = worker.get("reasoning_tokens")
    has_worker_rt = isinstance(raw_rt, list) and len(raw_rt) > 0
    if has_worker_rt:
        bucket["reasoning_tokens"].extend(int(x) for x in raw_rt)

    turn_sat = 0
    turn_ctx = 0
    turn_norm = 0
    turn_retry = 0
    turn_err = 0

    for t in turn_list:
        if not isinstance(t, dict):
            continue
        if not has_worker_rt and "reasoning_tokens" in t and t["reasoning_tokens"] is not None:
            bucket["reasoning_tokens"].append(int(t["reasoning_tokens"]))
        bucket["prompt_tokens"] += int(t.get("prompt_tokens") or 0)
        bucket["completion_tokens"] += int(t.get("completion_tokens") or 0)
        if t.get("budget_saturated"):
            turn_sat += 1
        if t.get("context_edited"):
            turn_ctx += 1
        turn_norm += int(t.get("arg_norm_count") or 0)
        if t.get("schema_retry"):
            turn_retry += 1
        errs = t.get("tool_errors") or []
        if isinstance(errs, list):
            turn_err += len(errs)
            for err in errs:
                _record_error(bucket, err)

    bucket["budget_saturation_count"] += int(worker.get("budget_saturation_count") or turn_sat)
    bucket["context_edits_count"] += int(worker.get("context_edits_count") or turn_ctx)
    bucket["arg_norm_count"] += int(worker.get("arg_norm_count") or turn_norm)
    bucket["schema_retries"] += int(worker.get("schema_retries") or turn_retry)
    bucket["tool_error_count"] += int(worker.get("tool_error_count") or turn_err)
    bucket["compaction_prompt_tokens"] += int(worker.get("compaction_prompt_tokens") or 0)
    bucket["compaction_completion_tokens"] += int(worker.get("compaction_completion_tokens") or 0)
    bucket["compaction_reasoning_tokens"] += int(worker.get("compaction_reasoning_tokens") or 0)

    for err in worker.get("sample_tool_errors") or []:
        _record_error(bucket, err)


def _finalize_bucket(bucket: dict[str, Any]) -> dict[str, Any]:
    rt: list[int] = bucket["reasoning_tokens"]
    turns = bucket["turns"]
    sat_count = bucket["budget_saturation_count"]
    return {
        "calls": bucket["calls"],
        "turns": turns,
        "reasoning_tokens": {
            "count": len(rt),
            "p50": percentile(rt, 50),
            "p75": percentile(rt, 75),
            "p90": percentile(rt, 90),
            "p95": percentile(rt, 95),
            "p99": percentile(rt, 99),
            "max": float(max(rt)) if rt else None,
        },
        "budget_saturation_count": sat_count,
        "saturation_rate": (sat_count / turns) if turns > 0 else 0.0,
        "context_edits_count": bucket["context_edits_count"],
        "arg_norm_count": bucket["arg_norm_count"],
        "schema_retries": bucket["schema_retries"],
        "tool_error_count": bucket["tool_error_count"],
        "sample_tool_errors": list(bucket["sample_tool_errors"]),
        "compaction_prompt_tokens": bucket["compaction_prompt_tokens"],
        "compaction_completion_tokens": bucket["compaction_completion_tokens"],
        "compaction_reasoning_tokens": bucket["compaction_reasoning_tokens"],
        "prompt_tokens": bucket["prompt_tokens"] + bucket["compaction_prompt_tokens"],
        "completion_tokens": bucket["completion_tokens"] + bucket["compaction_completion_tokens"],
    }


def summarize_workers(workers: Sequence[dict[str, Any] | WorkerSummary]) -> dict[str, Any]:
    """Compute model-agnostic per-operator and overall Pareto telemetry summaries."""
    per_op: dict[str, dict[str, Any]] = {}
    overall = _empty_bucket()

    for raw in workers:
        worker = raw.to_dict() if isinstance(raw, WorkerSummary) else dict(raw)
        op = str(worker.get("operator") or "default")
        bucket = per_op.setdefault(op, _empty_bucket())
        _ingest_worker(bucket, worker)
        _ingest_worker(overall, worker)

    return {
        "operators": {op: _finalize_bucket(per_op[op]) for op in sorted(per_op)},
        "overall": _finalize_bucket(overall),
    }
