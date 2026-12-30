"""Strict JSON Schema validation and tolerant pre-call argument normalization."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from jsonschema import Draft202012Validator

_INT_STR_RE = re.compile(r"^[+-]?\d+$", re.ASCII)


def _canon_key(key: str) -> str:
    return key.replace("_", "").lower()


def _expected_types(prop_schema: dict[str, Any]) -> set[str]:
    raw_type = prop_schema.get("type")
    if isinstance(raw_type, str):
        return {raw_type}
    if isinstance(raw_type, list):
        return {t for t in raw_type if isinstance(t, str)}
    types: set[str] = set()
    for branch_key in ("anyOf", "oneOf"):
        branches = prop_schema.get(branch_key)
        if isinstance(branches, list):
            for branch in branches:
                if isinstance(branch, dict):
                    types.update(_expected_types(branch))
    return types


def _items_schema(prop_schema: dict[str, Any]) -> dict[str, Any] | None:
    items = prop_schema.get("items")
    if isinstance(items, dict):
        return items
    for branch_key in ("anyOf", "oneOf"):
        branches = prop_schema.get(branch_key)
        if isinstance(branches, list):
            for branch in branches:
                if isinstance(branch, dict) and isinstance(branch.get("items"), dict):
                    return branch["items"]
    return None


def strip_code_fence(text: str) -> str:
    """Strip a single outer Markdown code fence if present (linear scan)."""
    s = text.strip()
    if not s.startswith("```"):
        return s
    nl = s.find("\n")
    if nl == -1:
        return s
    info = s[3:nl].rstrip(" \t\r")
    if not all(ch.isascii() and (ch.isalnum() or ch in "_+-") for ch in info):
        return s
    body_start = nl + 1
    if not s.endswith("```"):
        return s
    close_idx = len(s) - 3
    line_start = s.rfind("\n", body_start - 1, close_idx) + 1
    if s[line_start:close_idx].strip(" \t"):
        return s
    return s[body_start:line_start].strip()


def _reject_non_finite_constant(token: str) -> Any:
    raise json.JSONDecodeError(f"Non-finite JSON constant: {token}", "", 0)


def _reject_non_finite_float(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise json.JSONDecodeError(f"Non-finite JSON float: {token}", "", 0)
    return val


def parse_json_strict(raw: str | bytes) -> Any:
    """Parse JSON strictly per RFC 8259, rejecting NaN/Infinity/-Infinity."""
    try:
        return json.loads(
            raw,
            parse_float=_reject_non_finite_float,
            parse_constant=_reject_non_finite_constant,
        )
    except json.JSONDecodeError:
        raise
    except ValueError as exc:
        text = raw.decode("utf-8", errors="replace") if isinstance(raw, (bytes, bytearray)) else raw
        raise json.JSONDecodeError(str(exc), text, 0) from exc


def _try_parse_json(text: str) -> tuple[bool, Any]:
    cleaned = strip_code_fence(text)
    if not cleaned:
        return False, None
    try:
        return True, parse_json_strict(cleaned)
    except json.JSONDecodeError:
        return False, None


def _normalize_value(
    value: Any,
    prop_schema: dict[str, Any],
    *,
    _depth: int = 0,
    _max_depth: int = 32,
) -> tuple[Any, int]:
    if _depth >= _max_depth or not isinstance(prop_schema, dict):
        return value, 0

    expected = _expected_types(prop_schema)
    if not expected:
        return value, 0

    # Never coerce booleans into numeric types (bool is a subclass of int in Python).
    if isinstance(value, bool):
        return value, 0

    norm_count = 0

    # String-typed schemas accept strings verbatim without coercion.
    if "string" in expected and isinstance(value, str):
        return value, 0

    if isinstance(value, str):
        stripped = value.strip()

        if "integer" in expected and "number" not in expected:
            if _INT_STR_RE.match(stripped):
                try:
                    return int(stripped), 1
                except (ValueError, TypeError):
                    return value, 0
            return value, 0

        if "number" in expected:
            if "integer" in expected and _INT_STR_RE.match(stripped):
                try:
                    return int(stripped), 1
                except (ValueError, TypeError):
                    return value, 0
            if "_" in stripped:
                return value, 0
            try:
                num = float(stripped)
            except ValueError:
                return value, 0
            if math.isfinite(num):
                return num, 1
            return value, 0

        if "array" in expected or "object" in expected:
            parsed_ok, parsed = _try_parse_json(value)
            if parsed_ok and "array" in expected and isinstance(parsed, list):
                value = parsed
                norm_count += 1
            elif parsed_ok and "object" in expected and isinstance(parsed, dict):
                value = parsed
                norm_count += 1
            elif "array" in expected and "object" not in expected:
                item_schema = _items_schema(prop_schema)
                if item_schema is not None and "string" in _expected_types(item_schema):
                    return [value], 1
                return value, 0
            else:
                return value, 0

    if isinstance(value, dict):
        obj_schema: dict[str, Any] | None = None
        if isinstance(prop_schema.get("properties"), dict):
            obj_schema = prop_schema
        else:
            candidates: list[dict[str, Any]] = []
            for branch_key in ("anyOf", "oneOf"):
                branches = prop_schema.get(branch_key)
                if isinstance(branches, list):
                    for branch in branches:
                        if isinstance(branch, dict) and isinstance(branch.get("properties"), dict):
                            candidates.append(branch)
            if len(candidates) == 1:
                obj_schema = candidates[0]
        if obj_schema is not None:
            nested, nested_count = normalize_arguments(
                value,
                obj_schema,
                _depth=_depth + 1,
                _max_depth=_max_depth,
            )
            return nested, norm_count + nested_count

    if isinstance(value, list):
        item_schema = _items_schema(prop_schema)
        if item_schema is not None:
            new_items: list[Any] = []
            for item in value:
                coerced_item, c = _normalize_value(
                    item,
                    item_schema,
                    _depth=_depth + 1,
                    _max_depth=_max_depth,
                )
                new_items.append(coerced_item)
                norm_count += c
            value = new_items

    return value, norm_count


def normalize_arguments(
    args: dict[str, Any],
    schema: dict[str, Any],
    *,
    _depth: int = 0,
    _max_depth: int = 32,
) -> tuple[dict[str, Any], int]:
    """Normalize tool arguments against a JSON Schema without mutating the input dict.

    Returns ``(normalized_args, norm_count)``.
    """
    if _depth >= _max_depth or not isinstance(args, dict):
        return args, 0

    properties = schema.get("properties") if isinstance(schema, dict) else None
    if not isinstance(properties, dict):
        return dict(args), 0

    # Build unambiguous canonical key lookup (case- and underscore-insensitive).
    canon_buckets: dict[str, list[str]] = {}
    for prop_name in properties:
        canon_buckets.setdefault(_canon_key(prop_name), []).append(prop_name)
    canon_map = {k: names[0] for k, names in canon_buckets.items() if len(names) == 1}

    normalized: dict[str, Any] = {}
    norm_count = 0

    for raw_key, raw_val in args.items():
        target_key = raw_key
        if raw_key not in properties and isinstance(raw_key, str):
            mapped = canon_map.get(_canon_key(raw_key))
            if mapped is not None and mapped not in args and mapped not in normalized:
                target_key = mapped
                norm_count += 1

        prop_schema = properties.get(target_key)
        if isinstance(prop_schema, dict):
            val, count = _normalize_value(
                raw_val,
                prop_schema,
                _depth=_depth + 1,
                _max_depth=_max_depth,
            )
            norm_count += count
        else:
            val = raw_val
        normalized[target_key] = val

    return normalized, norm_count


def unwrap_finish_payload(
    payload: Any,
    schema: dict[str, Any] | None = None,
) -> tuple[Any, int]:
    """Unwrap fenced/stringified JSON ``finish`` payloads and normalize if structured."""
    if schema is None or not isinstance(schema, dict):
        effective_schema: dict[str, Any] = {"anyOf": [{"type": "object"}, {"type": "array"}]}
    elif not _expected_types(schema):
        effective_schema = {**schema, "anyOf": [{"type": "object"}, {"type": "array"}]}
    else:
        effective_schema = schema
    return _normalize_value(payload, effective_schema)


def _find_non_finite_paths(value: Any, prefix: str = "") -> list[str]:
    found: list[str] = []
    if isinstance(value, float) and not math.isfinite(value):
        found.append(f"{prefix or '<root>'}: non-finite float {value!r} is not allowed")
    elif isinstance(value, dict):
        for k, v in value.items():
            child = f"{prefix}.{k}" if prefix else str(k)
            found.extend(_find_non_finite_paths(v, child))
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            child = f"{prefix}.{i}" if prefix else str(i)
            found.extend(_find_non_finite_paths(item, child))
    return found


def validate_arguments(args: Any, schema: dict[str, Any]) -> list[str]:
    """Validate arguments strictly with JSON Schema Draft 2020-12.

    Returns concise ``"<path>: <message>"`` diagnostics (empty list when valid).
    """
    validator = Draft202012Validator(schema)
    errors = sorted(
        validator.iter_errors(args),
        key=lambda err: ([str(p) for p in err.absolute_path], err.message),
    )
    diagnostics: list[str] = []
    for err in errors:
        path = ".".join(str(p) for p in err.absolute_path) if err.absolute_path else "<root>"
        diagnostics.append(f"{path}: {err.message}")
    diagnostics.extend(_find_non_finite_paths(args))
    return diagnostics


def format_retry_diagnostic(errors: list[str]) -> str:
    """Format validation diagnostics into a targeted retry instruction."""
    if not errors:
        return "Schema validation failed; verify all required fields and types."
    bullet_lines = "\n".join(f"- {err}" for err in errors)
    return (
        "Schema validation failed on the following field(s):\n"
        f"{bullet_lines}\n"
        "Fix only the reported field(s) to match the required schema and retry."
    )
