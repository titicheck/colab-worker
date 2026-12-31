"""Offline tests for read-only vLLM metrics parsing and backend origin normalization."""

from __future__ import annotations

import pytest
from conftest import prom_text

from colab_worker.core import (
    METRIC_KV_USAGE,
    METRIC_WAITING,
    MetricsSnapshot,
    normalize_backend_origin,
    parse_vllm_metrics,
)


def test_parse_vllm_metrics_and_edge_cases() -> None:
    snap = parse_vllm_metrics(prom_text(0.73, 2, running=4))
    assert snap is not None
    assert snap.kv_cache_usage == pytest.approx(0.73)
    assert (snap.requests_waiting, snap.requests_running) == (2, 4)

    assert parse_vllm_metrics("# HELP foo bar\nother_metric 1.0\n") is None
    assert parse_vllm_metrics(f"{METRIC_KV_USAGE} NaN\n") is None

    escaped = parse_vllm_metrics(
        'vllm:kv_cache_usage_perc{engine="0",note="a\\"b}c"} 0.42\n'
        'vllm:num_requests_waiting{e="0"} 3\n'
    )
    assert escaped is not None
    assert escaped.kv_cache_usage == pytest.approx(0.42)
    assert escaped.requests_waiting == 3

    for bad_prom in (
        f"{METRIC_KV_USAGE} -0.1\n{METRIC_WAITING} 0\n",
        f"{METRIC_KV_USAGE} 0.5\n{METRIC_KV_USAGE} NaN\n",
        f"{METRIC_KV_USAGE} 0.5\n{METRIC_WAITING} -1\n",
        'vllm:num_requests_waiting{e="0"} 1e308\nvllm:num_requests_waiting{e="1"} 1e308\n',
        'vllm:kv_cache_usage_perc{e="0"} 0.2\n'
        'vllm:num_requests_running{e="0"} 1e308\n'
        'vllm:num_requests_running{e="1"} 1e308\n',
    ):
        assert parse_vllm_metrics(bad_prom) is None

    assert "fetched_at" not in MetricsSnapshot.__dataclass_fields__


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("http://127.0.0.1:8000/v1", "http://127.0.0.1:8000"),
        ("http://127.0.0.1:8000/v1/", "http://127.0.0.1:8000"),
        ("HTTP://LOCALHOST:8000/", "http://localhost:8000"),
        ("http://host/proxy/v1", "http://host/proxy"),
        ("http://user:pass@127.0.0.1:8000/v1", "http://127.0.0.1:8000"),
        ("https://alice:s3cr3t@example.com/api/v1/", "https://example.com/api"),
        ("http://token@[::1]:8000/v1", "http://[::1]:8000"),
        ("http://user:pass@[FD7A:115C:A1E0::1]:8080/v1", "http://[fd7a:115c:a1e0::1]:8080"),
        ("http://[::1]/v1", "http://[::1]"),
        ("user:pass@127.0.0.1:8000/v1", "127.0.0.1:8000"),
        ("user:pass@[::1]:8000/v1", "[::1]:8000"),
    ],
)
def test_normalize_backend_origin_strips_userinfo_and_preserves_ipv6(
    raw: str, expected: str
) -> None:
    assert normalize_backend_origin(raw) == expected
