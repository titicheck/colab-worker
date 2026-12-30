"""Offline tests for Qwen4 profiles, 7-dim cache key, and CLI routing/flags."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from conftest import run_async

from colab_worker.core import client as client_mod
from colab_worker.core.client import ClientConfig, InferenceClient, ProfileRegistry, parse_env_file
from colab_worker.core.trajectory import WorkerSummary
from colab_worker.core.worker import ConcurrencyPolicy, WorkerResult, reset_concurrency_controllers
from colab_worker.interfaces import cli
from colab_worker.interfaces.cli import compute_compile_cache_key
from colab_worker.mechanisms import JobRuntime
from colab_worker.mechanisms.workflow import WorkflowResult

REPO_ROOT = Path(__file__).resolve().parents[1]
PROFILES_DIR = REPO_ROOT / "profiles"
QWEN4_DIR = PROFILES_DIR / "qwen4-35b-a3b"


def _base_cache_kwargs() -> dict[str, Any]:
    return {
        "sm_arch": "sm80",
        "model_id": "Mohammed-nabulsi/Qwen4-35B-A3B-AWQ-W4A16",
        "model_rev": "b1b8a6f06c929b5c54a3ff3054a72bfb04b782ef",
        "vllm_version": "0.36.0",
        "torch_version": "2.14.0+cu130",
        "cuda_version": "13.0",
        "python_version": "3.13.18",
        "kv_cache_dtype": "fp8",
        "indexer_kv_dtype": "",
        "max_num_seqs": 8,
        "max_num_batched_tokens": 8192,
        "max_model_len": 262144,
        "language_model_only": "1",
        "spec_config": '{"method":"mtp","num_speculative_tokens":3}',
        "engram_config": '{"cpu_offload":true}',
        "hf_overrides": "",
    }


def _fake_worker_result(preset: str, result: Any = None, text: str = "ok") -> WorkerResult:
    return WorkerResult(
        status="ok",
        result=result,
        text=text,
        summary=WorkerSummary(operator="dispatch", turns=[]),
        turns=[],
        preset=preset,
        elapsed_s=0.1,
    )


def _fake_workflow_result(value: Any = None, *, traj: str | None = None) -> WorkflowResult:
    return WorkflowResult(
        status="ok",
        value=value,
        output="done\n" if value is not None else "",
        logs=["step1"] if value is not None else [],
        workers=[],
        summary={"workers": 1} if value is not None else {},
        elapsed_s=0.1,
        trajectory_path=traj,
    )


def test_qwen4_presets_schema_and_no_echo_reasoning_on_wire() -> None:
    reg = ProfileRegistry(profiles_dir=PROFILES_DIR)
    assert reg.list_presets() == ["qwen4-high", "qwen4-low", "qwen4-none", "qwen4-xhigh"]
    assert "qwen4-med" not in reg.list_presets()

    p_none = reg.get_preset("qwen4-none")
    assert (p_none.reasoning_effort, p_none.thinking_token_budget, p_none.max_tokens, p_none.echo_reasoning) == ("none", None, 4096, False)
    assert (p_none.temperature, p_none.top_p, p_none.top_k, p_none.presence_penalty) == (0.7, 0.8, 20, 1.5)
    assert p_none.extra_body == {"chat_template_kwargs": {"preserve_thinking": False}}
    assert "echo_reasoning" not in p_none.extra_body

    p_low = reg.get_preset("qwen4-low")
    assert (p_low.reasoning_effort, p_low.thinking_token_budget, p_low.max_tokens, p_low.echo_reasoning) == ("low", 24576, 40960, True)
    assert (p_low.temperature, p_low.top_p, p_low.top_k) == (1.0, 0.95, 20)
    assert "echo_reasoning" not in p_low.extra_body

    p_high = reg.get_preset("qwen4-high")
    assert (p_high.reasoning_effort, p_high.thinking_token_budget, p_high.max_tokens, p_high.echo_reasoning) == ("high", 32768, 49152, True)
    assert "echo_reasoning" not in p_high.extra_body

    p_xhigh = reg.get_preset("qwen4-xhigh")
    assert (p_xhigh.reasoning_effort, p_xhigh.thinking_token_budget, p_xhigh.max_tokens, p_xhigh.echo_reasoning) == ("xhigh", 49152, 65536, True)
    assert "echo_reasoning" not in p_xhigh.extra_body

    for tier in ("qwen4-none", "qwen4-low", "qwen4-high", "qwen4-xhigh"):
        assert reg.get_compaction_preset(tier) == "qwen4-low"

    overridden = p_high.with_override({"echo_reasoning": False, "name": "spoof"})
    assert overridden.name == "qwen4-high" and overridden.echo_reasoning is False
    assert "echo_reasoning" not in overridden.extra_body and "name" not in overridden.extra_body
    overridden.extra_body["chat_template_kwargs"]["preserve_thinking"] = False
    assert p_high.extra_body["chat_template_kwargs"]["preserve_thinking"] is True

    captured_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "qwen4-35b-a3b", "max_model_len": 262144}]})
        captured_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}},
        )

    async def _run_calls() -> None:
        async with InferenceClient(
            ClientConfig(base_url="http://mock.local/v1", stream=False),
            registry=reg,
            transport=httpx.MockTransport(handler),
        ) as client:
            await client.chat([{"role": "user", "content": "hi"}], preset="qwen4-none")
            await client.chat([{"role": "user", "content": "think"}], preset="qwen4-high")

    run_async(_run_calls())
    assert len(captured_payloads) == 2
    assert "echo_reasoning" not in captured_payloads[0]
    assert captured_payloads[0]["chat_template_kwargs"] == {"preserve_thinking": False}
    assert "thinking_token_budget" not in captured_payloads[0]
    assert "echo_reasoning" not in captured_payloads[1]
    assert captured_payloads[1]["chat_template_kwargs"] == {"preserve_thinking": True}
    assert captured_payloads[1]["thinking_token_budget"] == 32768


def test_hardware_env_profiles_match_calibration_ledger() -> None:
    a100_path, h100_path, g4_path = QWEN4_DIR / "a100-40g.env", QWEN4_DIR / "h100-80g.env", QWEN4_DIR / "g4-96g.env"
    a100 = parse_env_file(a100_path)
    assert a100["MODEL_ID"] == "Mohammed-nabulsi/Qwen4-35B-A3B-AWQ-W4A16"
    assert a100["MODEL_REV"] == "b1b8a6f06c929b5c54a3ff3054a72bfb04b782ef"
    assert (a100["MAX_MODEL_LEN"], a100["KV_CACHE_DTYPE"], a100["INDEXER_KV_DTYPE"]) == ("262144", "fp8", "")
    assert (a100["LANGUAGE_MODEL_ONLY"], a100["MAX_NUM_SEQS"], a100["MAX_NUM_BATCHED_TOKENS"], a100["GPU_MEM_UTIL"]) == ("1", "8", "8192", "0.95")
    assert json.loads(a100["SPEC_CONFIG"]) == {"method": "mtp", "num_speculative_tokens": 3}
    assert json.loads(a100["ENGRAM_CONFIG"]) == {"cpu_offload": True}
    assert "[VERIFIED]" in a100_path.read_text(encoding="utf-8")

    h100 = parse_env_file(h100_path)
    assert h100["MODEL_ID"] == "Qwen/Qwen4-35B-A3B-FP8"
    assert h100["MODEL_REV"] == "96ea0a8503cae69ab63ba4710bce595e50d2998e"
    assert (h100["MAX_MODEL_LEN"], h100["KV_CACHE_DTYPE"], h100["MAX_NUM_SEQS"], h100["MAX_NUM_BATCHED_TOKENS"]) == ("524288", "fp8", "24", "16384")
    assert "# [UNVERIFIED]" in h100_path.read_text(encoding="utf-8")

    g4 = parse_env_file(g4_path)
    assert g4["MODEL_ID"] == "Qwen/Qwen4-35B-A3B-FP8"
    assert g4["MODEL_REV"] == "96ea0a8503cae69ab63ba4710bce595e50d2998e"
    assert (g4["MAX_MODEL_LEN"], g4["KV_CACHE_DTYPE"], g4["INDEXER_KV_DTYPE"]) == ("524288", "nvfp4", "fp8")
    assert (g4["LANGUAGE_MODEL_ONLY"], g4["TRUST_REMOTE_CODE"], g4["MAX_NUM_SEQS"], g4["MAX_NUM_BATCHED_TOKENS"], g4["GPU_MEM_UTIL"]) == ("1", "1", "24", "16384", "auto")
    assert json.loads(g4["SPEC_CONFIG"]) == {"method": "mtp", "num_speculative_tokens": 3}
    assert "index_share_for_mtp_iteration" not in g4["SPEC_CONFIG"]
    assert json.loads(g4["ENGRAM_CONFIG"]) == {"cpu_offload": True}
    assert g4["HF_OVERRIDES"] == ""
    g4_text = g4_path.read_text(encoding="utf-8")
    assert "[VERIFIED] canonical baseline" in g4_text and "provisional" not in g4_text and "[UNVERIFIED]" not in g4_text

    g4_conc = ConcurrencyPolicy.from_env_file(g4_path)
    assert g4_conc.kv_pause_threshold == pytest.approx(0.88)
    assert g4_conc.kv_resume_threshold == pytest.approx(0.82)
    assert g4_conc.waiting_kv_gate == pytest.approx(0.75)
    assert g4_conc.max_admit_per_window == 4


def test_compile_cache_key_determinism_all_7_dimensions() -> None:
    base_kwargs = _base_cache_kwargs()
    base_key = compute_compile_cache_key(**base_kwargs)
    assert base_key == compute_compile_cache_key(**base_kwargs)

    reformatted = {
        **base_kwargs,
        "spec_config": '{ "num_speculative_tokens": 3, "method": "mtp" }',
        "engram_config": '{ "cpu_offload": true }',
    }
    assert compute_compile_cache_key(**reformatted) == base_key

    for field, new_val in (
        ("sm_arch", "sm90"),
        ("model_id", "Qwen/Qwen4-35B-A3B-FP8"),
        ("model_rev", "96ea0a8503cae69ab63ba4710bce595e50d2998e"),
        ("vllm_version", "0.37.0"),
        ("torch_version", "2.15.0+cu130"),
        ("cuda_version", "13.1"),
        ("python_version", "3.12.9"),
        ("max_num_seqs", 16),
        ("max_num_batched_tokens", 16384),
        ("kv_cache_dtype", "nvfp4"),
        ("language_model_only", "0"),
        ("max_model_len", 131072),
        ("indexer_kv_dtype", "fp8"),
        ("spec_config", '{"method":"mtp","num_speculative_tokens":1}'),
        ("engram_config", ""),
        ("hf_overrides", '{"text_config":{"rope_parameters":{"factor":2.0}}}'),
    ):
        assert compute_compile_cache_key(**{**base_kwargs, field: new_val}) != base_key, field


def test_bundled_dir_resolution_precedence_and_no_default_repo_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert not hasattr(cli, "_DEFAULT_REPO_ROOT")

    fake_repo = tmp_path / "repo"
    fake_client = fake_repo / "src" / "colab_worker" / "core" / "client.py"
    fake_client.parent.mkdir(parents=True)
    fake_client.write_text("", encoding="utf-8")
    (fake_repo / "pyproject.toml").write_text("", encoding="utf-8")
    for rel in ("profiles", "server"):
        (fake_repo / rel).mkdir()
        (fake_repo / "src" / "colab_worker" / "_bundled" / rel).mkdir(parents=True)
    monkeypatch.setattr(client_mod, "__file__", str(fake_client))
    assert client_mod._resolve_bundled_dir("profiles") == fake_repo / "src" / "colab_worker" / "_bundled" / "profiles"
    assert client_mod._resolve_bundled_dir("server") == fake_repo / "src" / "colab_worker" / "_bundled" / "server"

    for rel in ("profiles", "server"):
        shutil.rmtree(fake_repo / "src" / "colab_worker" / "_bundled" / rel)
    assert client_mod._resolve_bundled_dir("profiles") == fake_repo / "profiles"
    assert client_mod._resolve_bundled_dir("server") == fake_repo / "server"

    monkeypatch.setattr(client_mod, "__file__", str(Path(tmp_path.anchor) / "a" / "client.py"))
    assert client_mod._resolve_bundled_dir("profiles") is None
    assert client_mod._resolve_bundled_dir("server") is None


def test_cli_routing_and_module_help(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    assert cli.main(["presets", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == ["qwen4-high", "qwen4-low", "qwen4-none", "qwen4-xhigh"]

    env_path = QWEN4_DIR / "a100-40g.env"
    assert (
        cli.main(
            [
                "cache", "key", "--profile-env", str(env_path),
                "--sm-arch", "sm80", "--torch-version", "2.14.0+cu130",
                "--cuda-version", "13.0", "--python-version", "3.13.18",
            ]
        )
        == 0
    )
    assert capsys.readouterr().out.strip() == compute_compile_cache_key(**_base_cache_kwargs())

    schema_file = tmp_path / "schema.json"
    schema_file.write_text('{"type": "object", "properties": {"ok": {"type": "boolean"}}}', encoding="utf-8")
    captured_run: dict[str, Any] = {}

    async def fake_dispatch_one(base_url: str, target_root: str | Path, preset: str, prompt: str, **kwargs: Any) -> WorkerResult:
        captured_run.update(base_url=base_url, target_root=target_root, preset=preset, prompt=prompt, **kwargs)
        return _fake_worker_result(preset, result={"ok": True}, text='{"ok": true}')

    monkeypatch.setattr(cli, "dispatch_one", fake_dispatch_one)
    assert (
        cli.main(
            [
                "run", "--base-url", "http://127.0.0.1:8000/v1", "--target-root", str(tmp_path),
                "--preset", "qwen4-high", "--prompt", "audit this", "--schema-file", str(schema_file),
                "--permission-mode", "coding", "--batch-search-alias", "--trajectory", str(tmp_path / "traj.jsonl"),
                "--api-key", "k-test", "--no-persist", "--json",
            ]
        )
        == 0
    )
    run_out = json.loads(capsys.readouterr().out)
    assert (run_out["status"], run_out["job_id"], run_out["run_dir"], run_out["result"]) == ("ok", None, None, {"ok": True})
    assert captured_run["preset"] == "qwen4-high" and captured_run["permission_mode"] == "coding"
    assert captured_run["include_batch_search_alias"] is True and captured_run["api_key"] == "k-test"
    assert captured_run["json_schema"] == {"type": "object", "properties": {"ok": {"type": "boolean"}}}

    captured_wf: dict[str, Any] = {}

    async def fake_run_workflow(**kwargs: Any) -> WorkflowResult:
        captured_wf.update(kwargs)
        return _fake_workflow_result(value={"count": 2}, traj=str(tmp_path / "wf.jsonl"))

    monkeypatch.setattr(cli, "run_workflow", fake_run_workflow)
    assert (
        cli.main(
            [
                "workflow", "--base-url", "http://127.0.0.1:8000/v1", "--target-root", str(tmp_path),
                "--preset", "qwen4-low", "--script", "result = {'count': 2}",
                "--args", '{"n": 2}', "--model-map", '{"fast": "qwen4-low"}',
                "--permission-mode", "read_only", "--no-persist", "--json",
            ]
        )
        == 0
    )
    wf_out = json.loads(capsys.readouterr().out)
    assert (wf_out["status"], wf_out["job_id"], wf_out["run_dir"], wf_out["value"]) == ("ok", None, None, {"count": 2})
    assert captured_wf["default_preset"] == "qwen4-low" and captured_wf["args"] == {"n": 2}
    assert captured_wf["model_map"] == {"fast": "qwen4-low"} and captured_wf["script"] == "result = {'count': 2}"

    help_proc = subprocess.run([sys.executable, "-m", "colab_worker", "--help"], capture_output=True, text=True, check=False)
    assert help_proc.returncode == 0
    for word in ("presets", "workflow", "jobs", "cache"):
        assert word in help_proc.stdout


def test_cli_allowed_root_profile_env_and_cache_flags(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    reset_concurrency_controllers()
    extra1, extra2 = tmp_path / "extra1", tmp_path / "extra2"
    extra1.mkdir()
    extra2.mkdir()
    env_file = tmp_path / "custom-gpu.env"
    env_file.write_text(
        "KV_PAUSE_THRESHOLD=0.88\nKV_RESUME_THRESHOLD=0.82\nWAITING_KV_GATE=0.75\nMAX_ADMIT_PER_WINDOW=4\n",
        encoding="utf-8",
    )

    captured_run: dict[str, Any] = {}

    async def fake_dispatch_one(base_url: str, target_root: str | Path, preset: str, prompt: str, **kwargs: Any) -> WorkerResult:
        captured_run.update(base_url=base_url, target_root=target_root, **kwargs)
        return _fake_worker_result(preset)

    monkeypatch.setattr(cli, "dispatch_one", fake_dispatch_one)
    assert (
        cli.main(
            [
                "run", "--base-url", "http://127.0.0.1:8910/v1", "--target-root", str(tmp_path),
                "--allowed-root", str(extra1), "--allowed-root", str(extra2), "--allowed-root", str(extra1),
                "--profile-env", str(env_file), "--preset", "qwen4-high", "--prompt", "check", "--no-persist",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert captured_run["allowed_roots"] == [str(tmp_path), str(extra1), str(extra2)]
    ctrl = captured_run["controller"]
    assert ctrl is not None and ctrl.policy.kv_pause_threshold == pytest.approx(0.88)
    assert ctrl.policy.kv_resume_threshold == pytest.approx(0.82) and ctrl.policy.waiting_kv_gate == pytest.approx(0.75)
    assert ctrl.policy.max_admit_per_window == 4 and ctrl.policy.max_concurrency == 64

    captured_wf: dict[str, Any] = {}

    async def fake_run_workflow(**kwargs: Any) -> WorkflowResult:
        captured_wf.update(kwargs)
        return _fake_workflow_result()

    reset_concurrency_controllers()
    monkeypatch.setattr(cli, "run_workflow", fake_run_workflow)
    assert (
        cli.main(
            [
                "workflow", "--base-url", "http://127.0.0.1:8911/v1", "--target-root", str(tmp_path),
                "--allowed-root", str(extra1), "--profile-env", str(env_file),
                "--preset", "qwen4-low", "--script", "result = None", "--no-persist",
            ]
        )
        == 0
    )
    assert captured_wf["allowed_roots"] == [str(tmp_path), str(extra1)]
    assert captured_wf["controller"].policy.kv_pause_threshold == pytest.approx(0.88)
    assert captured_wf["controller"].policy.max_admit_per_window == 4
    reset_concurrency_controllers()

    env_path = QWEN4_DIR / "a100-40g.env"
    assert (
        cli.main(
            [
                "cache", "key", "--profile-env", str(env_path),
                "--sm-arch", "sm80", "--torch-version", "2.14.0+cu130", "--cuda-version", "13.0",
                "--python-version", "3.13.18", "--max-num-batched-tokens", "32768",
                "--hf-overrides", '{"text_config":{"rope_parameters":{"factor":2.0}}}',
            ]
        )
        == 0
    )
    cli_key = capsys.readouterr().out.strip()
    assert cli_key == compute_compile_cache_key(
        **{**_base_cache_kwargs(), "max_num_batched_tokens": "32768", "hf_overrides": '{"text_config":{"rope_parameters":{"factor":2.0}}}'}
    )
    assert cli_key != compute_compile_cache_key(**_base_cache_kwargs())


@pytest.mark.parametrize(
    "subcmd",
    [
        ["run", "--base-url", "http://127.0.0.1:8000/v1", "--target-root", "{root}", "--preset", "qwen4-low", "--prompt", "hi"],
        ["workflow", "--base-url", "http://127.0.0.1:8000/v1", "--target-root", "{root}", "--preset", "qwen4-low", "--script", "result = 1"],
        ["jobs", "resume", "job-1", "--base-url", "http://127.0.0.1:8000/v1", "--prompt", "cont"],
    ],
)
def test_cli_boolean_optional_flags_tri_state(tmp_path: Path, subcmd: list[str]) -> None:
    parser = cli.build_parser()
    cmd_argv = [part.format(root=str(tmp_path)) for part in subcmd]

    ns_def = parser.parse_args(cmd_argv)
    rt_def = cli._make_runtime(ns_def)
    assert ns_def.batch_search_alias is None and ns_def.compress_requests is None
    assert rt_def._explicit_batch_search_alias is None and rt_def._explicit_compress_requests is None
    assert rt_def._resolve_batch_search_alias({"include_batch_search_alias": True}) is True
    assert rt_def._resolve_compress_requests({"compress_requests": True}) is True

    ns_true = parser.parse_args([*cmd_argv, "--batch-search-alias", "--compress-requests"])
    rt_true = cli._make_runtime(ns_true)
    assert ns_true.batch_search_alias is True and ns_true.compress_requests is True
    assert rt_true._resolve_batch_search_alias({"include_batch_search_alias": False}) is True
    assert rt_true._resolve_compress_requests({"compress_requests": False}) is True

    ns_false = parser.parse_args([*cmd_argv, "--no-batch-search-alias", "--no-compress-requests"])
    rt_false = cli._make_runtime(ns_false)
    assert ns_false.batch_search_alias is False and ns_false.compress_requests is False
    assert rt_false._resolve_batch_search_alias({"include_batch_search_alias": True}) is False
    assert rt_false._resolve_compress_requests({"compress_requests": True}) is False


def test_cli_cache_env_resolution_detect_and_dim_dedup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = cli.build_parser()
    g4_env = QWEN4_DIR / "g4-96g.env"
    common = [
        "cache", "key", "--profile-env", str(g4_env),
        "--sm-arch", "sm120", "--vllm-version", "0.36.0", "--torch-version", "2.14.0+cu130",
        "--cuda-version", "13.0", "--python-version", "3.13.18",
    ]
    # S1:W-12: presence semantics (unset vs explicit empty env var).
    monkeypatch.delenv("INDEXER_KV_DTYPE", raising=False)
    ns_unset = parser.parse_args(common)
    env_unset = cli._resolve_cache_env(ns_unset)
    key_unset = compute_compile_cache_key(**{attr: env_unset.get(k, "") for k, attr in cli._CACHE_DIM_ATTRS})
    assert env_unset["INDEXER_KV_DTYPE"] == "fp8" and key_unset.endswith("__eng582e0ca5")

    monkeypatch.setenv("INDEXER_KV_DTYPE", "")
    env_empty = cli._resolve_cache_env(ns_unset)
    key_empty = compute_compile_cache_key(**{attr: env_empty.get(k, "") for k, attr in cli._CACHE_DIM_ATTRS})
    assert env_empty["INDEXER_KV_DTYPE"] == "" and key_empty.endswith("__eng4e0b2853")

    # PROFILE_ENV env var fallback vs explicit --profile-env.
    prof_env = tmp_path / "from_env.env"
    prof_env.write_text("MODEL_ID=org/from-env\nINDEXER_KV_DTYPE=fp8\n", encoding="utf-8", newline="\n")
    prof_cli = tmp_path / "from_cli.env"
    prof_cli.write_text("MODEL_ID=org/from-cli\nINDEXER_KV_DTYPE=bf16\n", encoding="utf-8", newline="\n")
    monkeypatch.setenv("PROFILE_ENV", str(prof_env))
    monkeypatch.delenv("MODEL_ID", raising=False)
    monkeypatch.delenv("INDEXER_KV_DTYPE", raising=False)
    assert cli._resolve_cache_env(parser.parse_args(["cache", "key"]))["MODEL_ID"] == "org/from-env"
    assert cli._resolve_cache_env(parser.parse_args(["cache", "key", "--profile-env", str(prof_cli)]))["INDEXER_KV_DTYPE"] == "bf16"

    # Storage/release defaults are None; --detect delegates without parse_env_file; 16 dims forwarded cleanly.
    ns_cache_min = parser.parse_args(["cache", "pull"])
    for attr in ("repo", "tag", "cache_dir", "flashinfer_cache_dir", "torchinductor_cache_dir"):
        assert getattr(ns_cache_min, attr) is None

    captured: dict[str, Any] = {}

    def _fake_run(cmd: list[str], *, env: dict[str, str], check: bool) -> subprocess.CompletedProcess[str]:
        captured["cmd"], captured["env"] = cmd, env
        return subprocess.CompletedProcess(cmd, 0)

    def _forbid_parse(_path: str) -> dict[str, str]:
        raise AssertionError("parse_env_file must not be called when delegating to cache_sync.sh")

    with monkeypatch.context() as mp:
        mp.setattr(cli, "parse_env_file", _forbid_parse)
        mp.setattr(cli.subprocess, "run", _fake_run)
        mp.setenv("RELEASE_REPO", "caller/repo")
        mp.delenv("RELEASE_TAG", raising=False)
        assert cli._cmd_cache(parser.parse_args(["cache", "key", "--detect", "--profile-env", str(g4_env), "--tag", "cli-tag", "--sm-arch", "sm120"])) == 0
    assert captured["env"]["MSYS_NO_PATHCONV"] == "1" and captured["env"]["MSYS2_ARG_CONV_EXCL"] == "*"
    assert captured["env"]["CW_PYTHON"] == sys.executable and captured["env"]["SM_ARCH"] == "sm120"
    assert "--tag" in captured["cmd"] and "cli-tag" in captured["cmd"] and "--repo" not in captured["cmd"]

    with monkeypatch.context() as mp:
        mp.setattr(cli.subprocess, "run", _fake_run)
        mp.delenv("RELEASE_TAG", raising=False)
        mp.delenv("TRITON_CACHE_DIR", raising=False)
        assert cli._cmd_cache(parser.parse_args(["cache", "pull", "--tag", "my-tag", "--cache-dir", "/tmp/tr", "--sm-arch", "sm120", "--hf-overrides", "{}"])) == 0
    assert len(cli._CACHE_DIM_ATTRS) == 16
    assert captured["env"]["SM_ARCH"] == "sm120" and captured["env"]["HF_OVERRIDES"] == "{}"
    assert "RELEASE_TAG" not in captured["env"] and "TRITON_CACHE_DIR" not in captured["env"]
    assert "--tag" in captured["cmd"] and "--cache-dir" in captured["cmd"]


def test_cli_no_persist_sigterm_json_errors_and_jobs_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = cli.build_parser()
    env_file = tmp_path / "np.env"
    env_file.write_text("KV_PAUSE_THRESHOLD=0.77\nMAX_ADMIT_PER_WINDOW=2\n", encoding="utf-8", newline="\n")
    with monkeypatch.context() as mp:
        mp.setenv("COLAB_WORKER_PROFILE_ENV", str(env_file))
        mp.setenv("COLAB_WORKER_BATCH_SEARCH_ALIAS", "true")
        mp.setenv("COLAB_WORKER_COMPRESS_REQUESTS", "yes")
        ns_np = parser.parse_args(["run", "--base-url", "http://127.0.0.1:8912/v1", "--target-root", str(tmp_path), "--preset", "qwen4-low", "--prompt", "hi", "--no-persist"])
        _reg, ctrl, wpol, _hooks, alias_flag = cli._run_no_persist_setup(ns_np)
        assert ctrl is not None and ctrl.policy.kv_pause_threshold == pytest.approx(0.77)
        assert wpol.client_config.compress_requests is True and alias_flag is True
    reset_concurrency_controllers()

    async def _test_sigterm() -> None:
        cb_holder: list[Any] = []
        loop = asyncio.get_running_loop()
        orig_os_name, orig_add, orig_rem = os.name, loop.add_signal_handler, loop.remove_signal_handler
        try:
            with monkeypatch.context() as mp:
                mp.setattr(os, "name", "posix")
                mp.setattr(loop, "add_signal_handler", lambda _sig, cb: cb_holder.append(cb))
                mp.setattr(loop, "remove_signal_handler", lambda _sig: None)

                async def _shielded() -> str:
                    if cb_holder:
                        cb_holder[0]()
                    return "normal_return"

                with pytest.raises(asyncio.CancelledError):
                    await asyncio.create_task(cli._run_with_sigterm(_shielded))
        finally:
            assert (os.name, loop.add_signal_handler, loop.remove_signal_handler) == (orig_os_name, orig_add, orig_rem)

    run_async(_test_sigterm())

    # F3-03 Option A: persisted --json emits error_kind & error_message.
    fake_handle = SimpleNamespace(job_id="abc123def456", run_dir=tmp_path / "run_dir")
    fake_res = {"status": "error", "result": None, "text": "", "error_kind": "worker_timeout", "error_message": "timed out after 5s", "summary": {}}
    monkeypatch.setattr(cli, "_run_persisted_cli_job", lambda args, starter: (fake_handle, fake_res))
    for argv in (
        ["run", "--base-url", "http://127.0.0.1:8000/v1", "--preset", "p", "--target-root", str(tmp_path), "--prompt", "hi", "--json"],
        ["workflow", "--base-url", "http://127.0.0.1:8000/v1", "--preset", "p", "--target-root", str(tmp_path), "--script", "result = 1", "--json"],
    ):
        assert cli.main(argv) == 1
        out = json.loads(capsys.readouterr().out)
        assert out["error_kind"] == "worker_timeout" and out["error_message"] == "timed out after 5s"

    # --no-persist rejects worktree; jobs list/status/result/cleanup roundtrip.
    assert (
        cli.main(
            [
                "run", "--base-url", "http://127.0.0.1:8000/v1", "--target-root", str(tmp_path),
                "--preset", "qwen4-low", "--prompt", "hi", "--workspace", "worktree", "--no-persist",
            ]
        )
        == 2
    )
    assert "cannot be combined" in capsys.readouterr().err

    run_root = tmp_path / "runs"
    jdir = run_root / "j123"
    jdir.mkdir(parents=True)
    (jdir / "meta.json").write_text(json.dumps({"job_id": "j123", "mechanism": "subagent", "state": "ok", "preset": "qwen4-low"}), encoding="utf-8")
    (jdir / "result.json").write_text(json.dumps({"job_id": "j123", "status": "ok", "result": "hello"}), encoding="utf-8")

    assert cli.main(["jobs", "list", "--run-root", str(run_root), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["job_id"] == "j123"
    assert cli.main(["jobs", "status", "j123", "--run-root", str(run_root), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["state"] == "ok"
    assert cli.main(["jobs", "result", "j123", "--run-root", str(run_root), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["result"] == "hello"
    assert cli.main(["jobs", "cleanup", "j123", "--run-root", str(run_root), "--remove-dir", "--json"]) == 0
    assert not jdir.exists()


def test_cli_cmd_remote_exec_controller_and_profile_env_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prof_env = tmp_path / "prof.env"
    prof_env.write_text("KV_PAUSE_THRESHOLD=0.86\nMAX_ADMIT_PER_WINDOW=3\n", encoding="utf-8", newline="\n")
    captured_rt: list[JobRuntime] = []

    class _FakeExecRuntime(JobRuntime):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            captured_rt.append(self)

        async def run_existing_spec(self, _spec: Any, *, run_root: Any) -> dict[str, Any]:
            return {"status": "ok"}

    monkeypatch.setattr(cli, "JobRuntime", _FakeExecRuntime)
    spec_file = tmp_path / "spec.json"
    spec_file.write_text(
        json.dumps({"job_id": "remexec1", "base_url": "http://127.0.0.1:18123/v1", "api_key": "k-spec", "concurrency_policy": {"max_concurrency": 9}}),
        encoding="utf-8",
    )
    monkeypatch.delenv("COLAB_WORKER_PROFILE_ENV", raising=False)
    monkeypatch.delenv("COLAB_WORKER_API_KEY", raising=False)
    assert cli._cmd_remote_exec(argparse.Namespace(spec=str(spec_file), run_root=str(tmp_path / "rr"))) == 0
    assert captured_rt[-1]._injected_controller is not None
    assert captured_rt[-1]._injected_controller.policy.max_concurrency == 9
    assert captured_rt[-1]._injected_controller._api_key == "k-spec"

    monkeypatch.setenv("COLAB_WORKER_PROFILE_ENV", str(prof_env))
    assert cli._cmd_remote_exec(argparse.Namespace(spec=str(spec_file), run_root=str(tmp_path / "rr"))) == 0
    assert captured_rt[-1]._injected_controller is not None
    assert captured_rt[-1]._injected_controller.policy.kv_pause_threshold == 0.86
    assert captured_rt[-1]._injected_controller.policy.max_concurrency == 64


def test_cli_int_or_str_rejects_non_ascii_digits() -> None:
    assert cli._int_or_str("42") == 42
    assert cli._int_or_str("²") == "²"
    assert cli._int_or_str("٣") == "٣"
