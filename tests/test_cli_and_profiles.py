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

from colab_worker.core import client as client_mod
from colab_worker.core.client import ClientConfig, InferenceClient, ProfileRegistry, parse_env_file
from colab_worker.core.trajectory import WorkerSummary
from colab_worker.core.worker import WorkerResult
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


async def test_qwen4_presets_schema_and_no_echo_reasoning_on_wire() -> None:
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

    async with InferenceClient(ClientConfig(base_url="http://mock.local/v1", stream=False), registry=reg, transport=httpx.MockTransport(handler)) as client:
        await client.chat([{"role": "user", "content": "hi"}], preset="qwen4-none")
        await client.chat([{"role": "user", "content": "think"}], preset="qwen4-high")
    assert len(captured_payloads) == 2
    assert "echo_reasoning" not in captured_payloads[0]
    assert captured_payloads[0]["chat_template_kwargs"] == {"preserve_thinking": False}
    assert "thinking_token_budget" not in captured_payloads[0]
    assert "echo_reasoning" not in captured_payloads[1]
    assert captured_payloads[1]["chat_template_kwargs"] == {"preserve_thinking": True}
    assert captured_payloads[1]["thinking_token_budget"] == 32768


def test_hardware_env_profiles_match_calibration_ledger() -> None:
    sm80_path, sm90_path, sm120_path = QWEN4_DIR / "sm80-40g.env", QWEN4_DIR / "sm90-80g.env", QWEN4_DIR / "sm120-96g.env"
    sm80 = parse_env_file(sm80_path)
    assert sm80["GPU_TIER"] == "sm80-40g"
    assert sm80["MODEL_ID"] == "Mohammed-nabulsi/Qwen4-35B-A3B-AWQ-W4A16"
    assert sm80["MODEL_REV"] == "b1b8a6f06c929b5c54a3ff3054a72bfb04b782ef"
    assert (sm80["MAX_MODEL_LEN"], sm80["KV_CACHE_DTYPE"], sm80["INDEXER_KV_DTYPE"]) == ("262144", "fp8", "")
    assert (sm80["LANGUAGE_MODEL_ONLY"], sm80["MAX_NUM_SEQS"], sm80["MAX_NUM_BATCHED_TOKENS"], sm80["GPU_MEM_UTIL"]) == ("1", "8", "8192", "0.95")
    assert json.loads(sm80["SPEC_CONFIG"]) == {"method": "mtp", "num_speculative_tokens": 3}
    assert json.loads(sm80["ENGRAM_CONFIG"]) == {"cpu_offload": True}
    assert "[VERIFIED]" in sm80_path.read_text(encoding="utf-8")

    sm90 = parse_env_file(sm90_path)
    assert sm90["GPU_TIER"] == "sm90-80g"
    assert sm90["MODEL_ID"] == "Qwen/Qwen4-35B-A3B-FP8"
    assert sm90["MODEL_REV"] == "96ea0a8503cae69ab63ba4710bce595e50d2998e"
    assert (sm90["MAX_MODEL_LEN"], sm90["KV_CACHE_DTYPE"], sm90["MAX_NUM_SEQS"], sm90["MAX_NUM_BATCHED_TOKENS"]) == ("524288", "fp8", "24", "16384")
    assert "# [UNVERIFIED]" in sm90_path.read_text(encoding="utf-8")

    sm120 = parse_env_file(sm120_path)
    assert sm120["GPU_TIER"] == "sm120-96g"
    assert sm120["MODEL_ID"] == "Qwen/Qwen4-35B-A3B-FP8"
    assert sm120["MODEL_REV"] == "96ea0a8503cae69ab63ba4710bce595e50d2998e"
    assert (sm120["MAX_MODEL_LEN"], sm120["KV_CACHE_DTYPE"], sm120["INDEXER_KV_DTYPE"]) == ("524288", "nvfp4", "fp8")
    assert (sm120["LANGUAGE_MODEL_ONLY"], sm120["TRUST_REMOTE_CODE"], sm120["MAX_NUM_SEQS"], sm120["MAX_NUM_BATCHED_TOKENS"], sm120["GPU_MEM_UTIL"]) == ("1", "1", "24", "16384", "auto")
    assert json.loads(sm120["SPEC_CONFIG"]) == {"method": "mtp", "num_speculative_tokens": 3}
    assert "index_share_for_mtp_iteration" not in sm120["SPEC_CONFIG"]
    assert json.loads(sm120["ENGRAM_CONFIG"]) == {"cpu_offload": True}
    assert sm120["HF_OVERRIDES"] == ""
    sm120_text = sm120_path.read_text(encoding="utf-8")
    assert "[VERIFIED] canonical baseline" in sm120_text and "provisional" not in sm120_text and "[UNVERIFIED]" not in sm120_text
    expected_sm120_keys = {
        "PROFILE_NAME", "GPU_TIER", "MODEL_ID", "MODEL_REV", "SERVED_MODEL_NAME",
        "MAX_MODEL_LEN", "KV_CACHE_DTYPE", "INDEXER_KV_DTYPE", "LANGUAGE_MODEL_ONLY",
        "TRUST_REMOTE_CODE", "MAX_NUM_SEQS", "MAX_NUM_BATCHED_TOKENS", "GPU_MEM_UTIL",
        "SPEC_CONFIG", "ENGRAM_CONFIG", "HF_OVERRIDES", "REASONING_PARSER",
        "TOOL_CALL_PARSER", "VLLM_VERSION", "TRANSFORMERS_VERSION", "TOKENIZERS_VERSION",
    }
    assert set(sm120) == expected_sm120_keys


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
    assert client_mod.resolve_bundled_dir("profiles") == fake_repo / "src" / "colab_worker" / "_bundled" / "profiles"
    assert client_mod.resolve_bundled_dir("server") == fake_repo / "src" / "colab_worker" / "_bundled" / "server"

    for rel in ("profiles", "server"):
        shutil.rmtree(fake_repo / "src" / "colab_worker" / "_bundled" / rel)
    assert client_mod.resolve_bundled_dir("profiles") == fake_repo / "profiles"
    assert client_mod.resolve_bundled_dir("server") == fake_repo / "server"

    monkeypatch.setattr(client_mod, "__file__", str(Path(tmp_path.anchor) / "a" / "client.py"))
    assert client_mod.resolve_bundled_dir("profiles") is None
    assert client_mod.resolve_bundled_dir("server") is None


def test_cli_routing_and_module_help(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    assert cli.main(["presets", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == ["qwen4-high", "qwen4-low", "qwen4-none", "qwen4-xhigh"]

    env_path = QWEN4_DIR / "sm80-40g.env"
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
                "--permission-mode", "coding", "--trajectory", str(tmp_path / "traj.jsonl"),
                "--api-key", "k-test", "--no-persist", "--json",
            ]
        )
        == 0
    )
    run_out = json.loads(capsys.readouterr().out)
    assert (run_out["status"], run_out["job_id"], run_out["run_dir"], run_out["result"]) == ("ok", None, None, {"ok": True})
    assert captured_run["preset"] == "qwen4-high" and captured_run["permission_mode"] == "coding"
    assert captured_run["api_key"] == "k-test"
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


def test_cli_allowed_root_and_cache_flags(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    extra1, extra2 = tmp_path / "extra1", tmp_path / "extra2"
    extra1.mkdir()
    extra2.mkdir()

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
                "--preset", "qwen4-high", "--prompt", "check", "--no-persist",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert captured_run["allowed_roots"] == [str(tmp_path), str(extra1), str(extra2)]

    captured_wf: dict[str, Any] = {}

    async def fake_run_workflow(**kwargs: Any) -> WorkflowResult:
        captured_wf.update(kwargs)
        return _fake_workflow_result()

    monkeypatch.setattr(cli, "run_workflow", fake_run_workflow)
    assert (
        cli.main(
            [
                "workflow", "--base-url", "http://127.0.0.1:8911/v1", "--target-root", str(tmp_path),
                "--allowed-root", str(extra1),
                "--preset", "qwen4-low", "--script", "result = None", "--no-persist",
            ]
        )
        == 0
    )
    assert captured_wf["allowed_roots"] == [str(tmp_path), str(extra1)]

    env_path = QWEN4_DIR / "sm80-40g.env"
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
    assert ns_def.compress_requests is None
    assert rt_def._explicit_compress_requests is None
    assert rt_def._resolve_compress_requests({"compress_requests": True}) is True

    ns_true = parser.parse_args([*cmd_argv, "--compress-requests"])
    rt_true = cli._make_runtime(ns_true)
    assert ns_true.compress_requests is True
    assert rt_true._resolve_compress_requests({"compress_requests": False}) is True

    ns_false = parser.parse_args([*cmd_argv, "--no-compress-requests"])
    rt_false = cli._make_runtime(ns_false)
    assert ns_false.compress_requests is False
    assert rt_false._resolve_compress_requests({"compress_requests": True}) is False


def test_cli_cache_env_resolution_detect_and_dim_dedup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = cli.build_parser()
    g4_env = QWEN4_DIR / "sm120-96g.env"
    common = [
        "cache", "key", "--profile-env", str(g4_env),
        "--sm-arch", "sm120", "--vllm-version", "0.36.0", "--torch-version", "2.14.0+cu130",
        "--cuda-version", "13.0", "--python-version", "3.13.18",
    ]
    # Presence semantics (unset vs explicit empty env var).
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


async def test_cli_no_persist_sigterm_json_errors_and_jobs_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = cli.build_parser()
    with monkeypatch.context() as mp:
        mp.setenv("COLAB_WORKER_COMPRESS_REQUESTS", "yes")
        ns_np = parser.parse_args(["run", "--base-url", "http://127.0.0.1:8912/v1", "--target-root", str(tmp_path), "--preset", "qwen4-low", "--prompt", "hi", "--no-persist"])
        _reg, wpol, _hooks = cli._run_no_persist_setup(ns_np, base_url=ns_np.base_url)
        assert wpol.client_config is not None and wpol.client_config.compress_requests is True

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

    # Persisted --json emits error_kind & error_message.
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

    # --no-persist rejects worktree.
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


def test_cli_jobs_lifecycle_roundtrip(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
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


def test_cli_cmd_remote_exec_forwards_api_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
        json.dumps({"job_id": "remexec1", "base_url": "http://127.0.0.1:18123/v1", "api_key": "k-spec"}),
        encoding="utf-8",
    )
    monkeypatch.delenv("COLAB_WORKER_API_KEY", raising=False)
    assert cli._cmd_remote_exec(argparse.Namespace(spec=str(spec_file), run_root=str(tmp_path / "rr"))) == 0
    assert captured_rt[-1].api_key == "k-spec"
    assert captured_rt[-1].base_url == "http://127.0.0.1:18123/v1"


def test_cli_int_or_str_rejects_non_ascii_digits() -> None:
    assert cli._int_or_str("42") == 42
    assert cli._int_or_str("²") == "²"
    assert cli._int_or_str("٣") == "٣"


def test_cli_wave2_remote_tailscale_flags_and_aclose(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from colab_worker.interfaces._endpoint import ResolvedEndpoint
    from colab_worker.mechanisms import JobHandle

    # Fail-closed flag combinations
    for bad_argv in (
        ["run", "--plane", "local", "--no-wait", "--base-url", "http://127.0.0.1:8000/v1", "--target-root", str(tmp_path), "--preset", "qwen4-low", "--prompt", "hi"],
        ["run", "--plane", "remote", "--no-persist", "--ssh-target", "root@100.64.0.1", "--target-root", str(tmp_path), "--preset", "qwen4-low", "--prompt", "hi"],
        ["run", "--plane", "remote", "--workspace", "worktree", "--ssh-target", "root@100.64.0.1", "--target-root", str(tmp_path), "--preset", "qwen4-low", "--prompt", "hi"],
        ["run", "--plane", "remote", "--no-wait", "--no-persist", "--ssh-target", "root@100.64.0.1", "--target-root", str(tmp_path), "--preset", "qwen4-low", "--prompt", "hi"],
    ):
        assert cli.main(bad_argv) == 2
        assert capsys.readouterr().err.strip()

    # --tailscale-tag with --no-persist resolves BEFORE dispatch_one
    seen_dispatch_url: list[str] = []

    async def _fake_resolve(self: Any, plane: str, **_kw: Any) -> ResolvedEndpoint:
        return ResolvedEndpoint(
            plane=plane,  # type: ignore[arg-type]
            base_url=("http://100.64.0.7:8080/v1" if plane == "local" else None),
            ssh_target=("root@100.64.0.7" if plane == "remote" else None),
            service_tag="tag:vllm",
        )

    async def _fake_dispatch(base_url: str, *_a: Any, **_kw: Any) -> WorkerResult:
        seen_dispatch_url.append(base_url)
        return _fake_worker_result("qwen4-low", result={"ok": True}, text='{"ok": true}')

    monkeypatch.setattr(cli.EndpointResolver, "resolve", _fake_resolve)
    monkeypatch.setattr(cli, "dispatch_one", _fake_dispatch)
    assert (
        cli.main(
            [
                "run", "--tailscale-tag", "tag:vllm", "--target-root", str(tmp_path),
                "--preset", "qwen4-low", "--prompt", "hi", "--no-persist", "--json",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert seen_dispatch_url == ["http://100.64.0.7:8080/v1"]

    # --plane remote --no-wait --remote-python invokes start + aclose (without wait)
    events: list[str] = []

    class _SpyRuntime:
        def __init__(self, **kw: Any) -> None:
            events.append(f"init:{kw.get('ssh_target')}:{kw.get('remote_python')}")

        def active_local_counts_by_base_url(self) -> dict[str, int]:
            return {}

        def has_active_task(self, _jid: str, *, run_root: Any = None) -> bool:
            return False

        async def start(self, *_a: Any, **kw: Any) -> JobHandle:
            events.append(f"start:{kw.get('plane')}:{kw.get('remote_python')}:{kw.get('service_tag')}")
            return JobHandle("rem123", "subagent", "remote", "inherit", tmp_path / "rem123", "running")

        async def wait(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            raise AssertionError("wait must not be called under --no-wait")

        async def sync_status(self, jid: str, **_kw: Any) -> dict[str, Any]:
            events.append(f"sync:{jid}")
            return {"job_id": jid, "plane": "remote", "state": "ok"}

        def status(self, jid: str, **_kw: Any) -> dict[str, Any]:
            return {"job_id": jid, "plane": "remote", "state": "running"}

        def result(self, jid: str, **_kw: Any) -> dict[str, Any]:
            events.append(f"result:{jid}")
            return {"job_id": jid, "status": "ok"}

        async def cancel(self, jid: str, **_kw: Any) -> dict[str, Any]:
            events.append(f"cancel:{jid}")
            return {"job_id": jid, "state": "cancelled"}

        async def aclose(self) -> None:
            events.append("aclose")

    monkeypatch.setattr(cli, "JobRuntime", _SpyRuntime)
    assert (
        cli.main(
            [
                "run", "--plane", "remote", "--no-wait", "--tailscale-tag", "tag:vllm",
                "--remote-python", "/opt/py", "--target-root", str(tmp_path),
                "--preset", "qwen4-low", "--prompt", "hi", "--json",
            ]
        )
        == 0
    )
    out = json.loads(capsys.readouterr().out)
    assert out["job_id"] == "rem123" and out["state"] == "running"
    assert "start:remote:/opt/py:tag:vllm" in events and "aclose" in events

    # Zero-arg cw jobs status / result / cancel all call sync_status/cancel + aclose
    for argv, expected_ev in (
        (["jobs", "status", "rem123", "--json"], "sync:rem123"),
        (["jobs", "result", "rem123", "--json"], "result:rem123"),
        (["jobs", "cancel", "rem123", "--json"], "cancel:rem123"),
    ):
        events.clear()
        assert cli.main(argv) == 0
        capsys.readouterr()
        assert expected_ev in events and events[-1] == "aclose"


def test_cli_mcp_flags_bind_guard_and_lazy_import(capsys: pytest.CaptureFixture[str]) -> None:
    parser = cli.build_parser()
    mcp_sub = next(
        a.choices["mcp"]
        for a in parser._actions
        if getattr(a, "choices", None) and "mcp" in a.choices
    )
    opts = {opt for action in mcp_sub._actions for opt in action.option_strings}
    assert "--transport" in opts
    assert "--host" in opts
    assert "--port" in opts
    assert "--path" in opts
    assert "--tailscale-tag" in opts
    assert "--tailscale-port" in opts
    assert "--tailscale-user" in opts
    assert "--api-key" not in opts
    assert "--profile-env" not in opts
    assert "--stateless-http" not in opts

    # Invalid --host 0.0.0.0 under streamable-http fails closed with exit code 2.
    assert cli.main(["mcp", "--transport", "streamable-http", "--host", "0.0.0.0"]) == 2
    assert "0.0.0.0" in capsys.readouterr().err

    # Importing cli and running `cw presets` must not import mcp_server or mcp SDK.
    probe = subprocess.run(
        [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            "-c",
            (
                "import sys, colab_worker.interfaces.cli as cli; "
                "assert cli.main(['presets', '--json']) == 0; "
                "assert 'colab_worker.interfaces.mcp_server' not in sys.modules; "
                "assert 'mcp.server.mcpserver' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr
