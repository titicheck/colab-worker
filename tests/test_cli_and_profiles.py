"""Offline tests for Qwen4 Profile, server scripts, 7-dim cache key, and Phase 1 CLI."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from colab_worker.core.client import ClientConfig, InferenceClient, ProfileRegistry
from colab_worker.core.trajectory import WorkerSummary
from colab_worker.core.worker import WorkerResult
from colab_worker.interfaces import cli
from colab_worker.interfaces.cli import compute_compile_cache_key, parse_env_file
from colab_worker.mechanisms.workflow import WorkflowResult

REPO_ROOT = Path(__file__).resolve().parents[1]
PROFILES_DIR = REPO_ROOT / "profiles"
QWEN4_DIR = PROFILES_DIR / "qwen4-35b-a3b"
SERVER_DIR = REPO_ROOT / "server"


def _to_wsl_path(path: Path) -> str:
    resolved = path.resolve()
    drive = resolved.drive.rstrip(":").lower()
    rest = resolved.as_posix().split(":", 1)[1]
    return f"/mnt/{drive}{rest}"


def _has_wsl_bash() -> bool:
    return shutil.which("wsl") is not None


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
        "max_model_len": 262144,
        "language_model_only": "1",
        "spec_config": '{"method":"mtp","num_speculative_tokens":3}',
        "engram_config": '{"cpu_offload":true}',
    }


def test_qwen4_presets_schema_and_no_echo_reasoning_on_wire() -> None:
    reg = ProfileRegistry(profiles_dir=PROFILES_DIR)
    assert reg.list_presets() == ["qwen4-high", "qwen4-low", "qwen4-none", "qwen4-xhigh"]
    assert "qwen4-med" not in reg.list_presets()

    p_none = reg.get_preset("qwen4-none")
    assert p_none.reasoning_effort == "none"
    assert p_none.thinking_token_budget is None
    assert p_none.max_tokens == 4096
    assert p_none.echo_reasoning is False
    assert (p_none.temperature, p_none.top_p, p_none.top_k, p_none.presence_penalty) == (0.7, 0.8, 20, 1.5)
    assert p_none.extra_body == {"chat_template_kwargs": {"preserve_thinking": False}}
    assert "echo_reasoning" not in p_none.extra_body

    p_low = reg.get_preset("qwen4-low")
    assert (p_low.reasoning_effort, p_low.thinking_token_budget, p_low.max_tokens) == ("low", 6144, 14336)
    assert p_low.echo_reasoning is True
    assert (p_low.temperature, p_low.top_p, p_low.top_k) == (1.0, 0.95, 20)
    assert "echo_reasoning" not in p_low.extra_body

    p_high = reg.get_preset("qwen4-high")
    assert (p_high.reasoning_effort, p_high.thinking_token_budget, p_high.max_tokens) == ("high", 16384, 32768)
    assert p_high.echo_reasoning is True
    assert "echo_reasoning" not in p_high.extra_body

    p_xhigh = reg.get_preset("qwen4-xhigh")
    assert (p_xhigh.reasoning_effort, p_xhigh.thinking_token_budget, p_xhigh.max_tokens) == ("xhigh", 24576, 40960)
    assert p_xhigh.echo_reasoning is True
    assert "echo_reasoning" not in p_xhigh.extra_body

    overridden = p_high.with_override({"echo_reasoning": False})
    assert overridden.echo_reasoning is False
    assert "echo_reasoning" not in overridden.extra_body

    captured_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "qwen4-35b-a3b", "max_model_len": 262144}]})
        captured_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    async def run_calls() -> None:
        transport = httpx.MockTransport(handler)
        client = InferenceClient(
            ClientConfig(base_url="http://mock.local/v1", stream=False),
            registry=reg,
            transport=transport,
        )
        try:
            await client.chat([{"role": "user", "content": "hi"}], preset="qwen4-none")
            await client.chat([{"role": "user", "content": "think"}], preset="qwen4-high")
        finally:
            await client.aclose()

    asyncio.run(run_calls())
    assert len(captured_payloads) == 2
    assert "echo_reasoning" not in captured_payloads[0]
    assert captured_payloads[0]["chat_template_kwargs"] == {"preserve_thinking": False}
    assert "thinking_token_budget" not in captured_payloads[0]
    assert "echo_reasoning" not in captured_payloads[1]
    assert captured_payloads[1]["chat_template_kwargs"] == {"preserve_thinking": True}
    assert captured_payloads[1]["thinking_token_budget"] == 16384


def test_hardware_env_profiles_match_calibration_ledger() -> None:
    a100_path = QWEN4_DIR / "a100-40g.env"
    h100_path = QWEN4_DIR / "h100-80g.env"
    g4_path = QWEN4_DIR / "g4-96g.env"

    a100 = parse_env_file(a100_path)
    assert a100["MODEL_ID"] == "Mohammed-nabulsi/Qwen4-35B-A3B-AWQ-W4A16"
    assert a100["MODEL_REV"] == "b1b8a6f06c929b5c54a3ff3054a72bfb04b782ef"
    assert a100["MAX_MODEL_LEN"] == "262144"
    assert a100["KV_CACHE_DTYPE"] == "fp8"
    assert a100["INDEXER_KV_DTYPE"] == ""
    assert a100["LANGUAGE_MODEL_ONLY"] == "1"
    assert a100["MAX_NUM_SEQS"] == "8"
    assert a100["MAX_NUM_BATCHED_TOKENS"] == "8192"
    assert a100["GPU_MEM_UTIL"] == "0.95"
    assert json.loads(a100["SPEC_CONFIG"]) == {"method": "mtp", "num_speculative_tokens": 3}
    assert json.loads(a100["ENGRAM_CONFIG"]) == {"cpu_offload": True}
    assert "[VERIFIED]" in a100_path.read_text(encoding="utf-8")

    h100 = parse_env_file(h100_path)
    assert h100["MODEL_ID"] == "Qwen/Qwen4-35B-A3B-FP8"
    assert h100["MODEL_REV"] == "96ea0a8503cae69ab63ba4710bce595e50d2998e"
    assert h100["MAX_MODEL_LEN"] == "524288"
    assert h100["KV_CACHE_DTYPE"] == "fp8"
    assert h100["MAX_NUM_SEQS"] == "24"
    assert h100["MAX_NUM_BATCHED_TOKENS"] == "16384"
    assert "# [UNVERIFIED]" in h100_path.read_text(encoding="utf-8")

    g4 = parse_env_file(g4_path)
    assert g4["MODEL_ID"] == "Qwen/Qwen4-35B-A3B-FP8"
    assert g4["MODEL_REV"] == "96ea0a8503cae69ab63ba4710bce595e50d2998e"
    assert g4["MAX_MODEL_LEN"] == "524288"
    assert g4["KV_CACHE_DTYPE"] == "nvfp4"
    assert g4["INDEXER_KV_DTYPE"] == "fp8"
    assert g4["MAX_NUM_SEQS"] == "24"
    assert g4["MAX_NUM_BATCHED_TOKENS"] == "16384"
    assert "# [UNVERIFIED]" in g4_path.read_text(encoding="utf-8")


def test_compile_cache_key_determinism_all_7_dimensions() -> None:
    base_kwargs = _base_cache_kwargs()
    base_key = compute_compile_cache_key(**base_kwargs)
    assert base_key == compute_compile_cache_key(**base_kwargs)

    # Whitespace/order invariance for JSON engine_opts fields.
    reformatted = dict(base_kwargs)
    reformatted["spec_config"] = '{ "num_speculative_tokens": 3, "method": "mtp" }'
    reformatted["engram_config"] = '{ "cpu_offload": true }'
    assert compute_compile_cache_key(**reformatted) == base_key

    mutations = {
        "sm_arch": "sm90",
        "model_id": "Qwen/Qwen4-35B-A3B-FP8",
        "model_rev": "96ea0a8503cae69ab63ba4710bce595e50d2998e",
        "vllm_version": "0.37.0",
        "torch_version": "2.15.0+cu130",
        "cuda_version": "13.1",
        "python_version": "3.12.9",
        "max_num_seqs": 16,
        "kv_cache_dtype": "nvfp4",
        "language_model_only": "0",
        "max_model_len": 131072,
        "indexer_kv_dtype": "fp8",
        "spec_config": '{"method":"mtp","num_speculative_tokens":1}',
        "engram_config": "",
    }
    for field, new_val in mutations.items():
        mutated = dict(base_kwargs)
        mutated[field] = new_val
        assert compute_compile_cache_key(**mutated) != base_key, f"Mutation of {field} did not change cache key"


def test_server_scripts_syntax_and_bash_python_key_parity() -> None:
    serve_sh = SERVER_DIR / "serve_vllm.sh"
    cache_sh = SERVER_DIR / "cache_sync.sh"
    assert b"\r" not in serve_sh.read_bytes()
    assert b"\r" not in cache_sh.read_bytes()

    if not _has_wsl_bash():
        pytest.skip("wsl not available")

    syntax = subprocess.run(
        ["wsl", "-u", "root", "-e", "bash", "-n", _to_wsl_path(serve_sh), _to_wsl_path(cache_sh)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert syntax.returncode == 0, f"bash -n failed: {syntax.stderr}"

    env_path = QWEN4_DIR / "a100-40g.env"
    parsed = parse_env_file(env_path)
    py_key = compute_compile_cache_key(
        sm_arch="sm80",
        model_id=parsed["MODEL_ID"],
        model_rev=parsed["MODEL_REV"],
        vllm_version=parsed["VLLM_VERSION"],
        torch_version="2.14.0+cu130",
        cuda_version="13.0",
        python_version="3.13.18",
        kv_cache_dtype=parsed["KV_CACHE_DTYPE"],
        indexer_kv_dtype=parsed["INDEXER_KV_DTYPE"],
        max_num_seqs=parsed["MAX_NUM_SEQS"],
        max_model_len=parsed["MAX_MODEL_LEN"],
        language_model_only=parsed["LANGUAGE_MODEL_ONLY"],
        spec_config=parsed["SPEC_CONFIG"],
        engram_config=parsed["ENGRAM_CONFIG"],
    )

    bash_proc = subprocess.run(
        [
            "wsl",
            "-u",
            "root",
            "-e",
            "env",
            "SM_ARCH=sm80",
            "TORCH_VERSION=2.14.0+cu130",
            "CUDA_VERSION=13.0",
            "PYTHON_VERSION=3.13.18",
            "bash",
            _to_wsl_path(cache_sh),
            "key",
            "--profile-env",
            _to_wsl_path(env_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bash_proc.returncode == 0, f"cache_sync.sh key failed: {bash_proc.stderr}"
    assert bash_proc.stdout.strip() == py_key

    # Confirm explicit env override wins over PROFILE_ENV in Bash and Python.
    py_override = compute_compile_cache_key(
        sm_arch="sm80",
        model_id=parsed["MODEL_ID"],
        model_rev=parsed["MODEL_REV"],
        vllm_version=parsed["VLLM_VERSION"],
        torch_version="2.14.0+cu130",
        cuda_version="13.0",
        python_version="3.13.18",
        kv_cache_dtype=parsed["KV_CACHE_DTYPE"],
        indexer_kv_dtype=parsed["INDEXER_KV_DTYPE"],
        max_num_seqs="16",
        max_model_len=parsed["MAX_MODEL_LEN"],
        language_model_only=parsed["LANGUAGE_MODEL_ONLY"],
        spec_config=parsed["SPEC_CONFIG"],
        engram_config=parsed["ENGRAM_CONFIG"],
    )
    assert py_override != py_key

    bash_override = subprocess.run(
        [
            "wsl",
            "-u",
            "root",
            "-e",
            "env",
            "SM_ARCH=sm80",
            "TORCH_VERSION=2.14.0+cu130",
            "CUDA_VERSION=13.0",
            "PYTHON_VERSION=3.13.18",
            "MAX_NUM_SEQS=16",
            "bash",
            _to_wsl_path(cache_sh),
            "key",
            "--profile-env",
            _to_wsl_path(env_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bash_override.returncode == 0, f"cache_sync.sh override failed: {bash_override.stderr}"
    assert bash_override.stdout.strip() == py_override


def test_cli_routing_and_module_help(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    rc = cli.main(["presets", "--json"])
    assert rc == 0
    assert json.loads(capsys.readouterr().out) == [
        "qwen4-high",
        "qwen4-low",
        "qwen4-none",
        "qwen4-xhigh",
    ]

    env_path = QWEN4_DIR / "a100-40g.env"
    rc = cli.main(
        [
            "cache",
            "key",
            "--profile-env",
            str(env_path),
            "--sm-arch",
            "sm80",
            "--torch-version",
            "2.14.0+cu130",
            "--cuda-version",
            "13.0",
            "--python-version",
            "3.13.18",
        ]
    )
    assert rc == 0
    expected_key = compute_compile_cache_key(**_base_cache_kwargs())
    assert capsys.readouterr().out.strip() == expected_key

    schema_file = tmp_path / "schema.json"
    schema_file.write_text('{"type": "object", "properties": {"ok": {"type": "boolean"}}}', encoding="utf-8")
    captured_run: dict[str, Any] = {}

    async def fake_dispatch_one(
        base_url: str,
        target_root: str | Path,
        preset: str,
        prompt: str,
        **kwargs: Any,
    ) -> WorkerResult:
        captured_run.update(
            base_url=base_url,
            target_root=target_root,
            preset=preset,
            prompt=prompt,
            **kwargs,
        )
        return WorkerResult(
            status="ok",
            result={"ok": True},
            text='{"ok": true}',
            summary=WorkerSummary(operator="dispatch", turns=[]),
            turns=[],
            preset=preset,
            elapsed_s=0.1,
        )

    monkeypatch.setattr(cli, "dispatch_one", fake_dispatch_one)
    rc = cli.main(
        [
            "run",
            "--base-url",
            "http://127.0.0.1:8000/v1",
            "--target-root",
            str(tmp_path),
            "--preset",
            "qwen4-high",
            "--prompt",
            "audit this",
            "--schema-file",
            str(schema_file),
            "--permission-mode",
            "verify",
            "--batch-search-alias",
            "--trajectory",
            str(tmp_path / "traj.jsonl"),
            "--api-key",
            "k-test",
            "--json",
        ]
    )
    assert rc == 0
    run_out = json.loads(capsys.readouterr().out)
    assert run_out["status"] == "ok"
    assert run_out["result"] == {"ok": True}
    assert captured_run["preset"] == "qwen4-high"
    assert captured_run["prompt"] == "audit this"
    assert captured_run["permission_mode"] == "verify"
    assert captured_run["include_batch_search_alias"] is True
    assert captured_run["json_schema"] == {"type": "object", "properties": {"ok": {"type": "boolean"}}}
    assert captured_run["api_key"] == "k-test"

    captured_wf: dict[str, Any] = {}

    async def fake_run_workflow(**kwargs: Any) -> WorkflowResult:
        captured_wf.update(kwargs)
        return WorkflowResult(
            status="ok",
            value={"count": 2},
            output="done\n",
            logs=["step1"],
            workers=[],
            summary={"workers": 1},
            elapsed_s=0.2,
            trajectory_path=str(tmp_path / "wf.jsonl"),
        )

    monkeypatch.setattr(cli, "run_workflow", fake_run_workflow)
    rc = cli.main(
        [
            "workflow",
            "--base-url",
            "http://127.0.0.1:8000/v1",
            "--target-root",
            str(tmp_path),
            "--preset",
            "qwen4-low",
            "--script",
            "return {'count': 2}",
            "--args",
            '{"n": 2}',
            "--model-map",
            '{"fast": "qwen4-low"}',
            "--permission-mode",
            "read_only",
            "--json",
        ]
    )
    assert rc == 0
    wf_out = json.loads(capsys.readouterr().out)
    assert wf_out["status"] == "ok"
    assert wf_out["value"] == {"count": 2}
    assert captured_wf["default_preset"] == "qwen4-low"
    assert captured_wf["args"] == {"n": 2}
    assert captured_wf["model_map"] == {"fast": "qwen4-low"}
    assert captured_wf["script"] == "return {'count': 2}"

    help_proc = subprocess.run(
        [sys.executable, "-m", "colab_worker", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0
    assert "presets" in help_proc.stdout
    assert "workflow" in help_proc.stdout
    assert "cache" in help_proc.stdout
