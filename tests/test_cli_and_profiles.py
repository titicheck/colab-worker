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
from colab_worker.core.worker import WorkerResult, reset_concurrency_controllers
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
        "max_num_batched_tokens": 8192,
        "max_model_len": 262144,
        "language_model_only": "1",
        "spec_config": '{"method":"mtp","num_speculative_tokens":3}',
        "engram_config": '{"cpu_offload":true}',
        "hf_overrides": "",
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
    assert (p_low.reasoning_effort, p_low.thinking_token_budget, p_low.max_tokens) == ("low", 24576, 40960)
    assert p_low.echo_reasoning is True
    assert (p_low.temperature, p_low.top_p, p_low.top_k) == (1.0, 0.95, 20)
    assert "echo_reasoning" not in p_low.extra_body

    p_high = reg.get_preset("qwen4-high")
    assert (p_high.reasoning_effort, p_high.thinking_token_budget, p_high.max_tokens) == ("high", 32768, 49152)
    assert p_high.echo_reasoning is True
    assert "echo_reasoning" not in p_high.extra_body

    p_xhigh = reg.get_preset("qwen4-xhigh")
    assert (p_xhigh.reasoning_effort, p_xhigh.thinking_token_budget, p_xhigh.max_tokens) == ("xhigh", 49152, 65536)
    assert p_xhigh.echo_reasoning is True
    assert "echo_reasoning" not in p_xhigh.extra_body

    for tier in ("qwen4-none", "qwen4-low", "qwen4-high", "qwen4-xhigh"):
        assert reg.get_compaction_preset(tier) == "qwen4-low"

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
    assert captured_payloads[1]["thinking_token_budget"] == 32768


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
    assert g4["LANGUAGE_MODEL_ONLY"] == "1"
    assert g4["TRUST_REMOTE_CODE"] == "1"
    assert g4["MAX_NUM_SEQS"] == "24"
    assert g4["MAX_NUM_BATCHED_TOKENS"] == "16384"
    assert g4["GPU_MEM_UTIL"] == "auto"
    assert json.loads(g4["SPEC_CONFIG"]) == {"method": "mtp", "num_speculative_tokens": 3}
    assert "index_share_for_mtp_iteration" not in g4["SPEC_CONFIG"]
    assert json.loads(g4["ENGRAM_CONFIG"]) == {"cpu_offload": True}
    assert g4["HF_OVERRIDES"] == ""
    g4_text = g4_path.read_text(encoding="utf-8")
    assert "[VERIFIED] canonical baseline" in g4_text
    assert "provisional" not in g4_text
    assert "[UNVERIFIED]" not in g4_text

    from colab_worker.core.worker import ConcurrencyPolicy

    g4_conc = ConcurrencyPolicy.from_env_file(g4_path)
    assert g4_conc.kv_pause_threshold == pytest.approx(0.88)
    assert g4_conc.kv_resume_threshold == pytest.approx(0.82)
    assert g4_conc.waiting_kv_gate == pytest.approx(0.75)
    assert g4_conc.max_admit_per_window == 4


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
        "max_num_batched_tokens": 16384,
        "kv_cache_dtype": "nvfp4",
        "language_model_only": "0",
        "max_model_len": 131072,
        "indexer_kv_dtype": "fp8",
        "spec_config": '{"method":"mtp","num_speculative_tokens":1}',
        "engram_config": "",
        "hf_overrides": '{"text_config":{"rope_parameters":{"factor":2.0}}}',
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
        max_num_batched_tokens=parsed["MAX_NUM_BATCHED_TOKENS"],
        max_model_len=parsed["MAX_MODEL_LEN"],
        language_model_only=parsed["LANGUAGE_MODEL_ONLY"],
        spec_config=parsed["SPEC_CONFIG"],
        engram_config=parsed["ENGRAM_CONFIG"],
        hf_overrides=parsed.get("HF_OVERRIDES", ""),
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
        max_num_batched_tokens=parsed["MAX_NUM_BATCHED_TOKENS"],
        max_model_len=parsed["MAX_MODEL_LEN"],
        language_model_only=parsed["LANGUAGE_MODEL_ONLY"],
        spec_config=parsed["SPEC_CONFIG"],
        engram_config=parsed["ENGRAM_CONFIG"],
        hf_overrides=parsed.get("HF_OVERRIDES", ""),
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

    # Confirm MAX_NUM_BATCHED_TOKENS and HF_OVERRIDES overrides produce identical bash/python keys.
    py_extra = compute_compile_cache_key(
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
        max_num_batched_tokens="32768",
        max_model_len=parsed["MAX_MODEL_LEN"],
        language_model_only=parsed["LANGUAGE_MODEL_ONLY"],
        spec_config=parsed["SPEC_CONFIG"],
        engram_config=parsed["ENGRAM_CONFIG"],
        hf_overrides='{"text_config":{"rope_parameters":{"factor":2.0}}}',
    )
    assert py_extra != py_key

    bash_extra = subprocess.run(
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
            "MAX_NUM_BATCHED_TOKENS=32768",
            'HF_OVERRIDES={"text_config":{"rope_parameters":{"factor":2.0}}}',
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
    assert bash_extra.returncode == 0, f"cache_sync.sh extra override failed: {bash_extra.stderr}"
    assert bash_extra.stdout.strip() == py_extra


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
            "coding",
            "--batch-search-alias",
            "--trajectory",
            str(tmp_path / "traj.jsonl"),
            "--api-key",
            "k-test",
            "--no-persist",
            "--json",
        ]
    )
    assert rc == 0
    run_out = json.loads(capsys.readouterr().out)
    assert run_out["status"] == "ok"
    assert run_out["job_id"] is None
    assert run_out["run_dir"] is None
    assert run_out["result"] == {"ok": True}
    assert captured_run["preset"] == "qwen4-high"
    assert captured_run["prompt"] == "audit this"
    assert captured_run["permission_mode"] == "coding"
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
            "--no-persist",
            "--json",
        ]
    )
    assert rc == 0
    wf_out = json.loads(capsys.readouterr().out)
    assert wf_out["status"] == "ok"
    assert wf_out["job_id"] is None
    assert wf_out["run_dir"] is None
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
    assert "jobs" in help_proc.stdout
    assert "cache" in help_proc.stdout


def test_serve_vllm_3row_gpu_routing_and_conditional_flags(tmp_path: Path) -> None:
    if not _has_wsl_bash():
        pytest.skip("wsl not available")

    serve_sh_wsl = _to_wsl_path(SERVER_DIR / "serve_vllm.sh")
    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir()
    fake_smi = fake_bin / "nvidia-smi"
    fake_smi.write_text("#!/usr/bin/env bash\necho \"$MOCK_GPU_LINE\"\n", encoding="utf-8", newline="\n")
    fake_smi_wsl = _to_wsl_path(fake_smi)

    subprocess.run(["wsl", "-u", "root", "-e", "chmod", "+x", fake_smi_wsl], check=True)
    fake_bin_wsl = _to_wsl_path(fake_bin)

    routing_cases = [
        ("97887, 12.0", 0, "g4-96g.env"),
        ("81559, 9.0", 0, "h100-80g.env"),
        ("40960, 8.0", 0, "a100-40g.env"),
        ("81920, 8.0", 0, "a100-40g.env"),  # A100 80GB must stay on sm80 profile
        ("15360, 7.5", 1, "Unsupported GPU"),  # T4 fail-fast
        ("23034, 8.9", 1, "Unsupported GPU"),  # L4 fail-fast
    ]
    for gpu_line, expected_rc, expected_substr in routing_cases:
        proc = subprocess.run(
            [
                "wsl",
                "-u",
                "root",
                "-e",
                "env",
                f"PATH={fake_bin_wsl}:/usr/local/bin:/usr/bin:/bin",
                f"MOCK_GPU_LINE={gpu_line}",
                "bash",
                "-c",
                f'source "{serve_sh_wsl}" && select_profile_env',
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == expected_rc, f"{gpu_line}: rc={proc.returncode} err={proc.stderr}"
        combined = proc.stdout + proc.stderr
        assert expected_substr in combined, f"{gpu_line}: expected {expected_substr!r} in {combined!r}"

    # Verify build_vllm_cmd conditional flags.
    def run_build(extra_env: dict[str, str]) -> list[str]:
        env_args = [f"{k}={v}" for k, v in extra_env.items()]
        script = (
            f'source "{serve_sh_wsl}"; '
            'HELP="--language-model-only --attention-config.indexer_kv_dtype --engram-config --speculative-config --hf-overrides"; '
            'MODEL_ID="Qwen/Qwen4-35B-A3B-FP8"; PROFILE_NAME="qwen4-35b-a3b"; '
            'build_vllm_cmd 524288 "$HELP"; '
            'printf "%s\\n" "${VLLM_ARGS[@]}"'
        )
        proc = subprocess.run(
            ["wsl", "-u", "root", "-e", "env", *env_args, "bash", "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        return proc.stdout.splitlines()

    args_auto = run_build({"GPU_MEM_UTIL": "auto", "TRUST_REMOTE_CODE": "1", "HF_OVERRIDES": ""})
    assert "--gpu-memory-utilization" not in args_auto
    assert "--trust-remote-code" in args_auto
    assert "--hf-overrides" not in args_auto

    args_empty = run_build({"GPU_MEM_UTIL": "", "TRUST_REMOTE_CODE": "0", "HF_OVERRIDES": ""})
    assert "--gpu-memory-utilization" not in args_empty
    assert "--trust-remote-code" not in args_empty
    assert "--hf-overrides" not in args_empty

    args_num = run_build(
        {
            "GPU_MEM_UTIL": "0.95",
            "TRUST_REMOTE_CODE": "1",
            "HF_OVERRIDES": '{"text_config":{"rope_parameters":{"factor":2.0}}}',
        }
    )
    gmu_idx = args_num.index("--gpu-memory-utilization")
    assert args_num[gmu_idx + 1] == "0.95"
    assert "--trust-remote-code" in args_num
    hf_idx = args_num.index("--hf-overrides")
    assert args_num[hf_idx + 1] == '{"text_config":{"rope_parameters":{"factor":2.0}}}'


def test_cache_sync_3dir_pack_and_extract_roundtrip(tmp_path: Path) -> None:
    if not _has_wsl_bash():
        pytest.skip("wsl not available")

    cache_sh_wsl = _to_wsl_path(SERVER_DIR / "cache_sync.sh")
    src_triton = tmp_path / "src" / "triton"
    src_fi = tmp_path / "src" / "flashinfer"
    src_ind = tmp_path / "src" / "inductor"
    (src_triton / "sub").mkdir(parents=True)
    src_fi.mkdir(parents=True)
    src_ind.mkdir(parents=True)
    (src_triton / "sub" / "kernel.cubin").write_bytes(b"triton-bytes-123")
    (src_fi / "sm120.so").write_bytes(b"flashinfer-bytes-456")
    (src_ind / "graph.py").write_bytes(b"inductor-bytes-789")

    archive = tmp_path / "bundle.tar.gz"
    pack_proc = subprocess.run(
        [
            "wsl",
            "-u",
            "root",
            "-e",
            "bash",
            "-c",
            (
                f'source "{cache_sh_wsl}" && '
                f'pack_cache_archive "{_to_wsl_path(archive)}" '
                f'"{_to_wsl_path(src_triton)}" "{_to_wsl_path(src_fi)}" "{_to_wsl_path(src_ind)}"'
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert pack_proc.returncode == 0, pack_proc.stderr
    assert archive.is_file()

    import tarfile

    with tarfile.open(archive, "r:gz") as tf:
        names = sorted(tf.getnames())
    assert names == [
        "flashinfer/sm120.so",
        "torchinductor/graph.py",
        "triton/sub/kernel.cubin",
    ]

    dst_triton = tmp_path / "dst" / "triton"
    dst_fi = tmp_path / "dst" / "flashinfer"
    dst_ind = tmp_path / "dst" / "inductor"
    ext_proc = subprocess.run(
        [
            "wsl",
            "-u",
            "root",
            "-e",
            "bash",
            "-c",
            (
                f'source "{cache_sh_wsl}" && '
                f'extract_cache_archive "{_to_wsl_path(archive)}" '
                f'"{_to_wsl_path(dst_triton)}" "{_to_wsl_path(dst_fi)}" "{_to_wsl_path(dst_ind)}"'
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ext_proc.returncode == 0, ext_proc.stderr
    assert (dst_triton / "sub" / "kernel.cubin").read_bytes() == b"triton-bytes-123"
    assert (dst_fi / "sm120.so").read_bytes() == b"flashinfer-bytes-456"
    assert (dst_ind / "graph.py").read_bytes() == b"inductor-bytes-789"


def test_cli_allowed_root_profile_env_and_cache_flags(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    reset_concurrency_controllers()
    extra1 = tmp_path / "extra1"
    extra2 = tmp_path / "extra2"
    extra1.mkdir()
    extra2.mkdir()

    env_file = tmp_path / "custom-gpu.env"
    env_file.write_text(
        "KV_PAUSE_THRESHOLD=0.88\n"
        "KV_RESUME_THRESHOLD=0.82\n"
        "WAITING_KV_GATE=0.75\n"
        "MAX_ADMIT_PER_WINDOW=4\n",
        encoding="utf-8",
    )

    captured_run: dict[str, Any] = {}

    async def fake_dispatch_one(
        base_url: str,
        target_root: str | Path,
        preset: str,
        prompt: str,
        **kwargs: Any,
    ) -> WorkerResult:
        captured_run.update(base_url=base_url, target_root=target_root, **kwargs)
        return WorkerResult(
            status="ok",
            result=None,
            text="ok",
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
            "http://127.0.0.1:8910/v1",
            "--target-root",
            str(tmp_path),
            "--allowed-root",
            str(extra1),
            "--allowed-root",
            str(extra2),
            "--allowed-root",
            str(extra1),  # duplicate ignored
            "--profile-env",
            str(env_file),
            "--preset",
            "qwen4-high",
            "--prompt",
            "check",
            "--no-persist",
        ]
    )
    assert rc == 0
    capsys.readouterr()
    assert captured_run["allowed_roots"] == [str(tmp_path), str(extra1), str(extra2)]
    ctrl = captured_run["controller"]
    assert ctrl is not None
    assert ctrl.policy.kv_pause_threshold == pytest.approx(0.88)
    assert ctrl.policy.kv_resume_threshold == pytest.approx(0.82)
    assert ctrl.policy.waiting_kv_gate == pytest.approx(0.75)
    assert ctrl.policy.max_admit_per_window == 4
    assert ctrl.policy.max_concurrency == 64

    captured_wf: dict[str, Any] = {}

    async def fake_run_workflow(**kwargs: Any) -> WorkflowResult:
        captured_wf.update(kwargs)
        return WorkflowResult(
            status="ok",
            value=None,
            output="",
            logs=[],
            workers=[],
            summary={},
            elapsed_s=0.1,
        )

    reset_concurrency_controllers()
    monkeypatch.setattr(cli, "run_workflow", fake_run_workflow)
    rc = cli.main(
        [
            "workflow",
            "--base-url",
            "http://127.0.0.1:8911/v1",
            "--target-root",
            str(tmp_path),
            "--allowed-root",
            str(extra1),
            "--profile-env",
            str(env_file),
            "--preset",
            "qwen4-low",
            "--script",
            "return None",
            "--no-persist",
        ]
    )
    assert rc == 0
    assert captured_wf["allowed_roots"] == [str(tmp_path), str(extra1)]
    wf_ctrl = captured_wf["controller"]
    assert wf_ctrl is not None
    assert wf_ctrl.policy.kv_pause_threshold == pytest.approx(0.88)
    assert wf_ctrl.policy.max_admit_per_window == 4
    reset_concurrency_controllers()

    # Verify cw cache key CLI accepts --max-num-batched-tokens and --hf-overrides.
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
            "--max-num-batched-tokens",
            "32768",
            "--hf-overrides",
            '{"text_config":{"rope_parameters":{"factor":2.0}}}',
        ]
    )
    assert rc == 0
    cli_key = capsys.readouterr().out.strip()
    expected = compute_compile_cache_key(
        **{
            **_base_cache_kwargs(),
            "max_num_batched_tokens": "32768",
            "hf_overrides": '{"text_config":{"rope_parameters":{"factor":2.0}}}',
        }
    )
    assert cli_key == expected
    assert cli_key != compute_compile_cache_key(**_base_cache_kwargs())
