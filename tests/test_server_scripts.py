"""Offline tests for server/serve_vllm.sh, server/cache_sync.sh, and hatchling bundling."""

from __future__ import annotations

import io
import os
import shutil
import socket
import subprocess
import sys
import tarfile
import tomllib
from pathlib import Path
from typing import Any

import pytest

from colab_worker.core.client import parse_env_file
from colab_worker.core.tools.builtins import _resolve_windows_bash
from colab_worker.interfaces.cli import compute_compile_cache_key

REPO_ROOT = Path(__file__).resolve().parents[1]
PROFILES_DIR = REPO_ROOT / "profiles"
QWEN4_DIR = PROFILES_DIR / "qwen4-35b-a3b"
SERVER_DIR = REPO_ROOT / "server"
SERVE_SH = SERVER_DIR / "serve_vllm.sh"
CACHE_SH = SERVER_DIR / "cache_sync.sh"


def _to_wsl_path(path: Path) -> str:
    resolved = path.resolve()
    drive = resolved.drive.rstrip(":").lower()
    rest = resolved.as_posix().split(":", 1)[1]
    return f"/mnt/{drive}{rest}"


def _require_wsl_bash() -> None:
    if shutil.which("wsl") is None:
        pytest.skip("wsl not available")


def _require_bash() -> str:
    bash_bin = _resolve_windows_bash() if os.name == "nt" else shutil.which("bash")
    if not bash_bin:
        pytest.skip("bash not available")
    return bash_bin


def _bash_env(**extra: str) -> dict[str, str]:
    env = {
        **os.environ,
        "CW_PYTHON": sys.executable,
        "MSYS_NO_PATHCONV": "1",
        "MSYS2_ARG_CONV_EXCL": "*",
    }
    env.update(extra)
    return env


def _run_bash(
    bash_bin: str,
    script: str,
    *args: str,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    cmd = [bash_bin, "-c", script, "_", *args] if args else [bash_bin, "-c", script]
    return subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)


def _write_tar_gz(path: Path, entries: list[tuple[str, bytes | None]]) -> Path:
    with tarfile.open(path, "w:gz") as tf:
        for name, data in entries:
            ti = tarfile.TarInfo(name=name)
            if data is None:
                ti.type = tarfile.DIRTYPE
                tf.addfile(ti)
            else:
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
    return path


def test_server_scripts_lf_syntax_and_hatchling_two_file_layout() -> None:
    # S1:W-02: server/ strictly 2 bundled scripts; profiles/ strictly 4 files.
    assert b"\r" not in SERVE_SH.read_bytes()
    assert b"\r" not in CACHE_SH.read_bytes()

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["build-system"]["build-backend"] == "hatchling.build"
    assert pyproject["build-system"]["requires"] == ["hatchling>=1.25"]
    hatch_wheel = pyproject["tool"]["hatch"]["build"]["targets"]["wheel"]
    assert hatch_wheel["packages"] == ["src/colab_worker"]
    assert hatch_wheel["force-include"] == {
        "server": "colab_worker/_bundled/server",
        "profiles": "colab_worker/_bundled/profiles",
    }
    assert pyproject["tool"]["hatch"]["build"]["targets"]["sdist"]["include"] == [
        "src/colab_worker",
        "server",
        "profiles",
        "README.md",
        "pyproject.toml",
    ]
    bundled_files = sorted(
        p.relative_to(REPO_ROOT).as_posix()
        for d in ("server", "profiles")
        for p in (REPO_ROOT / d).rglob("*")
        if p.is_file()
    )
    assert bundled_files == [
        "profiles/qwen4-35b-a3b/a100-40g.env",
        "profiles/qwen4-35b-a3b/g4-96g.env",
        "profiles/qwen4-35b-a3b/h100-80g.env",
        "profiles/qwen4-35b-a3b/presets.json",
        "server/cache_sync.sh",
        "server/serve_vllm.sh",
    ]

    _require_wsl_bash()
    syntax = subprocess.run(
        ["wsl", "-u", "root", "-e", "bash", "-n", _to_wsl_path(SERVE_SH), _to_wsl_path(CACHE_SH)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert syntax.returncode == 0, f"bash -n failed: {syntax.stderr}"


@pytest.mark.parametrize(
    ("env_overrides", "py_overrides"),
    [
        ({}, {}),
        ({"MAX_NUM_SEQS": "16"}, {"max_num_seqs": "16"}),
        (
            {
                "MAX_NUM_BATCHED_TOKENS": "32768",
                "HF_OVERRIDES": '{"text_config":{"rope_parameters":{"factor":2.0}}}',
            },
            {
                "max_num_batched_tokens": "32768",
                "hf_overrides": '{"text_config":{"rope_parameters":{"factor":2.0}}}',
            },
        ),
    ],
)
def test_cache_sync_wsl_python_bash_key_parity(
    env_overrides: dict[str, str],
    py_overrides: dict[str, Any],
) -> None:
    _require_wsl_bash()
    env_path = QWEN4_DIR / "a100-40g.env"
    parsed = parse_env_file(env_path)
    kwargs: dict[str, Any] = {
        "sm_arch": "sm80",
        "model_id": parsed["MODEL_ID"],
        "model_rev": parsed["MODEL_REV"],
        "vllm_version": parsed["VLLM_VERSION"],
        "torch_version": "2.14.0+cu130",
        "cuda_version": "13.0",
        "python_version": "3.13.18",
        "kv_cache_dtype": parsed["KV_CACHE_DTYPE"],
        "indexer_kv_dtype": parsed["INDEXER_KV_DTYPE"],
        "max_num_seqs": parsed["MAX_NUM_SEQS"],
        "max_num_batched_tokens": parsed["MAX_NUM_BATCHED_TOKENS"],
        "max_model_len": parsed["MAX_MODEL_LEN"],
        "language_model_only": parsed["LANGUAGE_MODEL_ONLY"],
        "spec_config": parsed["SPEC_CONFIG"],
        "engram_config": parsed["ENGRAM_CONFIG"],
        "hf_overrides": parsed.get("HF_OVERRIDES", ""),
    }
    kwargs.update(py_overrides)
    py_key = compute_compile_cache_key(**kwargs)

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
            *[f"{k}={v}" for k, v in env_overrides.items()],
            "bash",
            _to_wsl_path(CACHE_SH),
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


def test_cache_sync_presence_precedence_and_error_guards(tmp_path: Path) -> None:
    bash_bin = _require_bash()
    cache_sh = CACHE_SH.as_posix()
    g4_env = QWEN4_DIR / "g4-96g.env"
    base_env = _bash_env(
        SM_ARCH="sm120",
        VLLM_VERSION="0.36.0",
        TORCH_VERSION="2.14.0+cu130",
        CUDA_VERSION="13.0",
        PYTHON_VERSION="3.13.18",
    )
    base_env.pop("INDEXER_KV_DTYPE", None)

    parsed_g4 = parse_env_file(g4_env)
    common = dict(
        sm_arch="sm120",
        model_id=parsed_g4["MODEL_ID"],
        model_rev=parsed_g4["MODEL_REV"],
        vllm_version="0.36.0",
        torch_version="2.14.0+cu130",
        cuda_version="13.0",
        python_version="3.13.18",
        kv_cache_dtype=parsed_g4["KV_CACHE_DTYPE"],
        max_num_seqs=parsed_g4["MAX_NUM_SEQS"],
        max_num_batched_tokens=parsed_g4["MAX_NUM_BATCHED_TOKENS"],
        max_model_len=parsed_g4["MAX_MODEL_LEN"],
        language_model_only=parsed_g4["LANGUAGE_MODEL_ONLY"],
        spec_config=parsed_g4["SPEC_CONFIG"],
        engram_config=parsed_g4["ENGRAM_CONFIG"],
        hf_overrides=parsed_g4.get("HF_OVERRIDES", ""),
    )
    key_unset = compute_compile_cache_key(**common, indexer_kv_dtype=parsed_g4["INDEXER_KV_DTYPE"])
    key_empty = compute_compile_cache_key(**common, indexer_kv_dtype="")

    p_unset = subprocess.run(
        [bash_bin, cache_sh, "key", "--profile-env", str(g4_env)],
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_unset.returncode == 0, p_unset.stderr
    assert p_unset.stdout.strip() == key_unset and key_unset.endswith("__eng582e0ca5")

    p_empty = subprocess.run(
        [bash_bin, cache_sh, "key", "--profile-env", str(g4_env)],
        env={**base_env, "INDEXER_KV_DTYPE": ""},
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_empty.returncode == 0, p_empty.stderr
    assert p_empty.stdout.strip() == key_empty and key_empty.endswith("__eng4e0b2853")

    # Missing value guard before shift 2 exits 2.
    p_missing = subprocess.run(
        [bash_bin, cache_sh, "key", "--repo"],
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_missing.returncode == 2
    assert "Missing value" in p_missing.stderr

    # Malformed profile env exits 1.
    bad_env = tmp_path / "broken.env"
    bad_env.write_text('BROKEN="unterminated\n', encoding="utf-8", newline="\n")
    p_bad = subprocess.run(
        [bash_bin, cache_sh, "key", "--profile-env", bad_env.as_posix()],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_bad.returncode == 1

    # Precedence: CLI > caller env > PROFILE_ENV > defaults (zero eval, empty string preserved).
    prof = tmp_path / "prec.env"
    prof.write_text(
        "RELEASE_REPO=from/profile\nRELEASE_TAG=prof-tag\nMODEL_ID=m/prof\nINDEXER_KV_DTYPE=fp8\n"
        "SM_ARCH=sm80\nVLLM_VERSION=0.36.0\nTORCH_VERSION=2.14.0\nCUDA_VERSION=13.0\nPYTHON_VERSION=3.13.0\n",
        encoding="utf-8",
        newline="\n",
    )
    expected_prec = compute_compile_cache_key(
        sm_arch="sm80",
        model_id="m/prof",
        vllm_version="0.36.0",
        torch_version="2.14.0",
        cuda_version="13.0",
        python_version="3.13.0",
        indexer_kv_dtype="",
    )
    p_prec = _run_bash(
        bash_bin,
        (
            "set -u; "
            f'source "{cache_sh}"; '
            '[[ -z "${RELEASE_TAG+x}" ]] || { echo "LEAK_RELEASE_TAG"; exit 9; }; '
            '[[ -z "${TRITON_CACHE_DIR+x}" ]] || { echo "LEAK_TRITON"; exit 9; }; '
            'echo "PRE_REPO=${RELEASE_REPO} PRE_IDX=[${INDEXER_KV_DTYPE}]"; '
            'key_out="$(cache_sync_main key --profile-env "$1")" || exit 8; '
            'echo "KEY=${key_out}"; '
            '_cw_source_env_defaults "$1" || exit 7; '
            'echo "POST_REPO=${RELEASE_REPO} POST_TAG=${RELEASE_TAG} POST_IDX=[${INDEXER_KV_DTYPE}]"'
        ),
        str(prof),
        env=_bash_env(RELEASE_REPO="from/caller", INDEXER_KV_DTYPE=""),
    )
    assert p_prec.returncode == 0, f"stdout={p_prec.stdout!r} stderr={p_prec.stderr!r}"
    assert "PRE_REPO=from/caller PRE_IDX=[]" in p_prec.stdout
    assert f"KEY={expected_prec}" in p_prec.stdout
    assert "POST_REPO=from/caller POST_TAG=prof-tag POST_IDX=[]" in p_prec.stdout

    p_prec_cli = subprocess.run(
        [bash_bin, cache_sh, "key", "--profile-env", str(prof), "--repo", "from/cli"],
        env=_bash_env(RELEASE_REPO="from/caller", INDEXER_KV_DTYPE=""),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_prec_cli.returncode == 0, p_prec_cli.stderr
    assert p_prec_cli.stdout.strip() == expected_prec


def test_serve_vllm_gpu_routing_flags_and_hardening(tmp_path: Path) -> None:
    _require_wsl_bash()
    serve_sh_wsl = _to_wsl_path(SERVE_SH)
    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir()
    fake_smi = fake_bin / "nvidia-smi"
    fake_smi.write_text('#!/usr/bin/env bash\necho "$MOCK_GPU_LINE"\n', encoding="utf-8", newline="\n")
    fake_smi_wsl = _to_wsl_path(fake_smi)
    subprocess.run(["wsl", "-u", "root", "-e", "chmod", "+x", fake_smi_wsl], check=True)
    fake_bin_wsl = _to_wsl_path(fake_bin)

    for gpu_line, expected_rc, expected_substr in (
        ("97887, 12.0", 0, "g4-96g.env"),
        ("81559, 9.0", 0, "h100-80g.env"),
        ("40960, 8.0", 0, "a100-40g.env"),
        ("81920, 8.0", 0, "a100-40g.env"),
        ("15360, 7.5", 1, "Unsupported GPU"),
        ("23034, 8.9", 1, "Unsupported GPU"),
    ):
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
        assert expected_substr in (proc.stdout + proc.stderr)

    def _run_build(extra_env: dict[str, str]) -> list[str]:
        script = (
            f'source "{serve_sh_wsl}"; '
            'HELP="--language-model-only --attention-config.indexer_kv_dtype --engram-config --speculative-config --hf-overrides"; '
            'MODEL_ID="Qwen/Qwen4-35B-A3B-FP8"; PROFILE_NAME="qwen4-35b-a3b"; '
            'build_vllm_cmd 524288 "$HELP"; '
            'printf "%s\\n" "${VLLM_ARGS[@]}"'
        )
        proc = subprocess.run(
            ["wsl", "-u", "root", "-e", "env", *[f"{k}={v}" for k, v in extra_env.items()], "bash", "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        return proc.stdout.splitlines()

    args_auto = _run_build({"GPU_MEM_UTIL": "auto", "TRUST_REMOTE_CODE": "1", "HF_OVERRIDES": ""})
    assert "--gpu-memory-utilization" not in args_auto
    assert "--trust-remote-code" in args_auto
    assert "--hf-overrides" not in args_auto

    args_empty = _run_build({"GPU_MEM_UTIL": "", "TRUST_REMOTE_CODE": "0", "HF_OVERRIDES": ""})
    assert "--gpu-memory-utilization" not in args_empty
    assert "--trust-remote-code" not in args_empty
    assert "--hf-overrides" not in args_empty

    args_num = _run_build(
        {
            "GPU_MEM_UTIL": "0.95",
            "TRUST_REMOTE_CODE": "1",
            "HF_OVERRIDES": '{"text_config":{"rope_parameters":{"factor":2.0}}}',
        }
    )
    assert args_num[args_num.index("--gpu-memory-utilization") + 1] == "0.95"
    assert "--trust-remote-code" in args_num
    assert args_num[args_num.index("--hf-overrides") + 1] == '{"text_config":{"rope_parameters":{"factor":2.0}}}'


def test_serve_vllm_guards_probes_reap_and_oom_retry(tmp_path: Path) -> None:
    bash_bin = _require_bash()
    serve_sh = SERVE_SH.as_posix()
    base_env = _bash_env()

    p_no_env = subprocess.run(
        [bash_bin, serve_sh],
        env={**base_env, "PROFILE_ENV": str(tmp_path / "missing.env")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_no_env.returncode == 1 and "not found" in p_no_env.stderr

    empty_model_env = tmp_path / "empty_model.env"
    empty_model_env.write_text("MODEL_ID=\n", encoding="utf-8", newline="\n")
    p_empty_model = subprocess.run(
        [bash_bin, serve_sh],
        env={**base_env, "PROFILE_ENV": str(empty_model_env)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_empty_model.returncode == 1 and "MODEL_ID" in p_empty_model.stderr

    assert 'grep -Fq -- "--attention-config.indexer_kv_dtype"' in SERVE_SH.read_text(encoding="utf-8")

    p_hosts = _run_bash(
        bash_bin,
        (
            f'source "{serve_sh}"; '
            'echo "R0=$(_raw_probe_host 0.0.0.0) U0=$(_url_probe_host 0.0.0.0) '
            'R6=$(_raw_probe_host ::) U6=$(_url_probe_host ::) '
            'N=$(_cw_normalize_source_path bare.env)"'
        ),
        env=base_env,
    )
    assert p_hosts.returncode == 0, p_hosts.stderr
    assert "R0=127.0.0.1 U0=127.0.0.1 R6=::1 U6=[::1] N=./bare.env" in p_hosts.stdout

    p_reap = _run_bash(
        bash_bin,
        f'source "{serve_sh}"; sleep 30 & pid=$!; _reap_vllm_pgid "$pid" 0; ! kill -0 "$pid" 2>/dev/null',
        env=base_env,
    )
    assert p_reap.returncode == 0, p_reap.stderr

    if _run_bash(bash_bin, "command -v setsid >/dev/null 2>&1", env=base_env).returncode == 0:
        p_reap_pg = _run_bash(
            bash_bin,
            f'source "{serve_sh}"; setsid sleep 30 >/dev/null 2>&1 & pid=$!; sleep 0.2; _reap_vllm_pgid "$pid" 1; ! kill -0 "$pid" 2>/dev/null',
            env=base_env,
        )
        assert p_reap_pg.returncode == 0, p_reap_pg.stderr

    fake_vllm_dir = tmp_path / "fake_vllm_bin"
    fake_vllm_dir.mkdir()
    fake_vllm = fake_vllm_dir / "vllm"
    fake_vllm.write_text(
        """#!/bin/bash
if [[ "${1:-}" == "serve" && "${2:-}" == "--help=all" ]]; then
  if [[ "${FAKE_HELP_MODE:-ok}" == "fail" ]]; then exit 2; fi
  if [[ "${FAKE_HELP_MODE:-ok}" == "empty" ]]; then exit 0; fi
  echo "--language-model-only"
  exit 0
fi
if [[ "${FAKE_VLLM_BEHAVIOR:-benign}" == "benign" ]]; then
  echo "INFO: Available KV cache memory: 12.0 GiB"
  sleep 0.2
  exit 1
fi
if [[ "${FAKE_VLLM_BEHAVIOR:-benign}" == "oom" ]]; then
  if [[ "$*" == *"--max-model-len 131072"* ]]; then
    echo "RETRIED_131072" >> "${MOCK_RETRY_LOG}"
    sleep 0.2
    exit 1
  fi
  echo "ValueError: No available memory for the cache blocks"
  sleep 0.2
  exit 1
fi
exit 1
""",
        encoding="utf-8",
        newline="\n",
    )
    fake_vllm.chmod(0o755)
    fake_env_prof = tmp_path / "serve_test.env"
    fake_env_prof.write_text("MODEL_ID=Qwen/Test\nMAX_MODEL_LEN=262144\n", encoding="utf-8", newline="\n")
    retry_log = tmp_path / "retry.log"
    wrap_serve = (
        'PATH="$(cygpath -u "$1" 2>/dev/null || printf "%s" "$1"):$PATH"; export PATH; '
        f'source "{serve_sh}"; '
        "ensure_dependencies() { return 0; }; "
        "ensure_dependencies_and_main"
    )
    for bad_help in ("fail", "empty"):
        p_bh = _run_bash(
            bash_bin,
            wrap_serve,
            str(fake_vllm_dir),
            env={
                **base_env,
                "PROFILE_ENV": fake_env_prof.as_posix(),
                "ENABLE_CACHE_SYNC": "0",
                "FAKE_HELP_MODE": bad_help,
                "LOG_FILE": (tmp_path / f"vllm_{bad_help}.log").as_posix(),
                "PID_FILE": (tmp_path / f"vllm_{bad_help}.pid").as_posix(),
            },
        )
        assert p_bh.returncode == 1 and "--help=all" in p_bh.stderr

    retry_log.write_text("", encoding="utf-8", newline="\n")
    p_benign = _run_bash(
        bash_bin,
        wrap_serve,
        str(fake_vllm_dir),
        env={
            **base_env,
            "PROFILE_ENV": fake_env_prof.as_posix(),
            "ENABLE_CACHE_SYNC": "0",
            "FAKE_HELP_MODE": "ok",
            "FAKE_VLLM_BEHAVIOR": "benign",
            "MOCK_RETRY_LOG": retry_log.as_posix(),
            "PORT": "59123",
            "LOG_FILE": (tmp_path / "vllm_benign.log").as_posix(),
            "PID_FILE": (tmp_path / "vllm_benign.pid").as_posix(),
        },
    )
    assert p_benign.returncode == 1 and retry_log.read_text(encoding="utf-8") == ""

    retry_log.write_text("", encoding="utf-8", newline="\n")
    p_oom = _run_bash(
        bash_bin,
        wrap_serve,
        str(fake_vllm_dir),
        env={
            **base_env,
            "PROFILE_ENV": fake_env_prof.as_posix(),
            "ENABLE_CACHE_SYNC": "0",
            "FAKE_HELP_MODE": "ok",
            "FAKE_VLLM_BEHAVIOR": "oom",
            "MOCK_RETRY_LOG": retry_log.as_posix(),
            "PORT": "59124",
            "LOG_FILE": (tmp_path / "vllm_oom.log").as_posix(),
            "PID_FILE": (tmp_path / "vllm_oom.pid").as_posix(),
        },
    )
    assert p_oom.returncode == 1
    assert "retrying once with max_model_len=131072" in p_oom.stderr
    assert "RETRIED_131072" in retry_log.read_text(encoding="utf-8")


def test_cache_sync_roundtrip_safety_unified_py_and_tmp_skip(tmp_path: Path) -> None:
    cache_text = CACHE_SH.read_text(encoding="utf-8")
    assert "_cw_cache_py()" in cache_text
    assert "tempfile.mkdtemp" in cache_text

    # 3-dir pack and extract roundtrip via WSL bash.
    if shutil.which("wsl") is not None:
        cache_sh_wsl = _to_wsl_path(CACHE_SH)
        src_t, src_f, src_i = tmp_path / "src" / "triton", tmp_path / "src" / "flashinfer", tmp_path / "src" / "inductor"
        (src_t / "sub").mkdir(parents=True)
        src_f.mkdir(parents=True)
        src_i.mkdir(parents=True)
        (src_t / "sub" / "kernel.cubin").write_bytes(b"triton-bytes-123")
        (src_f / "sm120.so").write_bytes(b"flashinfer-bytes-456")
        (src_i / "graph.py").write_bytes(b"inductor-bytes-789")
        archive = tmp_path / "bundle.tar.gz"
        pack_proc = subprocess.run(
            [
                "wsl", "-u", "root", "-e", "bash", "-c",
                f'source "{cache_sh_wsl}" && pack_cache_archive "{_to_wsl_path(archive)}" '
                f'"{_to_wsl_path(src_t)}" "{_to_wsl_path(src_f)}" "{_to_wsl_path(src_i)}"',
            ],
            capture_output=True, text=True, check=False,
        )
        assert pack_proc.returncode == 0, pack_proc.stderr
        with tarfile.open(archive, "r:gz") as tf:
            assert sorted(tf.getnames()) == ["flashinfer/sm120.so", "torchinductor/graph.py", "triton/sub/kernel.cubin"]
        dst_t, dst_f, dst_i = tmp_path / "dst" / "triton", tmp_path / "dst" / "flashinfer", tmp_path / "dst" / "inductor"
        ext_proc = subprocess.run(
            [
                "wsl", "-u", "root", "-e", "bash", "-c",
                f'source "{cache_sh_wsl}" && extract_cache_archive "{_to_wsl_path(archive)}" '
                f'"{_to_wsl_path(dst_t)}" "{_to_wsl_path(dst_f)}" "{_to_wsl_path(dst_i)}"',
            ],
            capture_output=True, text=True, check=False,
        )
        assert ext_proc.returncode == 0, ext_proc.stderr
        assert (dst_t / "sub" / "kernel.cubin").read_bytes() == b"triton-bytes-123"
        assert (dst_f / "sm120.so").read_bytes() == b"flashinfer-bytes-456"
        assert (dst_i / "graph.py").read_bytes() == b"inductor-bytes-789"

    bash_bin = _require_bash()
    cache_sh = CACHE_SH.as_posix()
    base_env = _bash_env()

    def _ext(arch: Path, t: Path, f: Path, i: Path) -> subprocess.CompletedProcess[str]:
        return _run_bash(
            bash_bin,
            f'source "{cache_sh}"; extract_cache_archive "$1" "$2" "$3" "$4"',
            arch.as_posix(), t.as_posix(), f.as_posix(), i.as_posix(),
            env=base_env,
        )

    def _pack(arch: Path, t: Path, f: Path, i: Path) -> subprocess.CompletedProcess[str]:
        return _run_bash(
            bash_bin,
            f'source "{cache_sh}"; pack_cache_archive "$1" "$2" "$3" "$4"',
            arch.as_posix(), t.as_posix(), f.as_posix(), i.as_posix(),
            env=base_env,
        )

    t_dir, f_dir, i_dir = tmp_path / "ext_t", tmp_path / "ext_f", tmp_path / "ext_i"
    for d in (t_dir, f_dir, i_dir):
        d.mkdir()

    # Reject unsafe entry names, reserved device names (incl. CONIN$/CONOUT$), and legacy flat paths.
    for bad_name in (
        "./C:foo",
        "a.txt:stream",
        "CON.txt",
        "trail.",
        "bad\x01name",
        "con .txt",
        "nul .log",
        "triton/aux .bin",
        "triton/CONIN$",
        "triton/CONOUT$",
    ):
        bad_arch = _write_tar_gz(tmp_path / f"bad_{abs(hash(bad_name))}.tar.gz", [(bad_name, b"x")])
        assert _ext(bad_arch, t_dir, f_dir, i_dir).returncode != 0, f"expected reject for {bad_name!r}"

    # Truncated archive mid-stream leaves live dirs untouched and emits no restored prefix.
    good_buf = io.BytesIO()
    with tarfile.open(fileobj=good_buf, mode="w:gz") as tf:
        ti = tarfile.TarInfo(name="triton/should_not_appear.bin")
        ti.size = 1024
        tf.addfile(ti, io.BytesIO(b"a" * 1024))
    trunc_arch = tmp_path / "trunc.tar.gz"
    trunc_arch.write_bytes(good_buf.getvalue()[:40])
    res_trunc = _ext(trunc_arch, t_dir, f_dir, i_dir)
    assert res_trunc.returncode != 0 and res_trunc.stdout.strip() == ""
    assert not (t_dir / "should_not_appear.bin").exists()

    # F3-03: Unknown prefix (.triton/legacy.bin) rejected fail-closed with zero writes.
    t0, f0, i0 = tmp_path / "t0", tmp_path / "f0", tmp_path / "i0"
    for d in (t0, f0, i0):
        d.mkdir()
    dot_arch = _write_tar_gz(tmp_path / "dot_triton.tar.gz", [(".triton/legacy.bin", b"abc")])
    res_dot = _ext(dot_arch, t0, f0, i0)
    assert res_dot.returncode != 0
    assert list(t0.iterdir()) == [] and list(f0.iterdir()) == [] and list(i0.iterdir()) == []

    # F3-03: Top-level non-directory regular files named torchinductor/flashinfer rejected fail-closed.
    t1, f1, i1 = tmp_path / "t1", tmp_path / "f1", tmp_path / "i1"
    for d in (t1, f1, i1):
        d.mkdir()
    arch1 = _write_tar_gz(tmp_path / "flat_names.tar.gz", [("torchinductor", b"TI_BYTES"), ("flashinfer", b"FI_BYTES")])
    assert _ext(arch1, t1, f1, i1).returncode != 0
    assert list(t1.iterdir()) == [] and list(f1.iterdir()) == [] and list(i1.iterdir()) == []

    # F3-03: Legacy flat foo.cubin alongside triton/ rejected fail-closed; valid prefixed archive passes.
    t2, f2, i2 = tmp_path / "t2", tmp_path / "f2", tmp_path / "i2"
    for d in (t2, f2, i2):
        d.mkdir()
    arch2 = _write_tar_gz(tmp_path / "empty_triton_dir.tar.gz", [("triton/", None), ("foo.cubin", b"CUBIN")])
    assert _ext(arch2, t2, f2, i2).returncode != 0
    assert list(t2.iterdir()) == [] and list(f2.iterdir()) == [] and list(i2.iterdir()) == []

    t2_ok, f2_ok, i2_ok = tmp_path / "t2_ok", tmp_path / "f2_ok", tmp_path / "i2_ok"
    for d in (t2_ok, f2_ok, i2_ok):
        d.mkdir()
    arch2_ok = _write_tar_gz(tmp_path / "prefixed_ok.tar.gz", [("triton/", None), ("triton/foo.cubin", b"CUBIN")])
    assert _ext(arch2_ok, t2_ok, f2_ok, i2_ok).returncode == 0
    assert (t2_ok / "foo.cubin").read_bytes() == b"CUBIN"

    # LF-06: Duplicate regular file inside archive rejected fail-closed.
    t_dup, f_dup, i_dup = tmp_path / "t_dup", tmp_path / "f_dup", tmp_path / "i_dup"
    for d in (t_dup, f_dup, i_dup):
        d.mkdir()
    dup_arch = _write_tar_gz(tmp_path / "dup_cache.tar.gz", [("triton/dup.bin", b"1"), ("triton/dup.bin", b"2")])
    assert _ext(dup_arch, t_dup, f_dup, i_dup).returncode != 0
    assert list(t_dup.iterdir()) == []

    # LF-02: compute_key int_or_str does not coerce non-ASCII digit superscript to int.
    k_res = _run_bash(
        bash_bin,
        f'source "{cache_sh}"; compute_key',
        env=_bash_env(
            SM_ARCH="sm80",
            MODEL_ID="m",
            MODEL_REV="abcdef12",
            VLLM_VERSION="0.36.0",
            TORCH_VERSION="2.14.0+cu130",
            CUDA_VERSION="13.0",
            PYTHON_VERSION="3.13.18",
            MAX_MODEL_LEN="²",
        ),
    )
    assert k_res.returncode == 0
    assert k_res.stdout.strip() == compute_compile_cache_key(
        sm_arch="sm80",
        model_id="m",
        model_rev="abcdef12",
        vllm_version="0.36.0",
        torch_version="2.14.0+cu130",
        cuda_version="13.0",
        python_version="3.13.18",
        max_model_len="²",
    )

    # pack skips top-level .cw_tmp_* staging dirs but keeps nested ones.
    pt, pf, pi = tmp_path / "pt", tmp_path / "pf", tmp_path / "pi"
    for d in (pt, pf, pi):
        d.mkdir()
    (pt / "keep.bin").write_bytes(b"ok")
    (pt / ".cw_tmp_leftover").mkdir()
    (pt / ".cw_tmp_leftover" / "junk.bin").write_bytes(b"junk")
    (pt / "sub" / ".cw_tmp_nested").mkdir(parents=True)
    (pt / "sub" / ".cw_tmp_nested" / "inner.bin").write_bytes(b"inner")
    out_arch = tmp_path / "out.tar.gz"
    p_tmp = _pack(out_arch, pt, pf, pi)
    assert p_tmp.returncode == 0 and p_tmp.stdout.strip() == "triton"
    with tarfile.open(out_arch, "r:gz") as tf:
        names = sorted(tf.getnames())
    assert "triton/keep.bin" in names
    assert "triton/sub/.cw_tmp_nested/inner.bin" in names
    assert not any(".cw_tmp_leftover" in n for n in names)

    # Windows NTFS junction pack skip & extract reject.
    if os.name == "nt":
        jt, jf, ji = tmp_path / "jt", tmp_path / "jf", tmp_path / "ji"
        ext_dir = tmp_path / "m04_ext"
        for d in (jt, jf, ji, ext_dir):
            d.mkdir()
        (ext_dir / "secret.bin").write_bytes(b"SECRET")
        (jt / "ok.bin").write_bytes(b"OK")
        j_sub = jt / "j_sub"
        mk = subprocess.run(["cmd", "/c", "mklink", "/J", str(j_sub), str(ext_dir)], capture_output=True, text=True, check=False)
        assert mk.returncode == 0, mk.stderr
        try:
            packed = tmp_path / "m04_pack.tar.gz"
            assert _pack(packed, jt, jf, ji).returncode == 0
            with tarfile.open(packed, "r:gz") as tf:
                assert tf.getnames() == ["triton/ok.bin"]
            evil_arch = _write_tar_gz(tmp_path / "m04_evil.tar.gz", [("triton/j_sub/pwn.bin", b"PWN")])
            assert _ext(evil_arch, jt, jf, ji).returncode != 0
            assert not (ext_dir / "pwn.bin").exists()
        finally:
            if os.path.lexists(j_sub):
                os.rmdir(j_sub)


def test_cache_sync_push_and_pull_curl_protocol(tmp_path: Path) -> None:
    bash_bin = _require_bash()
    cache_sh = CACHE_SH.as_posix()
    g4_env = QWEN4_DIR / "g4-96g.env"
    parsed_g4 = parse_env_file(g4_env)
    key_unset = compute_compile_cache_key(
        sm_arch="sm120",
        model_id=parsed_g4["MODEL_ID"],
        model_rev=parsed_g4["MODEL_REV"],
        vllm_version="0.36.0",
        torch_version="2.14.0+cu130",
        cuda_version="13.0",
        python_version="3.13.18",
        kv_cache_dtype=parsed_g4["KV_CACHE_DTYPE"],
        indexer_kv_dtype=parsed_g4["INDEXER_KV_DTYPE"],
        max_num_seqs=parsed_g4["MAX_NUM_SEQS"],
        max_num_batched_tokens=parsed_g4["MAX_NUM_BATCHED_TOKENS"],
        max_model_len=parsed_g4["MAX_MODEL_LEN"],
        language_model_only=parsed_g4["LANGUAGE_MODEL_ONLY"],
        spec_config=parsed_g4["SPEC_CONFIG"],
        engram_config=parsed_g4["ENGRAM_CONFIG"],
        hf_overrides=parsed_g4.get("HF_OVERRIDES", ""),
    )
    base_env = _bash_env(
        SM_ARCH="sm120",
        VLLM_VERSION="0.36.0",
        TORCH_VERSION="2.14.0+cu130",
        CUDA_VERSION="13.0",
        PYTHON_VERSION="3.13.18",
    )
    base_env.pop("INDEXER_KV_DTYPE", None)

    empty_t, empty_f, empty_i = tmp_path / "et", tmp_path / "ef", tmp_path / "ei"
    nonempty_t, fake_bin = tmp_path / "nt", tmp_path / "fake_bin"
    for d in (empty_t, empty_f, empty_i, nonempty_t, fake_bin):
        d.mkdir()
    (nonempty_t / "k.bin").write_bytes(b"ok")

    # Empty push skips cleanly (pack_rc=3).
    p_empty = subprocess.run(
        [
            bash_bin, cache_sh, "push", "--profile-env", str(g4_env),
            "--cache-dir", str(empty_t), "--flashinfer-cache-dir", str(empty_f), "--torchinductor-cache-dir", str(empty_i),
        ],
        env={**base_env, "CW_CACHE_PAT": "tok_test"},
        capture_output=True, text=True, check=False,
    )
    assert p_empty.returncode == 0 and "CACHE_PUSH_SKIP" in p_empty.stderr

    # CR/LF token rejected cleanly.
    p_crlf = subprocess.run(
        [bash_bin, cache_sh, "push", "--profile-env", str(g4_env)],
        env={**base_env, "CW_CACHE_PAT": "bad\ntoken"},
        capture_output=True, text=True, check=False,
    )
    assert p_crlf.returncode == 0 and "CR/LF" in p_crlf.stderr

    captured_cfg = tmp_path / "curl_cfg.txt"
    call_log = tmp_path / "curl_calls.txt"
    sample_tar = _write_tar_gz(tmp_path / "sample_pull.tar.gz", [("triton/restored.bin", b"pulled-triton-data")])
    fake_curl = fake_bin / "curl"
    fake_curl.write_text(
        f"""#!/usr/bin/env bash
set -u
out_file=""
url=""
method="GET"
prev=""
for a in "$@"; do
  if [[ "$prev" == "-o" ]]; then out_file="$a"; fi
  if [[ "$prev" == "-X" ]]; then method="$a"; fi
  prev="$a"
  url="$a"
done
echo "${{method}} ${{url}}" >> '{call_log.as_posix()}'
case "${{FAKE_CURL_MODE:-exists}}" in
  exists)
    cat > '{captured_cfg.as_posix()}'
    printf '{{"id": 123, "assets": [{{"name": "{key_unset}.tar.gz"}}]}}\\n200'
    ;;
  push_ok)
    cat >/dev/null
    if [[ "$url" == *"/releases/tags/"* ]]; then printf '{{"id": 456, "assets": []}}\\n200'; else printf '{{"id": 789}}'; fi
    ;;
  push_404)
    cat >/dev/null
    if [[ "$url" == *"/releases/tags/"* ]]; then printf '{{"message": "Not Found"}}\\n404'
    elif [[ "$url" == *"/releases" && "$method" == "POST" ]]; then printf '{{"id": 999}}'
    else printf '{{"id": 1000}}'; fi
    ;;
  push_401) cat >/dev/null; printf '{{"message": "Bad credentials"}}\\n401' ;;
  push_403) cat >/dev/null; printf '{{"message": "Forbidden"}}\\n403' ;;
  push_500) cat >/dev/null; printf '{{"message": "Internal error"}}\\n500' ;;
  pull_ok) cp '{sample_tar.as_posix()}' "$out_file" ;;
esac
""",
        encoding="utf-8",
        newline="\n",
    )
    fake_curl.chmod(0o755)
    wrapper_cmd = 'PATH="$(cygpath -u "$1" 2>/dev/null || printf "%s" "$1"):$PATH"; export PATH; shift; exec bash "$@"'

    def _run_curl_case(action: str, mode: str, pat: str, t: Path, f: Path, i: Path) -> subprocess.CompletedProcess[str]:
        call_log.write_text("", encoding="utf-8", newline="\n")
        return subprocess.run(
            [
                bash_bin, "-c", wrapper_cmd, "_", str(fake_bin), cache_sh, action,
                "--profile-env", str(g4_env),
                "--cache-dir", str(t), "--flashinfer-cache-dir", str(f), "--torchinductor-cache-dir", str(i),
            ],
            env={**base_env, "CW_CACHE_PAT": pat, "FAKE_CURL_MODE": mode},
            capture_output=True, text=True, check=False,
        )

    assert _run_curl_case("push", "exists", 'ab\\c"d', nonempty_t, empty_f, empty_i).returncode == 0
    assert 'header = "Authorization: Bearer ab\\\\c\\"d"' in captured_cfg.read_text(encoding="utf-8")

    p_ok = _run_curl_case("push", "push_ok", "tok_ok", nonempty_t, empty_f, empty_i)
    assert p_ok.returncode == 0 and "CACHE_PUSH_OK" in p_ok.stdout

    p_404 = _run_curl_case("push", "push_404", "tok_ok", nonempty_t, empty_f, empty_i)
    assert p_404.returncode == 0 and "CACHE_PUSH_OK" in p_404.stdout
    assert "POST https://api.github.com/repos/" in call_log.read_text(encoding="utf-8")

    for mode, expected_code in (("push_401", "401"), ("push_403", "403"), ("push_500", "500")):
        p_err = _run_curl_case("push", mode, "tok_ok", nonempty_t, empty_f, empty_i)
        assert p_err.returncode == 0 and "CACHE_PUSH_WARN" in p_err.stderr and expected_code in p_err.stderr
        assert "POST " not in call_log.read_text(encoding="utf-8")

    pull_t, pull_f, pull_i = tmp_path / "pull_t", tmp_path / "pull_f", tmp_path / "pull_i"
    p_pull = _run_curl_case("pull", "pull_ok", "", pull_t, pull_f, pull_i)
    assert p_pull.returncode == 0 and "CACHE_HIT" in p_pull.stdout
    assert (pull_t / "restored.bin").read_bytes() == b"pulled-triton-data"


def test_serve_vllm_standalone_source_under_set_u_no_side_effects(tmp_path: Path) -> None:
    # S2:W-03: serve_vllm.sh can be sourced under set -u with zero side effects.
    bash_bin = _require_bash()
    serve_sh = SERVE_SH.as_posix()
    shim_dir = tmp_path / "shims"
    shim_dir.mkdir()
    py3_shim = shim_dir / "python3"
    py3_shim.write_text(f'#!/usr/bin/env bash\nexec "{Path(sys.executable).as_posix()}" "$@"\n', encoding="utf-8", newline="\n")
    smi_shim = shim_dir / "nvidia-smi"
    smi_shim.write_text('#!/usr/bin/env bash\necho "80000, 12.0"\n', encoding="utf-8", newline="\n")
    os.chmod(py3_shim, 0o755)
    os.chmod(smi_shim, 0o755)

    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"HOST", "PORT", "PROFILE_NAME", "PROFILE_ENV", "LOG_FILE", "PID_FILE", "HEALTH_TIMEOUT_S", "ENABLE_CACHE_SYNC", "SERVED_MODEL_NAME", "MODEL_ID"}
    }
    clean_env["PATH"] = f"{shim_dir.as_posix()}:{clean_env.get('PATH', '')}"
    clean_env["MSYS_NO_PATHCONV"] = "1"
    clean_env["MSYS2_ARG_CONV_EXCL"] = "*"

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        busy_port = srv.getsockname()[1]
        res = _run_bash(
            bash_bin,
            (
                "set -u; "
                f'source "{serve_sh}"; '
                'for v in HOST PORT PROFILE_NAME PROFILE_ENV LOG_FILE PID_FILE HEALTH_TIMEOUT_S ENABLE_CACHE_SYNC; do '
                '  if [[ -n "${!v+x}" ]]; then echo "SIDE_EFFECT:$v"; exit 11; fi; '
                "done; "
                'sel="$(select_profile_env)" || exit 12; '
                'echo "SEL=${sel}"; '
                'MODEL_ID="org/m" build_vllm_cmd 8192 "" || exit 13; '
                'echo "ARGS=${VLLM_ARGS[*]}"; '
                'rc=0; '
                f'PORT="{busy_port}" launch_and_wait 8192 "" || rc=$?; '
                'echo "LAUNCH_RC=${rc}"'
            ),
            env=clean_env,
        )
    assert res.returncode == 0, f"stdout={res.stdout!r} stderr={res.stderr!r}"
    assert "profiles/qwen4-35b-a3b/g4-96g.env" in res.stdout
    assert "--host 127.0.0.1 --port 8000 --served-model-name qwen4-35b-a3b" in res.stdout
    assert "LAUNCH_RC=3" in res.stdout


@pytest.mark.parametrize("script_name", ["serve_vllm.sh", "cache_sync.sh"])
def test_source_env_defaults_hostile_variants_and_atomicity(tmp_path: Path, script_name: str) -> None:
    # S1:W-01: UNEXP_CALLER becomes exported in _cw_source_env_defaults.
    bash_bin = _require_bash()
    script_sh = (SERVER_DIR / script_name).as_posix()
    hostile_env = tmp_path / "hostile.env"
    hostile_env.write_text(
        "\n".join(
            [
                'export HF_HOME="/tmp/cw_hf"',
                'export CUDA_VISIBLE_DEVICES="0"',
                'EXPANDED_FROM_HOME="$HOME/cache"',
                'EXPANDED_FROM_SEED="${CALLER_SEED}/sub"',
                "declare -ax HOSTILE_ARR_X=(one two)",
                "declare -Ax HOSTILE_ASSOC_X=([k]=v)",
                "HOSTILE_TARGET=secret_ref",
                "declare -n HOSTILE_NREF=HOSTILE_TARGET",
                "declare -nx HOSTILE_NREF_X=HOSTILE_TARGET",
                "declare -ix HOSTILE_INT_X=42",
                'declare -r HOSTILE_RO="ro_val"',
                'EMPTY_VAL=""',
                "KV_PAUSE_THRESHOLD=0.72",
                'UNEXP_CALLER="from_prof"',
                'MODEL_ID="from_prof"',
                "",
            ]
        ),
        encoding="utf-8",
        newline="\n",
    )
    base_env = _bash_env(HOME="/tmp/cw_test_home", CALLER_SEED="seed123", MODEL_ID="caller_wins")
    res = _run_bash(
        bash_bin,
        (
            "set -u; "
            f'source "{script_sh}"; '
            'UNEXP_CALLER="caller_local"; '
            '_cw_source_env_defaults "$1" || exit 20; '
            'is_exp() { local d; d="$(declare -p -- "$1" 2>/dev/null)" || { echo "MISSING"; return; }; '
            '  [[ "$d" == declare\\ -*x* ]] && echo "EXPORTED" || echo "LOCAL"; }; '
            'echo "HF_HOME=[${HF_HOME}] $(is_exp HF_HOME)"; '
            'echo "CUDA=[${CUDA_VISIBLE_DEVICES}] $(is_exp CUDA_VISIBLE_DEVICES)"; '
            'echo "EXP_HOME=[${EXPANDED_FROM_HOME}] $(is_exp EXPANDED_FROM_HOME)"; '
            'echo "EXP_SEED=[${EXPANDED_FROM_SEED}] $(is_exp EXPANDED_FROM_SEED)"; '
            'echo "INT_X=[${HOSTILE_INT_X}] $(is_exp HOSTILE_INT_X)"; '
            'echo "RO=[${HOSTILE_RO}] $(is_exp HOSTILE_RO)"; '
            'echo "EMPTY=[${EMPTY_VAL}] $(is_exp EMPTY_VAL)"; '
            'echo "KV=[${KV_PAUSE_THRESHOLD}] $(is_exp KV_PAUSE_THRESHOLD)"; '
            'echo "UNEXP=[${UNEXP_CALLER}] $(is_exp UNEXP_CALLER)"; '
            'echo "MODEL=[${MODEL_ID}] $(is_exp MODEL_ID)"; '
            'for bad in HOSTILE_ARR_X HOSTILE_ASSOC_X HOSTILE_NREF HOSTILE_NREF_X; do '
            '  if [[ -n "${!bad+x}" ]]; then echo "LEAK_BAD:$bad"; exit 21; fi; '
            "done; "
            'if compgen -v _cw_ | grep -q .; then echo "LEAK_CW"; exit 22; fi'
        ),
        hostile_env.as_posix(),
        env=base_env,
    )
    assert res.returncode == 0, f"stdout={res.stdout!r} stderr={res.stderr!r}"
    for expected in (
        "HF_HOME=[/tmp/cw_hf] EXPORTED",
        "CUDA=[0] EXPORTED",
        "EXP_HOME=[/tmp/cw_test_home/cache] LOCAL",
        "EXP_SEED=[seed123/sub] LOCAL",
        "INT_X=[42] EXPORTED",
        "RO=[ro_val] LOCAL",
        "EMPTY=[] LOCAL",
        "KV=[0.72] LOCAL",
        "UNEXP=[caller_local] EXPORTED",
        "MODEL=[caller_wins] EXPORTED",
    ):
        assert expected in res.stdout

    for idx, body in enumerate(("PARTIAL_BEFORE_FAIL=oops\nif then\n", "PARTIAL_BEFORE_FAIL=oops\nexit 1\n", "PARTIAL_BEFORE_FAIL=oops\nreturn 1\n")):
        bad_env = tmp_path / f"broken_{idx}.env"
        bad_env.write_text(body, encoding="utf-8", newline="\n")
        b_res = _run_bash(
            bash_bin,
            (
                "set -u; "
                f'source "{script_sh}"; '
                'if _cw_source_env_defaults "$1" 2>/dev/null; then exit 30; fi; '
                'if [[ -n "${PARTIAL_BEFORE_FAIL+x}" ]]; then echo "POLLUTED"; exit 31; fi; '
                'echo "ATOMIC_OK"'
            ),
            bad_env.as_posix(),
            env=base_env,
        )
        assert b_res.returncode == 0 and "ATOMIC_OK" in b_res.stdout
