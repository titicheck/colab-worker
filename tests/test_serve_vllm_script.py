"""Offline cross-platform tests for server/serve_vllm.sh and hatchling bundling."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from conftest import bash_env, require_bash, run_bash

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVER_DIR = REPO_ROOT / "server"
SERVE_SH = SERVER_DIR / "serve_vllm.sh"
CACHE_SH = SERVER_DIR / "cache_sync.sh"
TAILSCALE_SH = SERVER_DIR / "tailscale_up.sh"


def test_server_scripts_lf_syntax_and_hatchling_two_file_layout() -> None:
    assert b"\r" not in SERVE_SH.read_bytes()
    assert b"\r" not in CACHE_SH.read_bytes()
    assert b"\r" not in TAILSCALE_SH.read_bytes()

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
        "profiles/qwen4-35b-a3b/presets.json",
        "profiles/qwen4-35b-a3b/sm120-96g.env",
        "profiles/qwen4-35b-a3b/sm80-40g.env",
        "profiles/qwen4-35b-a3b/sm90-80g.env",
        "server/cache_sync.sh",
        "server/serve_vllm.sh",
        "server/tailscale_up.sh",
    ]

    bash_bin = require_bash()
    syntax = subprocess.run(
        [bash_bin, "-n", SERVE_SH.as_posix(), CACHE_SH.as_posix(), TAILSCALE_SH.as_posix()],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert syntax.returncode == 0, f"bash -n failed: {syntax.stderr}"


def test_serve_vllm_gpu_routing_and_build_vllm_cmd(tmp_path: Path) -> None:
    bash_bin = require_bash()
    serve_sh = SERVE_SH.as_posix()
    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir()
    fake_smi = fake_bin / "nvidia-smi"
    fake_smi.write_text('#!/usr/bin/env bash\necho "$MOCK_GPU_LINE"\n', encoding="utf-8", newline="\n")
    fake_smi.chmod(0o755)

    route_cases = (
        ("97887, 12.0", 0, "sm120-96g.env"),
        ("81559, 9.0", 0, "sm90-80g.env"),
        ("40960, 8.0", 0, "sm80-40g.env"),
        ("81920, 8.0", 0, "sm80-40g.env"),
        ("15360, 7.5", 1, "Unsupported GPU"),
        ("23034, 8.9", 1, "Unsupported GPU"),
    )
    combined_script = (
        'PATH="$(cygpath -u "$1" 2>/dev/null || printf "%s" "$1"):$PATH"; export PATH; shift; '
        f'source "{serve_sh}"; '
        'for line in "$@"; do '
        '  out="$(MOCK_GPU_LINE="$line" select_profile_env 2>&1)"; rc=$?; '
        '  out="$(printf "%s" "$out" | tr "\\r\\n" "  ")"; '
        '  printf "CASE=%s\\tRC=%d\\tOUT=%s\\n" "$line" "$rc" "$out"; '
        "done; "
        'echo "===BUILD==="; '
        'HELP="--language-model-only --attention-config.indexer_kv_dtype --engram-config --speculative-config --hf-overrides"; '
        'MODEL_ID="Qwen/Qwen4-35B-A3B-FP8"; PROFILE_NAME="qwen4-35b-a3b"; '
        'run_case() { (export GPU_MEM_UTIL="$1" TRUST_REMOTE_CODE="$2" HF_OVERRIDES="$3"; '
        '  build_vllm_cmd 524288 "$HELP"; printf "%s\\n" "${VLLM_ARGS[@]}"; ); echo "---CASE---"; }; '
        'run_case "auto" "1" ""; '
        'run_case "" "0" ""; '
        'run_case "0.95" "1" "$MOCK_HF_OVERRIDES"'
    )
    hf_json = '{"text_config":{"rope_parameters":{"factor":2.0}}}'
    proc = run_bash(
        bash_bin,
        combined_script,
        str(fake_bin),
        *(c[0] for c in route_cases),
        env=bash_env(MOCK_HF_OVERRIDES=hf_json),
    )
    assert proc.returncode == 0, proc.stderr
    route_out, build_out = proc.stdout.split("===BUILD===\n", 1)
    route_lines = route_out.splitlines()
    assert len(route_lines) == len(route_cases)
    for (gpu_line, exp_rc, exp_substr), actual in zip(route_cases, route_lines, strict=True):
        assert f"CASE={gpu_line}\tRC={exp_rc}\t" in actual, actual
        assert exp_substr in actual, actual

    blocks = [b.strip().splitlines() for b in build_out.split("---CASE---") if b.strip()]
    assert len(blocks) == 3
    args_auto, args_empty, args_num = blocks
    assert "--gpu-memory-utilization" not in args_auto
    assert "--trust-remote-code" in args_auto
    assert "--hf-overrides" not in args_auto
    assert "--gpu-memory-utilization" not in args_empty
    assert "--trust-remote-code" not in args_empty
    assert "--hf-overrides" not in args_empty
    assert args_num[args_num.index("--gpu-memory-utilization") + 1] == "0.95"
    assert "--trust-remote-code" in args_num
    assert args_num[args_num.index("--hf-overrides") + 1] == hf_json


def test_serve_vllm_input_guards_probes_and_reap(tmp_path: Path) -> None:
    bash_bin = require_bash()
    serve_sh = SERVE_SH.as_posix()
    assert 'grep -Fq -- "--attention-config.indexer_kv_dtype"' in SERVE_SH.read_text(encoding="utf-8")

    empty_model_env = tmp_path / "empty_model.env"
    empty_model_env.write_text("MODEL_ID=\n", encoding="utf-8", newline="\n")
    out_dir = tmp_path / "guards"
    out_dir.mkdir()
    script = (
        f'source "{serve_sh}"; '
        'missing_env="$1"; empty_env="$2"; out_dir="$3"; '
        '( PROFILE_ENV="$missing_env"; export PROFILE_ENV; ensure_dependencies_and_main ) '
        '  >/dev/null 2>"$out_dir/err_missing.txt"; echo "CASE=missing RC=$?"; '
        '( unset MODEL_ID; PROFILE_ENV="$empty_env"; export PROFILE_ENV; ensure_dependencies_and_main ) '
        '  >/dev/null 2>"$out_dir/err_empty.txt"; echo "CASE=empty RC=$?"; '
        'echo "HOSTS=R0=$(_raw_probe_host 0.0.0.0) U0=$(_url_probe_host 0.0.0.0) '
        'R6=$(_raw_probe_host ::) U6=$(_url_probe_host ::) '
        'N=$(_cw_normalize_source_path bare.env)"; '
        '( sleep 30 & pid=$!; _reap_vllm_pgid "$pid" 0; ! kill -0 "$pid" 2>/dev/null ); '
        'echo "CASE=reap RC=$?"; '
        'if command -v setsid >/dev/null 2>&1; then '
        '  ( setsid sleep 30 >/dev/null 2>&1 & pid=$!; sleep 0.2; '
        '    _reap_vllm_pgid "$pid" 1; ! kill -0 "$pid" 2>/dev/null ); '
        '  echo "CASE=reap_pg RC=$?"; '
        'else '
        '  echo "CASE=reap_pg RC=SKIP"; '
        'fi'
    )
    res = run_bash(
        bash_bin, script, (tmp_path / "missing.env").as_posix(), empty_model_env.as_posix(), out_dir.as_posix(),
        env=bash_env(),
    )
    assert res.returncode == 0, f"stdout={res.stdout!r} stderr={res.stderr!r}"
    lines = res.stdout.splitlines()
    assert "CASE=missing RC=1" in lines
    assert "not found" in (out_dir / "err_missing.txt").read_text(encoding="utf-8")
    assert "CASE=empty RC=1" in lines
    assert "MODEL_ID" in (out_dir / "err_empty.txt").read_text(encoding="utf-8")
    assert "HOSTS=R0=127.0.0.1 U0=127.0.0.1 R6=::1 U6=[::1] N=./bare.env" in lines
    assert "CASE=reap RC=0" in lines
    assert "CASE=reap_pg RC=0" in lines or "CASE=reap_pg RC=SKIP" in lines


def test_serve_vllm_help_probe_and_oom_retry(tmp_path: Path) -> None:
    bash_bin = require_bash()
    serve_sh = SERVE_SH.as_posix()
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
  exit 1
fi
if [[ "${FAKE_VLLM_BEHAVIOR:-benign}" == "oom" ]]; then
  if [[ "$*" == *"--max-model-len 131072"* ]]; then
    echo "RETRIED_131072" >> "${MOCK_RETRY_LOG}"
    exit 1
  fi
  echo "ValueError: No available memory for the cache blocks"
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
    out_dir = tmp_path / "cases"
    out_dir.mkdir()
    for name in ("benign", "oom"):
        (out_dir / f"retry_{name}.log").write_text("", encoding="utf-8", newline="\n")

    batch_script = (
        'PATH="$(cygpath -u "$1" 2>/dev/null || printf "%s" "$1"):$PATH"; export PATH; '
        'prof="$2"; out_dir="$3"; '
        f'source "{serve_sh}"; '
        "ensure_dependencies() { return 0; }; "
        "curl() { return 7; }; "
        "sleep() { command sleep 0.05; }; "
        'run_case() { '
        '  local name="$1" hmode="$2" behav="$3" port="$4"; '
        '  ( '
        '    export PROFILE_ENV="$prof" ENABLE_CACHE_SYNC="0" FAKE_HELP_MODE="$hmode" '
        '      FAKE_VLLM_BEHAVIOR="$behav" PORT="$port" '
        '      MOCK_RETRY_LOG="$out_dir/retry_${name}.log" '
        '      LOG_FILE="$out_dir/vllm_${name}.log" PID_FILE="$out_dir/vllm_${name}.pid"; '
        '    ensure_dependencies_and_main; '
        '  ) >/dev/null 2>"$out_dir/err_${name}.txt"; '
        '  echo "CASE=${name} RC=$?"; '
        '}; '
        'run_case fail fail benign 59121; '
        'run_case empty empty benign 59122; '
        'run_case benign ok benign 59123; '
        'run_case oom ok oom 59124'
    )
    res = run_bash(
        bash_bin, batch_script, str(fake_vllm_dir), fake_env_prof.as_posix(), out_dir.as_posix(), env=bash_env()
    )
    assert res.returncode == 0, f"stdout={res.stdout!r} stderr={res.stderr!r}"
    statuses = dict(line.split() for line in res.stdout.splitlines() if line.startswith("CASE="))
    assert statuses == {
        "CASE=fail": "RC=1", "CASE=empty": "RC=1", "CASE=benign": "RC=1", "CASE=oom": "RC=1",
    }
    assert "--help=all" in (out_dir / "err_fail.txt").read_text(encoding="utf-8")
    assert "--help=all" in (out_dir / "err_empty.txt").read_text(encoding="utf-8")
    assert (out_dir / "retry_benign.log").read_text(encoding="utf-8") == ""
    assert "retrying once with max_model_len=131072" in (out_dir / "err_oom.txt").read_text(encoding="utf-8")
    assert "RETRIED_131072" in (out_dir / "retry_oom.log").read_text(encoding="utf-8")


def test_serve_vllm_standalone_source_under_set_u_no_side_effects(tmp_path: Path) -> None:
    bash_bin = require_bash()
    serve_sh = SERVE_SH.as_posix()
    shim_dir = tmp_path / "shims"
    shim_dir.mkdir()
    py3_shim = shim_dir / "python3"
    py3_shim.write_text(f'#!/usr/bin/env bash\nexec "{Path(sys.executable).as_posix()}" "$@"\n', encoding="utf-8", newline="\n")
    smi_shim = shim_dir / "nvidia-smi"
    smi_shim.write_text('#!/usr/bin/env bash\necho "80000, 12.0"\n', encoding="utf-8", newline="\n")
    os.chmod(py3_shim, 0o755)
    os.chmod(smi_shim, 0o755)

    dropped = {
        "HOST", "PORT", "PROFILE_NAME", "PROFILE_ENV", "LOG_FILE", "PID_FILE",
        "HEALTH_TIMEOUT_S", "ENABLE_CACHE_SYNC", "SERVED_MODEL_NAME", "MODEL_ID", "CW_PYTHON",
    }
    clean_env = {k: v for k, v in os.environ.items() if k not in dropped}
    clean_env["MSYS_NO_PATHCONV"] = "1"
    clean_env["MSYS2_ARG_CONV_EXCL"] = "*"

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        busy_port = srv.getsockname()[1]
        res = run_bash(
            bash_bin,
            (
                "set -u; "
                'PATH="$(cygpath -u "$1" 2>/dev/null || printf "%s" "$1"):$PATH"; export PATH; '
                f'source "{serve_sh}"; '
                'for v in HOST PORT PROFILE_NAME PROFILE_ENV LOG_FILE PID_FILE HEALTH_TIMEOUT_S ENABLE_CACHE_SYNC; do '
                '  if [[ -n "${!v+x}" ]]; then echo "SIDE_EFFECT:$v"; exit 11; fi; '
                "done; "
                'sel="$(select_profile_env)" || exit 12; '
                'echo "SEL=${sel}"; '
                'MODEL_ID="org/m" build_vllm_cmd 8192 "" || exit 13; '
                'echo "ARGS=${VLLM_ARGS[*]}"; '
                "rc=0; "
                f'PORT="{busy_port}" launch_and_wait 8192 "" || rc=$?; '
                'echo "LAUNCH_RC=${rc}"'
            ),
            str(shim_dir),
            env=clean_env,
        )
    assert res.returncode == 0, f"stdout={res.stdout!r} stderr={res.stderr!r}"
    assert "profiles/qwen4-35b-a3b/sm120-96g.env" in res.stdout
    assert "--host 127.0.0.1 --port 8000 --served-model-name qwen4-35b-a3b" in res.stdout
    assert "LAUNCH_RC=3" in res.stdout


@pytest.mark.parametrize("script_name", ["serve_vllm.sh", "cache_sync.sh"])
def test_source_env_defaults_hostile_variants_and_atomicity(tmp_path: Path, script_name: str) -> None:
    bash_bin = require_bash()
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
                "TEST_OPT=0.72",
                'UNEXP_CALLER="from_prof"',
                'MODEL_ID="from_prof"',
                "",
            ]
        ),
        encoding="utf-8",
        newline="\n",
    )
    broken_paths = []
    for idx, body in enumerate(
        (
            "PARTIAL_BEFORE_FAIL=oops\nif then\n",
            "PARTIAL_BEFORE_FAIL=oops\nexit 1\n",
            "PARTIAL_BEFORE_FAIL=oops\nreturn 1\n",
        )
    ):
        bad_env = tmp_path / f"broken_{idx}.env"
        bad_env.write_text(body, encoding="utf-8", newline="\n")
        broken_paths.append(bad_env.as_posix())

    base_env = bash_env(HOME="/tmp/cw_test_home", CALLER_SEED="seed123", MODEL_ID="caller_wins")
    res = run_bash(
        bash_bin,
        (
            "set -u; "
            f'source "{script_sh}"; '
            'UNEXP_CALLER="caller_local"; '
            '_cw_source_env_defaults "$1" || exit 20; shift; '
            'is_exp() { local d; d="$(declare -p -- "$1" 2>/dev/null)" || { echo "MISSING"; return; }; '
            '  [[ "$d" == declare\\ -*x* ]] && echo "EXPORTED" || echo "LOCAL"; }; '
            'echo "HF_HOME=[${HF_HOME}] $(is_exp HF_HOME)"; '
            'echo "CUDA=[${CUDA_VISIBLE_DEVICES}] $(is_exp CUDA_VISIBLE_DEVICES)"; '
            'echo "EXP_HOME=[${EXPANDED_FROM_HOME}] $(is_exp EXPANDED_FROM_HOME)"; '
            'echo "EXP_SEED=[${EXPANDED_FROM_SEED}] $(is_exp EXPANDED_FROM_SEED)"; '
            'echo "INT_X=[${HOSTILE_INT_X}] $(is_exp HOSTILE_INT_X)"; '
            'echo "RO=[${HOSTILE_RO}] $(is_exp HOSTILE_RO)"; '
            'echo "EMPTY=[${EMPTY_VAL}] $(is_exp EMPTY_VAL)"; '
            'echo "KV=[${TEST_OPT}] $(is_exp TEST_OPT)"; '
            'echo "UNEXP=[${UNEXP_CALLER}] $(is_exp UNEXP_CALLER)"; '
            'echo "MODEL=[${MODEL_ID}] $(is_exp MODEL_ID)"; '
            'for bad in HOSTILE_ARR_X HOSTILE_ASSOC_X HOSTILE_NREF HOSTILE_NREF_X; do '
            '  if [[ -n "${!bad+x}" ]]; then echo "LEAK_BAD:$bad"; exit 21; fi; '
            "done; "
            'if compgen -v _cw_ | grep -q .; then echo "LEAK_CW"; exit 22; fi; '
            'for bf in "$@"; do '
            '  if _cw_source_env_defaults "$bf" 2>/dev/null; then exit 30; fi; '
            '  if [[ -n "${PARTIAL_BEFORE_FAIL+x}" ]]; then echo "POLLUTED:$bf"; exit 31; fi; '
            '  echo "ATOMIC_OK"; '
            "done"
        ),
        hostile_env.as_posix(),
        *broken_paths,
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
    assert res.stdout.count("ATOMIC_OK") == 3
