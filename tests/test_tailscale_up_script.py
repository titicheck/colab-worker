"""Offline cross-platform tests for server/tailscale_up.sh."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

from colab_worker.ops.tailscale import probe_ready_endpoints
from conftest import bash_env, require_bash, run_bash

REPO_ROOT = Path(__file__).resolve().parents[1]
TS_UP_SH = REPO_ROOT / "server" / "tailscale_up.sh"


def _write_mock_bins(bin_dir: Path) -> None:
    bin_dir.mkdir(parents=True, exist_ok=True)

    tailscaled = bin_dir / "tailscaled"
    tailscaled.write_text(
        """#!/usr/bin/env bash
printf '%s\n' "$*" >> "${MOCK_LOG_DIR}/tailscaled_args.log"
if [[ "${MOCK_KERNEL_FAIL:-0}" == "1" && "$*" != *"--tun=userspace-networking"* ]]; then
  echo "simulated kernel tun failure" >&2
  exit 1
fi
printf 'ready\n' > "${MOCK_STATE_DIR}/daemon_ready"
exec sleep 5
""",
        encoding="utf-8",
        newline="\n",
    )
    tailscaled.chmod(0o755)

    tailscale = bin_dir / "tailscale"
    tailscale.write_text(
        """#!/usr/bin/env bash
sub="${1:-}"
case "$sub" in
  status)
    if [[ ! -f "${MOCK_STATE_DIR}/daemon_ready" ]]; then
      echo "failed to connect to local tailscaled" >&2
      exit 1
    fi
    default_tags='["tag:cw-test"]'
    printf '{"Self":{"Tags":%s}}\n' "${MOCK_SELF_TAGS:-$default_tags}"
    exit 0
    ;;
  up)
    printf '%s\n' "$*" >> "${MOCK_LOG_DIR}/tailscale_up_args.log"
    for arg in "$@"; do
      case "$arg" in
        --auth-key=file:*)
          kf="${arg#--auth-key=file:}"
          printf '%s\n' "$kf" > "${MOCK_LOG_DIR}/last_key_file.txt"
          cat "$kf" > "${MOCK_LOG_DIR}/captured_key_content.txt"
          ;;
      esac
    done
    echo "Some peers are advertising routes but --accept-routes is false"
    if [[ "${MOCK_UP_FAIL:-0}" == "1" ]]; then
      echo "simulated tailscale up failure" >&2
      exit 1
    fi
    exit 0
    ;;
  ip)
    printf '%s\n' "${MOCK_TS_IP:-127.0.0.1}"
    exit 0
    ;;
  *)
    exit 1
    ;;
esac
""",
        encoding="utf-8",
        newline="\n",
    )
    tailscale.chmod(0o755)


def _run_case(
    bash_bin: str,
    tmp_path: Path,
    case_name: str,
    *,
    extra_env: dict[str, str],
    install_mocks: bool = True,
    pre_ready: bool = False,
    create_tun: bool = False,
    xtrace: bool = False,
) -> tuple[int, str, str, Path]:
    case_dir = tmp_path / case_name
    bin_dir = case_dir / "bin"
    log_dir = case_dir / "logs"
    state_dir = case_dir / "state"
    tmp_dir = case_dir / "tmp"
    for d in (log_dir, state_dir, tmp_dir):
        d.mkdir(parents=True, exist_ok=True)
    if install_mocks:
        _write_mock_bins(bin_dir)
    if pre_ready:
        (state_dir / "daemon_ready").write_text("ready\n", encoding="utf-8", newline="\n")

    tun_path = case_dir / "fake_tun"
    if create_tun:
        tun_path.write_text("", encoding="utf-8", newline="\n")

    env_map = bash_env(
        MOCK_LOG_DIR=log_dir.as_posix(),
        MOCK_STATE_DIR=state_dir.as_posix(),
        TS_WAIT_TIMEOUT_S="5",
        TS_UP_TIMEOUT_S="12",
        TS_AUTO_INSTALL="0",
        **extra_env,
    )
    for drop_k in ("TS_AUTHKEY", "TS_AUTHKEY_FILE", "TS_TAGS", "TS_HOSTNAME", "TS_ACCEPT_DNS"):
        if drop_k not in extra_env:
            env_map.pop(drop_k, None)

    run_cmd = "bash -x" if xtrace else "bash"
    script = (
        'bin_u="$(cygpath -u "$1" 2>/dev/null || printf "%s" "$1")"; '
        'case_u="$(cygpath -u "$2" 2>/dev/null || printf "%s" "$2")"; '
        'sh_u="$(cygpath -u "$3" 2>/dev/null || printf "%s" "$3")"; '
        'export MOCK_LOG_DIR="${case_u}/logs" MOCK_STATE_DIR="${case_u}/state"; '
        'export TMPDIR="${case_u}/tmp"; '
        'export TS_ENV_FILE="${case_u}/cw_tailscale.env"; '
        'export TS_LOG_FILE="${case_u}/tailscaled.log"; '
        'export TS_PID_FILE="${case_u}/tailscaled.pid"; '
        'export TS_SOCKET="${case_u}/run/tailscaled.sock"; '
        'export TS_TUN_DEV="$4"; '
        'if [[ "${MOCK_USE_BIN:-1}" == "1" ]]; then export PATH="${bin_u}:${PATH}"; '
        'else export PATH="/usr/bin:/bin"; fi; '
        f'{run_cmd} "$sh_u"; rc=$?; '
        'if [[ -f "$TS_PID_FILE" ]]; then kill "$(cat "$TS_PID_FILE")" 2>/dev/null || true; fi; '
        'exit "$rc"'
    )
    if not install_mocks:
        env_map["MOCK_USE_BIN"] = "0"
    proc = run_bash(bash_bin, script, str(bin_dir), str(case_dir), str(TS_UP_SH), tun_path.as_posix(), env=env_map)
    return proc.returncode, proc.stdout, proc.stderr, case_dir


def test_tailscale_up_missing_key_oauth_validation_and_zero_leak(tmp_path: Path) -> None:
    assert inspect.signature(probe_ready_endpoints).parameters["timeout_s"].default == 5.0
    bash_bin = require_bash()

    # 1. Missing TS_AUTHKEY -> exit 2
    rc, out, err, _ = _run_case(bash_bin, tmp_path, "missing_key", extra_env={})
    assert rc == 2
    assert out.strip() == ""
    assert "TS_AUTHKEY" in err

    # 2. OAuth tskey-client-... without TS_TAGS -> exit 2
    secret_oauth = "tskey-client-kOAuthSecret999-test"
    rc, out, err, cdir = _run_case(
        bash_bin,
        tmp_path,
        "oauth_missing_tags",
        extra_env={"TS_AUTHKEY": secret_oauth},
        xtrace=True,
    )
    assert rc == 2
    assert secret_oauth not in out and secret_oauth not in err
    assert "TS_TAGS" in err
    assert not list((cdir / "tmp").glob(".cw_ts_authkey.*"))

    # 3. OAuth tskey-client-... WITH TS_TAGS -> appends query string, file: flag, temp file deleted, no xtrace leak
    rc, out, err, cdir = _run_case(
        bash_bin,
        tmp_path,
        "oauth_ok",
        extra_env={
            "TS_AUTHKEY": secret_oauth,
            "TS_TAGS": "tag:cw-test",
            "TS_HOSTNAME": "gpu-node-1",
            "TS_ACCEPT_DNS": "1",
            "MOCK_TS_IP": "127.0.0.1",
        },
        create_tun=True,
        xtrace=True,
    )
    assert rc == 0, f"stderr={err}"
    assert secret_oauth not in out and secret_oauth not in err
    up_args = (cdir / "logs" / "tailscale_up_args.log").read_text(encoding="utf-8")
    assert secret_oauth not in up_args
    assert "--auth-key=file:" in up_args
    assert "--ssh" in up_args
    assert "--timeout=12s" in up_args
    assert "--accept-dns=true" in up_args
    assert "--advertise-tags=tag:cw-test" in up_args
    assert "--hostname=gpu-node-1" in up_args
    assert (cdir / "logs" / "captured_key_content.txt").read_text(encoding="utf-8").strip() == (
        f"{secret_oauth}?ephemeral=true&preauthorized=true"
    )
    assert not list((cdir / "tmp").glob(".cw_ts_authkey.*"))

    # Kernel mode bind on 127.0.0.1 succeeds -> CW_TS_MODE=kernel
    lines = out.strip().splitlines()
    assert lines == [
        "CW_TS_MODE=kernel",
        "CW_TS_IP=127.0.0.1",
        "CW_BIND_HOST=127.0.0.1",
        "CW_TS_TAGS=tag:cw-test",
    ]
    assert (cdir / "cw_tailscale.env").read_text(encoding="utf-8").strip().splitlines() == lines
    ts_args = (cdir / "logs" / "tailscaled_args.log").read_text(encoding="utf-8").strip().splitlines()
    assert ts_args == ["--state=mem:"]

    # 4. Temp key file cleaned up even when tailscale up fails
    secret_auth = "tskey-auth-kSecretFail123-test"
    rc, out, err, cdir = _run_case(
        bash_bin,
        tmp_path,
        "up_fail_cleanup",
        extra_env={"TS_AUTHKEY": secret_auth, "MOCK_UP_FAIL": "1"},
        pre_ready=True,
    )
    assert rc != 0
    assert secret_auth not in out and secret_auth not in err
    assert not list((cdir / "tmp").glob(".cw_ts_authkey.*"))


def test_tailscale_up_userspace_fallback_preexisting_daemon_and_empty_tags_warning(
    tmp_path: Path,
) -> None:
    bash_bin = require_bash()
    secret_auth = "tskey-auth-kReusable777-test"

    # 1. Kernel TUN exists but daemon exits early -> falls back immediately to userspace-networking
    #    And non-local IP 100.86.200.76 fails real socket.bind() -> CW_TS_MODE=userspace, CW_BIND_HOST=127.0.0.1
    rc, out, err, cdir = _run_case(
        bash_bin,
        tmp_path,
        "kernel_exit_fallback",
        extra_env={
            "TS_AUTHKEY": secret_auth,
            "MOCK_KERNEL_FAIL": "1",
            "MOCK_TS_IP": "100.86.200.76",
            "MOCK_SELF_TAGS": json.dumps([]),
        },
        create_tun=True,
    )
    assert rc == 0, f"stderr={err}"
    ts_args = (cdir / "logs" / "tailscaled_args.log").read_text(encoding="utf-8").strip().splitlines()
    assert ts_args == ["--state=mem:", "--tun=userspace-networking --state=mem:"]
    up_args = (cdir / "logs" / "tailscale_up_args.log").read_text(encoding="utf-8")
    assert "--accept-dns=false" in up_args
    assert "--ssh" in up_args
    assert out.strip().splitlines() == [
        "CW_TS_MODE=userspace",
        "CW_TS_IP=100.86.200.76",
        "CW_BIND_HOST=127.0.0.1",
        "CW_TS_TAGS=",
    ]
    assert "WARNING: Node joined without Tailscale tags" in err
    assert not list((cdir / "tmp").glob(".cw_ts_authkey.*"))

    # 2. Pre-existing responsive tailscaled -> skips launching a second daemon
    rc, out, err, cdir = _run_case(
        bash_bin,
        tmp_path,
        "existing_daemon",
        extra_env={
            "TS_AUTHKEY": secret_auth,
            "MOCK_TS_IP": "100.86.200.76",
            "MOCK_SELF_TAGS": json.dumps(["tag:qwen4-35b-a3b-fp8"]),
        },
        pre_ready=True,
    )
    assert rc == 0, f"stderr={err}"
    assert not (cdir / "logs" / "tailscaled_args.log").exists()
    assert "skipping daemon launch" in err
    assert "CW_TS_TAGS=tag:qwen4-35b-a3b-fp8" in out

    # 3. TS_AUTHKEY_FILE works without deleting caller's file
    caller_key = tmp_path / "caller.key"
    caller_key.write_text(f"{secret_auth}\n", encoding="utf-8", newline="\n")
    rc, out, err, cdir = _run_case(
        bash_bin,
        tmp_path,
        "key_file_input",
        extra_env={"TS_AUTHKEY_FILE": caller_key.as_posix(), "MOCK_TS_IP": "127.0.0.1"},
        pre_ready=True,
    )
    assert rc == 0, f"stderr={err}"
    assert caller_key.exists()
    assert (cdir / "logs" / "captured_key_content.txt").read_text(encoding="utf-8").strip() == secret_auth

    # 4. Missing binaries with TS_AUTO_INSTALL=0 -> exit 1
    rc, out, err, _ = _run_case(
        bash_bin,
        tmp_path,
        "missing_bins",
        extra_env={"TS_AUTHKEY": secret_auth},
        install_mocks=False,
    )
    assert rc == 1
    assert "TS_AUTO_INSTALL=0" in err
