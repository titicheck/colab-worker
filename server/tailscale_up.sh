#!/usr/bin/env bash
# Ephemeral-node dual-mode Tailscale bootstrap (kernel TUN -> userspace fallback).
# Strictly for ephemeral compute nodes (--state=mem:, --ssh); never persists secrets.
set -euo pipefail

CW_PYTHON="${CW_PYTHON:-python3}"
TS_ACCEPT_DNS="${TS_ACCEPT_DNS:-0}"
TS_UP_TIMEOUT_S="${TS_UP_TIMEOUT_S:-30}"
TS_WAIT_TIMEOUT_S="${TS_WAIT_TIMEOUT_S:-30}"
TS_AUTO_INSTALL="${TS_AUTO_INSTALL:-1}"
TS_ENV_FILE="${TS_ENV_FILE:-/tmp/cw_tailscale.env}"
TS_LOG_FILE="${TS_LOG_FILE:-/tmp/cw_tailscaled.log}"
TS_PID_FILE="${TS_PID_FILE:-/tmp/cw_tailscaled.pid}"
TS_SOCKET="${TS_SOCKET:-/var/run/tailscale/tailscaled.sock}"
TS_TUN_DEV="${TS_TUN_DEV:-/dev/net/tun}"
TS_TAGS="${TS_TAGS:-}"
TS_HOSTNAME="${TS_HOSTNAME:-}"
TS_AUTHKEY_FILE="${TS_AUTHKEY_FILE:-}"

_ts_log() { printf '[TS] %s\n' "$*" >&2; }
_ts_tmp_key=""
_ts_cleanup() {
  if [[ -n "${_ts_tmp_key:-}" ]]; then
    rm -f -- "$_ts_tmp_key"
    _ts_tmp_key=""
  fi
}
trap _ts_cleanup EXIT INT TERM

# Secret handling with xtrace disabled and strict 0600 temp key file.
_ts_xtrace=0
case "$-" in *x*) _ts_xtrace=1; set +x ;; esac
_ts_raw_key=""
if [[ -n "${TS_AUTHKEY:-}" ]]; then
  _ts_raw_key="$TS_AUTHKEY"
elif [[ -n "$TS_AUTHKEY_FILE" ]]; then
  if [[ ! -r "$TS_AUTHKEY_FILE" ]]; then
    _ts_log "ERROR: TS_AUTHKEY_FILE is not readable: $TS_AUTHKEY_FILE"
    exit 2
  fi
  _ts_raw_key="$(<"$TS_AUTHKEY_FILE")"
fi
_ts_raw_key="${_ts_raw_key%$'\n'}"
_ts_raw_key="${_ts_raw_key%$'\r'}"
if [[ -z "$_ts_raw_key" ]]; then
  _ts_log "ERROR: TS_AUTHKEY (or TS_AUTHKEY_FILE) is required. Relay it ephemerally from your local host environment."
  exit 2
fi
if [[ "$_ts_raw_key" == tskey-client-* ]]; then
  if [[ -z "$TS_TAGS" ]]; then
    _ts_log "ERROR: OAuth client secret (tskey-client-*) requires TS_TAGS (e.g. TS_TAGS=tag:qwen4-35b-a3b-fp8)."
    exit 2
  fi
  if [[ "$_ts_raw_key" != *\?* ]]; then
    _ts_raw_key="${_ts_raw_key}?ephemeral=true&preauthorized=true"
  fi
fi
_ts_tmp_key="$(umask 077 && mktemp "${TMPDIR:-/tmp}/.cw_ts_authkey.XXXXXX")"
chmod 600 "$_ts_tmp_key" 2>/dev/null || true
printf '%s\n' "$_ts_raw_key" >"$_ts_tmp_key"
unset _ts_raw_key TS_AUTHKEY
if (( _ts_xtrace )); then set -x; fi

if ! command -v tailscale >/dev/null 2>&1 || ! command -v tailscaled >/dev/null 2>&1; then
  if [[ "$TS_AUTO_INSTALL" != "1" ]]; then
    _ts_log "ERROR: tailscale/tailscaled not found and TS_AUTO_INSTALL=0."
    exit 1
  fi
  _ts_log "Installing Tailscale via official Linux install script..."
  curl -fsSL https://tailscale.com/install.sh | sh >&2
fi
if ! command -v tailscale >/dev/null 2>&1 || ! command -v tailscaled >/dev/null 2>&1; then
  _ts_log "ERROR: tailscale/tailscaled binaries still unavailable."
  exit 1
fi

_ts_start_and_wait() {
  local max_ticks=$(( TS_WAIT_TIMEOUT_S * 5 ))
  (( max_ticks < 1 )) && max_ticks=1
  local pid i
  if command -v setsid >/dev/null 2>&1; then
    setsid "$@" >"$TS_LOG_FILE" 2>&1 </dev/null &
  else
    nohup "$@" >"$TS_LOG_FILE" 2>&1 </dev/null &
  fi
  pid=$!
  printf '%s\n' "$pid" >"$TS_PID_FILE"
  for (( i = 0; i < max_ticks; i++ )); do
    if ! kill -0 "$pid" 2>/dev/null; then
      return 1
    fi
    if [[ -S "$TS_SOCKET" ]] || tailscale status --json >/dev/null 2>&1; then
      return 0
    fi
    sleep 0.2
  done
  kill "$pid" 2>/dev/null || true
  return 1
}

if tailscale status --json >/dev/null 2>&1; then
  _ts_log "tailscaled already responding; skipping daemon launch."
else
  mkdir -p "$(dirname "$TS_SOCKET")"
  _ts_ready=0
  if [[ -e "$TS_TUN_DEV" ]] && "$CW_PYTHON" -c 'import os, sys; fd=os.open(sys.argv[1], os.O_RDWR); os.close(fd)' "$TS_TUN_DEV" 2>/dev/null; then
    _ts_log "Starting tailscaled in kernel TUN mode (--state=mem:)..."
    if _ts_start_and_wait tailscaled --state=mem:; then
      _ts_ready=1
    else
      _ts_log "Kernel TUN tailscaled exited or did not become ready; falling back to userspace-networking..."
    fi
  else
    _ts_log "${TS_TUN_DEV} unavailable; starting tailscaled in userspace-networking mode..."
  fi
  if (( ! _ts_ready )); then
    if ! _ts_start_and_wait tailscaled --tun=userspace-networking --state=mem:; then
      _ts_log "ERROR: tailscaled failed to start within ${TS_WAIT_TIMEOUT_S}s (see ${TS_LOG_FILE})."
      exit 1
    fi
  fi
fi

_ts_up_args=(up "--auth-key=file:${_ts_tmp_key}" --ssh "--timeout=${TS_UP_TIMEOUT_S}s")
if [[ "$TS_ACCEPT_DNS" == "1" ]]; then
  _ts_up_args+=(--accept-dns=true)
else
  _ts_up_args+=(--accept-dns=false)
fi
[[ -n "$TS_TAGS" ]] && _ts_up_args+=("--advertise-tags=${TS_TAGS}")
[[ -n "$TS_HOSTNAME" ]] && _ts_up_args+=("--hostname=${TS_HOSTNAME}")

tailscale "${_ts_up_args[@]}" >&2
_ts_cleanup

CW_TS_IP="$(tailscale ip -4 | head -n 1 | tr -d '\r\n')"
if [[ -z "$CW_TS_IP" ]]; then
  _ts_log "ERROR: Failed to obtain Tailscale IPv4 address."
  exit 1
fi

_ts_env_out="$(tailscale status --json | "$CW_PYTHON" -c '
import json, socket, sys
ip = sys.argv[1].strip()
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
try:
    s.bind((ip, 0))
    mode, bind_host = "kernel", ip
except OSError:
    mode, bind_host = "userspace", "127.0.0.1"
finally:
    s.close()
st = json.load(sys.stdin)
tags = ",".join(str(t) for t in ((st.get("Self") or {}).get("Tags") or []) if t)
print(f"CW_TS_MODE={mode}")
print(f"CW_TS_IP={ip}")
print(f"CW_BIND_HOST={bind_host}")
print(f"CW_TS_TAGS={tags}")
' "$CW_TS_IP")"

printf '%s\n' "$_ts_env_out" >"$TS_ENV_FILE"
printf '%s\n' "$_ts_env_out"

if printf '%s\n' "$_ts_env_out" | grep -qx 'CW_TS_TAGS='; then
  _ts_log "WARNING: Node joined without Tailscale tags (CW_TS_TAGS is empty); --tailscale-tag discovery and tagged ACLs will not match this node."
fi
