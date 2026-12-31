#!/usr/bin/env bash
# Launch vLLM inference server routed by GPU VRAM & compute capability.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

_cw_source_env_defaults() {
  local _cw_env_file="$1"
  local _cw_env_k _cw_env_v _cw_env_x _cw_env_done=0
  while IFS= read -r -d '' _cw_env_k && IFS= read -r -d '' _cw_env_v && IFS= read -r -d '' _cw_env_x; do
    if [[ "$_cw_env_k" == "__CW_ENV_DONE__" ]]; then
      _cw_env_done=1
      break
    fi
    if [[ -z "${!_cw_env_k+x}" ]]; then
      printf -v "$_cw_env_k" '%s' "$_cw_env_v"
      if [[ "$_cw_env_x" == "x" ]]; then
        export "$_cw_env_k"
      fi
    else
      export "$_cw_env_k"
    fi
  done < <(
    env -u BASH_ENV -u ENV -u IFS -u PROMPT_COMMAND "${BASH:-bash}" -c '
      _cw_nl="" _cw_b="" _cw_k="" _cw_d="" _cw_flags="" _cw_x=""
      printf -v _cw_nl "\n"
      _cw_b="${_cw_nl}$(compgen -v)${_cw_nl}"
      # shellcheck disable=SC1090
      source "$1" >/dev/null || exit 1
      while IFS= read -r _cw_k; do
        case "$_cw_k" in
          _cw_*|BASH_*|FUNCNAME|PIPESTATUS|OLDPWD|PWD|SHLVL|_|IFS|OPTIND|OPTARG|REPLY|RANDOM|SRANDOM|SECONDS|EPOCHREALTIME|EPOCHSECONDS|LINENO|HISTCMD|__CW_ENV_DONE__) continue ;;
        esac
        [[ "$_cw_b" == *"${_cw_nl}${_cw_k}${_cw_nl}"* ]] && continue
        [[ -n "${!_cw_k+x}" ]] || continue
        _cw_d="$(declare -p -- "$_cw_k" 2>/dev/null)" || continue
        _cw_flags="${_cw_d#declare }"
        _cw_flags="${_cw_flags%% *}"
        case "$_cw_flags" in
          *[aAn]*) continue ;;
          *x*) _cw_x="x" ;;
          *) _cw_x="s" ;;
        esac
        printf "%s\0%s\0%s\0" "$_cw_k" "${!_cw_k}" "$_cw_x"
      done < <(compgen -v)
      printf "__CW_ENV_DONE__\0\0\0"
    ' _ "$_cw_env_file"
  )
  [[ "$_cw_env_done" -eq 1 ]] || return 1
  return 0
}
_cw_apply_serve_defaults() {
  HEALTH_TIMEOUT_S="${HEALTH_TIMEOUT_S:-720}"  # [VERIFIED] (cold start 295.9s G4 / 423-460s A100) — see docs/research/02-live-calibration-and-qwen38-27b.md
  ENABLE_CACHE_SYNC="${ENABLE_CACHE_SYNC:-1}"
  PORT="${PORT:-8000}"
  HOST="${HOST:-127.0.0.1}"
  LOG_FILE="${LOG_FILE:-/tmp/vllm_server.log}"
  PID_FILE="${PID_FILE:-/tmp/vllm_server.pid}"
  PROFILE_NAME="${PROFILE_NAME:-qwen4-35b-a3b}"
  PROFILE_ENV="${PROFILE_ENV:-}"
}
_cw_normalize_source_path() {
  local _p="$1"
  if command -v cygpath >/dev/null 2>&1; then
    _p="$(cygpath -u "$_p")"
  fi
  if [[ -n "$_p" && "$_p" != */* ]]; then
    _p="./$_p"
  fi
  printf '%s' "$_p"
}
_raw_probe_host() {
  local h="${1:-127.0.0.1}"
  h="${h#[}"
  h="${h%]}"
  case "$h" in
    0.0.0.0|"") printf '%s' "127.0.0.1" ;;
    ::) printf '%s' "::1" ;;
    *) printf '%s' "$h" ;;
  esac
}
_url_probe_host() {
  local h
  h="$(_raw_probe_host "${1:-127.0.0.1}")"
  if [[ "$h" == *:* ]]; then
    printf '[%s]' "$h"
  else
    printf '%s' "$h"
  fi
}
_is_pid_alive_non_zombie() {
  local pid="$1"
  kill -0 "$pid" 2>/dev/null || return 1
  if [[ -r "/proc/${pid}/stat" ]]; then
    local stat_line after_comm state
    stat_line="$(<"/proc/${pid}/stat")"
    after_comm="${stat_line##*) }"
    state="${after_comm%% *}"
    if [[ "$state" == "Z" || "$state" == "X" ]]; then
      return 1
    fi
  fi
  return 0
}

select_profile_env() {
  local profile_env="${PROFILE_ENV:-}" profile_name="${PROFILE_NAME:-qwen4-35b-a3b}"
  if [[ -n "$profile_env" ]]; then
    echo "$profile_env"
    return 0
  fi
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "[SERVE_ERROR] nvidia-smi not found and PROFILE_ENV not provided." >&2
    return 1
  fi
  local gpu_line vram_mib compute_cap tier
  gpu_line="$(nvidia-smi --query-gpu=memory.total,compute_cap --format=csv,noheader,nounits | head -n 1)"
  vram_mib="$(echo "$gpu_line" | cut -d',' -f1 | tr -d ' ')"
  compute_cap="$(echo "$gpu_line" | cut -d',' -f2 | tr -d ' ')"

  # Strict 3-row (compute_cap x min_vram) binding table:
  #   cc >= 10.0 & vram >= 75000       -> sm120-96g.env (sm120)
  #   9.0 <= cc < 10.0 & vram >= 75000 -> sm90-80g.env  (sm90)
  #   8.0 <= cc < 9.0 & vram >= 36000  -> sm80-40g.env  (sm80, covers A100 40GB & 80GB)
  #   otherwise                        -> fail-fast error requiring explicit PROFILE_ENV
  tier="$(
    "${CW_PYTHON:-python3}" - "$compute_cap" "$vram_mib" <<'PY'
import sys

try:
    cc = float(sys.argv[1])
    vram = int(float(sys.argv[2]))
except Exception:
    sys.exit(1)

if cc >= 10.0 and vram >= 75000:
    print("sm120-96g.env")
elif 9.0 <= cc < 10.0 and vram >= 75000:
    print("sm90-80g.env")
elif 8.0 <= cc < 9.0 and vram >= 36000:
    print("sm80-40g.env")
else:
    sys.exit(1)
PY
  )" || {
    echo "[SERVE_ERROR] Unsupported GPU (compute_cap=${compute_cap:-unknown}, vram_mib=${vram_mib:-unknown}); pass PROFILE_ENV explicitly." >&2
    return 1
  }

  local candidate="${REPO_ROOT}/profiles/${profile_name}/${tier}"
  if [[ ! -f "$candidate" ]]; then
    echo "[SERVE_ERROR] Selected profile env not found: ${candidate}" >&2
    return 1
  fi
  echo "$candidate"
}

ensure_dependencies() {
  local pkgs=()
  local check_out
  check_out="$(
    "${CW_PYTHON:-python3}" - "${VLLM_VERSION:-}" "${TRANSFORMERS_VERSION:-}" "${TOKENIZERS_VERSION:-}" <<'PY'
import importlib.metadata as md
import sys

specs = [
    ("vllm", sys.argv[1]),
    ("transformers", sys.argv[2]),
    ("tokenizers", sys.argv[3]),
    ("hf-transfer", ""),
]
missing = []
for pkg, expected in specs:
    try:
        installed = md.version(pkg)
    except md.PackageNotFoundError:
        missing.append(f"{pkg}=={expected}" if expected else pkg)
        continue
    if expected and installed != expected:
        missing.append(f"{pkg}=={expected}")
print(" ".join(missing))
PY
  )" || return 1

  if [[ -n "$check_out" ]]; then
    read -r -a pkgs <<< "$check_out"
    echo "[SERVE] Installing dependencies: ${pkgs[*]}"
    if command -v uv >/dev/null 2>&1; then
      uv pip install --system "${pkgs[@]}" || return 1
    else
      "${CW_PYTHON:-python3}" -m pip install -U "${pkgs[@]}" || return 1
    fi
  else
    echo "[SERVE] Python dependencies already match profile pins."
  fi

  if ! command -v rg >/dev/null 2>&1; then
    if command -v apt-get >/dev/null 2>&1; then
      echo "[SERVE] Installing ripgrep (rg) via apt-get..."
      apt-get update -qq && apt-get install -y -qq ripgrep || echo "[SERVE_WARN] Failed to install ripgrep." >&2
    else
      echo "[SERVE_WARN] ripgrep (rg) not found and apt-get unavailable." >&2
    fi
  fi
}

build_vllm_cmd() {
  local max_len="$1"
  local help_text="$2"
  local host="${HOST:-127.0.0.1}" port="${PORT:-8000}" served_name="${SERVED_MODEL_NAME:-${PROFILE_NAME:-qwen4-35b-a3b}}"
  VLLM_ARGS=(
    vllm serve "$MODEL_ID"
    --host "$host"
    --port "$port"
    --served-model-name "$served_name"
    --max-model-len "$max_len"
    --kv-cache-dtype "${KV_CACHE_DTYPE:-auto}"
    --max-num-seqs "${MAX_NUM_SEQS:-8}"
    --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS:-8192}"
    --enable-prefix-caching
  )
  local gmu_raw gmu_norm
  gmu_raw="${GPU_MEM_UTIL:-}"
  gmu_raw="$(echo "$gmu_raw" | tr -d '[:space:]')"
  gmu_norm="$(echo "$gmu_raw" | tr '[:upper:]' '[:lower:]')"
  # Omit --gpu-memory-utilization when empty or 'auto' (vLLM 0.34+ extensible_kv_cache).
  if [[ -n "$gmu_norm" && "$gmu_norm" != "auto" ]]; then
    VLLM_ARGS+=(--gpu-memory-utilization "$gmu_raw")
  fi
  if [[ -n "${MODEL_REV:-}" ]]; then
    VLLM_ARGS+=(--revision "$MODEL_REV")
  fi
  if [[ "${TRUST_REMOTE_CODE:-0}" == "1" ]]; then
    VLLM_ARGS+=(--trust-remote-code)
  fi
  if [[ -n "${REASONING_PARSER:-}" ]]; then
    VLLM_ARGS+=(--reasoning-parser "$REASONING_PARSER")
  fi
  if [[ -n "${TOOL_CALL_PARSER:-}" ]]; then
    VLLM_ARGS+=(--tool-call-parser "$TOOL_CALL_PARSER" --enable-auto-tool-choice)
  fi
  if [[ "${LANGUAGE_MODEL_ONLY:-0}" == "1" ]] && grep -q -- "--language-model-only" <<<"$help_text"; then
    VLLM_ARGS+=(--language-model-only)
  fi
  if [[ -n "${INDEXER_KV_DTYPE:-}" ]] && grep -Fq -- "--attention-config.indexer_kv_dtype" <<<"$help_text"; then
    VLLM_ARGS+=(--attention-config.indexer_kv_dtype "$INDEXER_KV_DTYPE")
  fi
  if [[ -n "${ENGRAM_CONFIG:-}" ]] && grep -q -- "--engram-config" <<<"$help_text"; then
    VLLM_ARGS+=(--engram-config "$ENGRAM_CONFIG")
  fi
  if [[ -n "${SPEC_CONFIG:-}" ]] && grep -q -- "--speculative-config" <<<"$help_text"; then
    VLLM_ARGS+=(--speculative-config "$SPEC_CONFIG")
  fi
  if [[ -n "${HF_OVERRIDES:-}" ]] && grep -q -- "--hf-overrides" <<<"$help_text"; then
    VLLM_ARGS+=(--hf-overrides "$HF_OVERRIDES")
  fi
}

_reap_vllm_pgid() {
  local pid="$1"
  local use_setsid="$2"
  local target="$pid"
  if [[ "$use_setsid" == "1" ]]; then
    target="-$pid"
  fi
  kill -TERM -- "$target" 2>/dev/null || true
  if ! _is_pid_alive_non_zombie "$pid"; then
    wait "$pid" 2>/dev/null || true
  fi
  local waited=0
  while kill -0 -- "$target" 2>/dev/null && [[ "$waited" -lt 10 ]]; do
    if ! _is_pid_alive_non_zombie "$pid"; then
      wait "$pid" 2>/dev/null || true
    fi
    sleep 1
    waited=$((waited + 1))
  done
  if kill -0 -- "$target" 2>/dev/null; then
    kill -KILL -- "$target" 2>/dev/null || true
  fi
  wait "$pid" 2>/dev/null || true
}

_LAUNCH_PID=""
_LAUNCH_USE_SETSID=0

_on_launch_signal() {
  local exit_code="$1"
  trap - TERM INT
  if [[ -n "${_LAUNCH_PID:-}" ]]; then
    _reap_vllm_pgid "$_LAUNCH_PID" "${_LAUNCH_USE_SETSID:-0}"
  fi
  exit "$exit_code"
}

launch_and_wait() {
  local max_len="$1"
  local help_text="$2"
  local host="${HOST:-127.0.0.1}" port="${PORT:-8000}" log_file="${LOG_FILE:-/tmp/vllm_server.log}" pid_file="${PID_FILE:-/tmp/vllm_server.pid}" health_timeout_s="${HEALTH_TIMEOUT_S:-720}"
  local probe_raw probe_url
  probe_raw="$(_raw_probe_host "$host")"
  probe_url="$(_url_probe_host "$host")"

  if "${CW_PYTHON:-python3}" - "$probe_raw" "$port" <<'PY' >/dev/null 2>&1
import socket, sys
host, port = sys.argv[1], int(sys.argv[2])
try:
    with socket.create_connection((host, port), timeout=1):
        sys.exit(0)
except OSError:
    sys.exit(1)
PY
  then
    echo "[SERVE_ERROR] Port ${probe_raw}:${port} is already in use; refusing to start vLLM." >&2
    return 3
  fi

  build_vllm_cmd "$max_len" "$help_text"
  echo "[SERVE] Starting vLLM (max_model_len=${max_len}): ${VLLM_ARGS[*]}"
  : > "$log_file"
  local use_setsid=0
  if command -v setsid >/dev/null 2>&1; then
    use_setsid=1
    setsid "${VLLM_ARGS[@]}" >"$log_file" 2>&1 < /dev/null &
  else
    nohup "${VLLM_ARGS[@]}" >"$log_file" 2>&1 < /dev/null &
  fi
  local pid=$!
  _LAUNCH_PID="$pid"
  _LAUNCH_USE_SETSID="$use_setsid"
  trap '_on_launch_signal 143' TERM
  trap '_on_launch_signal 130' INT
  echo "$pid" > "$pid_file"

  local start_ts now elapsed
  start_ts="$(date +%s)"
  while true; do
    if ! _is_pid_alive_non_zombie "$pid"; then
      echo "[SERVE_ERROR] vLLM process ${pid} exited prematurely." >&2
      _reap_vllm_pgid "$pid" "$use_setsid"
      _LAUNCH_PID=""
      trap - TERM INT
      return 1
    fi
    if curl -fsS --max-time 3 "http://${probe_url}:${port}/v1/models" >/dev/null 2>&1; then
      if ! _is_pid_alive_non_zombie "$pid"; then
        echo "[SERVE_ERROR] vLLM process ${pid} died/became zombie right after health 200." >&2
        _reap_vllm_pgid "$pid" "$use_setsid"
        _LAUNCH_PID=""
        trap - TERM INT
        return 1
      fi
      echo "[SERVE] vLLM ready on http://${probe_url}:${port}/v1 (pid=${pid}, max_model_len=${max_len})"
      _LAUNCH_PID=""
      trap - TERM INT
      return 0
    fi
    now="$(date +%s)"
    elapsed=$((now - start_ts))
    if [[ "$elapsed" -ge "$health_timeout_s" ]]; then
      echo "[SERVE_ERROR] Health check timed out after ${health_timeout_s}s (pid=${pid})." >&2
      _reap_vllm_pgid "$pid" "$use_setsid"
      _LAUNCH_PID=""
      trap - TERM INT
      return 2
    fi
    sleep 2
  done
}

ensure_dependencies_and_main() {
  SELECTED_ENV="$(select_profile_env)" || exit 1
  SELECTED_ENV="$(_cw_normalize_source_path "$SELECTED_ENV")"
  if [[ ! -f "$SELECTED_ENV" ]]; then
    echo "[SERVE_ERROR] Profile env file not found: ${SELECTED_ENV}" >&2
    exit 1
  fi
  echo "[SERVE] Using profile env: ${SELECTED_ENV}"
  _cw_source_env_defaults "$SELECTED_ENV" || exit 1
  _cw_apply_serve_defaults

  if [[ -z "${MODEL_ID:-}" ]]; then
    echo "[SERVE_ERROR] MODEL_ID is empty or unset in ${SELECTED_ENV}" >&2
    exit 1
  fi

  ensure_dependencies || exit 1

  export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"

  if [[ "$ENABLE_CACHE_SYNC" == "1" && -f "${SCRIPT_DIR}/cache_sync.sh" ]]; then
    bash "${SCRIPT_DIR}/cache_sync.sh" pull --profile-env "$SELECTED_ENV" || true
  fi

  local HELP_TEXT help_rc=0
  HELP_TEXT="$(vllm serve --help=all 2>/dev/null)" || help_rc=$?
  if [[ "$help_rc" -ne 0 || -z "${HELP_TEXT//[[:space:]]/}" ]]; then
    echo "[SERVE_ERROR] Failed to probe 'vllm serve --help=all' (rc=${help_rc})." >&2
    exit 1
  fi

  TARGET_MAX_LEN="${MAX_MODEL_LEN:-262144}"

  local launch_rc=0
  launch_and_wait "$TARGET_MAX_LEN" "$HELP_TEXT" || launch_rc=$?
  if [[ "$launch_rc" -eq 0 ]]; then
    exit 0
  fi

  # Retry once at half-window 131072 ONLY on rc==1 and explicit KV-OOM errors
  # (excluding benign 'Available KV cache memory:' informational lines).
  if [[ "$launch_rc" -eq 1 && "$TARGET_MAX_LEN" -gt 131072 ]] \
     && grep -Ev "Available KV cache memory:" "$LOG_FILE" 2>/dev/null \
        | grep -Eiq "no available memory for the cache blocks|kv cache.*(insufficient|not enough|oom|out of memory)|not enough memory|cuda out of memory|out of memory|larger than the maximum"; then
    echo "[SERVE_WARN] Low-VRAM KV capacity error detected; retrying once with max_model_len=131072." >&2
    launch_rc=0
    launch_and_wait 131072 "$HELP_TEXT" || launch_rc=$?
    if [[ "$launch_rc" -eq 0 ]]; then
      exit 0
    fi
  fi

  echo "[SERVE_ERROR] Failed to start vLLM. Tail of ${LOG_FILE}:" >&2
  tail -n 40 "$LOG_FILE" >&2 || true
  exit 1
}

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  ensure_dependencies_and_main
fi
