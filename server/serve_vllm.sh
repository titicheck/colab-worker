#!/usr/bin/env bash
# Launch vLLM inference server routed by GPU VRAM & compute capability.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

HEALTH_TIMEOUT_S="${HEALTH_TIMEOUT_S:-720}"  # [VERIFIED] (cold start 295.9s G4 / 423-460s A100) — see docs/research/02-live-calibration-and-qwen38-27b.md
ENABLE_CACHE_SYNC="${ENABLE_CACHE_SYNC:-1}"
PORT="${PORT:-8000}"
HOST="${HOST:-127.0.0.1}"
LOG_FILE="${LOG_FILE:-/tmp/vllm_server.log}"
PID_FILE="${PID_FILE:-/tmp/vllm_server.pid}"
PROFILE_NAME="${PROFILE_NAME:-qwen4-35b-a3b}"
PROFILE_ENV="${PROFILE_ENV:-}"

select_profile_env() {
  if [[ -n "$PROFILE_ENV" ]]; then
    echo "$PROFILE_ENV"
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
  #   cc >= 10.0 & vram >= 75000      -> g4-96g.env  (sm120)
  #   9.0 <= cc < 10.0 & vram >= 75000 -> h100-80g.env (sm90)
  #   8.0 <= cc < 9.0 & vram >= 36000  -> a100-40g.env (sm80, covers A100 40GB & 80GB)
  #   otherwise                        -> fail-fast error requiring explicit PROFILE_ENV
  tier="$(
    python3 - "$compute_cap" "$vram_mib" <<'PY'
import sys

try:
    cc = float(sys.argv[1])
    vram = int(float(sys.argv[2]))
except Exception:
    sys.exit(1)

if cc >= 10.0 and vram >= 75000:
    print("g4-96g.env")
elif 9.0 <= cc < 10.0 and vram >= 75000:
    print("h100-80g.env")
elif 8.0 <= cc < 9.0 and vram >= 36000:
    print("a100-40g.env")
else:
    sys.exit(1)
PY
  )" || {
    echo "[SERVE_ERROR] Unsupported GPU (compute_cap=${compute_cap:-unknown}, vram_mib=${vram_mib:-unknown}); pass PROFILE_ENV explicitly." >&2
    return 1
  }

  local candidate="${REPO_ROOT}/profiles/${PROFILE_NAME}/${tier}"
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
    python3 - "${VLLM_VERSION:-}" "${TRANSFORMERS_VERSION:-}" "${TOKENIZERS_VERSION:-}" <<'PY'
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
  )"

  if [[ -n "$check_out" ]]; then
    read -r -a pkgs <<< "$check_out"
    echo "[SERVE] Installing dependencies: ${pkgs[*]}"
    if command -v uv >/dev/null 2>&1; then
      uv pip install --system "${pkgs[@]}" || exit 1
    else
      python3 -m pip install -U "${pkgs[@]}" || exit 1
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

# Removed top-level ensure_dependencies; called inside ensure_dependencies_and_main.
build_vllm_cmd() {
  local max_len="$1"
  local help_text="$2"
  VLLM_ARGS=(
    vllm serve "$MODEL_ID"
    --host "$HOST"
    --port "$PORT"
    --served-model-name "${SERVED_MODEL_NAME:-$PROFILE_NAME}"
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
  if [[ -n "${INDEXER_KV_DTYPE:-}" ]] && grep -q -- "--attention-config.indexer_kv_dtype" <<<"$help_text"; then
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

launch_and_wait() {
  local max_len="$1"
  local help_text="$2"
  build_vllm_cmd "$max_len" "$help_text"
  echo "[SERVE] Starting vLLM (max_model_len=${max_len}): ${VLLM_ARGS[*]}"
  : > "$LOG_FILE"
  nohup "${VLLM_ARGS[@]}" >"$LOG_FILE" 2>&1 < /dev/null &
  local pid=$!
  echo "$pid" > "$PID_FILE"

  local start_ts now elapsed
  start_ts="$(date +%s)"
  while true; do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "[SERVE_ERROR] vLLM process ${pid} exited prematurely." >&2
      return 1
    fi
    if curl -fsS --max-time 3 "http://${HOST}:${PORT}/v1/models" >/dev/null 2>&1; then
      echo "[SERVE] vLLM ready on http://${HOST}:${PORT}/v1 (pid=${pid}, max_model_len=${max_len})"
      return 0
    fi
    now="$(date +%s)"
    elapsed=$((now - start_ts))
    if [[ "$elapsed" -ge "$HEALTH_TIMEOUT_S" ]]; then
      echo "[SERVE_ERROR] Health check timed out after ${HEALTH_TIMEOUT_S}s (pid=${pid})." >&2
      kill "$pid" 2>/dev/null || true
      return 2
    fi
    sleep 2
  done
}

ensure_dependencies_and_main() {
  SELECTED_ENV="$(select_profile_env)" || exit 1
  echo "[SERVE] Using profile env: ${SELECTED_ENV}"
  # shellcheck disable=SC1090
  source "$SELECTED_ENV"

  ensure_dependencies

  export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"

  if [[ "$ENABLE_CACHE_SYNC" == "1" && -f "${SCRIPT_DIR}/cache_sync.sh" ]]; then
    bash "${SCRIPT_DIR}/cache_sync.sh" pull --profile-env "$SELECTED_ENV" || true
  fi

  HELP_TEXT="$(vllm serve --help=all 2>/dev/null || true)"
  TARGET_MAX_LEN="${MAX_MODEL_LEN:-262144}"

  if launch_and_wait "$TARGET_MAX_LEN" "$HELP_TEXT"; then
    exit 0
  fi

  # Retry once at half-window 131072 if launch failed due to low-VRAM KV capacity.
  if [[ "$TARGET_MAX_LEN" -gt 131072 ]] && grep -Eiq "kv cache|not enough memory|cuda out of memory|larger than the maximum" "$LOG_FILE"; then
    echo "[SERVE_WARN] Low-VRAM KV capacity error detected; retrying once with max_model_len=131072." >&2
    if launch_and_wait 131072 "$HELP_TEXT"; then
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
