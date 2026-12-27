#!/usr/bin/env bash
# Launch vLLM inference server routed by GPU VRAM & compute capability.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

HEALTH_TIMEOUT_S="${HEALTH_TIMEOUT_S:-720}"  # [UNVERIFIED] (cold start 423-460s [VERIFIED]) — see docs/research/01-qwen4-multiturn-benchmark.md §8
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

  if [[ "${vram_mib:-0}" -ge 75000 ]]; then
    if python3 - "$compute_cap" <<'PY'
import sys
try:
    sys.exit(0 if float(sys.argv[1]) >= 10.0 else 1)
except Exception:
    sys.exit(1)
PY
    then
      tier="g4-96g.env"
    else
      tier="h100-80g.env"
    fi
  else
    tier="a100-40g.env"
  fi

  local candidate="${REPO_ROOT}/profiles/${PROFILE_NAME}/${tier}"
  if [[ ! -f "$candidate" ]]; then
    echo "[SERVE_ERROR] Selected profile env not found: ${candidate}" >&2
    return 1
  fi
  echo "$candidate"
}

SELECTED_ENV="$(select_profile_env)" || exit 1
echo "[SERVE] Using profile env: ${SELECTED_ENV}"
# shellcheck disable=SC1090
source "$SELECTED_ENV"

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

ensure_dependencies

export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"

if [[ "$ENABLE_CACHE_SYNC" == "1" && -f "${SCRIPT_DIR}/cache_sync.sh" ]]; then
  bash "${SCRIPT_DIR}/cache_sync.sh" pull --profile-env "$SELECTED_ENV" || true
fi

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
    --gpu-memory-utilization "${GPU_MEM_UTIL:-0.95}"
    --enable-prefix-caching
  )
  if [[ -n "${MODEL_REV:-}" ]]; then
    VLLM_ARGS+=(--revision "$MODEL_REV")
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
