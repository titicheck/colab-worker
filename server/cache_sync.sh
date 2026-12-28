#!/usr/bin/env bash
# GitHub Releases compile-cache sync helper (fail-open on miss/error).
# Never commits caches to Git and never writes or prints PAT tokens.
set -uo pipefail

CACHE_HTTP_TIMEOUT_S="${CACHE_HTTP_TIMEOUT_S:-120}"  # [VERIFIED] (pull 0.6-1.6s, push 2.2-9.6s) — see docs/research/02-live-calibration-and-qwen38-27b.md §§1.2, 9.5
RELEASE_REPO="${RELEASE_REPO:-titicheck/colab-worker}"
RELEASE_TAG="${RELEASE_TAG:-compile-caches}"
# 3-dir compile cache bundle [VERIFIED] — see docs/research/02-live-calibration-and-qwen38-27b.md §§1.2, 9.5
TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/root/.triton/cache}"
FLASHINFER_CACHE_DIR="${FLASHINFER_CACHE_DIR:-/root/.cache/flashinfer}"
TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/torchinductor_root}"

usage() {
  cat <<'EOF'
Usage: cache_sync.sh <key|pull|push> [--profile-env <path>] [options]

Options:
  --profile-env <path>             Source a declarative hardware Profile .env file
  --repo <owner/repo>              GitHub repository (default: titicheck/colab-worker)
  --tag <tag>                      GitHub Release tag (default: compile-caches)
  --cache-dir <path>               Local Triton cache directory (default: /root/.triton/cache)
  --flashinfer-cache-dir <path>    Local FlashInfer cache directory (default: /root/.cache/flashinfer)
  --torchinductor-cache-dir <path> Local TorchInductor cache directory (default: /tmp/torchinductor_root)
EOF
}

PY_BIN="python3"
if ! command -v "$PY_BIN" >/dev/null 2>&1; then
  PY_BIN="python"
fi

pack_cache_archive() {
  local archive_path="$1"
  local triton_dir="$2"
  local flashinfer_dir="$3"
  local inductor_dir="$4"
  "$PY_BIN" - "$archive_path" "$triton_dir" "$flashinfer_dir" "$inductor_dir" <<'PY'
import os
import sys
import tarfile

archive_path, triton_dir, flashinfer_dir, inductor_dir = sys.argv[1:5]
sources = [
    ("triton", triton_dir),
    ("flashinfer", flashinfer_dir),
    ("torchinductor", inductor_dir),
]
active = []
for prefix, src_dir in sources:
    if os.path.isdir(src_dir):
        try:
            if any(os.scandir(src_dir)):
                active.append((prefix, src_dir))
        except OSError:
            pass

if not active:
    sys.exit(3)

with tarfile.open(archive_path, "w:gz") as tf:
    for prefix, src_dir in active:
        for root, dirs, files in os.walk(src_dir):
            dirs.sort()
            files.sort()
            for fname in files:
                full = os.path.join(root, fname)
                rel = os.path.relpath(full, src_dir).replace(os.sep, "/")
                if os.path.islink(full):
                    continue
                tf.add(full, arcname=f"{prefix}/{rel}", recursive=False)
print(" ".join(p for p, _ in active))
PY
}

extract_cache_archive() {
  local archive_path="$1"
  local triton_dir="$2"
  local flashinfer_dir="$3"
  local inductor_dir="$4"
  "$PY_BIN" - "$archive_path" "$triton_dir" "$flashinfer_dir" "$inductor_dir" <<'PY'
import os
import shutil
import sys
import tarfile

archive_path, triton_dir, flashinfer_dir, inductor_dir = sys.argv[1:5]
targets = {
    "triton": triton_dir,
    "flashinfer": flashinfer_dir,
    "torchinductor": inductor_dir,
}


def _safe_join(base_dir: str, rel_parts: list[str]) -> str | None:
    if not rel_parts:
        return None
    for part in rel_parts:
        if part in ("", ".."):
            return None
    base_real = os.path.realpath(base_dir)
    dest = os.path.realpath(os.path.join(base_real, *rel_parts))
    if os.path.commonpath([base_real, dest]) != base_real:
        return None
    return dest


with tarfile.open(archive_path, "r:gz") as tf:
    members = tf.getmembers()
    has_prefixed = False
    for m in members:
        norm = m.name.replace("\\", "/").lstrip("./")
        top = norm.split("/", 1)[0]
        if top in targets:
            has_prefixed = True
            break

    restored_prefixes = set()
    for m in members:
        if m.issym() or m.islnk() or m.isdev():
            continue
        norm = m.name.replace("\\", "/")
        if norm.startswith("/") or norm.startswith("\\"):
            continue
        parts = [p for p in norm.split("/") if p and p != "."]
        if not parts or ".." in parts:
            continue

        if has_prefixed:
            prefix = parts[0]
            if prefix not in targets:
                continue
            rel_parts = parts[1:]
            base_dir = targets[prefix]
            restored_prefixes.add(prefix)
        else:
            # Fail-open backward compatibility for legacy flat Triton-only tarballs.
            prefix = "triton"
            rel_parts = parts
            base_dir = triton_dir
            restored_prefixes.add("triton")

        if not rel_parts:
            os.makedirs(base_dir, exist_ok=True)
            continue

        dest = _safe_join(base_dir, rel_parts)
        if dest is None:
            continue
        if m.isdir():
            os.makedirs(dest, exist_ok=True)
        elif m.isfile():
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            src = tf.extractfile(m)
            if src is None:
                continue
            with src, open(dest, "wb") as out:
                shutil.copyfileobj(src, out)
print(" ".join(sorted(restored_prefixes)))
PY
}

compute_key() {
  export _CW_SM_ARCH="${SM_ARCH:-}"
  export _CW_MODEL_ID="${MODEL_ID:-}"
  export _CW_MODEL_REV="${MODEL_REV:-}"
  export _CW_VLLM_VERSION="${VLLM_VERSION:-}"
  export _CW_TORCH_VERSION="${TORCH_VERSION:-}"
  export _CW_CUDA_VERSION="${CUDA_VERSION:-}"
  export _CW_PYTHON_VERSION="${PYTHON_VERSION:-}"
  export _CW_KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-}"
  export _CW_INDEXER_KV_DTYPE="${INDEXER_KV_DTYPE:-}"
  export _CW_MAX_NUM_SEQS="${MAX_NUM_SEQS:-}"
  export _CW_MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-}"
  export _CW_MAX_MODEL_LEN="${MAX_MODEL_LEN:-}"
  export _CW_LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY:-}"
  export _CW_SPEC_CONFIG="${SPEC_CONFIG:-}"
  export _CW_ENGRAM_CONFIG="${ENGRAM_CONFIG:-}"
  export _CW_HF_OVERRIDES="${HF_OVERRIDES:-}"

  # 7-dim Compile Cache Key with canonical engine_opts SHA-256 hash [VERIFIED] — see docs/research/02-live-calibration-and-qwen38-27b.md §9.5
  "$PY_BIN" - <<'PY'
import hashlib
import json
import os
import platform
import re
import subprocess


def slug(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9._-]+", "-", str(value or "").strip().lower()).strip("-")
    return cleaned or "unknown"


def rev_slug(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "", str(value or "").strip().lower())
    return cleaned[:8] or "unknown"


def canonical_json_or_str(raw: str):
    text = str(raw or "").strip()
    if not text:
        return ""
    try:
        parsed = json.loads(text)
    except Exception:
        return text
    return parsed


def int_or_str(raw: str):
    text = str(raw or "").strip()
    if text.isdigit():
        return int(text)
    return text


def detect_sm_arch() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip().splitlines()[0].strip()
        if out:
            return "sm" + out.replace(".", "")
    except Exception:
        pass
    return "unknown"


def detect_torch_cuda() -> tuple[str, str]:
    try:
        import torch  # type: ignore
        return str(torch.__version__), str(getattr(torch.version, "cuda", None) or "none")
    except Exception:
        return "unknown", "unknown"


def detect_vllm() -> str:
    try:
        import vllm  # type: ignore
        return str(vllm.__version__)
    except Exception:
        return "unknown"


sm_arch = os.environ.get("_CW_SM_ARCH", "").strip() or detect_sm_arch()
model_id = os.environ.get("_CW_MODEL_ID", "").strip()
model_rev = os.environ.get("_CW_MODEL_REV", "").strip()
vllm_ver = os.environ.get("_CW_VLLM_VERSION", "").strip() or detect_vllm()
torch_ver = os.environ.get("_CW_TORCH_VERSION", "").strip()
cuda_ver = os.environ.get("_CW_CUDA_VERSION", "").strip()
if not torch_ver or not cuda_ver:
    det_torch, det_cuda = detect_torch_cuda()
    torch_ver = torch_ver or det_torch
    cuda_ver = cuda_ver or det_cuda
py_ver = os.environ.get("_CW_PYTHON_VERSION", "").strip() or platform.python_version()

engine_opts = {
    "engram_config": canonical_json_or_str(os.environ.get("_CW_ENGRAM_CONFIG", "")),
    "hf_overrides": canonical_json_or_str(os.environ.get("_CW_HF_OVERRIDES", "")),
    "indexer_kv_dtype": os.environ.get("_CW_INDEXER_KV_DTYPE", "").strip(),
    "kv_cache_dtype": os.environ.get("_CW_KV_CACHE_DTYPE", "").strip(),
    "language_model_only": os.environ.get("_CW_LANGUAGE_MODEL_ONLY", "").strip(),
    "max_model_len": int_or_str(os.environ.get("_CW_MAX_MODEL_LEN", "")),
    "max_num_batched_tokens": int_or_str(os.environ.get("_CW_MAX_NUM_BATCHED_TOKENS", "")),
    "max_num_seqs": int_or_str(os.environ.get("_CW_MAX_NUM_SEQS", "")),
    "spec_config": canonical_json_or_str(os.environ.get("_CW_SPEC_CONFIG", "")),
}
canonical = json.dumps(engine_opts, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
eng_sha8 = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:8]

key = (
    f"{slug(sm_arch)}__{slug(model_id)}__{rev_slug(model_rev)}"
    f"__vllm{slug(vllm_ver)}__torch{slug(torch_ver)}__cu{slug(cuda_ver)}"
    f"__py{slug(py_ver)}__eng{eng_sha8}"
)
print(key)
PY
}

cache_sync_main() {
  local ACTION=""
  local PROFILE_ENV_ARG="${PROFILE_ENV:-}"

  while [[ $# -gt 0 ]]; do
    case "$1" in
      key|pull|push)
        if [[ -z "$ACTION" ]]; then
          ACTION="$1"
          shift
        else
          echo "[CACHE_ERROR] Unexpected extra action: $1" >&2
          exit 2
        fi
        ;;
      --profile-env)
        PROFILE_ENV_ARG="${2:-}"
        shift 2
        ;;
      --repo)
        RELEASE_REPO="${2:-}"
        shift 2
        ;;
      --tag)
        RELEASE_TAG="${2:-}"
        shift 2
        ;;
      --cache-dir)
        TRITON_CACHE_DIR="${2:-}"
        shift 2
        ;;
      --flashinfer-cache-dir)
        FLASHINFER_CACHE_DIR="${2:-}"
        shift 2
        ;;
      --torchinductor-cache-dir)
        TORCHINDUCTOR_CACHE_DIR="${2:-}"
        shift 2
        ;;
      -h|--help)
        usage
        exit 0
        ;;
      *)
        echo "[CACHE_ERROR] Unknown argument: $1" >&2
        usage >&2
        exit 2
        ;;
    esac
  done

  if [[ -z "$ACTION" ]]; then
    usage >&2
    exit 2
  fi

  # Preserve explicit caller overrides before sourcing PROFILE_ENV.
  local OVERRIDE_KEYS=(
    SM_ARCH MODEL_ID MODEL_REV VLLM_VERSION TORCH_VERSION CUDA_VERSION PYTHON_VERSION
    KV_CACHE_DTYPE INDEXER_KV_DTYPE MAX_NUM_SEQS MAX_NUM_BATCHED_TOKENS MAX_MODEL_LEN
    LANGUAGE_MODEL_ONLY SPEC_CONFIG ENGRAM_CONFIG HF_OVERRIDES
  )
  local _k _has
  for _k in "${OVERRIDE_KEYS[@]}"; do
    if [[ -n "${!_k+x}" ]]; then
      eval "_HAS_${_k}=1"
      eval "_VAL_${_k}=\${${_k}}"
    else
      eval "_HAS_${_k}=0"
    fi
  done

  if [[ -n "$PROFILE_ENV_ARG" ]]; then
    if [[ ! -f "$PROFILE_ENV_ARG" ]]; then
      echo "[CACHE_WARN] Profile env file not found: $PROFILE_ENV_ARG" >&2
      if [[ "$ACTION" == "key" ]]; then
        exit 1
      fi
      exit 0
    fi
    # shellcheck disable=SC1090
    source "$PROFILE_ENV_ARG"
  fi

  for _k in "${OVERRIDE_KEYS[@]}"; do
    eval "_has=\${_HAS_${_k}}"
    if [[ "$_has" == "1" ]]; then
      eval "export ${_k}=\${_VAL_${_k}}"
    fi
  done

  local KEY
  KEY="$(compute_key)" || {
    if [[ "$ACTION" == "key" ]]; then
      exit 1
    fi
    echo "[CACHE_MISS] Failed to compute Compile Cache Key; proceeding with cold compile." >&2
    exit 0
  }

  if [[ "$ACTION" == "key" ]]; then
    echo "$KEY"
    exit 0
  fi

  local ASSET_NAME="${KEY}.tar.gz"
  local DOWNLOAD_URL="https://github.com/${RELEASE_REPO}/releases/download/${RELEASE_TAG}/${ASSET_NAME}"

  if [[ "$ACTION" == "pull" ]]; then
    local TMP_ARCHIVE
    TMP_ARCHIVE="$(mktemp "/tmp/${KEY}.XXXXXX.tar.gz")"
    trap 'rm -f "$TMP_ARCHIVE"' EXIT
    if ! curl -fsSL --max-time "$CACHE_HTTP_TIMEOUT_S" -o "$TMP_ARCHIVE" "$DOWNLOAD_URL"; then
      echo "[CACHE_MISS] Could not pull ${ASSET_NAME} from ${RELEASE_REPO}@${RELEASE_TAG}; proceeding with cold compile." >&2
      exit 0
    fi
    local RESTORED
    if ! RESTORED="$(extract_cache_archive "$TMP_ARCHIVE" "$TRITON_CACHE_DIR" "$FLASHINFER_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR")"; then
      echo "[CACHE_MISS] Failed to extract ${ASSET_NAME}; proceeding with cold compile." >&2
      exit 0
    fi
    echo "[CACHE_HIT] Restored ${ASSET_NAME} (${RESTORED:-none}) into triton=${TRITON_CACHE_DIR} flashinfer=${FLASHINFER_CACHE_DIR} torchinductor=${TORCHINDUCTOR_CACHE_DIR}"
    exit 0
  fi

  if [[ "$ACTION" == "push" ]]; then
    local TOKEN="${CW_CACHE_PAT:-${GITHUB_TOKEN:-}}"
    if [[ -z "$TOKEN" ]]; then
      echo "[CACHE_PUSH_SKIP] No CW_CACHE_PAT or GITHUB_TOKEN set; skipping upload for ${ASSET_NAME}." >&2
      exit 0
    fi

    local TMP_ARCHIVE="/tmp/${ASSET_NAME}"
    trap 'rm -f "$TMP_ARCHIVE"' EXIT
    local PACKED pack_rc
    PACKED="$(pack_cache_archive "$TMP_ARCHIVE" "$TRITON_CACHE_DIR" "$FLASHINFER_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR")"
    pack_rc=$?
    if [[ "$pack_rc" -eq 3 ]]; then
      echo "[CACHE_PUSH_SKIP] All compile cache directories missing or empty." >&2
      exit 0
    fi
    if [[ "$pack_rc" -ne 0 ]]; then
      echo "[CACHE_PUSH_WARN] Failed to pack compile caches; skipping upload." >&2
      exit 0
    fi

    # Pass Authorization header via stdin (-K -) so the token never appears on argv or disk.
    local RELEASE_JSON RELEASE_INFO STATUS_WORD RELEASE_ID
    RELEASE_JSON="$(
      printf 'header = "Authorization: Bearer %s"\n' "$TOKEN" \
      | curl -sS --max-time "$CACHE_HTTP_TIMEOUT_S" -K - \
          -H "Accept: application/vnd.github+json" \
          "https://api.github.com/repos/${RELEASE_REPO}/releases/tags/${RELEASE_TAG}" 2>/dev/null || true
    )"

    RELEASE_INFO="$(
      "$PY_BIN" - "$ASSET_NAME" "$RELEASE_JSON" <<'PY'
import json, sys
asset_name = sys.argv[1]
raw = sys.argv[2]
try:
    data = json.loads(raw)
except Exception:
    print("MISSING")
    sys.exit(0)
rel_id = data.get("id")
if not rel_id:
    print("MISSING")
    sys.exit(0)
for asset in data.get("assets") or []:
    if asset.get("name") == asset_name:
        print(f"EXISTS {rel_id}")
        sys.exit(0)
print(f"OK {rel_id}")
PY
    )"

    STATUS_WORD="${RELEASE_INFO%% *}"
    RELEASE_ID="${RELEASE_INFO#* }"

    if [[ "$STATUS_WORD" == "EXISTS" ]]; then
      echo "[CACHE_PUSH_SKIP] Asset ${ASSET_NAME} already exists on ${RELEASE_REPO}@${RELEASE_TAG}."
      exit 0
    fi

    if [[ "$STATUS_WORD" == "MISSING" ]]; then
      local CREATE_BODY CREATED_JSON
      CREATE_BODY="$("$PY_BIN" -c 'import json,sys; print(json.dumps({"tag_name": sys.argv[1], "name": sys.argv[1], "draft": False, "prerelease": False}))' "$RELEASE_TAG")"
      CREATED_JSON="$(
        printf 'header = "Authorization: Bearer %s"\n' "$TOKEN" \
        | curl -sS --max-time "$CACHE_HTTP_TIMEOUT_S" -K - \
            -X POST \
            -H "Accept: application/vnd.github+json" \
            -H "Content-Type: application/json" \
            -d "$CREATE_BODY" \
            "https://api.github.com/repos/${RELEASE_REPO}/releases" 2>/dev/null || true
      )"
      RELEASE_ID="$(
        "$PY_BIN" - "$CREATED_JSON" <<'PY'
import json, sys
try:
    data = json.loads(sys.argv[1])
    print(data.get("id") or "")
except Exception:
    print("")
PY
      )"
    fi

    if [[ -z "${RELEASE_ID:-}" || "$RELEASE_ID" == "MISSING" ]]; then
      echo "[CACHE_PUSH_WARN] Could not resolve or create Release ${RELEASE_TAG} on ${RELEASE_REPO}; skipping upload." >&2
      exit 0
    fi

    local UPLOAD_URL="https://uploads.github.com/repos/${RELEASE_REPO}/releases/${RELEASE_ID}/assets?name=${ASSET_NAME}"
    if printf 'header = "Authorization: Bearer %s"\n' "$TOKEN" \
       | curl -fsSL --max-time "$CACHE_HTTP_TIMEOUT_S" -K - \
           -X POST \
           -H "Accept: application/vnd.github+json" \
           -H "Content-Type: application/gzip" \
           --data-binary "@${TMP_ARCHIVE}" \
           "$UPLOAD_URL" >/dev/null; then
      echo "[CACHE_PUSH_OK] Uploaded ${ASSET_NAME} (${PACKED}) to ${RELEASE_REPO}@${RELEASE_TAG}."
    else
      echo "[CACHE_PUSH_WARN] Upload failed for ${ASSET_NAME}; continuing without cache upload." >&2
    fi
    exit 0
  fi
}

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  cache_sync_main "$@"
fi
