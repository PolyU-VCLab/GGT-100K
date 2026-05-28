#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
  cat <<'EOF'
Usage:
  bash train.sh --method <method> [args...]

Supported methods:
  - daclip-uir
  - foundir
  - moce-ir
  - xrestormer
  - nafnet
  - promptir
  - mprnet
  - swinir

Common args (method-specific args are passed through as-is):
  --train-jsonl <path>     Training pairs JSONL (each line: {"gt":"...","lq":"..."}, absolute paths recommended)
  --val-jsonl <path>       Validation pairs JSONL (optional; defaults to --train-jsonl)
  --gpus <ids>             CUDA_VISIBLE_DEVICES (e.g., 0 or 0,1,2,3)
  --workdir <path>         Work/output directory (may be ignored by some methods)

Examples:
  bash train.sh --method swinir --train-jsonl /path/to/train.jsonl --gpus 0
  bash train.sh --method foundir --train-jsonl /path/to/train.jsonl --gpus 0
  bash train.sh --method moce-ir --train-jsonl /path/to/train.jsonl --gpus 0 --model MoCE_IR_S --epochs 120

EOF
}

METHOD=""
TRAIN_JSONL=""
VAL_JSONL=""
GPUS=""
WORKDIR=""

# extra passthrough args (method-specific)
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --method) METHOD="${2:-}"; shift 2 ;;
    --train-jsonl) TRAIN_JSONL="${2:-}"; shift 2 ;;
    --val-jsonl) VAL_JSONL="${2:-}"; shift 2 ;;
    --gpus) GPUS="${2:-}"; shift 2 ;;
    --workdir) WORKDIR="${2:-}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

if [[ -z "${METHOD}" ]]; then
  echo "[train.sh] Error: --method is required" >&2
  usage
  exit 2
fi

case "${METHOD}" in
  # backward-compatible aliases
  xrestormer:xrestormer) METHOD="xrestormer" ;;
  xrestormer:nafnet) METHOD="nafnet" ;;
  xrestormer:promptir) METHOD="promptir" ;;
  xrestormer:mprnet) METHOD="mprnet" ;;
  xrestormer:swinir) METHOD="swinir" ;;
esac

if [[ -n "${GPUS}" ]]; then
  export CUDA_VISIBLE_DEVICES="${GPUS}"
fi

tmp_cleanup=()
cleanup() {
  for f in "${tmp_cleanup[@]:-}"; do
    rm -f "${f}" 2>/dev/null || true
  done
}
trap cleanup EXIT

ensure_jsonl() {
  local p="$1"
  if [[ -z "${p}" ]]; then
    echo "[train.sh] Error: --train-jsonl is required" >&2
    exit 2
  fi
  if [[ ! -f "${p}" ]]; then
    echo "[train.sh] Error: file not found: ${p}" >&2
    exit 2
  fi
}

make_tmp_yml() {
  local src_yml="$1"
  local train_jsonl="$2"
  local val_jsonl="$3"
  local out_yml
  out_yml="$(mktemp /tmp/ggt_train_XXXXXX.yml)"
  tmp_cleanup+=("${out_yml}")
  python - "${src_yml}" "${out_yml}" "${train_jsonl}" "${val_jsonl}" <<'PY'
import re
import sys
from pathlib import Path

src, dst, train_jsonl, val_jsonl = sys.argv[1:5]
txt = Path(src).read_text(encoding="utf-8", errors="ignore")

def repl_first(pattern, repl, s):
    m = re.search(pattern, s, flags=re.MULTILINE)
    if not m:
        return s
    return s[:m.start()] + re.sub(pattern, repl, s[m.start():], count=1, flags=re.MULTILINE)

# Common keys: jsonl_file / jsonl_path
txt = repl_first(r'^(\\s*jsonl_file:)\\s*.*$', r'\\1 ' + str(Path(train_jsonl).expanduser().resolve()), txt)
txt = repl_first(r'^(\\s*jsonl_path:)\\s*.*$', r'\\1 ' + str(Path(train_jsonl).expanduser().resolve()), txt)

# Try to overwrite the validation JSONL (2nd occurrence of jsonl_*)
def repl_second_jsonl(key, s, new_val):
    matches = list(re.finditer(r'^(\\s*' + re.escape(key) + r':)\\s*.*$', s, flags=re.MULTILINE))
    if len(matches) < 2:
        return s
    m = matches[1]
    return s[:m.start()] + re.sub(r'^(\\s*' + re.escape(key) + r':)\\s*.*$', r'\\1 ' + new_val, s[m.start():], count=1, flags=re.MULTILINE)

val_abs = str(Path(val_jsonl).expanduser().resolve()) if val_jsonl else None
if val_abs:
    txt = repl_second_jsonl("jsonl_file", txt, val_abs)
    txt = repl_second_jsonl("jsonl_path", txt, val_abs)

Path(dst).write_text(txt, encoding="utf-8")
PY
  echo "${out_yml}"
}

case "${METHOD}" in
  xrestormer|nafnet|promptir|mprnet|swinir)
    ensure_jsonl "${TRAIN_JSONL}"
    if [[ -z "${VAL_JSONL}" ]]; then
      VAL_JSONL="${TRAIN_JSONL}"
    else
      ensure_jsonl "${VAL_JSONL}"
    fi
    case "${METHOD}" in
      xrestormer) CFG_REL="options/train/006_xrestormer_jsonl_restore.yml" ;;
      nafnet)     CFG_REL="options/train/007_nafnet_jsonl_restore.yml" ;;
      promptir)   CFG_REL="options/train/008_promptir_jsonl_restore.yml" ;;
      swinir)     CFG_REL="options/train/009_swinir_jsonl_restore.yml" ;;
      mprnet)     CFG_REL="options/train/A11_MPRNet_SR_bs16p192.yml" ;;
      *) echo "[train.sh] Error: unknown BasicSR method: ${METHOD}" >&2; exit 2 ;;
    esac

    REPO="${ROOT_DIR}/X-Restormer"
    CFG="${REPO}/${CFG_REL}"
    TMP_CFG="$(make_tmp_yml "${CFG}" "${TRAIN_JSONL}" "${VAL_JSONL}")"
    cd "${REPO}"
    python xrestormer/train.py -opt "${TMP_CFG}" --launcher none "${EXTRA_ARGS[@]}"
    ;;

  foundir)
    ensure_jsonl "${TRAIN_JSONL}"
    REPO="${ROOT_DIR}/FoundIR"
    cd "${REPO}"
    # FoundIR/train/train.py supports --meta as JSONL
    python train/train.py --meta "${TRAIN_JSONL}" "${EXTRA_ARGS[@]}"
    ;;

  moce-ir)
    ensure_jsonl "${TRAIN_JSONL}"
    REPO="${ROOT_DIR}/MoCE-IR"
    cd "${REPO}"
    # Recommended paired training: --trainset paired_meta --meta <train.jsonl>
    # Add extra args as needed, e.g. --model MoCE_IR_S --epochs 120 --num_gpus 1
    python train/train.py --trainset paired_meta --meta "${TRAIN_JSONL}" "${EXTRA_ARGS[@]}"
    ;;

  daclip-uir)
    ensure_jsonl "${TRAIN_JSONL}"
    if [[ -z "${VAL_JSONL}" ]]; then
      VAL_JSONL="${TRAIN_JSONL}"
    else
      ensure_jsonl "${VAL_JSONL}"
    fi
    REPO="${ROOT_DIR}/daclip-uir/universal-image-restoration/config/daclip-sde"
    CFG="${REPO}/options/train.yml"
    TMP_CFG="$(make_tmp_yml "${CFG}" "${TRAIN_JSONL}" "${VAL_JSONL}")"
    cd "${REPO}"
    python train.py -opt "${TMP_CFG}" "${EXTRA_ARGS[@]}"
    ;;

  *)
    echo "[train.sh] Error: unknown --method: ${METHOD}" >&2
    usage
    exit 2
    ;;
esac

