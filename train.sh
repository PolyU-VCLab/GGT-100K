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
  - qwen-image-edit
  - flux-controlnet

Common args (method-specific args are passed through as-is):
  --train-jsonl <path>     Training pairs JSONL (each line: {"gt":"...","lq":"..."}, absolute paths recommended)
  --val-jsonl <path>       Validation pairs JSONL (optional; defaults to --train-jsonl)
  --gpus <ids>             CUDA_VISIBLE_DEVICES (e.g., 0 or 0,1,2,3)
  --workdir <path>         Work/output directory (may be ignored by some methods)
  --qwen-pretrained-model <path>  Qwen-Image-Edit-2511 base weights (qwen-image-edit only)
  --flux-pretrained-model <path>  FLUX.1-dev base weights (flux-controlnet; auto-detected if omitted)
  --flux-ram-path <path>          RAM tagger weights for flux-controlnet (auto-detected if omitted)

Examples:
  bash train.sh --method swinir --train-jsonl /path/to/train.jsonl
  bash train.sh --method foundir --train-jsonl /path/to/train.jsonl
  bash train.sh --method moce-ir --train-jsonl /path/to/train.jsonl --model MoCE_IR_S --epochs 120

EOF
}

METHOD=""
TRAIN_JSONL=""
VAL_JSONL=""
GPUS=""
WORKDIR=""
FLUX_PRETRAINED_MODEL=""
FLUX_RAM_PATH=""
QWEN_PRETRAINED_MODEL=""

# extra passthrough args (method-specific)
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --method) METHOD="${2:-}"; shift 2 ;;
    --train-jsonl) TRAIN_JSONL="${2:-}"; shift 2 ;;
    --val-jsonl) VAL_JSONL="${2:-}"; shift 2 ;;
    --gpus) GPUS="${2:-}"; shift 2 ;;
    --workdir) WORKDIR="${2:-}"; shift 2 ;;
    --flux-pretrained-model|--pretrained-model) FLUX_PRETRAINED_MODEL="${2:-}"; shift 2 ;;
    --flux-ram-path) FLUX_RAM_PATH="${2:-}"; shift 2 ;;
    --qwen-pretrained-model) QWEN_PRETRAINED_MODEL="${2:-}"; shift 2 ;;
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
  qwenir) METHOD="qwen-image-edit" ;;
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
txt = repl_first(r'^(\s*jsonl_file:)\s*.*$', r'\1 ' + str(Path(train_jsonl).expanduser().resolve()), txt)
txt = repl_first(r'^(\s*jsonl_path:)\s*.*$', r'\1 ' + str(Path(train_jsonl).expanduser().resolve()), txt)

# Try to overwrite the validation JSONL (2nd occurrence of jsonl_*)
def repl_second_jsonl(key, s, new_val):
    matches = list(re.finditer(r'^(\s*' + re.escape(key) + r':)\s*.*$', s, flags=re.MULTILINE))
    if len(matches) < 2:
        return s
    m = matches[1]
    return s[:m.start()] + re.sub(r'^(\s*' + re.escape(key) + r':)\s*.*$', r'\1 ' + new_val, s[m.start():], count=1, flags=re.MULTILINE)

val_abs = str(Path(val_jsonl).expanduser().resolve()) if val_jsonl else None
if val_abs:
    txt = repl_second_jsonl("jsonl_file", txt, val_abs)
    txt = repl_second_jsonl("jsonl_path", txt, val_abs)

Path(dst).write_text(txt, encoding="utf-8")
PY
  echo "${out_yml}"
}

resolve_flux_pretrained() {
  if [[ -n "${FLUX_PRETRAINED_MODEL}" ]]; then
    echo "$(cd "$(dirname "${FLUX_PRETRAINED_MODEL}")" && pwd)/$(basename "${FLUX_PRETRAINED_MODEL}")"
    return 0
  fi
  local cand
  for cand in \
    "/home/notebook/data/group/zzq/LowLevelLLM/models/diffusion_models/FLUX.1-dev" \
    "${ROOT_DIR}/../Edit_model/FLUX.2-dev"
  do
    if [[ -f "${cand}/model_index.json" ]] && [[ -d "${cand}/transformer" ]]; then
      echo "$(cd "$(dirname "${cand}")" && pwd)/$(basename "${cand}")"
      return 0
    fi
  done
  echo "/home/notebook/data/group/zzq/LowLevelLLM/models/diffusion_models/FLUX.1-dev"
}

resolve_flux_ram() {
  if [[ -n "${FLUX_RAM_PATH}" ]]; then
    echo "$(cd "$(dirname "${FLUX_RAM_PATH}")" && pwd)/$(basename "${FLUX_RAM_PATH}")"
    return 0
  fi
  local cand="/home/notebook/data/group/wry/diffusers_srdpo/preset/models/ram_swin_large_14m.pth"
  if [[ -f "${cand}" ]]; then
    echo "${cand}"
    return 0
  fi
  echo ""
}

resolve_qwen_pretrained() {
  local repo="$1"
  if [[ -n "${QWEN_PRETRAINED_MODEL}" ]]; then
    echo "$(cd "$(dirname "${QWEN_PRETRAINED_MODEL}")" && pwd)/$(basename "${QWEN_PRETRAINED_MODEL}")"
    return 0
  fi
  local cand
  for cand in \
    "${repo}/Qwen-Image-Edit-2511" \
    "${ROOT_DIR}/../Edit_model/Qwen/Qwen-Image-Edit-2511"
  do
    if [[ -f "${cand}/text_encoder/model-00001-of-00004.safetensors" ]]; then
      echo "$(cd "$(dirname "${cand}")" && pwd)/$(basename "${cand}")"
      return 0
    fi
  done
  echo "${repo}/Qwen-Image-Edit-2511"
}

make_tmp_qwen_yml() {
  local src_yml="$1"
  local train_jsonl="$2"
  local out_dir="$3"
  local pretrained_dir="$4"
  local out_yml
  out_yml="$(mktemp /tmp/ggt_qwen_train_XXXXXX.yml)"
  tmp_cleanup+=("${out_yml}")
  python - "${src_yml}" "${out_yml}" "${train_jsonl}" "${out_dir}" "${pretrained_dir}" <<'PY'
import re
import sys
from pathlib import Path

src, dst, train_jsonl, out_dir, pretrained_dir = sys.argv[1:6]
txt = Path(src).read_text(encoding="utf-8", errors="ignore")
train_abs = str(Path(train_jsonl).expanduser().resolve())
out_abs = str(Path(out_dir).expanduser().resolve())
pretrained_abs = str(Path(pretrained_dir).expanduser().resolve())

txt = re.sub(r'^(\s*data_jsonl:)\s*.*$', r'\1 ' + train_abs, txt, flags=re.MULTILINE)
txt = re.sub(r'^(\s*output_dir:)\s*.*$', r'\1 ' + out_abs, txt, flags=re.MULTILINE)
txt = re.sub(r'^(\s*pretrained_model_path:)\s*.*$', r'\1 ' + pretrained_abs, txt, flags=re.MULTILINE)

Path(dst).write_text(txt, encoding="utf-8")
PY
  echo "${out_yml}"
}

infer_nproc() {
  # Prefer CUDA_VISIBLE_DEVICES (train.sh --gpus), fallback to torch.cuda.device_count().
  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    python - <<'PY'
import os
s = os.environ.get("CUDA_VISIBLE_DEVICES","").strip()
parts = [p for p in s.split(",") if p.strip()!=""] if s else []
print(max(1, len(parts)))
PY
    return
  fi
  python - <<'PY'
try:
    import torch
    n = int(torch.cuda.device_count())
    print(max(1, n))
except Exception:
    print(1)
PY
}

has_arg() {
  local key="$1"; shift || true
  for a in "$@"; do
    if [[ "$a" == "$key" ]]; then
      return 0
    fi
  done
  return 1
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
      xrestormer) CFG_REL="options/train/001_xrestormer_jsonl_restore.yml" ;;
      nafnet)     CFG_REL="options/train/002_nafnet_jsonl_restore.yml" ;;
      promptir)   CFG_REL="options/train/003_promptir_jsonl_restore.yml" ;;
      mprnet)     CFG_REL="options/train/004_mprnet_jsonl_restore.yml" ;;
      swinir)     CFG_REL="options/train/005_swinir_jsonl_restore.yml" ;;
      *) echo "[train.sh] Error: unknown BasicSR method: ${METHOD}" >&2; exit 2 ;;
    esac

    REPO="${ROOT_DIR}/X-Restormer"
    CFG="${REPO}/${CFG_REL}"
    TMP_CFG="$(make_tmp_yml "${CFG}" "${TRAIN_JSONL}" "${VAL_JSONL}")"
    cd "${REPO}"
    nproc="$(infer_nproc)"
    torchrun --standalone --nproc_per_node="${nproc}" xrestormer/train.py -opt "${TMP_CFG}" --launcher pytorch "${EXTRA_ARGS[@]}"
    ;;

  foundir)
    ensure_jsonl "${TRAIN_JSONL}"
    REPO="${ROOT_DIR}/FoundIR"
    cd "${REPO}"
    # FoundIR uses accelerate.Accelerator internally (multi-GPU via accelerate launch).
    nproc="$(infer_nproc)"
    accelerate launch --num_processes "${nproc}" train/train.py --meta "${TRAIN_JSONL}" "${EXTRA_ARGS[@]}"
    ;;

  moce-ir)
    ensure_jsonl "${TRAIN_JSONL}"
    REPO="${ROOT_DIR}/MoCE-IR"
    cd "${REPO}"
    # Recommended paired training: --trainset paired_meta --meta <train.jsonl>
    # Add extra args as needed, e.g. --model MoCE_IR_S --epochs 120 --num_gpus 1
    nproc="$(infer_nproc)"
    args=(--trainset paired_meta --meta "${TRAIN_JSONL}")
    if ! has_arg --num_gpus "${EXTRA_ARGS[@]}"; then
      args+=(--num_gpus "${nproc}")
    fi
    python train/train.py "${args[@]}" "${EXTRA_ARGS[@]}"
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
    nproc="$(infer_nproc)"
    torchrun --standalone --nproc_per_node="${nproc}" train.py -opt "${TMP_CFG}" --launcher pytorch "${EXTRA_ARGS[@]}"
    ;;

  qwen-image-edit)
    ensure_jsonl "${TRAIN_JSONL}"
    REPO="${ROOT_DIR}/qwen-image-edit"
    CFG="${REPO}/train_lora_qwen2511_restoration.yml"
    if [[ ! -f "${CFG}" ]]; then
      echo "[train.sh] Error: missing config template: ${CFG}" >&2
      exit 2
    fi
    QWEN_PRETRAINED="$(resolve_qwen_pretrained "${REPO}")"
    if [[ ! -f "${QWEN_PRETRAINED}/text_encoder/model-00001-of-00004.safetensors" ]]; then
      echo "[train.sh] Error: Qwen-Image-Edit-2511 weights not found under: ${QWEN_PRETRAINED}" >&2
      echo "[train.sh] Use --qwen-pretrained-model /path/to/Qwen-Image-Edit-2511" >&2
      exit 2
    fi
    out_dir="${WORKDIR:-${REPO}/outputs}"
    mkdir -p "${out_dir}"
    TMP_CFG="$(make_tmp_qwen_yml "${CFG}" "${TRAIN_JSONL}" "${out_dir}" "${QWEN_PRETRAINED}")"
    nproc="$(infer_nproc)"
    cd "${REPO}"
    echo "[train.sh] qwen pretrained: ${QWEN_PRETRAINED}"
    torchrun --standalone --nproc_per_node="${nproc}" train_lora_qwen2511_restoration_multigpu.py --config "${TMP_CFG}" "${EXTRA_ARGS[@]}"
    ;;

  flux-controlnet)
    ensure_jsonl "${TRAIN_JSONL}"
    FLUX_PRETRAINED="$(resolve_flux_pretrained)"
    if [[ ! -f "${FLUX_PRETRAINED}/model_index.json" ]]; then
      echo "[train.sh] Error: FLUX.1-dev not found under: ${FLUX_PRETRAINED}" >&2
      echo "[train.sh] Same path as wry train_controlnet_flux_ir.py:" >&2
      echo "  /home/notebook/data/group/zzq/LowLevelLLM/models/diffusion_models/FLUX.1-dev" >&2
      echo "[train.sh] Or pass: --flux-pretrained-model /path/to/FLUX.1-dev" >&2
      exit 2
    fi
    FLUX_RAM="$(resolve_flux_ram)"
    if [[ -z "${FLUX_RAM}" ]] || [[ ! -f "${FLUX_RAM}" ]]; then
      echo "[train.sh] Error: RAM weights not found (flux-controlnet needs --ram_path)." >&2
      echo "[train.sh] Default: /home/notebook/data/group/wry/diffusers_srdpo/preset/models/ram_swin_large_14m.pth" >&2
      echo "[train.sh] Or pass: --flux-ram-path /path/to/ram_swin_large_14m.pth" >&2
      exit 2
    fi
    if [[ -n "${VAL_JSONL}" ]]; then
      ensure_jsonl "${VAL_JSONL}"
    fi
    REPO="${ROOT_DIR}/flux-controlnet"
    cd "${REPO}"
    echo "[train.sh] flux pretrained: ${FLUX_PRETRAINED}"
    echo "[train.sh] flux ram checkpoint: ${FLUX_RAM}"
    echo "[train.sh] flux ram code: ${REPO}/ram/ (bundled)"
    args=(
      --pretrained_model_name_or_path "${FLUX_PRETRAINED}"
      --train_data "${TRAIN_JSONL}"
      --output_dir "${WORKDIR:-${REPO}/outputs}"
      --ram_path "${FLUX_RAM}"
      --no_save_validation_images
      --mixed_precision bf16
      --resolution 512
      --num_double_layers 4
      --num_single_layers 0
      --dataloader_num_workers 4
      --train_batch_size 2
      --gradient_accumulation_steps 1
      --learning_rate 5e-5
      --lr_scheduler constant
      --lr_warmup_steps 500
      --use_8bit_adam
      --max_train_steps 200001
      --checkpointing_steps 10000
      --validation_steps 10000
      --seed 42
    )
    # EXTRA_ARGS after this line can override any default above.
    if [[ -n "${VAL_JSONL}" ]]; then
      args+=(--validation_jsonl "${VAL_JSONL}")
    else
      args+=(--validation_jsonl "")
    fi
    nproc="$(infer_nproc)"
    echo "[train.sh] flux launch: ${nproc} GPU(s), mixed_precision=bf16"
    accelerate launch --num_processes "${nproc}" --mixed_precision bf16 \
      train_controlnet_flux_ir.py "${args[@]}" "${EXTRA_ARGS[@]}"
    ;;

  *)
    echo "[train.sh] Error: unknown --method: ${METHOD}" >&2
    usage
    exit 2
    ;;
esac

