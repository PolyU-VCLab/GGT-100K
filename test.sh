#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
  cat <<'EOF'
Usage:
  bash test.sh --method <method> [args...]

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

Common args:
  --test-jsonl <path>      Test pairs JSONL (each line: {"gt":"...","lq":"..."}, absolute paths recommended)
  --ckpt <path>            Checkpoint path (FoundIR: .pt, MoCE-IR: .ckpt, BasicSR family: .pth)
  --gpus <ids>             CUDA_VISIBLE_DEVICES (e.g., 0 or 0,1)
  --results-dir <path>     Output directory (meaning varies by method)

Qwen-Image-Edit extra args:
  --base-model <path>      Base model directory for Qwen-Image-Edit-2511 (required for qwen-image-edit)

Flux-ControlNet extra args:
  --flux-pretrained-model <path>   Base FLUX.1-dev directory (auto-detected if omitted)
  --flux-ram-path <path>           RAM checkpoint .pth (auto-detected if omitted; code is bundled under flux-controlnet/ram/)

DA-CLIP UIR extra args (directory-pair input):
  --lq-dir <path>          LQ directory
  --gt-dir <path>          GT directory

MoCE-IR extra args (examples):
  --model MoCE_IR_S
  --benchmarks paired_jsonl

Examples:
  bash test.sh --method swinir --test-jsonl /path/to/test.jsonl --ckpt /path/to/net_g.pth
  bash test.sh --method foundir --test-jsonl /path/to/test.jsonl --ckpt /path/to/model-2000.pt --results-dir ./results_foundir
  bash test.sh --method moce-ir --ckpt /path/to/last.ckpt --model MoCE_IR_S --benchmarks paired_jsonl --meta /path/to/test.jsonl --save_results

EOF
}

METHOD=""
TEST_JSONL=""
CKPT=""
GPUS=""
RESULTS_DIR=""
BASE_MODEL=""
FLUX_PRETRAINED_MODEL=""
FLUX_RAM_PATH=""

# daclip-only
LQ_DIR=""
GT_DIR=""

EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --method) METHOD="${2:-}"; shift 2 ;;
    --test-jsonl) TEST_JSONL="${2:-}"; shift 2 ;;
    --ckpt) CKPT="${2:-}"; shift 2 ;;
    --gpus) GPUS="${2:-}"; shift 2 ;;
    --results-dir) RESULTS_DIR="${2:-}"; shift 2 ;;
    --base-model) BASE_MODEL="${2:-}"; shift 2 ;;
    --flux-pretrained-model|--pretrained-model) FLUX_PRETRAINED_MODEL="${2:-}"; shift 2 ;;
    --flux-ram-path) FLUX_RAM_PATH="${2:-}"; shift 2 ;;
    --lq-dir) LQ_DIR="${2:-}"; shift 2 ;;
    --gt-dir) GT_DIR="${2:-}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

if [[ -z "${METHOD}" ]]; then
  echo "[test.sh] Error: --method is required" >&2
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

ensure_file() {
  local p="$1"
  if [[ -z "${p}" || ! -f "${p}" ]]; then
    echo "[test.sh] Error: file not found: ${p}" >&2
    exit 2
  fi
}

ensure_path_exists() {
  local p="$1"
  if [[ -z "${p}" || ! -e "${p}" ]]; then
    echo "[test.sh] Error: path not found: ${p}" >&2
    exit 2
  fi
}

make_tmp_yml_for_xrestormer_test() {
  local src_yml="$1"
  local jsonl="$2"
  local ckpt="$3"
  local results_dir="$4"
  local out_yml
  out_yml="$(mktemp /tmp/ggt_test_XXXXXX.yml)"
  tmp_cleanup+=("${out_yml}")
  python - "${src_yml}" "${out_yml}" "${jsonl}" "${ckpt}" "${results_dir}" <<'PY'
import re
import sys
from pathlib import Path

src, dst, jsonl_file, ckpt, results_dir = sys.argv[1:6]
txt = Path(src).read_text(encoding="utf-8", errors="ignore")
jsonl_abs = str(Path(jsonl_file).expanduser().resolve())
ckpt_abs = str(Path(ckpt).expanduser().resolve())

txt = re.sub(r'^(\s*jsonl_file:)\s*.*$', r'\1 ' + jsonl_abs, txt, flags=re.MULTILINE)
txt = re.sub(r'^(\s*pretrain_network_g:)\s*.*$', r'\1 ' + ckpt_abs, txt, flags=re.MULTILINE)
if results_dir:
    out_abs = str(Path(results_dir).expanduser().resolve())
    if re.search(r'^(\s*results_root:)\s*.*$', txt, flags=re.MULTILINE):
        txt = re.sub(r'^(\s*results_root:)\s*.*$', r'\1 ' + out_abs, txt, flags=re.MULTILINE)
    elif re.search(r'^(\s*path:\s*\n)', txt, flags=re.MULTILINE):
        txt = re.sub(
            r'^(\s*path:\s*\n)',
            r'\1  results_root: ' + out_abs + '\n',
            txt,
            count=1,
            flags=re.MULTILINE,
        )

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

infer_nproc() {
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

resolve_qwen_pretrained() {
  local repo="$1"
  if [[ -n "${BASE_MODEL}" ]]; then
    echo "$(cd "$(dirname "${BASE_MODEL}")" && pwd)/$(basename "${BASE_MODEL}")"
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
  echo ""
}

case "${METHOD}" in
  xrestormer|nafnet|promptir|mprnet|swinir)
    ensure_file "${TEST_JSONL}"
    ensure_file "${CKPT}"
    case "${METHOD}" in
      xrestormer) CFG_REL="options/test/001_xrestormer_jsonl_restore.yml" ;;
      nafnet)     CFG_REL="options/test/002_nafnet_jsonl_restore.yml" ;;
      promptir)   CFG_REL="options/test/003_promptir_jsonl_restore.yml" ;;
      mprnet)     CFG_REL="options/test/004_mprnet_jsonl_restore.yml" ;;
      swinir)     CFG_REL="options/test/005_swinir_jsonl_restore.yml" ;;
      *) echo "[test.sh] Error: unknown BasicSR method: ${METHOD}" >&2; exit 2 ;;
    esac

    REPO="${ROOT_DIR}/X-Restormer"
    CFG="${REPO}/${CFG_REL}"
    TMP_CFG="$(make_tmp_yml_for_xrestormer_test "${CFG}" "${TEST_JSONL}" "${CKPT}" "${RESULTS_DIR}")"
    cd "${REPO}"
    # BasicSR family unified entry: xrestormer/test.py
    nproc="$(infer_nproc)"
    args=(-opt "${TMP_CFG}" --launcher pytorch)
    if [[ -n "${RESULTS_DIR}" ]]; then
      args+=(--results-dir "${RESULTS_DIR}")
    fi
    torchrun --standalone --nproc_per_node="${nproc}" xrestormer/test.py "${args[@]}" "${EXTRA_ARGS[@]}"
    ;;

  foundir)
    ensure_file "${TEST_JSONL}"
    ensure_file "${CKPT}"
    REPO="${ROOT_DIR}/FoundIR"
    cd "${REPO}"
    args=(--meta "${TEST_JSONL}" --ckpt "${CKPT}")
    if [[ -n "${RESULTS_DIR}" ]]; then
      args+=(--results-dir "${RESULTS_DIR}")
    fi
    nproc="$(infer_nproc)"
    accelerate launch --num_processes "${nproc}" test.py "${args[@]}" "${EXTRA_ARGS[@]}"
    ;;

  moce-ir)
    REPO="${ROOT_DIR}/MoCE-IR"
    cd "${REPO}"
    # MoCE-IR has many CLI args. At minimum, provide --benchmarks and a checkpoint.
    # For JSONL paired testing, recommended:
    #   --benchmarks paired_jsonl --meta <test.jsonl> --de_type paired
    if [[ -n "${CKPT}" ]]; then
      EXTRA_ARGS=(--ckpt "${CKPT}" "${EXTRA_ARGS[@]}")
    fi
    if [[ -n "${RESULTS_DIR}" ]]; then
      EXTRA_ARGS=(--results_dir "${RESULTS_DIR}" "${EXTRA_ARGS[@]}")
    fi
    python src/test.py "${EXTRA_ARGS[@]}"
    ;;

  daclip-uir)
    # This method uses directory-pair input in test.yml. We generate a temp YAML to override dataroot_LQ/GT and ckpt path.
    REPO="${ROOT_DIR}/daclip-uir/universal-image-restoration/config/daclip-sde"
    CFG="${REPO}/options/test.yml"
    if [[ -z "${LQ_DIR}" || -z "${GT_DIR}" ]]; then
      echo "[test.sh] Error: daclip-uir requires --lq-dir and --gt-dir (directory-pair input)." >&2
      exit 2
    fi
    if [[ -n "${CKPT}" ]]; then
      ensure_file "${CKPT}"
    fi
    if [[ ! -d "${LQ_DIR}" || ! -d "${GT_DIR}" ]]; then
      echo "[test.sh] Error: --lq-dir/--gt-dir must be directories." >&2
      exit 2
    fi
    TMP_CFG="$(mktemp /tmp/ggt_daclip_test_XXXXXX.yml)"
    tmp_cleanup+=("${TMP_CFG}")
    python - "${CFG}" "${TMP_CFG}" "${LQ_DIR}" "${GT_DIR}" "${CKPT}" <<'PY'
import re
import sys
from pathlib import Path

src, dst, lq_dir, gt_dir, ckpt = sys.argv[1:6]
txt = Path(src).read_text(encoding="utf-8", errors="ignore")

def set_key(pattern, value, s):
    return re.sub(pattern, value, s, flags=re.MULTILINE)

txt = set_key(r'^(\s*dataroot_GT:)\s*.*$', r'\1 ' + str(Path(gt_dir).expanduser().resolve()), txt)
txt = set_key(r'^(\s*dataroot_LQ:)\s*.*$', r'\1 ' + str(Path(lq_dir).expanduser().resolve()), txt)
if ckpt:
    txt = set_key(r'^(\s*pretrain_model_G:)\s*.*$', r'\1 ' + str(Path(ckpt).expanduser().resolve()), txt)

Path(dst).write_text(txt, encoding="utf-8")
PY
    cd "${REPO}"
    nproc="$(infer_nproc)"
    args=(-opt "${TMP_CFG}" --launcher pytorch)
    if [[ -n "${RESULTS_DIR}" ]]; then
      args+=(--results-dir "${RESULTS_DIR}")
    fi
    torchrun --standalone --nproc_per_node="${nproc}" test.py "${args[@]}" "${EXTRA_ARGS[@]}"
    ;;

  qwen-image-edit)
    ensure_file "${TEST_JSONL}"
    ensure_file "${CKPT}"
    REPO="${ROOT_DIR}/qwen-image-edit"
    BASE_MODEL="$(resolve_qwen_pretrained "${REPO}")"
    if [[ -z "${BASE_MODEL}" ]] || [[ ! -f "${BASE_MODEL}/text_encoder/model-00001-of-00004.safetensors" ]]; then
      echo "[test.sh] Error: Qwen-Image-Edit-2511 weights not found. Pass --base-model or install full weights." >&2
      exit 2
    fi
    echo "[test.sh] qwen base model: ${BASE_MODEL}"
    cd "${REPO}"
    out="${RESULTS_DIR:-${REPO}/test_results}"
    mkdir -p "${out}"
    python inference.py --input_dir "${TEST_JSONL}" --output_dir "${out}" --pretrained_model "${BASE_MODEL}" --lora_model "${CKPT}" "${EXTRA_ARGS[@]}"
    ;;

  flux-controlnet)
    ensure_file "${TEST_JSONL}"
    ensure_path_exists "${CKPT}"
    FLUX_PRETRAINED="$(resolve_flux_pretrained)"
    if [[ ! -f "${FLUX_PRETRAINED}/model_index.json" ]]; then
      echo "[test.sh] Error: FLUX.1-dev not found under: ${FLUX_PRETRAINED}" >&2
      exit 2
    fi
    FLUX_RAM="$(resolve_flux_ram)"
    if [[ -z "${FLUX_RAM}" ]] || [[ ! -f "${FLUX_RAM}" ]]; then
      echo "[test.sh] Error: RAM checkpoint not found; pass --flux-ram-path" >&2
      exit 2
    fi
    REPO="${ROOT_DIR}/flux-controlnet"
    cd "${REPO}"
    echo "[test.sh] flux pretrained: ${FLUX_PRETRAINED}"
    echo "[test.sh] flux ram checkpoint: ${FLUX_RAM}"
    echo "[test.sh] flux ram code: ${REPO}/ram/ (bundled)"
    out="${RESULTS_DIR:-${REPO}/test_results}"
    mkdir -p "${out}"
    nproc="$(infer_nproc)"
    accelerate launch --num_processes "${nproc}" test_controlnet_flux_ir.py \
      --manifest "${TEST_JSONL}" \
      --checkpoint "${CKPT}" \
      --pretrained_model_name_or_path "${FLUX_PRETRAINED}" \
      --ram_path "${FLUX_RAM}" \
      --output_dir "${out}" \
      "${EXTRA_ARGS[@]}"
    ;;

  *)
    echo "[test.sh] Error: unknown --method: ${METHOD}" >&2
    usage
    exit 2
    ;;
esac

