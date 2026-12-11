#!/usr/bin/env bash
# ==============================================================================
# One-click GPU experiment launcher for strictly-causal CM-TFG & KT baselines.
#
# Covers:
#   1. check     : Verify CUDA/PyTorch, dataset integrity, and 10 causal unit tests
#   2. main      : 5-seed main comparison (DDKC-Base, CM-TFG-NoAttnDecay, CM-TFG)
#   3. ablation  : 3-seed Table 4 full ablation (all 8 CM-TFG variants)
#   4. baselines : 5-seed aligned KT baselines (DKT, DKT-F, DKVMN, SAKT, AKT, FoLiBiKT)
#   5. interpret : Quantitative interpretability correlation check on trained CM-TFG
#
# Usage examples:
#   bash run_gpu_full.sh --dry-run
#   bash run_gpu_full.sh --stage all
#   bash run_gpu_full.sh --stage main --datasets "algebra05 assistments17 nips34"
#   bash run_gpu_full.sh --stage baselines --datasets "algebra05" --seeds_main "0,1,2,3,4"
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
DATASETS="algebra05 assistments17 nips34"
STAGE="all"
SEEDS_MAIN="0,1,2,3,4"
SEEDS_ABLATION="0,1,2"
BASELINE_MODELS="dkt,dkt_f,dkvmn,sakt,akt,folibikt"
DEVICE="auto"
OUT_ROOT="runs_causal/gpu_full"
SAVE_ROOT="save_causal_cm_tfg_full"
SKIP_EXISTING=1
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --datasets)        DATASETS="$2"; shift 2 ;;
    --stage)           STAGE="$2"; shift 2 ;;
    --seeds_main)      SEEDS_MAIN="$2"; shift 2 ;;
    --seeds_ablation)  SEEDS_ABLATION="$2"; shift 2 ;;
    --models)          BASELINE_MODELS="$2"; shift 2 ;;
    --device)          DEVICE="$2"; shift 2 ;;
    --out_root)        OUT_ROOT="$2"; shift 2 ;;
    --save_root)       SAVE_ROOT="$2"; shift 2 ;;
    --python)          PYTHON_BIN="$2"; shift 2 ;;
    --no-resume)       SKIP_EXISTING=0; shift ;;
    --dry-run)         DRY_RUN=1; shift ;;
    -h|--help)
      sed -n '2,20p' "$0"
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

LOG_DIR="${OUT_ROOT}/logs"
mkdir -p "${OUT_ROOT}/main" "${OUT_ROOT}/ablation" "${OUT_ROOT}/baselines" "${LOG_DIR}"

run_cmd() {
  local log_file="$1"
  shift
  echo "[$(date '+%F %T')] CMD: $*"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "  (dry-run skipped; log -> ${log_file})"
    return 0
  fi
  "$@" 2>&1 | tee "$log_file"
}

stage_check() {
  echo "================ [Stage 1/5: Environment & Causality Check] ================"
  "$PYTHON_BIN" -c '
import os, torch
print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available(),
      "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None")
'
  for ds in $DATASETS; do
    for f in preprocessed_data.csv preprocessed_data_train.csv preprocessed_data_test.csv; do
      if [[ ! -f "data/${ds}/${f}" ]]; then
        echo "[ERROR] Missing data/${ds}/${f}" >&2
        exit 1
      fi
    done
    echo "[OK] Dataset ready: data/${ds}"
  done
  "$PYTHON_BIN" -m unittest discover -s tests -p "test_*.py" -v
}

RESUME_FLAG=()
if [[ "$SKIP_EXISTING" -eq 1 ]]; then
  RESUME_FLAG=(--skip_existing)
fi

stage_main() {
  echo "================ [Stage 2/5: 5-Seed Main Comparison (CM-TFG)] ================"
  for ds in $DATASETS; do
    run_cmd "${LOG_DIR}/main_${ds}.log" \
      "$PYTHON_BIN" -u run_causal_experiments.py \
        --dataset "$ds" \
        --mode 5seed \
        --seeds "$SEEDS_MAIN" \
        --device "$DEVICE" \
        --save_root "${SAVE_ROOT}" \
        --out_dir "${OUT_ROOT}/main" \
        "${RESUME_FLAG[@]}"
  done
}

stage_ablation() {
  echo "================ [Stage 3/5: Table 4 Full 8-Variant Ablation] ================"
  for ds in $DATASETS; do
    run_cmd "${LOG_DIR}/ablation_${ds}.log" \
      "$PYTHON_BIN" -u run_causal_experiments.py \
        --dataset "$ds" \
        --mode ablation \
        --seeds "$SEEDS_ABLATION" \
        --device "$DEVICE" \
        --save_root "${SAVE_ROOT}_ablation" \
        --out_dir "${OUT_ROOT}/ablation" \
        "${RESUME_FLAG[@]}"
  done
}

stage_baselines() {
  echo "================ [Stage 4/5: Strictly-Causal KT Baselines] ================"
  for ds in $DATASETS; do
    run_cmd "${LOG_DIR}/baselines_${ds}.log" \
      "$PYTHON_BIN" -u run_baselines.py \
        --dataset "$ds" \
        --models "$BASELINE_MODELS" \
        --seeds "$SEEDS_MAIN" \
        --device "$DEVICE" \
        --out_dir "${OUT_ROOT}/baselines" \
        "${RESUME_FLAG[@]}"
  done
}

stage_interpret() {
  echo "================ [Stage 5/5: CM-TFG Interpretability Analysis] ================"
  IFS=',' read -r -a seed_arr <<< "$SEEDS_MAIN"
  for ds in $DATASETS; do
    for s in "${seed_arr[@]}"; do
      s_trim="$(echo "$s" | xargs)"
      ckpt_dir="${SAVE_ROOT}/${ds}_CM-TFG_s${s_trim}"
      if [[ "$DRY_RUN" -eq 1 || -f "${ckpt_dir}/model.pt" ]]; then
        run_cmd "${LOG_DIR}/interpret_${ds}_s${s_trim}.log" \
          "$PYTHON_BIN" -u analyze_cm_tfg_interpretability.py \
            --savedir "$ckpt_dir" \
            --split test
      else
        echo "[SKIP] Checkpoint not found: ${ckpt_dir}/model.pt"
      fi
    done
  done
}

case "$STAGE" in
  all)
    stage_check
    stage_main
    stage_ablation
    stage_baselines
    stage_interpret
    ;;
  check)     stage_check ;;
  main)      stage_main ;;
  ablation)  stage_ablation ;;
  baselines) stage_baselines ;;
  interpret) stage_interpret ;;
  *)
    echo "[ERROR] Unknown --stage: $STAGE (expected: all|check|main|ablation|baselines|interpret)" >&2
    exit 1
    ;;
esac

echo "[$(date '+%F %T')] Done (stage=${STAGE}, out_root=${OUT_ROOT})."
