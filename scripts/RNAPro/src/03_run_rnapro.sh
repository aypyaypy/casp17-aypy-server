#!/bin/bash
# RNAPro inference pipeline (uses TBM outputs as templates).
# Updates default paths and adds PYTHONPATH for /040/, based on /037/01/03_run_rnapro.sh.
#
# Prerequisites:
#   - Activate the conda env "casp-aypy" (PyTorch + ninja etc.)
#   - RNAPro itself is bundled under vendor/RNAPro/ (loaded via PYTHONPATH;
#     intentionally not pip installed)
#   - submission_tbm.csv has been generated (Stage 1 of build_pred.py = via extract_c1prime.py)
#
# Processing:
#   1. Convert TBM output (submission_tbm.csv) -> templates.pt
#   2. Greedy-partition test_sequences.csv across N GPUs
#   3. Run rnapro_inference_parallel.sh with RNAPRO_ROOT as CWD
#
# Output: ${DUMP_DIR}/[gpuN/]{target_id}/seed_42/predictions/{target_id}_sample_K_new.cif

set -e

# === Path configuration (overridable via env vars) =============================
EXP_DIR="$(cd "$(dirname "$0")" && pwd)"
# REPO_ROOT = /040/01 (= 3 levels up from scripts/RNAPro/src/)
REPO_ROOT="$(cd "${EXP_DIR}/../../.." && pwd)"

RNAPRO_ROOT="${RNAPRO_ROOT:-${REPO_ROOT}/vendor/RNAPro}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${REPO_ROOT}/checkpoint/RNAPro/rnapro-private-best-500m.ckpt}"
RIBONANZA_PATH="${RIBONANZA_PATH:-${REPO_ROOT}/vendor/ribonanzanet2}"
RNA_MSA_DIR="${RNA_MSA_DIR:-/kaggle/input/stanford-rna-3d-folding-2/MSA}"
DATA_PATH="${DATA_PATH:-/kaggle/input/stanford-rna-3d-folding-2/}"

TBM_CSV="${TBM_CSV:-${EXP_DIR}/submission_tbm.csv}"
SPLIT_DIR="${SPLIT_DIR:-${EXP_DIR}/rnapro_split}"
DUMP_DIR="${DUMP_DIR:-${EXP_DIR}/rnapro_output}"
TEMPLATES_PT="${TEMPLATES_PT:-${EXP_DIR}/templates.pt}"
N_TEMPLATES_INF="${N_TEMPLATES_INF:-5}"
MAX_LEN="${MAX_LEN:-1000}"

# Add RNAPRO_ROOT to PYTHONPATH (required to resolve top-level imports of configs/ + rnapro/)
# Required because we are not running `pip install -e .` (PYTHONPATH-based instead).
export PYTHONPATH="${RNAPRO_ROOT}:${PYTHONPATH:-}"
# ==================================================================================

echo "=========================================="
echo "RNAPro pipeline"
echo "  EXP_DIR         : ${EXP_DIR}"
echo "  RNAPRO_ROOT     : ${RNAPRO_ROOT}"
echo "  CHECKPOINT      : ${CHECKPOINT_PATH}"
echo "  RIBONANZA       : ${RIBONANZA_PATH}"
echo "  RNA_MSA_DIR     : ${RNA_MSA_DIR}"
echo "  TBM_CSV         : ${TBM_CSV}"
echo "  SPLIT_DIR       : ${SPLIT_DIR}"
echo "  DUMP_DIR        : ${DUMP_DIR}"
echo "  TEMPLATES_PT    : ${TEMPLATES_PT}"
echo "  N_TEMPLATES_INF : ${N_TEMPLATES_INF}"
echo "=========================================="

# Prerequisite checks
[ -f "${TBM_CSV}" ] || { echo "ERROR: TBM_CSV not found: ${TBM_CSV}"; exit 1; }
[ -f "${CHECKPOINT_PATH}" ] || { echo "ERROR: checkpoint not found: ${CHECKPOINT_PATH}"; exit 1; }
[ -d "${RIBONANZA_PATH}" ] || { echo "ERROR: ribonanza dir not found: ${RIBONANZA_PATH}"; exit 1; }
[ -d "${RNA_MSA_DIR}" ] || { echo "ERROR: RNA_MSA_DIR not found: ${RNA_MSA_DIR}"; exit 1; }
[ -d "${RNAPRO_ROOT}" ] || { echo "ERROR: RNAPRO_ROOT not found: ${RNAPRO_ROOT}"; exit 1; }
[ -f "${RNAPRO_ROOT}/runner/inference.py" ] || { echo "ERROR: inference.py not found"; exit 1; }
[ -f "${RNAPRO_ROOT}/rnapro_inference_parallel.sh" ] || { echo "ERROR: parallel shell not found"; exit 1; }

# === Step 1: templates.pt conversion ============================================
echo
echo "[1/3] Converting TBM CSV -> templates.pt"
mkdir -p "$(dirname "${TEMPLATES_PT}")"
(
    cd "${RNAPRO_ROOT}"
    python preprocess/convert_templates_to_pt_files.py \
        --input_csv "${TBM_CSV}" \
        --output_name "${TEMPLATES_PT}"
)
ls -la "${TEMPLATES_PT}"

# === Step 2: GPU split ============================================================
echo
echo "[2/3] Splitting test_sequences.csv across GPUs"
DATA_PATH="${DATA_PATH}" SPLIT_DIR="${SPLIT_DIR}" MAX_LEN="${MAX_LEN}" \
    python "${EXP_DIR}/02_split_test_csv.py"

# === Step 3: parallel inference ===================================================
echo
echo "[3/3] Running RNAPro parallel inference"
mkdir -p "${DUMP_DIR}"
(
    cd "${RNAPRO_ROOT}"
    SPLIT_DIR="${SPLIT_DIR}" \
    DUMP_DIR="${DUMP_DIR}" \
    CHECKPOINT_PATH="${CHECKPOINT_PATH}" \
    TEMPLATE_DATA="${TEMPLATES_PT}" \
    RNA_MSA_DIR="${RNA_MSA_DIR}" \
    RIBONANZA_PATH="${RIBONANZA_PATH}" \
    N_TEMPLATES_INF="${N_TEMPLATES_INF}" \
        bash ./rnapro_inference_parallel.sh
)

echo
echo "=========================================="
echo "Done. cif outputs under: ${DUMP_DIR}"
echo "=========================================="
