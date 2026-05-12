#!/bin/bash
# BPP-Protenix inference (per-GPU, per-target onebyone, fault-tolerant)
#
# Pre-requisites:
#   - bash prepare_input.py (gpu{N}_targets.txt produced)
#   - python prepare_bpp.py (bpp_pt/, bpp_targets.csv, bpp_gpu{N}_targets.txt produced)
#   - conda env "casp-aypy" activated
#
# Usage:
#   bash run_bpp.sh                              # default settings (METHOD=A)
#   METHOD=L bash run_bpp.sh                     # Linear raw only (no binning, no Pairformer)
#   METHOD=A bash run_bpp.sh                     # Linear + Binning (bins=20, blocks=0)
#   METHOD=C bash run_bpp.sh                     # Linear + Binning + Pairformer (bins=20, blocks=2)
#   N_SAMPLE=5 SEEDS=101 bash run_bpp.sh
#
# Output:
#   ${OUTPUT_DIR}/${target_id}/seed_${seed}/predictions/${target_id}_sample_${rank}.cif

set -uo pipefail

THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$THIS_DIR/../../.." && pwd)"

# ===== METHOD setting (architecture for BPP feature injection) =====
# 4959_ema_0.995.pt was trained with METHOD=L, so default L (compatible with kaggle final notebook)
METHOD=${METHOD:-L}
case "${METHOD}" in
  L) bpp_n_bins=0;  bpp_n_blocks=0 ;;
  A) bpp_n_bins=20; bpp_n_blocks=0 ;;
  C) bpp_n_bins=20; bpp_n_blocks=2 ;;
  X) bpp_n_bins=0;  bpp_n_blocks=2 ;;
  *) echo "ERROR: METHOD must be L, A, C, or X (got: ${METHOD})"; exit 1 ;;
esac

# ===== Settings =====
INPUT_DIR="${INPUT_DIR:-protenix_work/inputs}"
OUTPUT_DIR="${OUTPUT_DIR:-protenix_work/output.bpp}"
BPP_DIR="${BPP_DIR:-protenix_work/bpp_pt}"
MODEL_NAME="${MODEL_NAME:-protenix_base_20250630_v1.0.0}"
SEEDS="${SEEDS:-101}"
N_SAMPLE="${N_SAMPLE:-5}"
USE_BPP="${USE_BPP:-true}"
USE_RNA_MSA="${USE_RNA_MSA:-true}"
USE_DEFAULT_PARAMS="${USE_DEFAULT_PARAMS:-true}"
NO_MSA_SUBSAMPLING="${NO_MSA_SUBSAMPLING:-true}"  # /039/ wrapper also true

# ckpt uses the user's custom layout
LOAD_CHECKPOINT_PATH="${LOAD_CHECKPOINT_PATH:-${REPO_ROOT}/checkpoint/protenix-bpp/4959_ema_0.995.pt}"

if [ ! -f "$LOAD_CHECKPOINT_PATH" ]; then
    echo "ERROR: BPP ckpt not found: $LOAD_CHECKPOINT_PATH"
    exit 1
fi

if command -v nvidia-smi &> /dev/null; then
    N_GPU=$(nvidia-smi --list-gpus | wc -l)
else
    N_GPU=1
fi

WRAPPER="$THIS_DIR/protenix_bpp.py"

echo "=========================================="
echo "BPP-Protenix Inference"
echo "METHOD: ${METHOD} (bpp_n_bins=${bpp_n_bins}, bpp_n_blocks=${bpp_n_blocks})"
echo "Model:  ${MODEL_NAME}"
echo "Ckpt:   ${LOAD_CHECKPOINT_PATH}"
echo "Seeds:  ${SEEDS}, N_sample: ${N_SAMPLE}"
echo "Input dir:  ${INPUT_DIR}"
echo "Output dir: ${OUTPUT_DIR}"
echo "BPP dir:    ${BPP_DIR}"
echo "USE_BPP=${USE_BPP}, NO_MSA_SUBSAMPLING=${NO_MSA_SUBSAMPLING}"
echo "Wrapper:    ${WRAPPER}"
echo "Detected GPUs: ${N_GPU}"
echo "=========================================="

mkdir -p "${OUTPUT_DIR}"

for GPU_ID in $(seq 0 $((N_GPU - 1))); do
(
    export CUDA_VISIBLE_DEVICES=$GPU_ID
    TARGET_LIST="${INPUT_DIR}/bpp_gpu${GPU_ID}_targets.txt"

    if [ ! -f "$TARGET_LIST" ]; then
        echo "[GPU ${GPU_ID}] Target list not found: ${TARGET_LIST}"
        exit 0
    fi

    N_TARGETS=$(wc -l < "$TARGET_LIST")
    if [ "$N_TARGETS" -eq 0 ]; then
        echo "[GPU ${GPU_ID}] No BPP targets assigned"
        exit 0
    fi
    echo "[GPU ${GPU_ID}] Processing ${N_TARGETS} BPP targets from ${TARGET_LIST}"

    DONE=0
    FAILED=0
    BPP_FOUND_COUNT=0
    BPP_MISSING_COUNT=0
    while IFS= read -r TARGET_ID || [ -n "$TARGET_ID" ]; do
        [ -z "$TARGET_ID" ] && continue

        JSON_PATH="${INPUT_DIR}/${TARGET_ID}.json"
        if [ ! -f "$JSON_PATH" ]; then
            echo "[GPU ${GPU_ID}] WARNING: JSON not found: ${JSON_PATH} - skipping"
            FAILED=$((FAILED + 1))
            continue
        fi

        # BPP .pt file existence check (warn only; BPP-Protenix runs even if missing)
        BPP_STATUS="no_bpp"
        if [ "${USE_BPP}" = "true" ] && [ -n "${BPP_DIR}" ]; then
            PDB_ID=$(echo "${TARGET_ID}" | cut -d'_' -f1 | tr '[:lower:]' '[:upper:]')
            BPP_MATCHES=$(ls "${BPP_DIR}/${PDB_ID}_"*.pt 2>/dev/null | wc -l)
            if [ "$BPP_MATCHES" -gt 0 ]; then
                BPP_STATUS="bpp_found(${BPP_MATCHES})"
                BPP_FOUND_COUNT=$((BPP_FOUND_COUNT + 1))
            else
                BPP_STATUS="bpp_NOT_FOUND"
                BPP_MISSING_COUNT=$((BPP_MISSING_COUNT + 1))
            fi
        fi

        echo "[GPU ${GPU_ID}] Starting (bpp): ${TARGET_ID} [${BPP_STATUS}]"
        START_TIME=$(date +%s)

        python "$WRAPPER" pred \
            -i "$JSON_PATH" \
            -o "$OUTPUT_DIR" \
            -n "$MODEL_NAME" \
            -s "$SEEDS" \
            -e "$N_SAMPLE" \
            --use_rna_msa "$USE_RNA_MSA" \
            --use_default_params "$USE_DEFAULT_PARAMS" \
            --use_bpp "$USE_BPP" \
            --bpp_dir "$BPP_DIR" \
            --bpp_n_bins "$bpp_n_bins" \
            --bpp_n_blocks "$bpp_n_blocks" \
            --no_msa_subsampling "$NO_MSA_SUBSAMPLING" \
            --load_checkpoint_path "$LOAD_CHECKPOINT_PATH" \
            2>&1 || {
                echo "[GPU ${GPU_ID}] FAILED: ${TARGET_ID}"
                FAILED=$((FAILED + 1))
                continue
            }

        END_TIME=$(date +%s)
        ELAPSED=$((END_TIME - START_TIME))
        DONE=$((DONE + 1))
        echo "[GPU ${GPU_ID}] Completed: ${TARGET_ID} (${ELAPSED}s) [${DONE}/${N_TARGETS}]"
    done < "$TARGET_LIST"

    echo "[GPU ${GPU_ID}] Finished: ${DONE} succeeded, ${FAILED} failed out of ${N_TARGETS}"
    if [ "${USE_BPP}" = "true" ]; then
        echo "[GPU ${GPU_ID}] BPP summary: found=${BPP_FOUND_COUNT}, missing=${BPP_MISSING_COUNT}"
    fi
) &
done

wait

echo ""
echo "=========================================="
echo "BPP inference completed!"
echo "Output directory: ${OUTPUT_DIR}"
echo "Expected CIF: \${OUTPUT_DIR}/<tid>/seed_<S>/predictions/<tid>_sample_<R>.cif"
echo "=========================================="
