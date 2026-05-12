#!/bin/bash
# Plain Protenix.1.0.0 inference (per-GPU, per-target onebyone, fault-tolerant)
#
# Pre-requisites:
#   - bash prepare_input.py has produced protenix_work/inputs/{tid}.json + gpu{N}_targets.txt
#   - conda env "casp-aypy" activated (PyTorch + ninja + arnie etc.)
#   - PYTHONPATH override is performed inside protenix_plain.py (this shell only references PROTENIX_ROOT_DIR)
#
# Usage:
#   bash run_plain.sh                           # default settings
#   N_SAMPLE=5 SEEDS=101 bash run_plain.sh
#   INPUT_DIR=protenix_work/inputs OUTPUT_DIR=protenix_work/output.plain bash run_plain.sh
#
#   # When overriding chunk-related configs (= env vars consumed by protenix_plain.py):
#   PROTENIX_CHUNK_SIZE=128 PROTENIX_DYNAMIC_CHUNK_SIZE=False \
#   PROTENIX_SAMPLE_DIFFUSION_CHUNK_SIZE=1 bash run_plain.sh
#
# Output:
#   ${OUTPUT_DIR}/${target_id}/seed_${seed}/predictions/${target_id}_sample_${rank}.cif

set -uo pipefail

THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$THIS_DIR/../../.." && pwd)"

# ===== Settings =====
INPUT_DIR="${INPUT_DIR:-protenix_work/inputs}"
OUTPUT_DIR="${OUTPUT_DIR:-protenix_work/output.plain}"
MODEL_NAME="${MODEL_NAME:-protenix_base_20250630_v1.0.0}"
SEEDS="${SEEDS:-101}"
N_SAMPLE="${N_SAMPLE:-5}"
USE_RNA_MSA="${USE_RNA_MSA:-true}"
USE_DEFAULT_PARAMS="${USE_DEFAULT_PARAMS:-true}"
TARGET_LIST_PREFIX="${TARGET_LIST_PREFIX:-gpu}"  # switch to plain_gpu after the bpp split

# Auto-detect GPU count
if command -v nvidia-smi &> /dev/null; then
    N_GPU=$(nvidia-smi --list-gpus | wc -l)
else
    N_GPU=1
fi

WRAPPER="$THIS_DIR/protenix_plain.py"

echo "=========================================="
echo "Plain Protenix Inference"
echo "Model: ${MODEL_NAME}"
echo "Seeds: ${SEEDS}"
echo "N_sample: ${N_SAMPLE}"
echo "Input dir:  ${INPUT_DIR}"
echo "Output dir: ${OUTPUT_DIR}"
echo "Wrapper:    ${WRAPPER}"
echo "Detected GPUs: ${N_GPU}"
# echo when chunk-related env vars are set (= when absent, protenix_plain.py
# uses the vanilla configs_base default; no message)
[ -n "${PROTENIX_CHUNK_SIZE:-}" ] && echo "PROTENIX_CHUNK_SIZE=${PROTENIX_CHUNK_SIZE}"
[ -n "${PROTENIX_DYNAMIC_CHUNK_SIZE:-}" ] && echo "PROTENIX_DYNAMIC_CHUNK_SIZE=${PROTENIX_DYNAMIC_CHUNK_SIZE}"
[ -n "${PROTENIX_SAMPLE_DIFFUSION_CHUNK_SIZE:-}" ] && echo "PROTENIX_SAMPLE_DIFFUSION_CHUNK_SIZE=${PROTENIX_SAMPLE_DIFFUSION_CHUNK_SIZE}"
echo "=========================================="

mkdir -p "${OUTPUT_DIR}"

for GPU_ID in $(seq 0 $((N_GPU - 1))); do
(
    export CUDA_VISIBLE_DEVICES=$GPU_ID
    TARGET_LIST="${INPUT_DIR}/${TARGET_LIST_PREFIX}${GPU_ID}_targets.txt"

    if [ ! -f "$TARGET_LIST" ]; then
        echo "[GPU ${GPU_ID}] Target list not found: ${TARGET_LIST}"
        exit 0
    fi

    N_TARGETS=$(wc -l < "$TARGET_LIST")
    if [ "$N_TARGETS" -eq 0 ]; then
        echo "[GPU ${GPU_ID}] No plain targets assigned"
        exit 0
    fi
    echo "[GPU ${GPU_ID}] Processing ${N_TARGETS} targets from ${TARGET_LIST}"

    DONE=0
    FAILED=0
    while IFS= read -r TARGET_ID || [ -n "$TARGET_ID" ]; do
        [ -z "$TARGET_ID" ] && continue

        JSON_PATH="${INPUT_DIR}/${TARGET_ID}.json"
        if [ ! -f "$JSON_PATH" ]; then
            echo "[GPU ${GPU_ID}] WARNING: JSON not found: ${JSON_PATH} - skipping"
            FAILED=$((FAILED + 1))
            continue
        fi

        echo "[GPU ${GPU_ID}] Starting (plain): ${TARGET_ID}"
        START_TIME=$(date +%s)

        python "$WRAPPER" pred \
            -i "$JSON_PATH" \
            -o "$OUTPUT_DIR" \
            -n "$MODEL_NAME" \
            -s "$SEEDS" \
            -e "$N_SAMPLE" \
            --use_rna_msa "$USE_RNA_MSA" \
            --use_default_params "$USE_DEFAULT_PARAMS" \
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
) &
done

wait

echo ""
echo "=========================================="
echo "Plain inference completed!"
echo "Output directory: ${OUTPUT_DIR}"
echo "Expected CIF: \${OUTPUT_DIR}/<tid>/seed_<S>/predictions/<tid>_sample_<R>.cif"
echo "=========================================="
