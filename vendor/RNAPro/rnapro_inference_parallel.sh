#!/bin/bash
# RNAPro 並列推論スクリプト (notebook内蔵版)

set -e

export LAYERNORM_TYPE=${LAYERNORM_TYPE:-torch}

# ===== 設定 =====
SPLIT_DIR="${SPLIT_DIR:?SPLIT_DIR must be set}"
DUMP_DIR="${DUMP_DIR:?DUMP_DIR must be set}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:?CHECKPOINT_PATH must be set}"
TEMPLATE_DATA="${TEMPLATE_DATA:?TEMPLATE_DATA must be set}"
RNA_MSA_DIR="${RNA_MSA_DIR:?RNA_MSA_DIR must be set}"
RIBONANZA_PATH="${RIBONANZA_PATH:?RIBONANZA_PATH must be set}"
N_TEMPLATES_INF="${N_TEMPLATES_INF:?N_TEMPLATES_INF must be set}"

# multi-seed 化: 上位から SEEDS env で comma-separated list を渡せるようにした
# (ml_collections ListValue は --seeds "101,102,..." を comma split する)
SEEDS="${SEEDS:-42}"
N_SAMPLE="${N_SAMPLE:-1}"
N_STEP=200
N_CYCLE=10
TEMPLATE_IDX=0
# N_TEMPLATES_INF=2
MODEL_NAME="rnapro_base"
MAX_LEN=1000

# GPU数を自動検出
if command -v nvidia-smi &> /dev/null; then
    N_GPU=$(nvidia-smi --list-gpus | wc -l)
else
    N_GPU=1
fi

echo "=========================================="
echo "RNAPro Parallel Inference"
echo "N_GPU: ${N_GPU}"
echo "Split dir: ${SPLIT_DIR}"
echo "Dump dir: ${DUMP_DIR}"
echo "=========================================="

# CSVファイルの存在確認
MISSING=0
for g in $(seq 0 $((N_GPU - 1))); do
    if [ ! -f "${SPLIT_DIR}/gpu${g}_sequences.csv" ]; then
        echo "ERROR: ${SPLIT_DIR}/gpu${g}_sequences.csv not found"
        MISSING=$((MISSING + 1))
    fi
done
if [ $MISSING -gt 0 ]; then exit 1; fi

COMMON_ARGS="--model_name ${MODEL_NAME} \
    --seeds ${SEEDS} \
    --load_checkpoint_path ${CHECKPOINT_PATH} \
    --use_msa true \
    --use_template ca_precomputed \
    --model.use_template ca_precomputed \
    --model.use_RibonanzaNet2 true \
    --model.template_embedder.n_blocks 2 \
    --model.ribonanza_net_path ${RIBONANZA_PATH} \
    --template_data ${TEMPLATE_DATA} \
    --template_idx ${TEMPLATE_IDX} \
    --n_templates_inf ${N_TEMPLATES_INF} \
    --rna_msa_dir ${RNA_MSA_DIR} \
    --model.N_cycle ${N_CYCLE} \
    --sample_diffusion.N_sample ${N_SAMPLE} \
    --sample_diffusion.N_step ${N_STEP} \
    --load_strict true \
    --num_workers 0 \
    --triangle_attention torch \
    --triangle_multiplicative torch \
    --max_len ${MAX_LEN}"

if [ "$N_GPU" -le 1 ]; then
    echo "Single-GPU mode"
    mkdir -p "${DUMP_DIR}"
    python3 runner/inference.py \
        ${COMMON_ARGS} \
        --dump_dir "${DUMP_DIR}" \
        --sequences_csv "${SPLIT_DIR}/gpu0_sequences.csv"
else
    echo "Multi-GPU mode: ${N_GPU} GPUs"
    PIDS=()
    for g in $(seq 0 $((N_GPU - 1))); do
        GPU_DUMP_DIR="${DUMP_DIR}/gpu${g}"
        GPU_LOG="${DUMP_DIR}/rnapro_gpu${g}.log"
        mkdir -p "${GPU_DUMP_DIR}"

        N_TARGETS=$(python3 -c "import pandas as pd; print(len(pd.read_csv('${SPLIT_DIR}/gpu${g}_sequences.csv')))")
        echo "  GPU ${g}: ${N_TARGETS} targets -> ${GPU_LOG}"

        CUDA_VISIBLE_DEVICES=${g} python3 runner/inference.py \
            ${COMMON_ARGS} \
            --dump_dir "${GPU_DUMP_DIR}" \
            --sequences_csv "${SPLIT_DIR}/gpu${g}_sequences.csv" \
            > "${GPU_LOG}" 2>&1 &
        PIDS+=($!)
    done

    echo "PIDs: ${PIDS[*]}"
    echo "Waiting..."

    FAILED=0
    for i in "${!PIDS[@]}"; do
        if wait ${PIDS[$i]}; then
            echo "GPU ${i}: done"
        else
            echo "GPU ${i}: FAILED"
            FAILED=$((FAILED + 1))
        fi
    done

    if [ $FAILED -gt 0 ]; then
        echo "WARNING: ${FAILED} GPU(s) failed!"
        for g in $(seq 0 $((N_GPU - 1))); do
            echo "  Log: ${DUMP_DIR}/rnapro_gpu${g}.log"
        done
    else
        echo "All GPUs completed successfully!"
    fi
fi

echo "=========================================="
