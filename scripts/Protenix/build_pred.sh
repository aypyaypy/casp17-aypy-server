#!/bin/bash
# High-level orchestrator for the Protenix predictor (Stage 1 -> 2 -> 3a + 3b in order)
#
# Generates plain + bpp ensemble cifs for all entries in test_sequences.csv with one command.
# Designed to be invoked from the CASP server with just
# `bash build_pred.sh /path/to/test_sequences.csv`.
#
# Prerequisites:
#   - conda env "casp-aypy" is activated (Protenix is not pip-installed; loaded via PYTHONPATH)
#   - vendor/Protenix.1.0.0/, vendor/protenix-bpp/, vendor/EternaFold/, vendor/arnie.conf are placed (setup.sh)
#   - checkpoint/protenix-v1/protenix_base_20250630_v1.0.0.pt, checkpoint/protenix-bpp/4959_ema_0.995.pt are placed
#
# Usage:
#   bash build_pred.sh                                                    # default test_csv
#   bash build_pred.sh /path/to/test_sequences.csv                        # custom test_csv
#   N_SAMPLE=5 N_GPU=1 bash build_pred.sh
#   SKIP_BPP=1 bash build_pred.sh                                         # plain only
#   SKIP_PLAIN=1 bash build_pred.sh                                       # bpp only
#   PROTENIX_WORK=/some/other/dir bash build_pred.sh                      # override output dir
#   TARGET_IDS=9OBM,9IWF bash build_pred.sh                                # subset (for smoke testing)
#
# Stages:
#   Stage 1   : prepare_input.py     test_csv -> JSON + MSA + GPU partition
#   Stage 2   : prepare_bpp.py       BPP eligibility filter + .pt generation + bpp/plain split
#   Stage 3a  : run_plain.sh         plain Protenix inference
#   Stage 3b  : run_bpp.sh           BPP-Protenix inference
#
# Outputs:
#   ${PROTENIX_WORK}/inputs/{<tid>.json, gpu{N}_targets.txt, bpp_gpu{N}_..., plain_gpu{N}_...}
#   ${PROTENIX_WORK}/msa_split/<tid>*.a3m
#   ${PROTENIX_WORK}/bpp_pt/<PDBID>_<eid>.pt
#   ${PROTENIX_WORK}/bpp_targets.csv
#   ${PROTENIX_WORK}/output.plain/<tid>/seed_<S>/predictions/<tid>_sample_<R>.cif
#   ${PROTENIX_WORK}/output.bpp/<tid>/seed_<S>/predictions/<tid>_sample_<R>.cif
set -euo pipefail

THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$THIS_DIR/src"

# ===== Args / Env =====
TEST_CSV="${1:-/kaggle/input/stanford-rna-3d-folding-2/test_sequences.csv}"
PROTENIX_WORK="${PROTENIX_WORK:-$THIS_DIR/protenix_work}"
N_SAMPLE="${N_SAMPLE:-5}"
N_GPU="${N_GPU:-1}"
SEEDS="${SEEDS:-101,102,103,104,105,106,107,108,109,110,111,112,113,114,115,116,117,118,119,120}"
SKIP_PLAIN="${SKIP_PLAIN:-0}"
SKIP_BPP="${SKIP_BPP:-0}"
TARGET_IDS="${TARGET_IDS:-}"  # comma-separated subset (for smoke testing; empty = all targets)

if [ ! -f "$TEST_CSV" ]; then
    echo "ERROR: test_csv not found: $TEST_CSV"
    exit 1
fi

mkdir -p "$PROTENIX_WORK"

echo "=========================================="
echo "Protenix build_pred orchestrator"
echo "  TEST_CSV     = $TEST_CSV"
echo "  PROTENIX_WORK = $PROTENIX_WORK"
echo "  N_SAMPLE     = $N_SAMPLE"
echo "  N_GPU        = $N_GPU"
echo "  SEEDS        = $SEEDS"
echo "  SKIP_PLAIN   = $SKIP_PLAIN"
echo "  SKIP_BPP     = $SKIP_BPP"
echo "  TARGET_IDS   = ${TARGET_IDS:-(all)}"
echo "=========================================="

# Common flag for passing subset arg to python scripts
if [ -n "$TARGET_IDS" ]; then
    SUBSET_ARGS="--target_ids $TARGET_IDS"
else
    SUBSET_ARGS=""
fi

# ===== Stage 1: prepare_input =====
echo ""
echo "==> Stage 1: prepare_input.py"
python "$SRC/prepare_input.py" \
    --test_csv "$TEST_CSV" \
    --protenix_work_dir "$PROTENIX_WORK" \
    --n_gpu "$N_GPU" \
    $SUBSET_ARGS

# ===== Stage 2: prepare_bpp (only when running BPP) =====
if [ "$SKIP_BPP" = "0" ]; then
    echo ""
    echo "==> Stage 2: prepare_bpp.py (BPP eligibility filter + .pt generation + target split)"
    python "$SRC/prepare_bpp.py" \
        --test_csv "$TEST_CSV" \
        --protenix_work_dir "$PROTENIX_WORK" \
        $SUBSET_ARGS
fi

# ===== Stage 3a: plain Protenix =====
if [ "$SKIP_PLAIN" = "0" ]; then
    echo ""
    echo "==> Stage 3a: run_plain.sh (plain Protenix inference)"
    if [ "$SKIP_BPP" = "0" ]; then
        # After bpp split -> plain uses plain_gpu_targets.txt
        TARGET_LIST_PREFIX=plain_gpu
    else
        # bpp skipped -> all targets via plain (gpu_targets.txt)
        TARGET_LIST_PREFIX=gpu
    fi
    INPUT_DIR="$PROTENIX_WORK/inputs" \
    OUTPUT_DIR="$PROTENIX_WORK/output.plain" \
    N_SAMPLE="$N_SAMPLE" \
    SEEDS="$SEEDS" \
    TARGET_LIST_PREFIX="$TARGET_LIST_PREFIX" \
        bash "$SRC/run_plain.sh"
fi

# ===== Stage 3b: BPP-Protenix =====
if [ "$SKIP_BPP" = "0" ]; then
    echo ""
    echo "==> Stage 3b: run_bpp.sh (BPP-Protenix inference)"
    INPUT_DIR="$PROTENIX_WORK/inputs" \
    OUTPUT_DIR="$PROTENIX_WORK/output.bpp" \
    BPP_DIR="$PROTENIX_WORK/bpp_pt" \
    N_SAMPLE="$N_SAMPLE" \
    SEEDS="$SEEDS" \
        bash "$SRC/run_bpp.sh"
fi

echo ""
echo "=========================================="
echo "build_pred.sh: completed"
echo "  plain cif: $PROTENIX_WORK/output.plain/<tid>/seed_<S>/predictions/<tid>_sample_<R>.cif"
echo "  bpp   cif: $PROTENIX_WORK/output.bpp/<tid>/seed_<S>/predictions/<tid>_sample_<R>.cif"
echo "=========================================="
