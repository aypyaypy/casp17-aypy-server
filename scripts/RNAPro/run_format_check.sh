#!/bin/bash
# Thin wrapper that verifies RNAPro casp_submission/ outputs (model_{1..5}.pdb)
# with format_check.py (Stage 9).
#
# Input:  ${RNAPRO_WORK}/casp_submission/<tid>/model_{1..5}.pdb
# Output: ${RNAPRO_WORK}/casp_submission/<tid>/format_check.json (+ report)
#
# Same shape as tbm_*/run_format_check.sh.
#
# Usage:
#   bash run_format_check.sh                  # default rnapro_work
#   bash run_format_check.sh /custom/rnapro_work
set -euo pipefail

THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FORMAT_CHECK_CLI="$(cd "$THIS_DIR/../format_utils" && pwd)/format_check.py"

RNAPRO_WORK="${1:-${RNAPRO_WORK:-$THIS_DIR/rnapro_work}}"
DATA_PATH="${DATA_PATH:-/kaggle/input/stanford-rna-3d-folding-2/}"
TEST_CSV="${TEST_CSV:-${DATA_PATH%/}/test_sequences.csv}"

if [ ! -d "$RNAPRO_WORK" ]; then
    echo "ERROR: RNAPRO_WORK not found: $RNAPRO_WORK"
    exit 1
fi

SUB_ROOT="$RNAPRO_WORK/casp_submission"
if [ ! -d "$SUB_ROOT" ]; then
    echo "ERROR: casp_submission dir not found: $SUB_ROOT (run run_add_casp_header.sh first)"
    exit 1
fi

# Forward TEST_CSV to format_check.py when it points at a real file (= caller-supplied
# csv that contains the target rows). Without this, the inner format_check falls back
# to its default csv (= kaggle dataset), which lacks CASP17 targets.
TEST_CSV_ARGS=()
if [ -f "$TEST_CSV" ]; then
    TEST_CSV_ARGS=(--test_csv "$TEST_CSV")
fi

count=0
n_pass=0
n_fail=0
for tgt_dir in "$SUB_ROOT"/*/; do
    [ -d "$tgt_dir" ] || continue
    tid="$(basename "$tgt_dir")"

    python "$FORMAT_CHECK_CLI" \
        --target "$tid" \
        --src_dir "$tgt_dir" \
        --out_dir "$tgt_dir" \
        "${TEST_CSV_ARGS[@]}"

    # Extract all_pass from format_check.json for aggregation
    if grep -q '"all_pass": true' "$tgt_dir/format_check.json" 2>/dev/null; then
        n_pass=$((n_pass + 1))
    else
        n_fail=$((n_fail + 1))
    fi
    count=$((count + 1))
done

echo ""
echo "[run_format_check] processed $count targets  (pass=$n_pass, fail=$n_fail)"
