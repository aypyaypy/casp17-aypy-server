#!/bin/bash
# Thin wrapper that adds the CASP TS header to RNAPro clean PDBs (Stage 8).
# Similar to scripts/Protenix/run_add_casp_header.sh, but RNAPro is R-monomer only,
# so no category dispatch is needed (all targets processed as R-monomer, --rna_chain 0).
#
# Input:  ${RNAPRO_WORK}/${CLEAN_DIR_NAME}/<tid>/clean/model_{1..5}.pdb
#         (default CLEAN_DIR_NAME=clean_top5; result of multi-seed -> filter 100->5)
#         For single-seed compatibility, pass CLEAN_DIR_NAME=clean.
# Output: ${RNAPRO_WORK}/casp_submission/<tid>/model_{1..5}.pdb
#
# For each target:
#   add_casp_header.py --pipeline rnapro_concat --category R-monomer
#                       --rna_chain 0
#
# Usage:
#   bash run_add_casp_header.sh                  # default rnapro_work
#   bash run_add_casp_header.sh /custom/rnapro_work
set -uo pipefail

THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HEADER_CLI="$(cd "$THIS_DIR/../format_utils" && pwd)/add_casp_header.py"

RNAPRO_WORK="${1:-${RNAPRO_WORK:-$THIS_DIR/rnapro_work}}"
# multi-seed mode: passed as CLEAN_DIR_NAME=clean_top5 from build_pred.py.
# For single-seed compatibility, use CLEAN_DIR_NAME=clean.
CLEAN_DIR_NAME="${CLEAN_DIR_NAME:-clean_top5}"

if [ ! -d "$RNAPRO_WORK" ]; then
    echo "ERROR: RNAPRO_WORK not found: $RNAPRO_WORK"
    exit 1
fi

CLEAN_ROOT="$RNAPRO_WORK/$CLEAN_DIR_NAME"
SUB_ROOT="$RNAPRO_WORK/casp_submission"

if [ ! -d "$CLEAN_ROOT" ]; then
    echo "ERROR: clean dir not found: $CLEAN_ROOT (run clean_with_rpr.sh first)"
    exit 1
fi

echo "[run_add_casp_header] in=$CLEAN_ROOT  out=$SUB_ROOT  pipeline=rnapro_concat"

count=0
for tid_dir in "$CLEAN_ROOT"/*/; do
    [ -d "$tid_dir/clean" ] || continue
    tid="$(basename "$tid_dir")"
    clean_dir="$tid_dir/clean"
    out_sub="$SUB_ROOT/$tid"

    python "$HEADER_CLI" \
        --target "$tid" \
        --src_dir "$clean_dir" \
        --out_dir "$out_sub" \
        --pipeline rnapro_concat \
        --category R-monomer \
        --rna_chain 0
    count=$((count + 1))
done

echo ""
echo "[run_add_casp_header] processed $count target(s)"
