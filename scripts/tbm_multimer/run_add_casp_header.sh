#!/bin/bash
# Thin wrapper (tbm_multimer version) that adds the CASP TS header to
# postprocess.py output (out/<tid>/prod/) and stores results in
# out/<tid>/casp_submission/.
#
# Difference from the tbm_single version:
#   --pipeline tbm_multi    (METHOD line uses multi-chain template wording)
#   --category R-multimer
#   --rna_chain removed     (build_complex.py already assigns numeric chain IDs
#                            "0","1",..., and the downstream clean
#                            (--dont-rename-chains) and postprocess also keep
#                            them, so Mode C: no chain rewrite)
#
# Usage:
#   bash run_add_casp_header.sh                    # all R-multimer targets
#   bash run_add_casp_header.sh /custom/out_dir    # specify out_dir
set -euo pipefail

THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${1:-$THIS_DIR/out}"
HEADER_CLI="$(cd "$THIS_DIR/../format_utils" && pwd)/add_casp_header.py"
BUILD_STATS="$OUT_DIR/build_stats.csv"

if [ ! -f "$BUILD_STATS" ]; then
    echo "ERROR: $BUILD_STATS not found. Run build_complex.py first."
    exit 1
fi

count=0
for tgt_dir in "$OUT_DIR"/*/prod; do
    [ -d "$tgt_dir" ] || continue
    tid="$(basename "$(dirname "$tgt_dir")")"
    out_sub="$(dirname "$tgt_dir")/casp_submission"

    python "$HEADER_CLI" \
        --target "$tid" \
        --src_dir "$tgt_dir" \
        --out_dir "$out_sub" \
        --pipeline tbm_multi \
        --category R-multimer \
        --build_stats "$BUILD_STATS"
    count=$((count + 1))
done
echo "[run_add_casp_header] processed $count targets"
