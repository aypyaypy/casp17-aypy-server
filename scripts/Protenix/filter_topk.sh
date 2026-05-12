#!/bin/bash
# Post-stage that selects top-K Protenix multi-seed outputs via warp filter + ranking_score.
# Run after clean_with_rpr.sh and before run_add_casp_header.sh.
#
# Inputs:  ${PROTENIX_WORK}/clean.{plain,bpp}/<tid>/clean/model_<1..N>.pdb
#         (N = N_seed * N_sample, e.g. 20 * 5 = 100)
# Outputs: ${PROTENIX_WORK}/clean_top5.{plain,bpp}/<tid>/clean/model_<1..K>.pdb
#         (K = 5, per CASP TS 5-model rule)
#         + ${PROTENIX_WORK}/clean_top5.{plain,bpp}/<tid>/SLOT_LOG.json
#
# Ranking source: ranking_score from Protenix summary_confidence JSON
#   = 0.8 * iPTM + 0.2 * PTM - 100 * has_clash
# Warp filter:
#   - OK     : max C1'-C1' < 10 A  -> selected first in descending ranking order
#   - mild   : 15 <= max < 20 A    -> backfill OK shortfall in ascending warp distance (relaxed 10->15 on 2026-05-02)
#   - severe : max >= 20 A         -> backfill mild shortfall in ascending warp distance
#
# Usage:
#   bash filter_topk.sh                        # default protenix_work + both plain and bpp
#   PROTENIX_WORK=/path bash filter_topk.sh
#   PIPELINES=plain bash filter_topk.sh        # plain only
#   K=5 WARP_TH=15 SEVERE_TH=20 bash filter_topk.sh

set -uo pipefail

THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FILTER_CLI="$(cd "$THIS_DIR/../format_utils" && pwd)/filter_warp_and_rank.py"

PROTENIX_WORK="${1:-${PROTENIX_WORK:-$THIS_DIR/protenix_work}}"
PIPELINES="${PIPELINES:-plain bpp}"
K="${K:-5}"
WARP_TH="${WARP_TH:-15.0}"
SEVERE_TH="${SEVERE_TH:-20.0}"

if [ ! -d "$PROTENIX_WORK" ]; then
    echo "ERROR: protenix_work dir not found: $PROTENIX_WORK"
    exit 1
fi
if [ ! -f "$FILTER_CLI" ]; then
    echo "ERROR: filter_warp_and_rank.py not found: $FILTER_CLI"
    exit 1
fi

for pipeline in $PIPELINES; do
    SRC_DIR="$PROTENIX_WORK/clean.$pipeline"
    OUT_DIR="$PROTENIX_WORK/clean_top5.$pipeline"
    INFERENCE_ROOT="$PROTENIX_WORK/output.$pipeline"

    if [ ! -d "$SRC_DIR" ]; then
        echo "[filter_topk] skip pipeline '$pipeline' (no $SRC_DIR)"
        continue
    fi

    echo "[filter_topk] pipeline=$pipeline"
    echo "  src=$SRC_DIR"
    echo "  out=$OUT_DIR"
    echo "  inference_root=$INFERENCE_ROOT"

    python3 "$FILTER_CLI" \
        --src_dir "$SRC_DIR" \
        --out_dir "$OUT_DIR" \
        --k "$K" \
        --warp_threshold "$WARP_TH" \
        --severe_threshold "$SEVERE_TH" \
        --ranking_source protenix \
        --inference_root "$INFERENCE_ROOT" \
        --verbose
done

echo ""
echo "[filter_topk] done. Next: bash run_add_casp_header.sh"
