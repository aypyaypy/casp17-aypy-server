#!/bin/bash
# Add CASP TS header + chain ID rename to RNAPro_assembly clean PDBs (Stage 8).
# R-multimer-capable version of scripts/RNAPro/run_add_casp_header.sh.
#
# Input:  ${RNAPRO_ASM_WORK}/clean/<tid>/clean/model_{1..5}.pdb
#         (chain IDs are alphabetic A,B,... = from RNAPro_assembly cif)
# Output: ${RNAPRO_ASM_WORK}/casp_submission/<tid>/model_{1..5}.pdb
#         (with CASP TS header, chain IDs are numeric 0,1,...)
#
# For each target:
#   1. Enumerate chain IDs from model_1.pdb (alphabetic A,B,...)
#   2. Build chain_remap "A=0,B=1,..." (occurrence order = input order = entity canonical order)
#   3. add_casp_header.py --pipeline rnapro_assembly --category R-multimer --chain_remap ...
#
# Usage:
#   bash run_add_casp_header.sh                        # default rnapro_assembly_work
#   bash run_add_casp_header.sh /custom/work
set -uo pipefail

THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HEADER_CLI="$(cd "$THIS_DIR/../format_utils" && pwd)/add_casp_header.py"

RNAPRO_ASM_WORK="${1:-${RNAPRO_ASM_WORK:-$THIS_DIR/rnapro_assembly_work}}"

if [ ! -d "$RNAPRO_ASM_WORK" ]; then
    echo "ERROR: RNAPRO_ASM_WORK not found: $RNAPRO_ASM_WORK"
    exit 1
fi

# multi-seed: passed from build_pred.py as CLEAN_DIR_NAME=clean_top5.
# single-seed compat: CLEAN_DIR_NAME=clean.
CLEAN_DIR_NAME="${CLEAN_DIR_NAME:-clean_top5}"
CLEAN_ROOT="$RNAPRO_ASM_WORK/$CLEAN_DIR_NAME"
SUB_ROOT="$RNAPRO_ASM_WORK/casp_submission"

if [ ! -d "$CLEAN_ROOT" ]; then
    echo "ERROR: clean dir not found: $CLEAN_ROOT (run clean_with_rpr.sh first)"
    exit 1
fi

echo "[run_add_casp_header] in=$CLEAN_ROOT  out=$SUB_ROOT  pipeline=rnapro_assembly"

count=0
for tid_dir in "$CLEAN_ROOT"/*/; do
    [ -d "$tid_dir/clean" ] || continue
    tid="$(basename "$tid_dir")"
    clean_dir="$tid_dir/clean"
    out_sub="$SUB_ROOT/$tid"

    ref_pdb="$clean_dir/model_1.pdb"
    if [ ! -f "$ref_pdb" ]; then
        echo "  [skip] $tid: model_1.pdb missing"
        continue
    fi

    # Enumerate chain IDs (alphabetic, occurrence order) -> "A=0,B=1,..."
    chain_remap=$(python3 -c "
import sys
seen = []
with open('$ref_pdb') as f:
    for line in f:
        if line.startswith('ATOM') or line.startswith('HETATM'):
            ch = line[21:22]
            if ch not in seen:
                seen.append(ch)
print(','.join(f'{c}={i}' for i, c in enumerate(seen)))
")

    if [ -z "$chain_remap" ]; then
        echo "  [skip] $tid: no chain ID extracted from $ref_pdb"
        continue
    fi

    echo "  [$tid] chain_remap=$chain_remap"
    python "$HEADER_CLI" \
        --target "$tid" \
        --src_dir "$clean_dir" \
        --out_dir "$out_sub" \
        --pipeline rnapro_assembly \
        --category R-multimer \
        --chain_remap "$chain_remap"
    count=$((count + 1))
done

echo ""
echo "[run_add_casp_header] processed $count target(s)"
