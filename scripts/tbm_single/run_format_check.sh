#!/bin/bash
# Thin wrapper that invokes format_utils/format_check.py against
# casp_submission/ output (out/<tid>/casp_submission/model_{1..5}.pdb)
# in bulk for all 28 targets.
#
# Usage:
#   bash run_format_check.sh                    # all targets
#   bash run_format_check.sh /custom/out_dir    # specify out_dir
set -euo pipefail

THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${1:-$THIS_DIR/out}"
FORMAT_CHECK_CLI="$(cd "$THIS_DIR/../format_utils" && pwd)/format_check.py"

if [ ! -d "$OUT_DIR" ]; then
    echo "ERROR: $OUT_DIR not found. Run build_v1.py / postprocess.py / run_add_casp_header.sh first."
    exit 1
fi

count=0
n_pass=0
n_fail=0
for tgt_dir in "$OUT_DIR"/*/casp_submission; do
    [ -d "$tgt_dir" ] || continue
    tid="$(basename "$(dirname "$tgt_dir")")"
    target_root="$(dirname "$tgt_dir")"

    python "$FORMAT_CHECK_CLI" \
        --target "$tid" \
        --src_dir "$tgt_dir" \
        --out_dir "$target_root"

    # Extract all_pass from format_check.json for aggregation
    if grep -q '"all_pass": true' "$target_root/format_check.json" 2>/dev/null; then
        n_pass=$((n_pass + 1))
    else
        n_fail=$((n_fail + 1))
    fi
    count=$((count + 1))
done
echo ""
echo "[run_format_check] processed $count targets  (pass=$n_pass, fail=$n_fail)"
