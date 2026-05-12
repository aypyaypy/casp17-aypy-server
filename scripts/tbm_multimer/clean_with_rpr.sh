#!/bin/bash
# Post-process tbm_multimer raw PDBs with rna_pdb_tools --get-rnapuzzle-ready.
#
# For every <target>/raw/model_*.pdb, copy it to <target>/clean/model_*.pdb
# and run --rpr --inplace to fill missing atoms and standardize format.
#
# Difference from the tbm_single version: adds --dont-rename-chains.
# rna-tools rpr by default force-renames chain IDs to A,B,C..., but
# build_complex.py in tbm_multimer outputs numeric chain IDs (0,1,2,...)
# per CASP RNA convention. --dont-rename-chains preserves the original IDs.

set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")"/.. && pwd)"
# OUT_DIR="${1:-$ROOT/variant_1/out}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${1:-$SCRIPT_DIR/out}"
# Resolve rna-tools relative to this script so /01/ stays self-contained.
# /01/scripts/tbm_single/clean_with_rpr.sh -> /01/vendor/rna-tools
# rna-tools is git-cloned by 01/setup.sh and gitignored from the predictor repo.
RNA_TOOLS="${SCRIPT_DIR}/../../vendor/rna-tools"

export PYTHONPATH="${RNA_TOOLS}:${PYTHONPATH:-}"

echo "[clean_with_rpr] scanning $OUT_DIR ..."

shopt -s nullglob
count_ok=0
count_fail=0
for tgt_raw_dir in "$OUT_DIR"/*/raw; do
    tgt_dir="$(dirname "$tgt_raw_dir")"
    tgt_name="$(basename "$tgt_dir")"
    clean_dir="$tgt_dir/clean"
    mkdir -p "$clean_dir"
    for raw_pdb in "$tgt_raw_dir"/model_*.pdb; do
        fname="$(basename "$raw_pdb")"
        dst="$clean_dir/$fname"
        cp -f "$raw_pdb" "$dst"
        if python3 "$RNA_TOOLS/rna_tools/rna_pdb_tools.py" \
                --get-rnapuzzle-ready --inplace \
                --dont-rename-chains \
                "$dst" \
                > "$dst.rpr.log" 2>&1; then
            # Post-fix for the rna-tools --rpr bug that writes the element column
            # (col 77-78) with duplicated chars such as "PP"/"OO"/"CC"/"NN".
            # Only when "col 77 and col 78 are both alphabetic and identical",
            # replace col 77 with space (leaves valid 1-char/2-char elements alone).
            awk '
                /^ATOM|^HETATM/ {
                    if (length($0) >= 78) {
                        c1 = substr($0, 77, 1)
                        c2 = substr($0, 78, 1)
                        if (c1 ~ /[A-Za-z]/ && c1 == c2) {
                            $0 = substr($0, 1, 76) " " c2 substr($0, 79)
                        }
                    }
                    print
                    next
                }
                { print }
            ' "$dst" > "$dst.fixed" && mv "$dst.fixed" "$dst"
            count_ok=$((count_ok + 1))
        else
            echo "  FAIL  $tgt_name/$fname (see $dst.rpr.log)"
            count_fail=$((count_fail + 1))
        fi
    done
done

echo "[clean_with_rpr] done. ok=$count_ok fail=$count_fail"
