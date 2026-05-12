#!/bin/bash
# Post-stage that converts Protenix-output cifs to clean PDBs (formatted per CASP RNA-Puzzles).
# Protenix counterpart of tbm_single/clean_with_rpr.sh (also requires cif -> pdb conversion).
#
# Inputs:  protenix_work/output.{plain,bpp}/<tid>/seed_<S>/predictions/<tid>_sample_<R>.cif
# Outputs: protenix_work/clean.{plain,bpp}/<tid>/clean/model_<N>.pdb
#         (N = 1..K; Protenix sample_0 (= top by ranking score) is mapped to model_1)
#
# Processing flow (target * seed * sample loop):
#   1. cif -> pdb conversion (src/cif_to_pdb.py; preserves B-factor = pLDDT)
#   2. rna_pdb_tools.py --get-rnapuzzle-ready --inplace --dont-rename-chains
#      (Keep Protenix chain IDs "A","B",... as-is. Renaming to CASP-numeric is done
#       in a separate stage = run_add_casp_header.sh.)
#   3. Workaround for repeated chars in the element column (cols 77-78) (same awk fix as tbm)
#
# Usage:
#   bash clean_with_rpr.sh                                    # default protenix_work
#   PROTENIX_WORK=/some/dir bash clean_with_rpr.sh
#   PIPELINES=plain bash clean_with_rpr.sh                    # plain only (default: plain bpp)
#   bash clean_with_rpr.sh /custom/protenix_work_dir          # specify work dir via arg1 (compat)
set -u

THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$THIS_DIR/../.." && pwd)"
RNA_TOOLS="${REPO_ROOT}/vendor/rna-tools"
SRC="$THIS_DIR/src"

PROTENIX_WORK="${1:-${PROTENIX_WORK:-$THIS_DIR/protenix_work}}"
PIPELINES="${PIPELINES:-plain bpp}"

if [ ! -d "$PROTENIX_WORK" ]; then
    echo "ERROR: protenix_work dir not found: $PROTENIX_WORK"
    exit 1
fi

export PYTHONPATH="${RNA_TOOLS}:${PYTHONPATH:-}"

shopt -s nullglob

count_ok=0
count_fail=0

for pipeline in $PIPELINES; do
    OUTPUT_DIR="$PROTENIX_WORK/output.$pipeline"
    if [ ! -d "$OUTPUT_DIR" ]; then
        echo "[clean_with_rpr] skip pipeline '$pipeline' (no $OUTPUT_DIR)"
        continue
    fi
    CLEAN_ROOT="$PROTENIX_WORK/clean.$pipeline"
    echo "[clean_with_rpr] pipeline=$pipeline  in=$OUTPUT_DIR  out=$CLEAN_ROOT"

    for tid_dir in "$OUTPUT_DIR"/*/; do
        tid="$(basename "$tid_dir")"
        clean_dir="$CLEAN_ROOT/$tid/clean"
        mkdir -p "$clean_dir"

        # Emit cif -> model_<N>.pdb mapping as JSONL (= source used by the downstream
        # filter_warp_and_rank.py to inject src_cif_path into SLOT_LOG.json. Pins a
        # physical mapping to a file rather than relying on sort-order assumptions.)
        mapping_file="$clean_dir/cif_mapping.jsonl"
        > "$mapping_file"

        # collect all sample cif files in deterministic order: seed asc, sample asc
        # (For Protenix, sample_0 has the highest ranking_score, so model_1 ends up being the most confident)
        mapfile -t cifs < <(find "$tid_dir" -path "*/predictions/*_sample_*.cif" | sort)
        if [ ${#cifs[@]} -eq 0 ]; then
            echo "  [skip] $tid (no cif)"
            continue
        fi

        model_idx=1
        for cif in "${cifs[@]}"; do
            pdb="$clean_dir/model_$model_idx.pdb"

            # Step 1: cif → pdb
            if ! python "$SRC/cif_to_pdb.py" "$cif" "$pdb" > "$pdb.cif2pdb.log" 2>&1; then
                echo "  FAIL (cif2pdb): $tid model_$model_idx (see $pdb.cif2pdb.log)"
                count_fail=$((count_fail + 1))
                model_idx=$((model_idx + 1))
                continue
            fi

            # Step 2: rna_pdb_tools --rpr --inplace --dont-rename-chains
            if ! python3 "$RNA_TOOLS/rna_tools/rna_pdb_tools.py" \
                    --get-rnapuzzle-ready --inplace --dont-rename-chains "$pdb" \
                    > "$pdb.rpr.log" 2>&1; then
                echo "  FAIL (rpr): $tid model_$model_idx (see $pdb.rpr.log)"
                count_fail=$((count_fail + 1))
                model_idx=$((model_idx + 1))
                continue
            fi

            # Step 3: workaround for repeated chars in the element column (same awk fix as tbm)
            #   When col 77 and col 78 are the same alphabetic char, e.g. "PP"/"OO"/"CC"/"NN",
            #   replace col 77 with a space (normal 1-char/2-char elements are unchanged).
            awk '
                /^ATOM|^HETATM/ {
                    if (length($0) >= 78) {
                        c1 = substr($0, 77, 1)
                        c2 = substr($0, 78, 1)
                        if (c1 ~ /[A-Za-z]/ && c1 == c2) {
                            $0 = substr($0, 1, 76) " " c2 substr($0, 79)
                        }
                    }
                    print; next
                }
                { print }
            ' "$pdb" > "$pdb.fixed" && mv "$pdb.fixed" "$pdb"

            # Append cif -> pdb mapping to JSONL (= physical file-based reverse-lookup source
            # that does not rely on sort-order assumptions)
            python3 -c "
import json, sys
print(json.dumps({
    'model_idx': $model_idx,
    'out_pdb':  sys.argv[1],
    'src_cif':  sys.argv[2],
}))
" "$pdb" "$cif" >> "$mapping_file"

            count_ok=$((count_ok + 1))
            model_idx=$((model_idx + 1))
        done
        echo "  [done] $tid: $((model_idx - 1)) model(s)"
    done
done

echo ""
echo "[clean_with_rpr] summary: ok=$count_ok fail=$count_fail"
