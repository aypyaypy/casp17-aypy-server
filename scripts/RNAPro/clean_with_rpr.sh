#!/bin/bash
# Convert RNAPro output cif (with B-factor injected) into CASP RNA-Puzzles formatted PDB.
# Stage 7: invoked as Stage 7 of build_pred.py.
#
# Input:  ${RNAPRO_WORK}/output_bfac/<tid>/seed_42/predictions/<tid>_sample_K.cif
# Output: ${RNAPRO_WORK}/clean/<tid>/clean/model_<K+1>.pdb
#         (sample_K (0-indexed) -> model_<K+1> (1-indexed))
#
# Processing:
#   Stage 7-A: bulk-convert all targets x 5 samples via convert_cif_to_pdb_rnapro.py
#              -> ${CLEAN_ROOT}/<tid>/clean/model_K.pdb (chain "0", chain_types.json bundled)
#   Stage 7-B: rna_pdb_tools rpr + element column fix per model_K.pdb
#
# Usage:
#   bash clean_with_rpr.sh                        # default rnapro_work
#   bash clean_with_rpr.sh /custom/rnapro_work
set -u

THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$THIS_DIR/../.." && pwd)"
RNA_TOOLS="${REPO_ROOT}/vendor/rna-tools"
SRC="$THIS_DIR/src"

RNAPRO_WORK="${1:-${RNAPRO_WORK:-$THIS_DIR/rnapro_work}}"
DATA_PATH="${DATA_PATH:-/kaggle/input/stanford-rna-3d-folding-2/}"

if [ ! -d "$RNAPRO_WORK" ]; then
    echo "ERROR: RNAPRO_WORK not found: $RNAPRO_WORK"
    exit 1
fi

OUTPUT_BFAC_DIR="$RNAPRO_WORK/output_bfac"
CLEAN_ROOT="$RNAPRO_WORK/clean"
TEST_CSV="$DATA_PATH/test_sequences.csv"

if [ ! -d "$OUTPUT_BFAC_DIR" ]; then
    echo "ERROR: output_bfac dir not found: $OUTPUT_BFAC_DIR (run Stage 6 first)"
    exit 1
fi
if [ ! -f "$TEST_CSV" ]; then
    echo "ERROR: test_sequences.csv not found: $TEST_CSV"
    exit 1
fi
if [ ! -d "$RNA_TOOLS" ]; then
    echo "ERROR: rna-tools not found: $RNA_TOOLS (run setup.sh)"
    exit 1
fi

export PYTHONPATH="${RNA_TOOLS}:${PYTHONPATH:-}"

# ===== Stage 7-A: cif -> PDB (convert_cif_to_pdb_rnapro.py) =====
# convert_cif_to_pdb_rnapro.py outputs <out_dir>/<tid>/clean/model_K.pdb +
# generates <tid>/chain_types.json (RNAPro_concat convention). Passing CLEAN_ROOT
# directly matches the final layout, so no tmp dir is needed.
echo "[clean_with_rpr] Stage 7-A: cif -> PDB (convert_cif_to_pdb_rnapro.py)"
mkdir -p "$CLEAN_ROOT"
if ! python "$SRC/convert_cif_to_pdb_rnapro.py" \
        --rnapro_out "$OUTPUT_BFAC_DIR" \
        --test_csv "$TEST_CSV" \
        --out_dir "$CLEAN_ROOT" \
        > "$RNAPRO_WORK/clean.log" 2>&1; then
    echo "ERROR: convert_cif_to_pdb_rnapro.py failed (see $RNAPRO_WORK/clean.log)"
    cat "$RNAPRO_WORK/clean.log" | tail -20
    exit 1
fi

# silent fail detection: convert_cif_to_pdb_rnapro.py exits normally with 0 targets
# when no input cif is found, so detect "Converting 0 target(s)" in log and fail.
if grep -q "Converting 0 target(s)" "$RNAPRO_WORK/clean.log"; then
    echo "ERROR: convert_cif_to_pdb_rnapro.py found 0 target(s) (silent fail upstream)"
    cat "$RNAPRO_WORK/clean.log" | tail -10
    exit 1
fi

# Verify that actual PDBs were generated (depth 3: <tid>/clean/*.pdb)
n_pdbs=$(find "$CLEAN_ROOT" -path "*/clean/model_*.pdb" 2>/dev/null | wc -l)
if [ "$n_pdbs" -eq 0 ]; then
    echo "ERROR: convert_cif_to_pdb_rnapro.py produced 0 PDB files in $CLEAN_ROOT"
    cat "$RNAPRO_WORK/clean.log" | tail -10
    exit 1
fi
echo "[clean_with_rpr] Stage 7-A: produced $n_pdbs PDB(s) under $CLEAN_ROOT"

# ===== Stage 7-B: rpr per model =====
echo "[clean_with_rpr] Stage 7-B: rna_pdb_tools rpr per model"
shopt -s nullglob
count_ok=0
count_fail=0
for tid_dir in "$CLEAN_ROOT"/*/; do
    [ -d "$tid_dir/clean" ] || continue
    tid="$(basename "$tid_dir")"
    n_target_ok=0
    for pdb in "$tid_dir/clean"/model_*.pdb; do
        if ! python3 "$RNA_TOOLS/rna_tools/rna_pdb_tools.py" \
                --get-rnapuzzle-ready --inplace --dont-rename-chains \
                "$pdb" \
                > "$pdb.rpr.log" 2>&1; then
            echo "  FAIL (rpr): $tid $(basename $pdb) (see $pdb.rpr.log)"
            count_fail=$((count_fail + 1))
            continue
        fi

        # element column repeated-char workaround (same awk as tbm/Protenix)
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
        count_ok=$((count_ok + 1))
        n_target_ok=$((n_target_ok + 1))
    done
    echo "  [done] $tid: $n_target_ok model(s)"
done

echo ""
echo "[clean_with_rpr] summary: ok=$count_ok fail=$count_fail"

# Exit 1 on any failure (silent fail prevention)
if [ "$count_fail" -gt 0 ] || [ "$count_ok" -eq 0 ]; then
    echo "ERROR: clean_with_rpr.sh: ok=$count_ok fail=$count_fail (no successful models)"
    exit 1
fi
