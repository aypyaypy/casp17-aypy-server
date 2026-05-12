#!/bin/bash
# Convert RNAPro_assembly output cif (with B-factor injected) to CASP RNA-Puzzles formatted PDB.
# Stage 7: invoked as Stage 7 of build_pred.py.
#
# Multi-chain version of scripts/RNAPro/clean_with_rpr.sh.
# Main differences:
#   - Uses convert_cif_to_pdb_assembly.py (no concat split logic needed; already multi-chain)
#   - HETATM (ligand) is dropped at the convert stage (per 9I9W B2R smoke test evaluation)
#   - chain ID is output to PDB as alphabetic (A,B,...). Renaming to numeric (0,1,...)
#     is done at Stage 8 (run_add_casp_header.sh's --chain_remap).
#
# Input:  ${RNAPRO_ASM_WORK}/output_bfac/<tid>/seed_42/predictions/<tid>_sample_K_new.cif
# Output: ${RNAPRO_ASM_WORK}/clean/<tid>/clean/model_<K+1>.pdb
#         (sample_K (0-indexed) -> model_<K+1> (1-indexed))
#
# Processing:
#   Stage 7-A: Batch convert all targets x 5 samples with convert_cif_to_pdb_assembly.py
#              -> ${CLEAN_ROOT}/<tid>/clean/model_K.pdb (alphabetic chain ID preserved, HETATM dropped)
#   Stage 7-B: rna_pdb_tools rpr + element column fix for each model_K.pdb
#
# Usage:
#   bash clean_with_rpr.sh                         # default rnapro_assembly_work
#   bash clean_with_rpr.sh /custom/work
set -u

THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$THIS_DIR/../.." && pwd)"
RNA_TOOLS="${REPO_ROOT}/vendor/rna-tools"
SRC="$THIS_DIR/src"

RNAPRO_ASM_WORK="${1:-${RNAPRO_ASM_WORK:-$THIS_DIR/rnapro_assembly_work}}"
DATA_PATH="${DATA_PATH:-/kaggle/input/stanford-rna-3d-folding-2/}"

if [ ! -d "$RNAPRO_ASM_WORK" ]; then
    echo "ERROR: RNAPRO_ASM_WORK not found: $RNAPRO_ASM_WORK"
    exit 1
fi

OUTPUT_BFAC_DIR="$RNAPRO_ASM_WORK/output_bfac"
CLEAN_ROOT="$RNAPRO_ASM_WORK/clean"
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

# ===== Stage 7-A: cif -> PDB (convert_cif_to_pdb_assembly.py) =====
echo "[clean_with_rpr] Stage 7-A: cif -> PDB (convert_cif_to_pdb_assembly.py, multi-chain)"
mkdir -p "$CLEAN_ROOT"
if ! python "$SRC/convert_cif_to_pdb_assembly.py" \
        --rnapro_out "$OUTPUT_BFAC_DIR" \
        --test_csv "$TEST_CSV" \
        --out_dir "$CLEAN_ROOT" \
        > "$RNAPRO_ASM_WORK/clean.log" 2>&1; then
    echo "ERROR: convert_cif_to_pdb_assembly.py failed (see $RNAPRO_ASM_WORK/clean.log)"
    cat "$RNAPRO_ASM_WORK/clean.log" | tail -20
    exit 1
fi

# silent fail detection
if grep -q "Converting 0 target(s)" "$RNAPRO_ASM_WORK/clean.log"; then
    echo "ERROR: convert_cif_to_pdb_assembly.py found 0 target(s) (silent fail upstream)"
    cat "$RNAPRO_ASM_WORK/clean.log" | tail -10
    exit 1
fi

n_pdbs=$(find "$CLEAN_ROOT" -path "*/clean/model_*.pdb" 2>/dev/null | wc -l)
if [ "$n_pdbs" -eq 0 ]; then
    echo "ERROR: convert_cif_to_pdb_assembly.py produced 0 PDB files in $CLEAN_ROOT"
    cat "$RNAPRO_ASM_WORK/clean.log" | tail -10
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

        # element column repeated-char workaround (same awk as tbm/Protenix/RNAPro)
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

if [ "$count_fail" -gt 0 ] || [ "$count_ok" -eq 0 ]; then
    echo "ERROR: clean_with_rpr.sh: ok=$count_ok fail=$count_fail (no successful models)"
    exit 1
fi
