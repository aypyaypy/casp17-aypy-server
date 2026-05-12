#!/bin/bash
# Thin wrapper (tbm_multimer version) that invokes
# format_utils/format_check.py against casp_submission/ output
# (out/<tid>/casp_submission/model_{1..5}.pdb) in bulk for the 7 R-multimer
# targets.
#
# Effective difference from the tbm_single version: target set is R-multimer
# (7 cases). The parent format_check.py is predictor-agnostic and does not
# need changes.
#
# Expected results (via kaggle-style test_sequences.csv):
#   - 6 homo-multimers (9G4Q/9I9W/9JGM/9MME/9WHV/9ZCC): all expected to PASS
#   - 1 heterodimer (9G4P): PASS if FASTA appearance order matches the
#     sequence concat order, FAIL otherwise (= reveals chain-order issue)
#
# Relation to actual CASP run:
#   - This wrapper builds the reference template from all_sequences in
#     kaggle test_sequences.csv (format_check.py default path)
#   - In the actual CASP run the canonical order is determined by the CASP-
#     supplied query FASTA, so a PASS in this local smoke test does not
#     guarantee production correctness
#   - In production we need Layer 2 (canonical order parser) -> chain_remap.py
#     in between to align predicted PDB chain order to CASP canonical
#
# Usage:
#   bash run_format_check.sh                    # all R-multimer targets
#   bash run_format_check.sh /custom/out_dir    # specify out_dir
set -euo pipefail

THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${1:-$THIS_DIR/out}"
FORMAT_CHECK_CLI="$(cd "$THIS_DIR/../format_utils" && pwd)/format_check.py"

if [ ! -d "$OUT_DIR" ]; then
    echo "ERROR: $OUT_DIR not found. Run build_complex.py / clean_with_rpr.sh / postprocess.py / run_add_casp_header.sh first."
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
