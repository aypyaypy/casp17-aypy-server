#!/bin/bash
# Thin wrapper that adds a CASP TS header to Protenix clean PDBs.
# Adapted to Protenix output structure based on tbm_multimer/run_add_casp_header.sh.
#
# Supported categories:
#   - R-monomer:        force all atom chain IDs to "0" via --rna_chain 0
#   - R-multimer-homo:  inspect actual chain IDs in model_1.pdb and auto-generate alphabetic->numeric mapping
#   - R-multimer-hetero / M-target: derive auth->CASP mapping from TEST_CSV via canonical_chain_mapping.py
#                       (= entity FASTA appearance order in csv all_sequences + entity-type classification)
#
# Inputs:  ${PROTENIX_WORK}/clean_top5.{plain,bpp}/<tid>/clean/model_{1..5}.pdb
#         (multi-seed -> 5 models warp-filtered + ranked by filter_topk.sh)
#         single-seed compat: pass CLEAN_DIR_SUFFIX=clean to use the old clean.{plain,bpp}.
# Outputs: ${PROTENIX_WORK}/casp_submission.{plain,bpp}/<tid>/model_{1..5}.pdb
#
# For each target:
#   1. Determine target category from entities.raw/<tid>.json
#   2. Decide chain-ID rewrite rule per-category branch -> invoke add_casp_header.py
#
# Usage:
#   bash run_add_casp_header.sh                       # default protenix_work
#   bash run_add_casp_header.sh /custom/protenix_work # specify work dir via arg1
#   PROTENIX_WORK=/path bash run_add_casp_header.sh
#   PIPELINES=plain bash run_add_casp_header.sh       # plain only (default: plain bpp)
#   TEST_CSV=/path/to/test_sequences.csv bash run_add_casp_header.sh
#         # ^ Required for R-multimer-hetero / M-target (= source for deriving canonical mapping)
set -uo pipefail

THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HEADER_CLI="$(cd "$THIS_DIR/../format_utils" && pwd)/add_casp_header.py"
MAPPING_CLI="$(cd "$THIS_DIR/../format_utils" && pwd)/canonical_chain_mapping.py"

PROTENIX_WORK="${1:-${PROTENIX_WORK:-$THIS_DIR/protenix_work}}"
PIPELINES="${PIPELINES:-plain bpp}"
# multi-seed: by default, use the output of filter_topk.sh (clean_top5.<pipeline>) as input.
# For single-seed compatibility, switch to CLEAN_DIR_SUFFIX=clean.
CLEAN_DIR_SUFFIX="${CLEAN_DIR_SUFFIX:-clean_top5}"

if [ ! -d "$PROTENIX_WORK" ]; then
    echo "ERROR: protenix_work dir not found: $PROTENIX_WORK"
    exit 1
fi
ENTITIES_RAW_DIR="$PROTENIX_WORK/entities.raw"
if [ ! -d "$ENTITIES_RAW_DIR" ]; then
    echo "ERROR: $ENTITIES_RAW_DIR not found (run prepare_input.py first)"
    exit 1
fi

count_ok=0
count_skip=0

for pipeline in $PIPELINES; do
    CLEAN_ROOT="$PROTENIX_WORK/${CLEAN_DIR_SUFFIX}.$pipeline"
    if [ ! -d "$CLEAN_ROOT" ]; then
        echo "[run_add_casp_header] skip pipeline '$pipeline' (no $CLEAN_ROOT)"
        continue
    fi
    SUB_ROOT="$PROTENIX_WORK/casp_submission.$pipeline"
    pipeline_tag="protenix_$pipeline"
    echo "[run_add_casp_header] pipeline=$pipeline tag=$pipeline_tag in=$CLEAN_ROOT out=$SUB_ROOT"

    for tid_dir in "$CLEAN_ROOT"/*/; do
        [ -d "$tid_dir/clean" ] || continue
        tid="$(basename "$tid_dir")"
        clean_dir="$tid_dir/clean"
        out_sub="$SUB_ROOT/$tid"

        entities_json="$ENTITIES_RAW_DIR/$tid.json"
        if [ ! -f "$entities_json" ]; then
            echo "  [skip] $tid: no entities.raw json"
            count_skip=$((count_skip + 1))
            continue
        fi

        # Category classification (R-monomer / R-multimer / M-target / R-multimer-homo)
        # R-multimer-homo (= homodimer etc.): n_rna_entity=1 + n_rna_total>=2 (= same sequence * N copies)
        #   -> chain order is irrelevant (= simple alphabetic->numeric rename is sufficient)
        # R-multimer-hetero / M-target: canonical chain order depends on CASP query -> currently skipped
        category=$(python3 -c "
import json
ents = json.load(open('$entities_json'))
n_rna_entity = sum(1 for e in ents if e['entity'] == 'rna')
n_rna_total = sum(e['count'] for e in ents if e['entity'] == 'rna')
has_partner = any(e['entity'] in ('protein', 'dna', 'rna.partner') for e in ents)
if has_partner:
    print('M-target')
elif n_rna_entity == 1 and n_rna_total == 1:
    print('R-monomer')
elif n_rna_entity == 1 and n_rna_total >= 2:
    print('R-multimer-homo')
else:
    print('R-multimer-hetero')
")

        if [ "$category" = "R-monomer" ]; then
            # R-monomer: force-rename chain to "0"
            python "$HEADER_CLI" \
                --target "$tid" \
                --src_dir "$clean_dir" \
                --out_dir "$out_sub" \
                --pipeline "$pipeline_tag" \
                --category R-monomer \
                --rna_chain 0
            count_ok=$((count_ok + 1))
        elif [ "$category" = "R-multimer-homo" ]; then
            # R-multimer-homo (homodimer etc.): inspect actual chain IDs in clean_dir/model_1.pdb
            # and auto-generate mapping alphabetic A,B,C,... -> numeric 0,1,2,...
            # Since it is homo, chain order has no meaning; just renaming satisfies CASP rules.
            ref_pdb="$clean_dir/model_1.pdb"
            if [ ! -f "$ref_pdb" ]; then
                echo "  [skip] $tid: ref model_1.pdb not found"
                count_skip=$((count_skip + 1))
                continue
            fi
            mapping=$(python3 -c "
chains = []
with open('$ref_pdb') as f:
    for line in f:
        if line.startswith('ATOM') or line.startswith('HETATM'):
            ch = line[21:22]
            if ch not in chains:
                chains.append(ch)
print(','.join(f'{c}={i}' for i, c in enumerate(chains)))
")
            echo "  [R-multimer-homo] $tid: chain remap = $mapping"
            python "$HEADER_CLI" \
                --target "$tid" \
                --src_dir "$clean_dir" \
                --out_dir "$out_sub" \
                --pipeline "$pipeline_tag" \
                --category R-multimer \
                --chain_remap "$mapping"
            count_ok=$((count_ok + 1))
        elif [ "$category" = "R-multimer-hetero" ] || [ "$category" = "M-target" ]; then
            # R-multimer-hetero / M-target: trust the all_sequences FASTA order in TEST_CSV
            # and derive the auth -> CASP chain ID mapping via canonical_chain_mapping.py.
            # CASP rules:
            #   RNA      -> numeric (0,1,2,...) in entity FASTA appearance order
            #   protein  -> alphabetic (A,B,C,...) in entity FASTA appearance order
            #   DNA      -> alphabetic (= not explicit in CASP rules, conservative choice)
            if [ -z "${TEST_CSV:-}" ]; then
                echo "  [skip] $tid: TEST_CSV env not set (= $category requires mapping derivation from csv)"
                count_skip=$((count_skip + 1))
                continue
            fi
            # Compose with protenix2auth_mapping so the chain_remap is keyed by
            # Protenix output chain IDs (= what add_casp_header.py sees in PDB),
            # not by csv auth IDs. For RNA-only R-multimer-hetero targets the
            # two systems coincide, so this is identity; for M-targets (mixed
            # entity types) it prevents the protein / DNA chain ID collision
            # observed in 9JFO smoke testing.
            P2A_JSON="$PROTENIX_WORK/protenix2auth_mapping/${tid}.json"
            p2a_args=()
            if [ -f "$P2A_JSON" ]; then
                p2a_args=(--protenix2auth_mapping "$P2A_JSON")
            else
                echo "  [warn] $tid: $P2A_JSON missing, falling back to auth-keyed mapping"
            fi
            mapping=$(python3 "$MAPPING_CLI" \
                --test_csv "$TEST_CSV" --target_id "$tid" "${p2a_args[@]}" 2>&1)
            mapping_ec=$?
            if [ $mapping_ec -ne 0 ] || [ -z "$mapping" ]; then
                echo "  [skip] $tid: canonical mapping derivation failed (ec=$mapping_ec): $mapping"
                count_skip=$((count_skip + 1))
                continue
            fi
            # Pass category to add_casp_header.py (= it accepts R-multimer-hetero/M-target directly)
            echo "  [$category] $tid: chain remap = $mapping"
            python "$HEADER_CLI" \
                --target "$tid" \
                --src_dir "$clean_dir" \
                --out_dir "$out_sub" \
                --pipeline "$pipeline_tag" \
                --category "$category" \
                --chain_remap "$mapping"
            count_ok=$((count_ok + 1))
        else
            echo "  [skip] $tid: category=$category (= unsupported category)"
            count_skip=$((count_skip + 1))
            continue
        fi
    done
done

echo ""
echo "[run_add_casp_header] summary: ok=$count_ok skip=$count_skip"
