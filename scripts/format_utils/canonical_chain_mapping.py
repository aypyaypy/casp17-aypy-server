#!/usr/bin/env python3
"""Deterministically derive the CASP canonical chain ID mapping from the organizer-provided csv.

Helper that fills Layer 2 (= chain canonical ordering for R-multimer-hetero / M-target).
The csv `all_sequences` column (FASTA appearance order) is the primary source;
`stoichiometry` / `rna_auth_chain_ids` / `protein_sequences` are used as reinforcement
and cross-checks.

CASP rule (rules_format.md L260-264, L324-326):
  - RNA      chain -> numeric (= 0, 1, 2, ...) in entity FASTA appearance order
  - protein  chain -> alphabetic (= A, B, C, ...) in entity FASTA appearance order
  - DNA      chain -> not explicitly specified by CASP rules; safe default = alphabetic

Validation (= M2320, 2026-05-10):
  csv all_sequences:
    >M2320_1|Chain A[auth A]|RNA|  (721 nt)
    >M2320_2|Chain B[auth B]|RNA|  (10 nt)
  -> mapping = {"A": "0", "B": "1"}
  -> Matches the chain block order in Template.M2320.pdb (chain '0' 721 nt -> chain '1' 10 nt)

CLI usage:
  python canonical_chain_mapping.py --test_csv <CSV> --target_id <TID>
  -> "A=0,B=1" form on stdout (= directly usable as add_casp_header.py --chain_remap)

Python module:
  from canonical_chain_mapping import derive_chain_mapping
  m = derive_chain_mapping(test_csv, target_id)
  # -> {"A": "0", "B": "1", ...}
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Dict

import pandas as pd

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS_DIR)
from entity_utils import (  # noqa: E402
    _parse_fasta_official,
    _parse_stoichiometry,
    _classify_partner_chain,
)


def derive_chain_mapping(test_csv: str, target_id: str) -> Dict[str, str]:
    """Build a mapping from auth chain ID -> CASP canonical chain ID for one csv row.

    Args:
        test_csv: organizer-provided test_sequences.csv path
        target_id: target_id to filter (= csv row select)

    Returns:
        dict[str, str]: e.g. {"A": "0", "B": "1"} (= R-multimer-hetero RNA-RNA)
                       e.g. {"A": "0", "B": "A"}  (= M-target, RNA + protein)

    Raises:
        ValueError: target missing, or csv consistency check detects a contradiction
    """
    if not os.path.isfile(test_csv):
        raise FileNotFoundError(f"test_csv not found: {test_csv}")
    df = pd.read_csv(test_csv)
    rows = df[df["target_id"] == target_id]
    if len(rows) == 0:
        raise ValueError(f"target {target_id!r} not found in {test_csv}")
    row = rows.iloc[0]

    all_seq = str(row["all_sequences"])
    sto = str(row["stoichiometry"])

    # Entity classification (= follow entity_utils._classify_partner_chain logic)
    parsed = _parse_fasta_official(all_seq)        # {primary_auth: (seq, [auths...])}
    sto_cnt = _parse_stoichiometry(sto)            # {symbol: count}

    rna_counter = 0       # 0, 1, 2, ...
    alphabetic_counter = 0  # A, B, C, ...
    mapping: Dict[str, str] = {}
    trace: list = []        # (auth, kind, casp_id) for debug

    # parsed is a dict (Python 3.7+ preserves insertion order) -> FASTA appearance order
    for primary, (seq, auth_chain_ids) in parsed.items():
        if primary in sto_cnt:
            kind = "rna"
            n_copy = sto_cnt[primary]
        else:
            # Not in stoichiometry = partner (protein/dna/rna.partner)
            kind = _classify_partner_chain(seq)
            n_copy = 1

        # Assign a CASP chain ID to each copy's auth ID
        # auth_chain_ids = ["A"] (single), ["A", "B"] (homodimer with 2 chains in 1 entity), etc.
        # If n_copy differs from len(auth_chain_ids), prefer len(auth_chain_ids)
        for ci in range(n_copy):
            if ci < len(auth_chain_ids):
                auth = auth_chain_ids[ci]
            else:
                # stoichiometry copy count > len(auth_chain_ids) (= csv consistency issue)
                # -> fall back to primary auth, only emit a warning
                auth = primary
                print(
                    f"  [warn] {target_id} entity {primary!r} copy {ci}: "
                    f"len(auth_chain_ids) {len(auth_chain_ids)} < n_copy {n_copy}, "
                    f"falling back to primary {primary!r}",
                    file=sys.stderr,
                )

            if kind in ("rna", "rna.partner"):
                casp_id = str(rna_counter)
                rna_counter += 1
            else:  # protein, dna
                casp_id = chr(ord("A") + alphabetic_counter)
                alphabetic_counter += 1

            if auth in mapping:
                raise ValueError(
                    f"duplicate auth chain ID {auth!r} in mapping (= the same auth "
                    f"appearing in multiple entities of csv all_sequences?)"
                )
            mapping[auth] = casp_id
            trace.append((auth, kind, casp_id))

    # Reinforcement check: cross-check the rna_auth_chain_ids column with the auth list of RNA chains
    rna_auth_csv = str(row.get("rna_auth_chain_ids", ""))
    if rna_auth_csv and rna_auth_csv.lower() != "nan":
        rna_auth_csv_set = set(a.strip() for a in rna_auth_csv.split(";") if a.strip())
        rna_auth_derived_set = {
            a for a, c in mapping.items() if c.isdigit()
        }
        if rna_auth_csv_set != rna_auth_derived_set:
            raise ValueError(
                f"rna_auth_chain_ids mismatch:\n"
                f"  csv:     {sorted(rna_auth_csv_set)}\n"
                f"  derived: {sorted(rna_auth_derived_set)}\n"
                f"  trace:   {trace}"
            )

    return mapping


def _compose_with_protenix2auth(
    auth_to_canonical: Dict[str, str],
    protenix2auth_mapping_json: str,
) -> Dict[str, str]:
    """Compose `auth -> canonical` with `protenix_output -> auth` to obtain
    `protenix_output -> canonical`.

    The `protenix_output_id -> auth_id` bridge is required because Protenix
    labels output chains by the order of `sequences[]` in the JSON it
    consumes (= A, B, C, D, ...), which does NOT necessarily match the
    auth chain IDs of the original entities (e.g. for M-target 9JFO the
    RNA's auth ID is `F` while Protenix outputs it as chain `A`). Without
    the bridge, `add_casp_header.py` applies the auth-keyed mapping
    against Protenix's chain IDs and either no-ops or, worse, collides
    two entities into one chain ID.

    Args:
        auth_to_canonical: mapping returned by `derive_chain_mapping()`
            (e.g. `{"F": "0", "A": "A", "C": "B", "D": "C"}`).
        protenix2auth_mapping_json: path to the json emitted by
            prepare_input.py (= `protenix2auth_mapping/<tid>.json`).

    Returns:
        protenix_output_id -> canonical_id (e.g.
        `{"A": "0", "B": "A", "C": "B", "D": "C"}`).
    """
    import json
    if not os.path.isfile(protenix2auth_mapping_json):
        raise FileNotFoundError(
            f"protenix2auth_mapping json not found: {protenix2auth_mapping_json}"
        )
    with open(protenix2auth_mapping_json) as f:
        entries = json.load(f)
    protenix2auth: Dict[str, str] = {}
    for entry in entries:
        sym = entry.get("protenix2auth_symbol", {})
        for prot_id, auth_id in sym.items():
            if prot_id in protenix2auth:
                raise ValueError(
                    f"duplicate Protenix output chain {prot_id!r} in "
                    f"{protenix2auth_mapping_json}"
                )
            protenix2auth[prot_id] = auth_id

    composed: Dict[str, str] = {}
    for prot_id, auth_id in protenix2auth.items():
        if auth_id not in auth_to_canonical:
            # The auth chain isn't present in the auth->canonical mapping
            # (likely because canonical_chain_mapping excluded it for some
            # reason, e.g. ligand or unknown entity). Skip silently.
            continue
        composed[prot_id] = auth_to_canonical[auth_id]
    return composed


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--test_csv", required=True,
                    help="organizer-provided test_sequences.csv")
    ap.add_argument("--target_id", required=True,
                    help="target_id of interest")
    ap.add_argument("--format", choices=["kv", "json"], default="kv",
                    help="output format: kv='A=0,B=1' / json='{\"A\":\"0\",\"B\":\"1\"}'")
    ap.add_argument("--protenix2auth_mapping", default=None,
                    help="Optional path to protenix2auth_mapping/<tid>.json "
                         "(emitted by prepare_input.py). When supplied, the "
                         "returned mapping is composed to "
                         "protenix_output_id -> canonical_id instead of "
                         "auth_id -> canonical_id. This is the form that "
                         "add_casp_header.py expects because the PDB it "
                         "rewrites carries Protenix output chain IDs, not "
                         "auth IDs.")
    args = ap.parse_args()

    mapping = derive_chain_mapping(args.test_csv, args.target_id)
    if args.protenix2auth_mapping is not None:
        mapping = _compose_with_protenix2auth(mapping, args.protenix2auth_mapping)

    if args.format == "kv":
        print(",".join(f"{k}={v}" for k, v in mapping.items()))
    else:
        import json
        print(json.dumps(mapping))


if __name__ == "__main__":
    main()
