#!/usr/bin/env python3
"""Parser that uses Template.<TID>.pdb (CASP-official distribution) as primary input to resolve target assembly entities.

Background:
    The CASP-official fasta is shipped as a single entry, so homodimers (R2303/R2305 etc.) appear
    as a single entry like `>R2303 0 84 residues,|` with stoichiometry dropped. The official server
    sends a separate query variable `STOICHIOMETRY` via another channel, which is not reflected in
    the organizer-provided test_sequences.csv, where stoichiometry reads "A:1".

    Meanwhile, the `Template.<TID>.pdb` distributed by CASP as a placeholder for format check
    authoritatively encodes the chain layout, sequence per chain, and chain-ID typing
    (numeric = RNA, alphabetic = protein/DNA). Using this as the primary input lets us recover
    the stoichiometry without relying on the csv.

Output structure (compatible with entity_utils.resolve_entities()):
    list[dict]: each dict has the following keys.
        - seq: str               1-letter sequence (RNA: A/C/G/U, protein: 1-letter,
                                  DNA: A/C/G/T canonicalized)
        - chain_symbol_auth: str synthetic alphabetic label assigned to the first chain in
                                  the entity (= the X in `[auth X]` of the generated FASTA).
                                  Alphabetic, by CASP-canonical / kaggle shared convention.
        - entity: str            "rna" | "protein" | "dna"
                                  (rna.partner does not appear when sourced from Template.pdb)
        - count: int             number of chains with the same sequence (= >=2 for homo)
        - chain_ids_template: list[str]  chain ID appearance order in Template.pdb
                                  (= expected chain IDs in the submitted PDB. RNA=numeric/protein=alphabetic)
        - chain_labels: list[str]        synthetic alphabetic labels used in the generated FASTA's
                                  Chains field (A,B,C,... numbered across all entities)

CLI:
    python template_pdb_parser.py --template /path/to/Template.R2305.pdb
    python template_pdb_parser.py --template Template.R2305.pdb --target_id R2305
    python template_pdb_parser.py --template Template.R2305.pdb --out_json result.json

API import:
    from input_parser.template_pdb_parser import (
        resolve_entities_from_template,
        classify_target,
        to_stoichiometry,
        to_all_sequences_fasta,
    )
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import OrderedDict
from typing import OrderedDict as TOrderedDict


# --- residue type maps ---

# Standard RNA (1-letter resname)
RNA_RESNAMES: set[str] = {"A", "C", "G", "U"}

# Standard DNA (2-letter resname). CASP rules state `Modified nucleotides treated as
# unmodified`, but DNA must be tracked as a different entity type so the distinction
# is preserved.
DNA_RESNAMES: set[str] = {"DA", "DC", "DG", "DT"}

# Non-standard (modified) NA. Template.pdb usually only carries canonicals, but as a
# safety net we keep a canonicalization map (CASP rules: modified -> unmodified treatment,
# rules_format.md L281).
MODIFIED_TO_CANONICAL_NA: dict[str, str] = {
    "PSU": "U", "5MU": "U", "OMU": "U", "4SU": "U", "BRU": "U", "H2U": "U",
    "M2G": "G", "1MG": "G", "7MG": "G", "OMG": "G", "2MG": "G", "YYG": "G",
    "5MC": "C", "OMC": "C", "4OC": "C",
    "1MA": "A", "M2A": "A", "I": "A", "6MA": "A", "A2M": "A",
    "B8H": "U",   # 5-bromo family (appears in PDB 9ZCC)
    "T": "U",     # safety net for T (DNA T) written in an RNA context
    "DU": "U",    # DNA-U
}

# Protein standard 20 + selenocysteine/pyrrolysine + selenomethionine (3-letter -> 1-letter)
PROTEIN_3TO1: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D",
    "CYS": "C", "GLU": "E", "GLN": "Q", "GLY": "G",
    "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
    "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "SEC": "U", "PYL": "O", "MSE": "M",
}


# --- core parsing ---

def parse_template_pdb(template_path: str) -> "TOrderedDict[str, list[tuple[int, str]]]":
    """Parse the Template PDB and return resname rows per chain.

    Preserves the chain appearance order in the PDB (ATOM record order). For each unique
    (chain, resid) pair only the first occurrence is kept (= duplicates from multi-atom
    records are ignored).

    Returns:
        OrderedDict[chain_id, list[(resid, resname_3char)]]
    """
    chains: "TOrderedDict[str, list]" = OrderedDict()
    seen: dict[tuple[str, int], None] = {}
    with open(template_path) as f:
        for line in f:
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            chain_id = line[21:22].strip() or "_"
            try:
                resid = int(line[22:26])
            except ValueError:
                continue
            resname = line[17:20].strip()
            if not resname:
                continue
            key = (chain_id, resid)
            if key in seen:
                continue
            seen[key] = None
            chains.setdefault(chain_id, []).append((resid, resname))

    # Sort residues within each chain by ascending resid (safety net if PDB is out of order)
    for c in chains:
        chains[c].sort()
    return chains


def classify_chain(rows: list[tuple[int, str]]) -> tuple[str, str]:
    """Classify the entity type and 1-letter sequence from a single chain's residue list.

    Logic (majority vote):
      - For each residue, tally whether it matches RNA / DNA / protein
      - Adopt the type covering at least half the residues (priority RNA / DNA / protein)
      - If canonicalization fails (= entirely unknown), return entity_type="unknown"

    RNA: A/C/G/U + modified -> canonicalize
    DNA: DA/DC/DG/DT -> A/C/G/T (CASP rules: modified -> unmodified treatment, but
         DNA backbone is preserved)
    protein: 3-letter -> 1-letter (PROTEIN_3TO1); unknown -> "X"
    """
    if not rows:
        return "unknown", ""

    rna_count = sum(1 for _, rn in rows
                    if rn in RNA_RESNAMES or rn in MODIFIED_TO_CANONICAL_NA)
    dna_count = sum(1 for _, rn in rows if rn in DNA_RESNAMES)
    protein_count = sum(1 for _, rn in rows if rn in PROTEIN_3TO1)

    n = len(rows)
    half = (n + 1) // 2

    if rna_count >= half and rna_count >= dna_count and rna_count >= protein_count:
        chars = []
        for _, rn in rows:
            if rn in RNA_RESNAMES:
                chars.append(rn)
            elif rn in MODIFIED_TO_CANONICAL_NA:
                chars.append(MODIFIED_TO_CANONICAL_NA[rn])
            else:
                chars.append("N")
        return "rna", "".join(chars)

    if dna_count >= half and dna_count >= protein_count:
        chars = []
        for _, rn in rows:
            if rn in DNA_RESNAMES:
                chars.append(rn[1])  # DA->A, DC->C, DG->G, DT->T
            elif rn in MODIFIED_TO_CANONICAL_NA:
                chars.append(MODIFIED_TO_CANONICAL_NA[rn])
            else:
                chars.append("N")
        return "dna", "".join(chars)

    if protein_count >= half:
        chars = [PROTEIN_3TO1.get(rn, "X") for _, rn in rows]
        return "protein", "".join(chars)

    return "unknown", ""


def resolve_entities_from_template(template_path: str) -> list[dict]:
    """Resolve the entity list from Template.pdb.

    Chains with the same (entity_type, seq) are merged into one entity (count incremented).
    Preserves Template's chain appearance order: each new entity is created on first sight,
    and subsequent same-sequence chains bump count + append to chain_ids_template + chain_labels.

    chain_labels (synthetic alphabetic A, B, C...) are **numbered across all entities**
    (= 2 chains in entity 0 -> A,B; 1 chain in entity 1 -> C,...). This avoids the same label
    appearing in multiple entities of the generated FASTA.

    Returns: list[dict] (see module docstring for keys)
    """
    pdb_chains = parse_template_pdb(template_path)
    if not pdb_chains:
        return []

    entities: list[dict] = []
    key_to_idx: dict[tuple[str, str], int] = {}
    label_counter = 0  # cross-entity counter (A=0, B=1, ...)

    def label_for(idx: int) -> str:
        # 0..25 -> A..Z; 26+ -> AA, AB, ... (CASP doesn't expect >26 chains
        # but a 2-char fallback is provided just in case)
        if idx < 26:
            return chr(ord("A") + idx)
        return chr(ord("A") + idx // 26 - 1) + chr(ord("A") + idx % 26)

    for chain_id, rows in pdb_chains.items():
        ent_type, seq = classify_chain(rows)
        if ent_type == "unknown" or not seq:
            # Warning emitted to stderr by the CLI side
            continue

        key = (ent_type, seq)
        chain_label = label_for(label_counter)
        label_counter += 1

        if key in key_to_idx:
            ent = entities[key_to_idx[key]]
            ent["count"] += 1
            ent["chain_ids_template"].append(chain_id)
            ent["chain_labels"].append(chain_label)
        else:
            ent = {
                "seq": seq,
                "chain_symbol_auth": chain_label,
                "entity": ent_type,
                "count": 1,
                "chain_ids_template": [chain_id],
                "chain_labels": [chain_label],
            }
            key_to_idx[key] = len(entities)
            entities.append(ent)
    return entities


# --- derived utilities ---

def classify_target(entities: list[dict]) -> str:
    """Determine target category from entity list.

    - R-monomer        : 1 RNA entity, count=1
    - R-multimer-homo  : 1 RNA entity, count>=2
    - R-multimer-hetero: 2+ RNA entities (no protein/DNA)
    - M-target         : contains a protein or DNA entity (RNA-protein/DNA hybrid)
    - unknown          : none of the above (empty entity list, etc.)
    """
    rna_entities = [e for e in entities if e["entity"] == "rna"]
    has_protein = any(e["entity"] == "protein" for e in entities)
    has_dna = any(e["entity"] == "dna" for e in entities)

    if has_protein or has_dna:
        return "M-target"
    if not rna_entities:
        return "unknown"
    if len(rna_entities) == 1:
        return "R-monomer" if rna_entities[0]["count"] == 1 else "R-multimer-homo"
    return "R-multimer-hetero"


def to_stoichiometry(entities: list[dict]) -> str:
    """Build the CASP/kaggle-compatible stoichiometry string ("A:2;B:1" form).

    Each entity's chain_symbol_auth (= first chain_label) and count joined by ";".
    Entity order follows Template.pdb appearance.
    """
    if not entities:
        return ""
    return ";".join(f"{ent['chain_symbol_auth']}:{ent['count']}" for ent in entities)


def to_all_sequences_fasta(target_id: str, entities: list[dict]) -> str:
    """Build the CASP-canonical FASTA string (for the all_sequences column of test_sequences.csv).

    Format:
        >TID_<i>|Chain(s) <label>[auth <label>], <label>[auth <label>]|<type description>|
        SEQUENCE

    - i is the entity number (1-indexed, in Template appearance order)
    - <label> is each chain_label inside the entity (= synthetic alphabetic, numbered across all entities)
    - The auth in `[auth <label>]` uses the same label (= matches kaggle FASTA convention,
      so `entity_utils._parse_fasta_official` extracts chain ID via `[auth X]`)
    - description is a simple tag based on entity type plus a note that it came from Template

    Generation example (R2305 homodimer, 105 nt unique):
        >R2305_1|Chains A[auth A], B[auth B]|RNA (auto from Template.pdb)|
        GCGCCGGAGG...

    Generation example (R2306 monomer, 100 nt):
        >R2306_1|Chain A[auth A]|RNA (auto from Template.pdb)|
        GGACGCCCGG...
    """
    type_desc_map = {"rna": "RNA", "protein": "protein", "dna": "DNA"}
    lines: list[str] = []
    for i, ent in enumerate(entities, start=1):
        labels = ent["chain_labels"]
        chains_kw = "Chain" if len(labels) == 1 else "Chains"
        chain_descs = ", ".join(f"{lbl}[auth {lbl}]" for lbl in labels)
        type_desc = type_desc_map.get(ent["entity"], ent["entity"])
        lines.append(
            f">{target_id}_{i}|{chains_kw} {chain_descs}|"
            f"{type_desc} (auto from Template.pdb)|"
        )
        lines.append(ent["seq"])
    return "\n".join(lines) + "\n"


# --- CLI ---

def _infer_target_id_from_filename(template_path: str) -> str | None:
    bn = os.path.basename(template_path)
    if bn.startswith("Template.") and bn.endswith(".pdb"):
        return bn[len("Template."):-len(".pdb")]
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--template", type=str, required=True,
                    help="Template.<TID>.pdb path (CASP-official distribution)")
    ap.add_argument("--target_id", type=str, default=None,
                    help="target ID (default: inferred from Template filename = "
                         "expects Template.<TID>.pdb form)")
    ap.add_argument("--out_json", type=str, default=None,
                    help="output JSON path (default: stdout)")
    args = ap.parse_args()

    if not os.path.isfile(args.template):
        sys.exit(f"ERROR: Template not found: {args.template}")

    if args.target_id is None:
        args.target_id = _infer_target_id_from_filename(args.template)
        if args.target_id is None:
            sys.exit(
                f"ERROR: cannot infer target_id from filename: "
                f"{os.path.basename(args.template)}; supply --target_id"
            )

    pdb_chains = parse_template_pdb(args.template)
    entities = resolve_entities_from_template(args.template)

    # Detect unknown chains (= classify failed): warn to stderr only
    classified_chain_ids: set[str] = set()
    for ent in entities:
        for cid in ent["chain_ids_template"]:
            classified_chain_ids.add(cid)
    unknown_chains = [c for c in pdb_chains if c not in classified_chain_ids]
    if unknown_chains:
        print(
            f"WARNING: {len(unknown_chains)} chain(s) could not be classified "
            f"(skipped from entity resolution): {unknown_chains}",
            file=sys.stderr,
        )

    category = classify_target(entities)
    sto = to_stoichiometry(entities)
    fasta = to_all_sequences_fasta(args.target_id, entities)

    result = {
        "target_id": args.target_id,
        "template_path": os.path.abspath(args.template),
        "category": category,
        "stoichiometry": sto,
        "all_sequences": fasta,
        "n_chains_template": len(pdb_chains),
        "chain_ids_template": list(pdb_chains.keys()),
        "entities": entities,
    }
    out = json.dumps(result, indent=2, ensure_ascii=False)

    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w") as f:
            f.write(out)
        print(f"[template_pdb_parser] wrote {args.out_json}")
    else:
        print(out)


if __name__ == "__main__":
    main()
