#!/usr/bin/env python3
"""Generic PDB chain ID remap + (default) block reorder.

Predictor-agnostic Layer 1 tool:
- Input: a prediction PDB + mapping info (old chain ID -> new chain ID)
- Output: PDB with the chain ID column rewritten per the mapping
- (default) Reorder chain blocks in natural-sort order of the post-mapping new chain IDs
- Renumber ATOM serial from 1
- Preserve the CASP TS header (PFRMAT/TARGET/AUTHOR/METHOD/MODEL/PARENT)

Mapping can be supplied two ways (mutually exclusive, one required):

  Mode A (CSV inline):    --mapping "old=new,old=new,..."
                          Example: --mapping "0=1,1=0,A=B"
                          Easy to type at the CLI for early manual operation
  Mode B (JSON file):     --mapping_json /path/to/mapping.json
                          Example (mapping.json):
                            {"0": "1", "1": "0"}
                          The format produced by an upstream auto-parser (future work)

Invocation examples:

  # Heterodimer 9G4P: swap chains 0 and 1
  python chain_remap.py \\
      --input  out/9G4P/casp_submission/model_1.pdb \\
      --output out/9G4P/casp_submission_aligned/model_1.pdb \\
      --mapping "0=1,1=0"

  # M-target: keep protein, swap RNA
  python chain_remap.py \\
      --input  out/M0001/casp_submission/model_1.pdb \\
      --output out/M0001/casp_submission_aligned/model_1.pdb \\
      --mapping "A=A,B=B,0=1,1=0"

  # JSON path (typical case after auto-parser is wired up)
  python chain_remap.py \\
      --input  in.pdb \\
      --output out.pdb \\
      --mapping_json /tmp/9G4P_mapping.json

Mapping can express trimer-or-larger and protein-RNA-mixed (M-target) cases as any string -> string.
The chain ID value range (RNA=numeric / protein=alphabetic) is the caller's responsibility; this
tool does not enforce CASP rules and applies the supplied mapping mechanically.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import Optional


# =============================================================================
# Mapping parsers (Mode A / Mode B)
# =============================================================================

def _parse_csv_mapping(s: str) -> dict[str, str]:
    """'A=B,0=1' -> {'A': 'B', '0': '1'}"""
    mapping: dict[str, str] = {}
    for kv in s.split(","):
        kv = kv.strip()
        if not kv:
            continue
        if "=" not in kv:
            raise SystemExit(f"--mapping element must be 'old=new', got: {kv!r}")
        k, v = kv.split("=", 1)
        k, v = k.strip(), v.strip()
        if len(k) != 1 or len(v) != 1:
            raise SystemExit(
                f"--mapping key/value must be 1 char (PDB chain ID column), "
                f"got: {k!r}={v!r}"
            )
        if k in mapping:
            raise SystemExit(f"duplicate mapping key: {k!r}")
        mapping[k] = v
    if not mapping:
        raise SystemExit("--mapping resolved to empty dict")
    return mapping


def _parse_json_mapping(path: str) -> dict[str, str]:
    """JSON file -> dict[str, str]; key/value must be 1 char each, otherwise error."""
    if not os.path.exists(path):
        raise SystemExit(f"--mapping_json not found: {path}")
    with open(path) as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise SystemExit(f"mapping JSON must be an object, got: {type(raw).__name__}")
    mapping: dict[str, str] = {}
    for k, v in raw.items():
        k_str = str(k)
        v_str = str(v)
        if len(k_str) != 1 or len(v_str) != 1:
            raise SystemExit(
                f"mapping key/value must be 1 char, got: {k_str!r}={v_str!r}"
            )
        mapping[k_str] = v_str
    if not mapping:
        raise SystemExit("mapping JSON resolved to empty dict")
    return mapping


# =============================================================================
# Natural sort helper (for --reorder_blocks)
# =============================================================================

def _natural_key(s: str):
    """Key function that sorts '0','1',...,'9','A','B',... naturally.

    Numbers come first, then letters (respecting the CASP convention
    RNA=numeric / protein=alphabetic).
    """
    if s.isdigit():
        return (0, int(s))
    return (1, s)


# =============================================================================
# PDB parser (lightweight, line-oriented)
# =============================================================================

# CASP TS header records (= metadata appearing before the chain blocks)
_HEADER_PREFIXES = (
    "PFRMAT", "TARGET", "AUTHOR", "METHOD", "REMARK",
    "MODEL ", "PARENT", "STOICH",
)


def _parse_pdb_blocks(in_path: str) -> tuple[list[str], dict[str, list[str]], list[str]]:
    """Split a PDB into 3 groups:

    headers  : header lines before ATOM begins (PFRMAT/TARGET/AUTHOR/METHOD/MODEL/PARENT etc.)
    blocks   : chain ID -> list of ATOM/HETATM/TER lines belonging to that chain
    footers  : lines after the last ATOM (END/ENDMDL/others)

    Chain block boundaries are detected via TER lines and chain-column (col 22) changes.
    """
    headers: list[str] = []
    blocks: dict[str, list[str]] = {}
    footers: list[str] = []
    current_chain: Optional[str] = None
    seen_atom = False

    with open(in_path) as f:
        for line in f:
            if line.startswith(("ATOM", "HETATM")):
                seen_atom = True
                if len(line) > 21:
                    chain_id = line[21]
                    blocks.setdefault(chain_id, []).append(line)
                    current_chain = chain_id
                else:
                    # Malformed ATOM line (does not reach col 22) -> treat as footers
                    footers.append(line)
            elif line.startswith("TER"):
                if current_chain is not None:
                    blocks[current_chain].append(line)
                else:
                    footers.append(line)
            elif line.startswith(("END", "ENDMDL")):
                footers.append(line)
            elif not seen_atom:
                # Before ATOM begins = header region
                headers.append(line)
            else:
                # Non-ATOM lines after ATOM begins (REMARK etc.) go to footers
                footers.append(line)
    return headers, blocks, footers


# =============================================================================
# Core remap
# =============================================================================

class ChainRemapError(Exception):
    pass


def remap_pdb_chains(
    input_path: str,
    output_path: str,
    mapping: dict[str, str],
    reorder_blocks: bool = True,
    strict: bool = True,
) -> dict:
    """Rewrite the chain ID column of a PDB per the mapping + reorder chain blocks naturally.

    Args:
        mapping: {old_chain_id: new_chain_id}
        reorder_blocks: True -> reorder chain blocks in natural-sort order of the post-mapping
            new chain IDs. False -> preserve original appearance order.
        strict: True -> raise ChainRemapError if a chain in the PDB is missing from mapping.
            False -> chains missing from mapping are **kept under their original chain ID**.

    Returns:
        stats dict (n_atoms_rewritten, n_chains_input, n_chains_output, dropped_chains)
    """
    headers, blocks, footers = _parse_pdb_blocks(input_path)
    input_chains = list(blocks.keys())

    # How to handle chains missing from mapping
    if strict:
        unmapped = [ch for ch in input_chains if ch not in mapping]
        if unmapped:
            raise ChainRemapError(
                f"chain(s) {unmapped} in PDB have no mapping. "
                f"Either add them to --mapping (use 'X=X' to keep as-is) or "
                f"pass --no_strict (chains keep their original IDs)."
            )
        effective_mapping = dict(mapping)
    else:
        # Non-strict: chains missing from mapping use identity (X=X)
        effective_mapping = {ch: mapping.get(ch, ch) for ch in input_chains}

    # Verify the mapping does not produce duplicate new chain IDs
    new_ids = list(effective_mapping.values())
    if len(set(new_ids)) != len(new_ids):
        # Duplicate new chain IDs would fail format_check, so abort early
        dups = [v for v in set(new_ids) if new_ids.count(v) > 1]
        raise ChainRemapError(
            f"mapping produces duplicate new chain IDs: {dups}. "
            f"Each chain must have a unique new ID."
        )

    # Decide chain block emission order
    pairs = [(old, effective_mapping[old]) for old in input_chains]
    if reorder_blocks:
        # Natural sort order of new chain ID
        pairs.sort(key=lambda kv: _natural_key(kv[1]))
    # else: preserve input PDB chain appearance order

    # Write PDB: header -> reordered chain blocks (with chain ID rewrite + serial renumber) -> footer
    n_atoms_rewritten = 0
    with open(output_path, "w") as f:
        for h in headers:
            f.write(h)
        atom_serial = 1
        for old_id, new_id in pairs:
            for line in blocks[old_id]:
                rec = line[:6].rstrip()
                if rec in ("ATOM", "HETATM"):
                    # Rewrite serial column (cols 7-11, 0-based 6-10) and chain column (col 22, 0-based 21)
                    new_line = (
                        line[:6]
                        + f"{atom_serial:>5d}"
                        + line[11:21]
                        + new_id
                        + line[22:]
                    )
                    f.write(new_line)
                    atom_serial += 1
                    n_atoms_rewritten += 1
                elif rec == "TER":
                    # TER: rewrite serial + chain columns only (preserve residue info)
                    new_line = (
                        line[:6]
                        + f"{atom_serial:>5d}"
                        + line[11:21]
                        + new_id
                        + line[22:]
                    )
                    f.write(new_line)
                    atom_serial += 1
                else:
                    f.write(line)
        # Append footer (END / ENDMDL / etc.) verbatim at the end
        for fl in footers:
            f.write(fl)

    return {
        "n_atoms_rewritten": n_atoms_rewritten,
        "n_chains_input": len(input_chains),
        "n_chains_output": len(pairs),
        "input_order": input_chains,
        "output_order": [new_id for _, new_id in pairs],
        "mapping_applied": effective_mapping,
    }


# =============================================================================
# Entrypoint
# =============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", required=True, help="input prediction PDB")
    ap.add_argument("--output", required=True, help="output PDB (after chain remap)")

    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--mapping", type=str, default=None,
                     help='Mode A: CSV inline mapping. Example: "0=1,1=0,A=B"')
    grp.add_argument("--mapping_json", type=str, default=None,
                     help='Mode B: JSON file. Example: {"0":"1","1":"0"}')

    ap.add_argument("--no_reorder_blocks", action="store_true",
                    help="default reorders blocks by natural sort of new chain IDs. "
                         "With this flag, preserve the input PDB's chain appearance order.")
    ap.add_argument("--no_strict", action="store_true",
                    help="default errors on a chain missing from mapping. With this flag, "
                         "chains missing from mapping keep their original chain IDs.")
    args = ap.parse_args()

    # Parse mapping
    if args.mapping is not None:
        mapping = _parse_csv_mapping(args.mapping)
        mapping_source = f"--mapping={args.mapping!r}"
    else:
        mapping = _parse_json_mapping(args.mapping_json)
        mapping_source = f"--mapping_json={args.mapping_json}"

    # Run
    if not os.path.exists(args.input):
        raise SystemExit(f"input not found: {args.input}")
    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)

    print(f"[chain_remap] input  : {args.input}")
    print(f"[chain_remap] output : {args.output}")
    print(f"[chain_remap] mapping ({mapping_source}): {mapping}")
    print(f"[chain_remap] reorder_blocks: {not args.no_reorder_blocks}")
    print(f"[chain_remap] strict: {not args.no_strict}")

    stats = remap_pdb_chains(
        input_path=args.input,
        output_path=args.output,
        mapping=mapping,
        reorder_blocks=not args.no_reorder_blocks,
        strict=not args.no_strict,
    )

    print(f"[chain_remap] input chain order : {stats['input_order']}")
    print(f"[chain_remap] output chain order: {stats['output_order']}")
    print(f"[chain_remap] applied mapping   : {stats['mapping_applied']}")
    print(f"[chain_remap] atoms rewritten   : {stats['n_atoms_rewritten']}")


if __name__ == "__main__":
    main()
