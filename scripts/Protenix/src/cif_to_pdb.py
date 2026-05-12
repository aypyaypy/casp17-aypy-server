#!/usr/bin/env python
"""Convert the mmCIF emitted by Protenix to PDB (preserving B-factor = pLDDT).

This is the first stage invoked by clean_with_rpr.sh because
rna_pdb_tools.py --get-rnapuzzle-ready only accepts PDB input.

Usage:
    python cif_to_pdb.py <input.cif> <output.pdb>

Behavior:
- Read the structure with BioPython's MMCIFParser
- If a chain ID exceeds the 1-char PDB limit (e.g. "A0" emitted by plain
  Protenix), remap in appearance order to A, B, C, ..., 0, 1, 2, ...
  The remap table is saved to <output.pdb>.chain_map.txt.
- Residue numbers / B-factor (pLDDT) are preserved as-is
- Emit via PDBIO (assumes 1 model; if multiple, only the first model is used)

Notes:
- BPP-Protenix emits chain ID "A" (1-char) so remap is unnecessary, but the
  code is harmless
- plain Protenix.1.0.0 emits chain ID "A0", "A1", ... so remap always triggers
- Final renaming to CASP convention (RNA = numeric: 0, 1, 2, ...) happens in
  a separate stage (run_add_casp_header.sh's --rna_chain "0" or chain_remap.py).
"""
from __future__ import annotations

import os
import string
import sys
import warnings

from Bio.PDB.MMCIFParser import MMCIFParser
from Bio.PDB.PDBIO import PDBIO

# remap candidates: A-Z -> a-z -> 0-9 (BioPython PDBIO accepts any 1-char chain)
REMAP_CHARS = list(string.ascii_uppercase) + list(string.ascii_lowercase) + list(string.digits)


def remap_chain_ids(structure):
    """Normalize chain IDs in `structure` to single character.

    If needed (any len(id) > 1), remap all chains in appearance order.
    Leave alone when all are already 1-char ("A","B","C",...).

    Returns: dict {old_chain_id: new_chain_id}
    """
    chains = []
    for model in structure:
        for chain in model:
            chains.append(chain)
    needs_remap = any(len(c.id) > 1 for c in chains)
    if not needs_remap:
        return {c.id: c.id for c in chains}

    # Assign new IDs in appearance order
    seen: dict[str, str] = {}
    next_idx = 0
    for c in chains:
        if c.id in seen:
            continue
        if next_idx >= len(REMAP_CHARS):
            raise RuntimeError(f"too many chains ({next_idx + 1}) for 1-char PDB ID space")
        seen[c.id] = REMAP_CHARS[next_idx]
        next_idx += 1

    # Physically rename
    # BioPython detects chain ID conflicts within the same model, so first move
    # to a temporary ID that cannot collide, then 2-pass to the final ID.
    for model in structure:
        # pass 1: to temp ID (using ASCII control-char prefix to guarantee no collision)
        tmp_to_new: dict[str, str] = {}
        for chain in list(model):
            old = chain.id
            tmp = f"\x00{old}"
            chain.id = tmp
            tmp_to_new[tmp] = seen[old]
        # pass 2: to final ID
        for chain in list(model):
            chain.id = tmp_to_new[chain.id]
    return seen


def main():
    if len(sys.argv) != 3:
        print("Usage: cif_to_pdb.py <input.cif> <output.pdb>", file=sys.stderr)
        sys.exit(1)
    cif_path, pdb_path = sys.argv[1], sys.argv[2]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parser = MMCIFParser(QUIET=True)
        structure = parser.get_structure("model", cif_path)

    chain_map = remap_chain_ids(structure)
    if any(old != new for old, new in chain_map.items()):
        # Record the remap table to a side file (in case downstream wants to invert it)
        with open(pdb_path + ".chain_map.txt", "w") as f:
            for old, new in chain_map.items():
                f.write(f"{old}\t{new}\n")

    io = PDBIO()
    io.set_structure(structure)
    io.save(pdb_path)


if __name__ == "__main__":
    main()
