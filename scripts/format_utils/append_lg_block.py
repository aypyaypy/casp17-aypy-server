#!/usr/bin/env python3
"""Post-hoc converter that appends a LIGAND record + MDL V2000 block to a TS-format
CASP submission PDB to produce an LG-format PDB.

The input TS PDB is assumed to already have the CASP TS-format header (PFRMAT TS /
TARGET / AUTHOR / METHOD / MODEL / PARENT) + ATOM (RNA) + TER + END structure
(= the output of add_casp_header.py). This script:
  1. Rewrites line 1 from 'PFRMAT TS' to 'PFRMAT LG'
  2. (optional) Appends a METHOD line (= explicitly mark LG mode)
  3. Removes trailing END
  4. Extracts ligand coordinates from HETATM rows of the original Protenix cif
  5. Builds an RDKit Mol from SMILES and obtains its bonds
  6. Builds the MDL V2000 block
  7. Appends LIGAND record + MDL block + END at the end
producing an LG-format PDB.

LG format spec (= rules_format.md example 6.1):
  PFRMAT LG
  TARGET ...
  AUTHOR ...
  METHOD ...
  MODEL <k>
  PARENT N/A
  ATOM ...
  TER
  LIGAND <id> <name>
  <ligand name>           <- MDL header line 1
       RDKit          3D  <- MDL header line 2
                          <- MDL header line 3 (empty)
  <natoms> <nbonds>  0  0 ... V2000
  <x> <y> <z> <element> ...
  ...
  <i> <j> <type>  0
  ...
  M  END
  END

Usage:
  python append_lg_block.py \\
      --ts_pdb <path>/casp_submission.plain/<tid>/model_<N>.pdb \\
      --cif <path>/output.plain/<tid>/seed_<S>/predictions/<tid>_sample_<R>.cif \\
      --ligand_smiles 'c1ccc2c(c1)c(c[nH]2)C[C@@H](C(=O)O)N' \\
      --ligand_id 0 \\
      --ligand_name TRP \\
      --output_pdb <path>/casp_submission.lg.plain/<tid>/model_<N>.pdb \\
      --extra_method 'Ligand pose prediction (TRP, pose only)'

Atom mapping assumption:
  HETATM atom names in the Protenix cif (e.g. C1, C2, ..., N1, N2, O1, O2) match
  the SMILES -> RDKit canonical order 1:1 (= empirically confirmed on R2314 / TRP).
  Mismatches (= atom count mismatch or element order mismatch) cause exit 1.
"""
from __future__ import annotations

import argparse
import os
import sys


# =============================================================================
# cif HETATM parser
# =============================================================================

def parse_cif_hetatm(cif_path: str) -> list[dict]:
    """Extract HETATM atom info from a Protenix-output cif in source order.

    Column order in the Protenix cif _atom_site loop (= fixed schema):
      0: group_PDB ('HETATM' or 'ATOM')
      1: type_symbol  <- element
      2: label_atom_id  <- atom name (e.g. C1, N2, ...)
      3-13: alt / comp / asym / entity / seq / ins / auth_seq / auth_comp /
             auth_asym / auth_atom / B_iso_or_equiv
      14: Cartn_x
      15: Cartn_y
      16: Cartn_z
      17-19: model_num / id / occupancy
    """
    atoms: list[dict] = []
    if not os.path.isfile(cif_path):
        return atoms
    with open(cif_path) as f:
        for line in f:
            if not line.startswith("HETATM"):
                continue
            cols = line.split()
            if len(cols) < 17:
                continue
            try:
                atoms.append({
                    "atom_name": cols[2],
                    "element": cols[1],
                    "x": float(cols[14]),
                    "y": float(cols[15]),
                    "z": float(cols[16]),
                })
            except (ValueError, IndexError):
                continue
    return atoms


# =============================================================================
# Build RDKit MDL V2000 block
# =============================================================================

def build_mdl_v2000_lines(hetatms: list[dict], smiles: str,
                            ligand_name: str) -> list[str]:
    """Use RDKit Mol from SMILES to derive bonds + build V2000 block from cif HETATM coords.

    Atom mapping assumes cif HETATM source order == RDKit canonical order (= 1:1 mapping).
    Element-order mismatches are detected and trigger a safe stop.

    Returns: MDL block lines (= 3 header lines + counts + atoms + bonds + "M  END")
    """
    try:
        from rdkit import Chem
    except ImportError:
        sys.exit("ERROR: RDKit not available. Verify the conda env (= casp-aypy)")

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        sys.exit(f"ERROR: failed to parse SMILES: {smiles!r}")
    mol = Chem.RemoveHs(mol)

    if len(hetatms) != mol.GetNumAtoms():
        sys.exit(
            f"ERROR: HETATM count ({len(hetatms)}) != RDKit Mol heavy atoms "
            f"({mol.GetNumAtoms()}). SMILES and HETATM may not correspond."
        )

    rdkit_elements = [a.GetSymbol().upper() for a in mol.GetAtoms()]
    mismatches = []
    for i, het in enumerate(hetatms):
        he = (het["element"] or "").strip().upper()
        rd = rdkit_elements[i]
        if he and he != rd:
            mismatches.append((i, het["atom_name"], he, rd))
    if mismatches:
        msg = "\n".join(
            f"    pos {i}: HETATM atom_name={name} element={he} vs RDKit={rd}"
            for i, name, he, rd in mismatches[:10]
        )
        sys.exit(
            f"ERROR: element order mismatch between cif HETATM and RDKit Mol "
            f"({len(mismatches)} pos):\n{msg}"
        )

    n_atoms = len(hetatms)
    n_bonds = mol.GetNumBonds()
    lines: list[str] = []
    lines.append(ligand_name)
    lines.append("     RDKit          3D")
    lines.append("")
    lines.append(
        f"{n_atoms:>3d}{n_bonds:>3d}  0  0  0  0  0  0  0  0999 V2000"
    )
    for het in hetatms:
        elem = het["element"] or "C"
        lines.append(
            f"{het['x']:>10.4f}{het['y']:>10.4f}{het['z']:>10.4f} "
            f"{elem:<3s}0  0  0  0  0  0  0  0  0  0  0  0"
        )
    bond_type_map = {1.0: 1, 2.0: 2, 3.0: 3, 1.5: 4}
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx() + 1
        j = bond.GetEndAtomIdx() + 1
        mt = bond_type_map.get(bond.GetBondTypeAsDouble(), 1)
        lines.append(f"{i:>3d}{j:>3d}{mt:>3d}  0")
    lines.append("M  END")
    return lines


# =============================================================================
# Main: append LG block to a TS PDB
# =============================================================================

def append_lg_block(ts_pdb: str, cif: str, smiles: str,
                     ligand_id: int, ligand_name: str,
                     output_pdb: str,
                     extra_method: str | None = None) -> None:
    """Read the TS PDB -> rewrite the PFRMAT line + append LIGAND/MDL block at the end -> write LG PDB."""
    if not os.path.isfile(ts_pdb):
        sys.exit(f"ERROR: --ts_pdb not found: {ts_pdb}")
    if not os.path.isfile(cif):
        sys.exit(f"ERROR: --cif not found: {cif}")

    # 1. Read TS PDB
    with open(ts_pdb) as f:
        lines = [l.rstrip("\n") for l in f]
    if not lines:
        sys.exit(f"ERROR: empty file: {ts_pdb}")
    if not lines[0].startswith("PFRMAT TS"):
        sys.exit(
            f"ERROR: first line must start with 'PFRMAT TS', got: {lines[0]!r}"
        )

    # 2. Rewrite PFRMAT line
    lines[0] = "PFRMAT LG"

    # 3. (optional) Insert METHOD line right after the last existing METHOD line
    if extra_method:
        last_method_idx = -1
        for i, l in enumerate(lines):
            if l.startswith("METHOD"):
                last_method_idx = i
        if last_method_idx >= 0:
            lines.insert(last_method_idx + 1, f"METHOD {extra_method}")
        else:
            sys.exit(f"ERROR: --extra_method given but no METHOD line found in {ts_pdb}")

    # 4. Strip trailing END / blank lines (= reserve room for the LG block)
    while lines and lines[-1].strip() in ("", "END"):
        lines.pop()

    # 5. Extract HETATMs from cif
    hetatms = parse_cif_hetatm(cif)
    if not hetatms:
        sys.exit(f"ERROR: no HETATM rows found in cif: {cif}")

    # 6. Build MDL V2000 block
    mdl_lines = build_mdl_v2000_lines(hetatms, smiles, ligand_name)

    # 7. Append LIGAND record + MDL block + END at the end
    out_lines = list(lines)
    out_lines.append(f"LIGAND {ligand_id} {ligand_name}")
    out_lines.extend(mdl_lines)
    out_lines.append("END")

    os.makedirs(os.path.dirname(output_pdb) or ".", exist_ok=True)
    with open(output_pdb, "w") as f:
        f.write("\n".join(out_lines) + "\n")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--ts_pdb", required=True,
                    help="TS-format CASP submission PDB (= output of add_casp_header.py). "
                         "Expected: line 1 'PFRMAT TS' + ATOM (RNA) + TER + END")
    ap.add_argument("--cif", required=True,
                    help="original Protenix cif (= contains HETATM, source of ligand coordinates)")
    ap.add_argument("--ligand_smiles", required=True,
                    help="ligand SMILES (= RDKit infers bonds)")
    ap.add_argument("--ligand_id", type=int, default=0,
                    help="LIGAND record id (= the SMILES file ID column, default 0)")
    ap.add_argument("--ligand_name", required=True,
                    help="LIGAND record name (e.g. TRP)")
    ap.add_argument("--output_pdb", required=True,
                    help="output LG-format PDB path")
    ap.add_argument("--extra_method", default=None,
                    help="text to append as a METHOD line (e.g. 'Ligand pose prediction'). "
                         "When omitted, METHOD lines are left untouched.")
    args = ap.parse_args()

    append_lg_block(
        ts_pdb=args.ts_pdb,
        cif=args.cif,
        smiles=args.ligand_smiles,
        ligand_id=args.ligand_id,
        ligand_name=args.ligand_name,
        output_pdb=args.output_pdb,
        extra_method=args.extra_method,
    )
    print(f"[append_lg_block] wrote {args.output_pdb}")


if __name__ == "__main__":
    main()
