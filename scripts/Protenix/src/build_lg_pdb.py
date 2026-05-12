#!/usr/bin/env python3
"""Assemble a CASP LG format PDB from the original PDB (with HETATM) + cleaned ATOM PDB + SMILES.

The cif emitted by Protenix mixes ATOM (RNA) and HETATM (ligand). Because the
rna_pdb_tools cleanup invoked by clean_with_rpr.sh only targets ATOM (= drops HETATM),
this script attaches the HETATM info from the original cif together with an MDL V2000
block built from RDKit-derived bonds onto the cleaned ATOM (RNA) PDB, and emits an
LG format PDB.

LG format spec (= rules_format.md example 6.1):
  ATOM ...     <- receptor (RNA) coords (= use the rna_pdb input as-is)
  ...
  TER
  LIGAND <id> <name>           <- LIGAND record (= ID/Name columns of the SMILES file)
  <ligand name>                <- MDL header line 1
       RDKit          3D       <- MDL header line 2
                               <- MDL header line 3 (= empty)
  <natoms> <nbonds>  0  0 ...  <- MDL counts line (V2000)
  <x> <y> <z> <element> 0 0 ...<- atoms block (natoms lines, fixed-width)
  ...
  <i> <j> <type> 0             <- bonds block (nbonds lines, 1-indexed)
  ...
  M  END                       <- MDL terminator
  END                          <- outer END (shared by CASP TS / LG)

Usage:
  python build_lg_pdb.py \\
      --rna_pdb <cleaned ATOM PDB> \\
      --hetatm_file <HETATM-line stash file> \\
      --smiles 'c1ccc2c(c1)c(c[nH]2)C[C@@H](C(=O)O)N' \\
      --ligand_id 0 \\
      --ligand_name TRP \\
      --output_pdb <output LG PDB>

Atom mapping assumption:
  The atom names of cif HETATM (e.g. C1, C2, ..., N1, N2, O1, O2) are assumed to
  match the SMILES -> RDKit canonical order (= empirically confirmed on R2314,
  spec of Protenix 1.0.0 plain branch).
  Exits with code 1 if a mismatch is detected (= atom count mismatch or element
  order mismatch).
"""
from __future__ import annotations

import argparse
import os
import re
import sys


def parse_hetatm_file(path: str) -> list[dict]:
    """Parse the HETATM-line stash file (= extracted via grep "^HETATM" in clean_with_rpr.sh).

    Returns list of {'atom_name', 'element', 'x', 'y', 'z', 'raw_line'}.
    Preserves cif appearance order (= no sorting).
    Follows PDB fixed-column format (col 13-16 = atom name, 77-78 = element).
    """
    atoms: list[dict] = []
    if not os.path.isfile(path):
        return atoms
    with open(path) as f:
        for line in f:
            if not line.startswith("HETATM"):
                continue
            try:
                atom_name = line[12:16].strip()
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                element = line[76:78].strip() if len(line) >= 78 else ""
                if not element:
                    element = re.sub(r"\d", "", atom_name)[:1]
            except (ValueError, IndexError):
                continue
            atoms.append({
                "atom_name": atom_name,
                "element": element,
                "x": x, "y": y, "z": z,
                "raw_line": line.rstrip("\n"),
            })
    return atoms


def smiles_to_mol_heavy(smiles: str):
    """SMILES -> RDKit Mol (heavy atoms only, H removed). Auto-sanitize H."""
    try:
        from rdkit import Chem
    except ImportError:
        sys.exit("ERROR: RDKit not available. Check the conda env (= casp-aypy)")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        sys.exit(f"ERROR: failed to parse SMILES: {smiles!r}")
    mol = Chem.RemoveHs(mol)
    return mol


def map_hetatm_to_rdkit(hetatms: list[dict], rdkit_mol) -> list[int]:
    """Map cif HETATM order -> RDKit Mol atom index.

    Assumption: the appearance order of HETATM atom names (= C1, C2, ..., O1, O2,
    N1, N2, ...) matches 1:1 with the SMILES -> RDKit canonical order.
    Empirically confirmed on R2314 (= TRP).

    Validation:
      1. FAIL if atom counts disagree
      2. FAIL if the element list does not match in order (= 1:1 mapping breakdown)

    Returns: [hetatm_idx -> rdkit_idx] mapping list (= [0, 1, 2, ...] by default)
    """
    if len(hetatms) != rdkit_mol.GetNumAtoms():
        sys.exit(
            f"ERROR: HETATM atom count ({len(hetatms)}) != RDKit Mol heavy atoms "
            f"({rdkit_mol.GetNumAtoms()}). SMILES and HETATM may not correspond"
        )

    rdkit_elements = [a.GetSymbol() for a in rdkit_mol.GetAtoms()]
    mismatches = []
    for i, het in enumerate(hetatms):
        het_elem = het["element"].strip().upper()
        rdkit_elem = rdkit_elements[i].upper()
        if het_elem and het_elem != rdkit_elem:
            mismatches.append((i, het["atom_name"], het_elem, rdkit_elem))
    if mismatches:
        msg = "\n".join(
            f"    pos {i}: HETATM atom_name={name} element={he} vs RDKit element={rd}"
            for i, name, he, rd in mismatches[:10]
        )
        sys.exit(
            f"ERROR: element order mismatch between HETATM and RDKit Mol "
            f"({len(mismatches)} pos). atom name order may differ from SMILES "
            f"canonical order; mapping logic needs to be revisited:\n{msg}"
        )
    return list(range(len(hetatms)))


def build_mdl_v2000_block(hetatms: list[dict], rdkit_mol, ligand_name: str) -> list[str]:
    """Build V2000 MDL block lines (= the part placed after the LIGAND record).

    Format spec (RDKit / OpenBabel compatible):
      header line 1: ligand name (= e.g. "TRP")
      header line 2: 6 spaces + program info (e.g. "     RDKit          3D")
      header line 3: comment (may be empty)
      counts line:   "%3d%3d  0  0  0  0  0  0  0  0999 V2000"
      atom lines:    "%10.4f%10.4f%10.4f %-3s 0  0  0  0  0  0  0  0  0  0  0  0"
      bond lines:    "%3d%3d%3d  0"
      "M  END"
    """
    n_atoms = len(hetatms)
    n_bonds = rdkit_mol.GetNumBonds()

    lines: list[str] = []
    lines.append(ligand_name)
    lines.append("     RDKit          3D")
    lines.append("")
    lines.append(
        f"{n_atoms:>3d}{n_bonds:>3d}  0  0  0  0  0  0  0  0999 V2000"
    )
    # atoms block (= cif HETATM order, assumed equivalent to RDKit canonical order)
    for het in hetatms:
        elem = het["element"]
        if not elem:
            elem = re.sub(r"\d", "", het["atom_name"])[:1] or "C"
        lines.append(
            f"{het['x']:>10.4f}{het['y']:>10.4f}{het['z']:>10.4f} "
            f"{elem:<3s}0  0  0  0  0  0  0  0  0  0  0  0"
        )
    # bonds block (= 1-indexed, type: 1=single, 2=double, 3=triple, 4=aromatic)
    bond_type_map = {1.0: 1, 2.0: 2, 3.0: 3, 1.5: 4}
    for bond in rdkit_mol.GetBonds():
        i = bond.GetBeginAtomIdx() + 1
        j = bond.GetEndAtomIdx() + 1
        bt = bond.GetBondTypeAsDouble()
        mdl_type = bond_type_map.get(bt, 1)
        lines.append(f"{i:>3d}{j:>3d}{mdl_type:>3d}  0")
    lines.append("M  END")
    return lines


def build_lg_pdb(rna_pdb_path: str, hetatm_file: str,
                  smiles: str, ligand_id: int, ligand_name: str,
                  output_pdb_path: str) -> None:
    """Assemble and emit the LG format PDB.

    Output structure:
      <ATOM ... TER block from rna_pdb>
      LIGAND <id> <name>
      <MDL block (= header + counts + atoms + bonds + "M  END")>
      END
    """
    if not os.path.isfile(rna_pdb_path):
        sys.exit(f"ERROR: rna_pdb not found: {rna_pdb_path}")

    hetatms = parse_hetatm_file(hetatm_file)
    if not hetatms:
        sys.exit(f"ERROR: no HETATM rows parsed from {hetatm_file}")

    mol = smiles_to_mol_heavy(smiles)
    map_hetatm_to_rdkit(hetatms, mol)  # element-order validation (sys.exit on mismatch)

    mdl_lines = build_mdl_v2000_block(hetatms, mol, ligand_name)

    # Read rna_pdb (= keep up to ATOM ... TER, drop trailing END line)
    with open(rna_pdb_path) as f:
        rna_lines = [l.rstrip("\n") for l in f]
    # Trim trailing END / EOF etc. (= LG format inserts the LIGAND block before END)
    while rna_lines and rna_lines[-1].strip() in ("", "END"):
        rna_lines.pop()

    out_lines = list(rna_lines)
    out_lines.append(f"LIGAND {ligand_id} {ligand_name}")
    out_lines.extend(mdl_lines)
    out_lines.append("END")

    with open(output_pdb_path, "w") as f:
        f.write("\n".join(out_lines) + "\n")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--rna_pdb", required=True,
                    help="cleaned ATOM (RNA) PDB (= after rpr applied)")
    ap.add_argument("--hetatm_file", required=True,
                    help="HETATM-line stash file (= PDB lines extracted via grep '^HETATM')")
    ap.add_argument("--smiles", required=True,
                    help="ligand SMILES (= single ligand assumed, bonds inferred via RDKit)")
    ap.add_argument("--ligand_id", type=int, default=0,
                    help="id field of the LIGAND record (= ID column from SMILES file, default 0)")
    ap.add_argument("--ligand_name", required=True,
                    help="name field of the LIGAND record (= e.g. TRP)")
    ap.add_argument("--output_pdb", required=True,
                    help="output LG format PDB path")
    args = ap.parse_args()

    build_lg_pdb(
        rna_pdb_path=args.rna_pdb,
        hetatm_file=args.hetatm_file,
        smiles=args.smiles,
        ligand_id=args.ligand_id,
        ligand_name=args.ligand_name,
        output_pdb_path=args.output_pdb,
    )
    print(f"[build_lg_pdb] wrote {args.output_pdb}")


if __name__ == "__main__":
    main()
