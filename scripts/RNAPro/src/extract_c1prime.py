#!/usr/bin/env python3
"""Extract C1' coordinates from tbm_single output PDBs and convert to an RNAPro template CSV.

Output format (same as kaggle submission.csv):
    ID,resname,resid,x_1,y_1,z_1,x_2,y_2,z_2,...,x_5,y_5,z_5

ID = "<target_id>_<resid>" (resid 1-indexed)
resname = A / C / G / U
x_K, y_K, z_K = C1' coordinates of the corresponding residue in model_K (K=1..5)

Input:  tbm_root/<tid>/<subdir>/model_{1..5}.pdb (default subdir=clean)
Output: <out_csv> (input to RNAPro's preprocess/convert_templates_to_pt_files.py)

Notes:
- RNAPro supports R-monomer only, so only single-chain RNA tbm_single outputs are read.
  tbm_multimer is out of scope.
- If model_K.pdb is partially missing, fill with (0,0,0) (following the kaggle
  submission.csv fillna convention).
- Use model 1 (or the first non-None model) as the reference for resid/resname.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPTS_DIR = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))  # scripts/

DEFAULT_TBM_ROOT = os.path.join(SCRIPTS_DIR, "tbm_single", "out")


def parse_pdb_c1prime(pdb_path: str) -> list[tuple[int, str, float, float, float]]:
    """Return list of (resid, resname, x, y, z) for C1' atoms in PDB."""
    rows = []
    with open(pdb_path) as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            atom_name = line[12:16].strip()
            if atom_name != "C1'":
                continue
            resname = line[17:20].strip()
            try:
                resid = int(line[22:26])
            except ValueError:
                continue
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue
            rows.append((resid, resname, x, y, z))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tbm_root", type=str, default=DEFAULT_TBM_ROOT,
                    help=f"path to tbm_single/out (default: {DEFAULT_TBM_ROOT})")
    ap.add_argument("--subdir", type=str, default="clean",
                    help="subdir under <tid>/ to read PDBs from (default: clean)")
    ap.add_argument("--out_csv", type=str, required=True,
                    help="output submission_tbm.csv path")
    ap.add_argument("--target_ids", type=str, default=None,
                    help="comma-separated subset of target_ids (default: all)")
    ap.add_argument("--n_models", type=int, default=5,
                    help="number of model_*.pdb files per target (default: 5)")
    args = ap.parse_args()

    tbm_root = Path(args.tbm_root)
    if not tbm_root.is_dir():
        raise SystemExit(f"ERROR: tbm_root not found: {tbm_root}")

    keep_tids = None
    if args.target_ids:
        keep_tids = set(t.strip() for t in args.target_ids.split(",") if t.strip())
        print(f"[extract_c1prime] subset: {len(keep_tids)} target(s) = {sorted(keep_tids)}")

    rows = []
    skipped = []
    processed = []

    for tid_dir in sorted(tbm_root.iterdir()):
        if not tid_dir.is_dir():
            continue
        tid = tid_dir.name
        if keep_tids is not None and tid not in keep_tids:
            continue

        # collect 5 model PDBs (None if missing)
        model_pdbs: list = []
        n_present = 0
        for k in range(1, args.n_models + 1):
            pdb = tid_dir / args.subdir / f"model_{k}.pdb"
            if not pdb.exists():
                model_pdbs.append(None)
            else:
                parsed = parse_pdb_c1prime(str(pdb))
                model_pdbs.append(parsed)
                n_present += 1

        if n_present == 0:
            skipped.append((tid, f"no PDBs under {args.subdir}/"))
            continue

        # use first non-None model as reference for residue ordering
        ref = next((m for m in model_pdbs if m is not None), None)
        if ref is None or len(ref) == 0:
            skipped.append((tid, "reference model has 0 C1' atoms"))
            continue

        for residx, (resid, resname, _, _, _) in enumerate(ref):
            row: dict = {"ID": f"{tid}_{resid}", "resname": resname, "resid": resid}
            for k in range(args.n_models):
                m = model_pdbs[k]
                if m is None or residx >= len(m):
                    row[f"x_{k+1}"] = 0.0
                    row[f"y_{k+1}"] = 0.0
                    row[f"z_{k+1}"] = 0.0
                else:
                    _, _, x, y, z = m[residx]
                    row[f"x_{k+1}"] = x
                    row[f"y_{k+1}"] = y
                    row[f"z_{k+1}"] = z
            rows.append(row)
        processed.append((tid, len(ref), n_present))
        print(f"  [{tid}] {len(ref)} residues x {n_present} models")

    if not rows:
        raise SystemExit("ERROR: no rows extracted; check tbm_root and target_ids")

    cols = ["ID", "resname", "resid"]
    for k in range(args.n_models):
        cols += [f"x_{k+1}", f"y_{k+1}", f"z_{k+1}"]
    df = pd.DataFrame(rows)[cols]

    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"\n[extract_c1prime] wrote {args.out_csv}: {len(df)} rows ({len(processed)} target(s))")

    if skipped:
        print(f"\n[extract_c1prime] skipped {len(skipped)} target(s):")
        for tid, reason in skipped:
            print(f"  {tid}: {reason}")


if __name__ == "__main__":
    main()
