#!/usr/bin/env python3
"""Coordinate repair for glycosidic bond (C1'-N9/N1) + base atoms.

Same template-Kabsch approach as O2' fix, extended to the entire base.
Kabsch-fits the sugar ring (C1', C2', C3', C4', O4') of an A/G/C/U template
derived from 4tna, and replaces the prediction's base atoms with the
transformed base atoms.

Premise: fix_o2prime.py (O2'-repaired cif) must already have run.
Input:  rnapro_output_fixed/<tid>/seed_*/predictions/*.cif  (O2'-fixed)
Output: rnapro_output_fixed_glyco/<tid>/seed_*/predictions/*.cif

Broken criterion: C1'-N9 (A/G) or C1'-N1 (C/U) deviates from ideal value by >= +/-0.5A
Healthy residues are not touched.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFParser


# ---- Template ------------------------------------------------------------

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
TEMPLATE_PATH = os.path.join(THIS_DIR, "templates_base_sugar.json")

RING_ATOMS = ["C1'", "C2'", "C3'", "C4'", "O4'"]
BASE_ATOMS = {
    "A": ["N9","C8","N7","C5","C6","N6","N1","C2","N3","C4"],
    "G": ["N9","C8","N7","C5","C6","O6","N1","C2","N2","N3","C4"],
    "C": ["N1","C2","O2","N3","C4","N4","C5","C6"],
    "U": ["N1","C2","O2","N3","C4","O4","C5","C6"],
}
GLYCOSIDIC_ATOM = {"A": "N9", "G": "N9", "C": "N1", "U": "N1"}
GLYCOSIDIC_IDEAL = {"A": 1.47, "G": 1.47, "C": 1.48, "U": 1.48}
BROKEN_TOL = 0.5  # A deviation threshold

RNA_RES = {"A", "C", "G", "U"}


def load_templates(path: str = TEMPLATE_PATH) -> dict:
    with open(path) as f:
        raw = json.load(f)
    # convert to np.array
    return {
        base: {atom: np.asarray(xyz, dtype=np.float64) for atom, xyz in d.items()}
        for base, d in raw.items()
    }


def kabsch(src: np.ndarray, dst: np.ndarray):
    c_src = src.mean(axis=0); c_dst = dst.mean(axis=0)
    S = src - c_src; D = dst - c_dst
    H = S.T @ D
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    diag = np.diag([1.0, 1.0, d])
    R = Vt.T @ diag @ U.T
    t = c_dst - c_src @ R.T
    return R, t


# ---- Per-residue fix computation -----------------------------------------

def compute_fixed_base_atoms(structure, templates: dict
                              ) -> dict[tuple[str, int, str], np.ndarray]:
    """For each broken RNA residue, return atom coordinates after replacement.
    Key: (chain_id, res_id, atom_name)  Value: new coord
    """
    fixed: dict[tuple[str, int, str], np.ndarray] = {}
    stats = {"total": 0, "broken": 0, "fixed": 0, "skipped_missing_ring": 0}
    for model in structure:
        for chain in model:
            for res in chain:
                if res.id[0] != " ":
                    continue
                rname = res.resname.strip()
                if rname not in RNA_RES:
                    continue
                stats["total"] += 1

                atoms = {a.name.strip(): np.asarray(a.coord, dtype=np.float64)
                          for a in res}
                # broken check
                gn = GLYCOSIDIC_ATOM[rname]
                if "C1'" not in atoms or gn not in atoms:
                    continue
                d = float(np.linalg.norm(atoms["C1'"] - atoms[gn]))
                if abs(d - GLYCOSIDIC_IDEAL[rname]) < BROKEN_TOL:
                    continue
                stats["broken"] += 1

                # Sugar ring 5-atom Kabsch fit
                if not all(a in atoms for a in RING_ATOMS):
                    stats["skipped_missing_ring"] += 1
                    continue
                mdl_ring = np.array([atoms[a] for a in RING_ATOMS])
                tpl = templates[rname]
                tpl_ring = np.array([tpl[a] for a in RING_ATOMS])
                R, t = kabsch(tpl_ring, mdl_ring)

                # Transform all base atoms and add to replacement dict
                for atom_name in BASE_ATOMS[rname]:
                    new_coord = tpl[atom_name] @ R.T + t
                    fixed[(chain.id, res.id[1], atom_name)] = new_coord
                stats["fixed"] += 1
        break
    return fixed, stats


# ---- Text-edit cif --------------------------------------------------------

def _parse_cif_atom_headers(lines: list[str]) -> list[str] | None:
    headers = []
    in_atom = False
    for line in lines:
        s = line.strip()
        if s.startswith("_atom_site."):
            headers.append(s[len("_atom_site."):])
            in_atom = True
        elif in_atom and not s.startswith("_atom_site."):
            break
    return headers if headers else None


def rewrite_cif(input_cif: str, output_cif: str,
                fixed_map: dict[tuple[str, int, str], np.ndarray]) -> int:
    with open(input_cif) as fin:
        lines = fin.readlines()
    headers = _parse_cif_atom_headers(lines)
    if headers is None:
        raise RuntimeError(f"No _atom_site headers: {input_cif}")
    try:
        i_group = headers.index("group_PDB")
        i_aname = headers.index("label_atom_id")
        i_aasym = headers.index("auth_asym_id")
        i_aseq  = headers.index("auth_seq_id")
        i_x     = headers.index("Cartn_x")
        i_y     = headers.index("Cartn_y")
        i_z     = headers.index("Cartn_z")
    except ValueError as e:
        raise RuntimeError(f"Missing column: {e}")

    out_lines = []
    n_replaced = 0
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("ATOM"):
            parts = stripped.split()
            if len(parts) > max(i_x, i_y, i_z, i_aname, i_aasym, i_aseq):
                if parts[i_group] == "ATOM":
                    atom_name = parts[i_aname].strip('"')
                    chain_id = parts[i_aasym]
                    try:
                        res_id = int(parts[i_aseq])
                    except ValueError:
                        res_id = None
                    key = (chain_id, res_id, atom_name)
                    if key in fixed_map:
                        nx, ny, nz = fixed_map[key]
                        parts[i_x] = f"{nx:.6f}"
                        parts[i_y] = f"{ny:.6f}"
                        parts[i_z] = f"{nz:.6f}"
                        line = " ".join(parts) + "\n"
                        n_replaced += 1
        out_lines.append(line)

    with open(output_cif, "w") as fout:
        fout.writelines(out_lines)
    return n_replaced


# ---- Per-target ---------------------------------------------------------

def process_cif(in_cif: str, out_cif: str, templates: dict) -> dict:
    parser = MMCIFParser(QUIET=True)
    s = parser.get_structure("x", in_cif)
    fixed_map, stats = compute_fixed_base_atoms(s, templates)
    n_rep = rewrite_cif(in_cif, out_cif, fixed_map)
    stats["n_atoms_replaced"] = n_rep
    return stats


def find_target_seed_dirs(src_root: str, target: str) -> list[str]:
    """multi-seed support: enumerate sorted <src_root>/<target>/seed_*/."""
    tgt_root = os.path.join(src_root, target)
    if not os.path.isdir(tgt_root):
        return []
    out = []
    for entry in sorted(os.listdir(tgt_root)):
        if entry.startswith("seed_") and os.path.isdir(
                os.path.join(tgt_root, entry, "predictions")):
            out.append(os.path.join(tgt_root, entry))
    return out


def find_sample_cifs(pred_dir: str, tid: str,
                      suffix_priority=("_new.cif", ".cif")) -> list[tuple[int, str]]:
    """Enumerate all sample_K K and paths from one pred_dir (no fixed K upper bound for multi-template support)."""
    if not os.path.isdir(pred_dir):
        return []
    indices: set[int] = set()
    prefix = f"{tid}_sample_"
    for fname in os.listdir(pred_dir):
        if not fname.startswith(prefix):
            continue
        rest = fname[len(prefix):]
        for sfx in suffix_priority:
            if rest.endswith(sfx):
                token = rest[:-len(sfx)]
                if token.isdigit():
                    indices.add(int(token))
                break
    out = []
    for k in sorted(indices):
        for suffix in suffix_priority:
            p = os.path.join(pred_dir, f"{tid}_sample_{k}{suffix}")
            if os.path.exists(p):
                out.append((k, p))
                break
    return out


def process_target(target: str, src_root: str, dst_root: str,
                    templates: dict) -> dict:
    """Replicate all multi-seed entries in seed_<S>/predictions/ layout."""
    seed_dirs = find_target_seed_dirs(src_root, target)
    if not seed_dirs:
        return {"target": target, "n_samples": 0}
    agg = {"total": 0, "broken": 0, "fixed": 0, "n_atoms_replaced": 0,
           "skipped_missing_ring": 0}
    n_samples_total = 0
    for seed_dir in seed_dirs:
        seed_name = os.path.basename(seed_dir)
        pred_dir = os.path.join(seed_dir, "predictions")
        cifs = find_sample_cifs(pred_dir, target)
        if not cifs:
            continue
        out_dir = os.path.join(dst_root, target, seed_name, "predictions")
        os.makedirs(out_dir, exist_ok=True)
        for k, cif in cifs:
            out_cif = os.path.join(out_dir, os.path.basename(cif))
            s = process_cif(cif, out_cif, templates)
            for key in agg:
                agg[key] += s.get(key, 0)
            n_samples_total += 1
    agg["target"] = target
    agg["n_samples"] = n_samples_total
    if n_samples_total:
        broken_per_sample = agg["broken"] / n_samples_total
        fixed_per_sample = agg["fixed"] / n_samples_total
        print(f"  [ok] {target}: {len(seed_dirs)} seed(s) {n_samples_total} samples, "
              f"broken {broken_per_sample:.1f}/res, fixed {fixed_per_sample:.1f}/res, "
              f"total atom replace {agg['n_atoms_replaced']}")
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=str,
                    default="/rna/exp/037.casp_RNAPro/02.assembly/rnapro_output_fixed",
                    help="input cif tree (O2'-fixed)")
    ap.add_argument("--dst", type=str,
                    default="/rna/exp/037.casp_RNAPro/02.assembly/N-fix/01/rnapro_output_fixed_glyco",
                    help="output cif tree")
    ap.add_argument("--seed", type=int, default=None,
                    help="(deprecated) ignored in multi-seed support version. Auto-enumerates all seed_*/.")
    ap.add_argument("--only", type=str, default=None)
    args = ap.parse_args()

    templates = load_templates()
    print(f"Loaded templates: {list(templates.keys())}")
    for k, v in templates.items():
        print(f"  {k}: {len(v)} atoms")

    os.makedirs(args.dst, exist_ok=True)
    # multi-seed: treat as target if seed_*/ subdir exists
    targets = sorted(p.name for p in Path(args.src).iterdir()
                     if p.is_dir() and find_target_seed_dirs(args.src, p.name))
    if args.only:
        targets = [args.only]

    print(f"\nFixing {len(targets)} target(s)")
    print(f"  src: {args.src}")
    print(f"  dst: {args.dst}")
    print()
    all_stats = []
    for tid in targets:
        st = process_target(tid, args.src, args.dst, templates)
        all_stats.append(st)

    # Summary
    total_broken = sum(s.get("broken", 0) for s in all_stats)
    total_fixed = sum(s.get("fixed", 0) for s in all_stats)
    total_atom_rep = sum(s.get("n_atoms_replaced", 0) for s in all_stats)
    print(f"\n=== Summary ===")
    print(f"  total broken residues (across all samples): {total_broken}")
    print(f"  total residues fixed (residue count):       {total_fixed}")
    print(f"  total ATOM lines replaced:                  {total_atom_rep}")


if __name__ == "__main__":
    main()
