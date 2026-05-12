#!/usr/bin/env python3
"""Repair O2' coordinates of RNAPro output cif via template-based Kabsch fit.

RNAPro's O2' is 100% broken due to a checkpoint bug (C2'-O2' bond averages
27A with random direction). The sugar ring (C1', C2', C3', C4', O4') is
perfect (ring fit RMSD 0.03A), so applying the Kabsch transform of the ring
atoms with a template to the template's O2' restores the correct position.

Processing:
  1. For each RNA residue, Kabsch-fit the 5 ring atoms with TEMPLATE_SUGAR_RING
  2. Apply the fit's R,t to TEMPLATE_O2P to get the correct O2' coord in model frame
  3. Replace only Cartn_x/y/z of the original cif's O2' ATOM lines (other lines/metadata unchanged)

template: extracted from residue 1 (anchored at C4') of ${KAGGLE_DATA_DIR}/PDB_RNA/4tna.cif.

Usage:
  python3 fix_o2prime.py                         # process all 26 targets, seed_42, _new.cif
  python3 fix_o2prime.py --only 9QZJ            # only 1 target
  python3 fix_o2prime.py --in_cif X.cif --out_cif Y.cif  # process 1 file
"""
from __future__ import annotations
import argparse
import os
import re
from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFParser


# Ideal sugar template (extracted from 4tna residue 1, 2026-04-19)
TEMPLATE_SUGAR_RING: dict[str, np.ndarray] = {
    "C1'": np.array([25.833, 2.612, 55.903], dtype=np.float64),
    "C2'": np.array([27.282, 3.124, 55.808], dtype=np.float64),
    "C3'": np.array([27.185, 4.241, 54.785], dtype=np.float64),
    "C4'": np.array([25.808, 4.801, 55.152], dtype=np.float64),
    "O4'": np.array([24.983, 3.707, 55.565], dtype=np.float64),
}
TEMPLATE_O2P: np.ndarray = np.array([27.691, 3.684, 57.045], dtype=np.float64)

RING_ATOMS = ["C1'", "C2'", "C3'", "C4'", "O4'"]
RNA_RES = {"A", "C", "G", "U"}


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


def compute_fixed_o2p(input_cif: str) -> dict[tuple[str, int], np.ndarray]:
    """Return repaired O2' coords for each RNA residue.
    Key: (auth_chain_id, auth_res_id) -- original cif's chain 'A', res_id 1..N
    """
    parser = MMCIFParser(QUIET=True)
    s = parser.get_structure("x", input_cif)
    tpl_ring = np.array([TEMPLATE_SUGAR_RING[a] for a in RING_ATOMS])

    fixed = {}
    for model in s:
        for chain in model:
            for res in chain:
                if res.id[0] != " ":
                    continue
                if res.resname.strip() not in RNA_RES:
                    continue
                # Collect 5 ring atoms
                atoms = {}
                for atom in res:
                    an = atom.name.strip()
                    if an in RING_ATOMS:
                        atoms[an] = np.asarray(atom.coord, dtype=np.float64)
                if len(atoms) != 5:
                    # Missing ring atom -> skip (leave O2' as-is)
                    continue
                mdl_ring = np.array([atoms[a] for a in RING_ATOMS])
                R, t = kabsch(tpl_ring, mdl_ring)
                new_o2p = TEMPLATE_O2P @ R.T + t
                fixed[(chain.id, res.id[1])] = new_o2p
        break  # 1 model only
    return fixed


# ---- Edit lines of the original cif (writing back via Biopython mangles metadata, so use text edit) ----

_ATOM_HDR_ORDER = [
    "group_PDB", "type_symbol", "label_atom_id", "label_alt_id",
    "label_comp_id", "label_asym_id", "label_entity_id", "label_seq_id",
    "pdbx_PDB_ins_code", "auth_seq_id", "auth_comp_id", "auth_asym_id",
    "auth_atom_id", "B_iso_or_equiv", "Cartn_x", "Cartn_y", "Cartn_z",
    "pdbx_PDB_model_num", "id", "occupancy",
]
_IDX = {k: i for i, k in enumerate(_ATOM_HDR_ORDER)}


def _parse_cif_atom_headers(lines: list[str]) -> list[str] | None:
    """Return the order of _atom_site.* headers under loop_."""
    headers = []
    in_loop = False
    for line in lines:
        s = line.strip()
        if s.startswith("_atom_site."):
            headers.append(s[len("_atom_site."):])
            in_loop = True
        elif in_loop and not s.startswith("_atom_site."):
            # End of header block
            break
    return headers if headers else None


def rewrite_cif_with_fixed_o2p(input_cif: str, output_cif: str,
                                 fixed_map: dict[tuple[str, int], np.ndarray]) -> int:
    with open(input_cif) as fin:
        lines = fin.readlines()

    headers = _parse_cif_atom_headers(lines)
    if headers is None:
        raise RuntimeError(f"No _atom_site headers in {input_cif}")
    # Get the index of required columns
    try:
        i_group = headers.index("group_PDB")
        i_aname = headers.index("label_atom_id")
        i_aasym = headers.index("auth_asym_id")
        i_aseq  = headers.index("auth_seq_id")
        i_x     = headers.index("Cartn_x")
        i_y     = headers.index("Cartn_y")
        i_z     = headers.index("Cartn_z")
    except ValueError as e:
        raise RuntimeError(f"Missing expected atom_site column: {e}")

    out_lines = []
    n_fixed = 0
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("ATOM") or stripped.startswith("HETATM"):
            parts = stripped.split()
            if len(parts) > max(i_x, i_y, i_z, i_aname, i_aasym, i_aseq):
                atom_name_raw = parts[i_aname]
                # CIF atom names like "O2'" may be wrapped in "...". The trailing
                # apostrophe in "O2'" is part of the atom name, so do not strip it.
                atom_name = atom_name_raw.strip('"')
                if atom_name == "O2'" and parts[i_group] == "ATOM":
                    chain_id = parts[i_aasym]
                    try:
                        res_id = int(parts[i_aseq])
                    except ValueError:
                        res_id = None
                    key = (chain_id, res_id)
                    if key in fixed_map:
                        new_x, new_y, new_z = fixed_map[key]
                        parts[i_x] = f"{new_x:.6f}"
                        parts[i_y] = f"{new_y:.6f}"
                        parts[i_z] = f"{new_z:.6f}"
                        line = " ".join(parts) + "\n"
                        n_fixed += 1
        out_lines.append(line)

    with open(output_cif, "w") as fout:
        fout.writelines(out_lines)
    return n_fixed


# ---- per-target processing ----

def find_target_seed_dirs(rnapro_out: str, target: str) -> list[str]:
    """multi-seed support: enumerate all <rnapro_out>/<target>/seed_*/predictions/.
    Returns sorted list of seed dir paths (e.g. /.../seed_101)."""
    tgt_root = os.path.join(rnapro_out, target)
    if not os.path.isdir(tgt_root):
        return []
    out = []
    for entry in sorted(os.listdir(tgt_root)):
        if entry.startswith("seed_"):
            seed_dir = os.path.join(tgt_root, entry)
            pred = os.path.join(seed_dir, "predictions")
            if os.path.isdir(pred):
                out.append(seed_dir)
    return out


def find_sample_cifs(seed_dir: str, target: str,
                      suffix_priority: tuple[str, ...]) -> list[tuple[int, str]]:
    """Scan predictions/ under one seed_dir. Return sample_K K values and paths.
    No fixed upper bound on K; pick up all output samples (multi-seed x multi-template).
    For each sample, adopt only one in suffix_priority order (prefer _new.cif)."""
    pred_dir = os.path.join(seed_dir, "predictions")
    if not os.path.isdir(pred_dir):
        return []
    # First collect the relevant set of sample numbers
    indices: set[int] = set()
    prefix = f"{target}_sample_"
    for fname in os.listdir(pred_dir):
        if not fname.startswith(prefix):
            continue
        # ex: 9QZJ_sample_3_new.cif -> 3, 9QZJ_sample_3.cif -> 3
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
            p = os.path.join(pred_dir, f"{target}_sample_{k}{suffix}")
            if os.path.exists(p):
                out.append((k, p))
                break
    return out


def process_target(target: str, rnapro_out: str, fixed_out: str,
                    suffix_priority: tuple[str, ...]) -> int:
    """Process all multi-seed entries. Output is replicated in same layout (seed_<S>/predictions/)."""
    seed_dirs = find_target_seed_dirs(rnapro_out, target)
    if not seed_dirs:
        return 0
    n_fixed_total = 0
    n_samples_total = 0
    for seed_dir in seed_dirs:
        seed_name = os.path.basename(seed_dir)  # e.g. "seed_101"
        cifs = find_sample_cifs(seed_dir, target, suffix_priority)
        if not cifs:
            continue
        out_dir = os.path.join(fixed_out, target, seed_name, "predictions")
        os.makedirs(out_dir, exist_ok=True)
        for k, cif in cifs:
            fixed_map = compute_fixed_o2p(cif)
            out_name = os.path.basename(cif)
            out_cif = os.path.join(out_dir, out_name)
            n_fixed = rewrite_cif_with_fixed_o2p(cif, out_cif, fixed_map)
            n_fixed_total += n_fixed
            n_samples_total += 1
    print(f"  [ok] {target}: {len(seed_dirs)} seed(s) {n_samples_total} samples, "
          f"{n_fixed_total} O2' atoms fixed")
    return n_fixed_total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rnapro_out", type=str,
                    default="/rna/exp/037.casp_RNAPro/01.kaggle_alltom/rnapro_output")
    ap.add_argument("--fixed_out", type=str,
                    default="/rna/exp/037.casp_RNAPro/eval/out/rnapro_output_fixed",
                    help="output dir for repaired cif (build a tree mirroring rnapro_output)")
    ap.add_argument("--seed", type=int, default=None,
                    help="(deprecated) ignored in multi-seed support version. Auto-enumerates all seed_*/.")
    ap.add_argument("--only", type=str, default=None)
    ap.add_argument("--suffix_priority", type=str, default="_new.cif,.cif",
                    help="priority order for .cif file extensions")
    ap.add_argument("--in_cif", type=str, default=None,
                    help="process a single cif directly (use with --out_cif)")
    ap.add_argument("--out_cif", type=str, default=None)
    args = ap.parse_args()

    suffix_priority = tuple(args.suffix_priority.split(","))

    # Single file mode
    if args.in_cif is not None:
        assert args.out_cif, "--out_cif required when --in_cif is specified"
        os.makedirs(os.path.dirname(args.out_cif) or ".", exist_ok=True)
        fixed_map = compute_fixed_o2p(args.in_cif)
        n = rewrite_cif_with_fixed_o2p(args.in_cif, args.out_cif, fixed_map)
        print(f"Fixed {n} O2' atoms: {args.in_cif} -> {args.out_cif}")
        return

    # Batch mode (multi-seed support: --seed arg ignored, auto-enumerates all seed_*/)
    os.makedirs(args.fixed_out, exist_ok=True)
    targets = sorted(p.name for p in Path(args.rnapro_out).iterdir()
                     if p.is_dir() and p.name != "ERR"
                     and find_target_seed_dirs(args.rnapro_out, p.name))
    if args.only:
        targets = [args.only]

    print(f"Fixing O2' for {len(targets)} target(s) (multi-seed auto-enumeration)")
    print(f"  input : {args.rnapro_out}")
    print(f"  output: {args.fixed_out}")
    grand_total = 0
    for tid in targets:
        grand_total += process_target(tid, args.rnapro_out, args.fixed_out,
                                        suffix_priority=suffix_priority)
    print(f"\nTotal O2' atoms fixed: {grand_total}")


if __name__ == "__main__":
    main()
