#!/usr/bin/env python3
"""Replace the B-factor of RNAPro cif with pseudo-pLDDT.

Prerequisites:
  - O2'-repaired cif from fix_o2prime.py is in out/rnapro_output_fixed/
  - pseudo_plddt_sigma<sigma>.npy from compute_pseudo_plddt.py is in out/pseudo_plddt/<tid>/

Processing:
  1. Load atom_to_res_id and atom_names from <tid>/meta.json and build the
     lookup dict {(res_id, atom_name): pseudo_plddt_value}
  2. Read each sample cif as text, replace the B_iso_or_equiv column of ATOM
     lines with the pseudo-pLDDT value, and write out
  3. Coordinates / metadata are unchanged

Output: out/rnapro_output_fixed_bfac/<tid>/seed_42/predictions/<tid>_sample_*.cif
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path

import numpy as np


DEFAULT_FIXED_DIR = "/rna/exp/037.casp_RNAPro/eval/out/rnapro_output_fixed"
DEFAULT_PSEUDO_DIR = "/rna/exp/037.casp_RNAPro/eval/out/pseudo_plddt"
DEFAULT_OUT_DIR = "/rna/exp/037.casp_RNAPro/eval/out/rnapro_output_fixed_bfac"


def _parse_cif_atom_headers(lines: list[str]) -> list[str] | None:
    """Return the order of _atom_site.* headers under loop_."""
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


def load_pseudo_plddt_lookup(pseudo_dir: str, target: str, sigma0: float):
    """Return dict {(res_id, atom_name): float}."""
    tdir = os.path.join(pseudo_dir, target)
    meta_path = os.path.join(tdir, "meta.json")
    npy_path = os.path.join(tdir, f"pseudo_plddt_sigma{sigma0:.2f}.npy")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"meta.json not found: {meta_path}")
    if not os.path.exists(npy_path):
        raise FileNotFoundError(
            f"pseudo_plddt npy not found: {npy_path}\n"
            f"Hint: run `compute_pseudo_plddt.py --sigma0 {sigma0}` first."
        )
    meta = json.load(open(meta_path))
    plddt = np.load(npy_path)
    res_ids = meta["atom_to_res_id"]
    atom_names = meta["atom_names"]
    if not (len(res_ids) == len(atom_names) == len(plddt)):
        raise RuntimeError(
            f"{target}: length mismatch  res_ids={len(res_ids)} "
            f"atom_names={len(atom_names)} plddt={len(plddt)}"
        )
    lookup = {}
    for rid, an, val in zip(res_ids, atom_names, plddt):
        key = (int(rid), str(an))
        # Same key should not appear multiple times normally (alt_loc etc.). On duplicates, keep the last value.
        lookup[key] = float(val)
    return lookup


def rewrite_cif_with_pseudo_plddt(input_cif: str, output_cif: str,
                                     lookup: dict[tuple[int, str], float]) -> tuple[int, int]:
    """Returns (n_replaced, n_atom_lines)."""
    with open(input_cif) as fin:
        lines = fin.readlines()
    headers = _parse_cif_atom_headers(lines)
    if headers is None:
        raise RuntimeError(f"No _atom_site headers in {input_cif}")
    try:
        i_group = headers.index("group_PDB")
        i_aname = headers.index("label_atom_id")
        i_aseq  = headers.index("auth_seq_id")
        i_bfac  = headers.index("B_iso_or_equiv")
    except ValueError as e:
        raise RuntimeError(f"Missing expected column: {e}")

    out_lines = []
    n_replaced = 0
    n_atom = 0
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("ATOM"):
            parts = stripped.split()
            if len(parts) > max(i_aname, i_aseq, i_bfac):
                n_atom += 1
                if parts[i_group] == "ATOM":
                    atom_name_raw = parts[i_aname]
                    # CIF atom names like "O2'" are quoted only with " characters
                    atom_name = atom_name_raw.strip('"')
                    try:
                        res_id = int(parts[i_aseq])
                    except ValueError:
                        res_id = None
                    key = (res_id, atom_name)
                    if key in lookup:
                        new_bfac = lookup[key]
                        parts[i_bfac] = f"{new_bfac:.2f}"
                        line = " ".join(parts) + "\n"
                        n_replaced += 1
        out_lines.append(line)

    with open(output_cif, "w") as fout:
        fout.writelines(out_lines)
    return n_replaced, n_atom


def find_target_seed_dirs(fixed_dir: str, target: str) -> list[str]:
    """multi-seed support: list and sort <fixed_dir>/<target>/seed_*/."""
    tgt_root = os.path.join(fixed_dir, target)
    if not os.path.isdir(tgt_root):
        return []
    out = []
    for entry in sorted(os.listdir(tgt_root)):
        if entry.startswith("seed_") and os.path.isdir(
                os.path.join(tgt_root, entry, "predictions")):
            out.append(os.path.join(tgt_root, entry))
    return out


def find_sample_cifs(seed_dir: str, target: str,
                      suffix_priority: tuple[str, ...]) -> list[tuple[int, str]]:
    """List all sample numbers 0..N from one seed_dir's predictions/."""
    pred_dir = os.path.join(seed_dir, "predictions")
    if not os.path.isdir(pred_dir):
        return []
    indices: set[int] = set()
    prefix = f"{target}_sample_"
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
            p = os.path.join(pred_dir, f"{target}_sample_{k}{suffix}")
            if os.path.exists(p):
                out.append((k, p))
                break
    return out


def process_target(target: str, fixed_dir: str, pseudo_dir: str,
                    out_dir: str, sigma0: float,
                    suffix_priority: tuple[str, ...]) -> None:
    """Inject the same pseudo-pLDDT lookup into every multi-seed entry."""
    try:
        lookup = load_pseudo_plddt_lookup(pseudo_dir, target, sigma0)
    except FileNotFoundError as e:
        print(f"  [skip] {target}: {e}")
        return
    seed_dirs = find_target_seed_dirs(fixed_dir, target)
    if not seed_dirs:
        print(f"  [skip] {target}: no seed_*/ dir found")
        return
    n_rep_total = 0
    n_atom_total = 0
    n_samples_total = 0
    for seed_dir in seed_dirs:
        seed_name = os.path.basename(seed_dir)
        cifs = find_sample_cifs(seed_dir, target, suffix_priority)
        if not cifs:
            continue
        out_pred_dir = os.path.join(out_dir, target, seed_name, "predictions")
        os.makedirs(out_pred_dir, exist_ok=True)
        for k, cif in cifs:
            out_name = os.path.basename(cif)
            out_cif = os.path.join(out_pred_dir, out_name)
            n_rep, n_atom = rewrite_cif_with_pseudo_plddt(cif, out_cif, lookup)
            n_rep_total += n_rep
            n_atom_total += n_atom
            n_samples_total += 1
    coverage = n_rep_total / n_atom_total if n_atom_total else 0
    print(f"  [ok] {target}: {len(seed_dirs)} seed(s) {n_samples_total} samples, "
          f"replaced {n_rep_total}/{n_atom_total} ATOM lines "
          f"(coverage={coverage:.2%}), lookup size={len(lookup)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixed_dir", type=str, default=DEFAULT_FIXED_DIR)
    ap.add_argument("--pseudo_dir", type=str, default=DEFAULT_PSEUDO_DIR)
    ap.add_argument("--out_dir", type=str, default=DEFAULT_OUT_DIR)
    ap.add_argument("--seed", type=int, default=None,
                    help="(deprecated) Ignored in the multi-seed version. The same pseudo-pLDDT is injected into every seed_*/.")
    ap.add_argument("--sigma0", type=float, default=10.0)
    ap.add_argument("--only", type=str, default=None)
    ap.add_argument("--suffix_priority", type=str, default="_new.cif,.cif")
    args = ap.parse_args()

    suffix_priority = tuple(args.suffix_priority.split(","))
    # multi-seed: treat dirs containing seed_*/ subdirs as targets
    targets = sorted(p.name for p in Path(args.fixed_dir).iterdir()
                     if p.is_dir() and find_target_seed_dirs(args.fixed_dir, p.name))
    if args.only:
        targets = [args.only]

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Injecting pseudo-pLDDT (sigma0={args.sigma0}) into B-factor "
          f"for {len(targets)} target(s)")
    print(f"  input fixed cif: {args.fixed_dir}")
    print(f"  pseudo npy     : {args.pseudo_dir}")
    print(f"  output         : {args.out_dir}")
    for tid in targets:
        process_target(tid, args.fixed_dir, args.pseudo_dir, args.out_dir,
                       sigma0=args.sigma0,
                       suffix_priority=suffix_priority)


if __name__ == "__main__":
    main()
