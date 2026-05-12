#!/usr/bin/env python3
"""Approach 2: compute per-atom RMSF from 5 samples via iterative mean Kabsch alignment.

Flow (per target):
  1. Load <rnapro_out>/<tid>/seed_42/predictions/<tid>_sample_{0..4}_new.cif
     (fall back to <tid>_sample_0.cif if absent)
  2. All 5 samples share the same atom ordering (RNAPro generates them from the
     concat sequence), so Kabsch can be applied directly (no sequence mapping needed)
  3. Iteratively align to mean structure (max 10 iter, convergence: mean diff < 1e-4)
  4. per-atom RMSF = sqrt( mean_s |x_i^s - x_i_mean|^2 )
  5. Provisional pseudo-pLDDT = 100 * exp(-rmsf / sigma0_default)
     (sigma0 is calibrated by a separate script)

Outputs:
  <out_dir>/<tid>/rmsf_per_atom.npy        # [N_atom] float32
  <out_dir>/<tid>/rmsf_per_residue.npy     # [N_res] float32 (mean within residue)
  <out_dir>/<tid>/pseudo_plddt_sigma<sig0>.npy  # [N_atom], 0-100 scale
  <out_dir>/<tid>/meta.json                # chain structure / atom-to-residue mapping / sigma0
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFParser


DEFAULT_RNAPRO_OUT = "/rna/exp/037.casp_RNAPro/01.kaggle_alltom/rnapro_output"
DEFAULT_OUT_DIR = "/rna/exp/037.casp_RNAPro/eval/out/pseudo_plddt"
RNA_RESIDUES = {"A", "C", "G", "U"}


def load_sample_coords(cif_path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract RNA atom coordinates + res_id + atom_name from CIF. Atom order
    follows the order in the CIF.
    Returns:
        coords: [N_atom, 3] float64
        res_ids: [N_atom] int
        atom_names: [N_atom] str
    """
    parser = MMCIFParser(QUIET=True)
    s = parser.get_structure("x", cif_path)
    model = next(s.get_models())
    coords, res_ids, atom_names = [], [], []
    for chain in model:
        for residue in chain:
            if residue.id[0] != " ":
                continue
            if residue.resname.strip() not in RNA_RESIDUES:
                continue
            rid = residue.id[1]
            for atom in residue:
                coords.append(np.asarray(atom.coord, dtype=np.float64))
                res_ids.append(rid)
                atom_names.append(atom.name.strip())
    return np.asarray(coords), np.asarray(res_ids), np.asarray(atom_names)


def kabsch(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c_src = src.mean(axis=0); c_dst = dst.mean(axis=0)
    S = src - c_src; D = dst - c_dst
    H = S.T @ D
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    diag = np.diag([1.0, 1.0, d])
    R = Vt.T @ diag @ U.T
    t = c_dst - c_src @ R.T
    return R, t


def iterative_mean_align(samples: np.ndarray,
                          max_iter: int = 10,
                          tol: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
    """samples: [N_samp, N_atom, 3]
    Returns:
        aligned: [N_samp, N_atom, 3]  (all aligned to iterative mean)
        mean: [N_atom, 3]
    """
    X = samples.copy()
    mean = X.mean(axis=0)
    for it in range(max_iter):
        aligned_list = []
        for s in X:
            R, t = kabsch(s, mean)
            aligned_list.append(s @ R.T + t)
        X = np.stack(aligned_list)
        new_mean = X.mean(axis=0)
        delta = np.sqrt(((new_mean - mean) ** 2).sum(axis=-1).mean())
        mean = new_mean
        if delta < tol:
            break
    return X, mean


def per_atom_rmsf(samples_aligned: np.ndarray) -> np.ndarray:
    """samples_aligned: [N_samp, N_atom, 3] -> [N_atom] RMSF."""
    mean = samples_aligned.mean(axis=0)
    sq_dev = ((samples_aligned - mean) ** 2).sum(axis=-1)  # [N_samp, N_atom]
    msd = sq_dev.mean(axis=0)                              # [N_atom]
    return np.sqrt(msd)


def per_residue_aggregate(per_atom: np.ndarray, res_ids: np.ndarray,
                            mode: str = "mean") -> tuple[np.ndarray, np.ndarray]:
    """Aggregate atom -> residue. res_ids is 1-based per residue.
    Returns: (per_res_values, unique_res_ids)
    """
    uniq = np.unique(res_ids)
    vals = np.zeros(len(uniq), dtype=per_atom.dtype)
    for i, rid in enumerate(uniq):
        m = res_ids == rid
        if mode == "mean":
            vals[i] = per_atom[m].mean()
        elif mode == "max":
            vals[i] = per_atom[m].max()
        else:
            raise ValueError(mode)
    return vals, uniq


def find_all_sample_cifs(rnapro_out: str, tid: str) -> list[str]:
    """multi-seed support: list all <rnapro_out>/<tid>/seed_*/predictions/<tid>_sample_*.cif.
    For each sample index, prefer _new.cif (when both .cif and _new.cif exist, take _new.cif only).
    Returns paths sorted by (seed asc, sample_idx asc).
    """
    tgt_root = os.path.join(rnapro_out, tid)
    if not os.path.isdir(tgt_root):
        return []
    out: list[str] = []
    for seed_entry in sorted(os.listdir(tgt_root)):
        if not seed_entry.startswith("seed_"):
            continue
        pred_dir = os.path.join(tgt_root, seed_entry, "predictions")
        if not os.path.isdir(pred_dir):
            continue
        # Collect the set of sample numbers for this seed
        prefix = f"{tid}_sample_"
        idx_to_path: dict[int, str] = {}
        for fname in sorted(os.listdir(pred_dir)):
            if not fname.startswith(prefix):
                continue
            rest = fname[len(prefix):]
            for sfx in ("_new.cif", ".cif"):
                if rest.endswith(sfx):
                    token = rest[:-len(sfx)]
                    if token.isdigit():
                        k = int(token)
                        # Prefer _new.cif (last-write-wins is fine: ".cif" -> "_new.cif" hit order)
                        if k not in idx_to_path or sfx == "_new.cif":
                            idx_to_path[k] = os.path.join(pred_dir, fname)
                    break
        for k in sorted(idx_to_path.keys()):
            out.append(idx_to_path[k])
    return out


def process_one(target_id: str, rnapro_out: str, out_dir: str,
                 sigma0_default: float) -> dict | None:
    """Stack all structures from every seed_*/predictions/ cif (multi-seed x
    multi-template = up to 100), compute RMSF -> derive pseudo-pLDDT.
    pseudo-pLDDT is one array per target (assumed assigned identically to all samples)."""
    cifs = find_all_sample_cifs(rnapro_out, target_id)
    if len(cifs) < 2:
        print(f"  [skip] {target_id}: only {len(cifs)} sample(s), cannot compute RMSF")
        return None

    # Load every sample (multi-seed x multi-template)
    coords_list, res_ids_ref, atom_names_ref = [], None, None
    used_cif_paths: list[str] = []  # <- cif index -> source path mapping (= used by k-medoid)
    skipped = 0
    for c in cifs:
        xyz, rids, anames = load_sample_coords(c)
        if res_ids_ref is None:
            res_ids_ref = rids
            atom_names_ref = anames
        elif len(xyz) != len(res_ids_ref):
            skipped += 1
            continue  # Drop samples with mismatched atom count and use the rest (rare in multi-seed)
        coords_list.append(xyz)
        used_cif_paths.append(c)
    if len(coords_list) < 2:
        print(f"  [skip] {target_id}: only {len(coords_list)} valid sample(s) (after atom-count check)")
        return None
    samples = np.stack(coords_list)  # [N_s, N_atom, 3]
    if skipped > 0:
        print(f"  [warn] {target_id}: dropped {skipped} sample(s) with mismatched atom count")

    aligned, mean = iterative_mean_align(samples)
    rmsf_atom = per_atom_rmsf(aligned).astype(np.float32)
    rmsf_res, uniq_res = per_residue_aggregate(rmsf_atom, res_ids_ref, mode="mean")
    pseudo_plddt = 100.0 * np.exp(-rmsf_atom / sigma0_default)

    tgt_out = os.path.join(out_dir, target_id)
    os.makedirs(tgt_out, exist_ok=True)
    np.save(os.path.join(tgt_out, "rmsf_per_atom.npy"), rmsf_atom)
    np.save(os.path.join(tgt_out, "rmsf_per_residue.npy"), rmsf_res)
    np.save(os.path.join(tgt_out, f"pseudo_plddt_sigma{sigma0_default:.2f}.npy"),
            pseudo_plddt.astype(np.float32))
    # NEW: write aligned_samples.npy (= used as input for k-medoid clustering)
    np.save(os.path.join(tgt_out, "aligned_samples.npy"), aligned.astype(np.float32))
    meta = {
        "target_id": target_id,
        "n_samples": len(samples),
        "n_atoms": int(rmsf_atom.size),
        "n_residues": int(rmsf_res.size),
        "atom_to_res_id": res_ids_ref.astype(int).tolist(),
        "atom_names": atom_names_ref.tolist(),
        "rmsf_atom_stats": {
            "min": float(rmsf_atom.min()),
            "max": float(rmsf_atom.max()),
            "mean": float(rmsf_atom.mean()),
            "std": float(rmsf_atom.std()),
        },
        "sigma0_default": sigma0_default,
        # NEW: cif index -> source path mapping (= used by k-medoid script to recover original PDB from medoid)
        "cif_paths": used_cif_paths,
    }
    with open(os.path.join(tgt_out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"  [ok]   {target_id}: N_atom={rmsf_atom.size} N_res={rmsf_res.size} "
          f"rmsf_mean={rmsf_atom.mean():.3f}A  std={rmsf_atom.std():.3f}A  "
          f"range=[{rmsf_atom.min():.3f}, {rmsf_atom.max():.3f}]")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rnapro_out", type=str, default=DEFAULT_RNAPRO_OUT)
    ap.add_argument("--out_dir", type=str, default=DEFAULT_OUT_DIR)
    ap.add_argument("--seed", type=int, default=None,
                    help="(deprecated) Ignored in the multi-seed version. All seed_*/ are auto-listed "
                         "and RMSF is computed from every cif (= multi-seed x multi-template, up to 100).")
    ap.add_argument("--sigma0", type=float, default=1.5,
                    help="provisional sigma0 (default before calibration)")
    ap.add_argument("--only", type=str, default=None)
    args = ap.parse_args()

    existing = [p.name for p in sorted(Path(args.rnapro_out).iterdir())
                if p.is_dir() and p.name != "ERR"]
    if args.only:
        existing = [args.only]

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Computing per-atom RMSF for {len(existing)} target(s) -> {args.out_dir}")
    print(f"  multi-seed mode: aggregating all seed_*/predictions/*.cif for RMSF computation")
    for tid in existing:
        process_one(tid, args.rnapro_out, args.out_dir,
                    sigma0_default=args.sigma0)


if __name__ == "__main__":
    main()
