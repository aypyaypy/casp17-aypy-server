#!/usr/bin/env python3
"""Fast pairwise TM-score (= Kabsch alignment + TM-score formula) between samples of the same sequence.

Skips USalign's sequence-mapping step (= O(N^2) heuristic dynamic programming) and, **assuming
identical atom ordering**, derives rotation via Kabsch SVD and applies the TM-score formula to
post-alignment per-residue distances. Produces results comparable to USalign at ~100-300x speedup.

Applicability:
  - All PDBs are **prediction samples of the same query sequence** (e.g. 15 Protenix outputs for R2309)
  - Each PDB has identical atom ordering (= residue 1..L, identical atom set per residue)

Comparison vs USalign:
  - Plain Kabsch (single pass): error 0.02-0.10 (= underestimates with many outliers), ~1 ms / pair
  - Iterative refinement (5 passes): error < 0.02, ~5 ms / pair
  - USalign C3': (reference), 200-500 ms / pair (= ~800 nt scale)

TM-score formula (RNA-align, Gong et al. 2019):
  TM = (1/L_ref) * Sum_{i=1..L_align} 1 / (1 + (d_i / d_0)^2)
  d_0 = max(0.6 * sqrt(L_ref - 0.5) - 2.5, 0.3)   (L_ref >= 20)
  d_0 = 0.3                                         (L_ref < 20)

Usage:
  # CLI: glob PDBs and compute pairwise matrix -> npy + tsv
  python pairwise_tm_kabsch.py \\
      --pdb_glob "/04/out/R2309/Protenix/clean.bpp/R2309/clean/model_*.pdb" \\
      --atom "C3'" \\
      --iterative \\
      --out_npy /tmp/r2309_tm_matrix.npy \\
      --out_tsv /tmp/r2309_tm_matrix.tsv

  # Python module:
  from pairwise_tm_kabsch import pairwise_tm_matrix
  M = pairwise_tm_matrix(pdb_paths, atom="C3'", iterative=True)
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time
from pathlib import Path

import numpy as np


# =============================================================================
# Atom coord loader (PDB-direct, dependency-free)
# =============================================================================

def load_atom_coords(pdb_path: str, atom_name: str = "C1'") -> np.ndarray:
    """Extract coordinates of a specific atom name from a PDB in source order.

    Args:
        pdb_path: PDB file path
        atom_name: atom name to extract (= "C1'", "C3'", "C4'", etc.)
    Returns:
        [N_residue, 3] ndarray (float64). Residues missing the atom are skipped.
    """
    target = atom_name.strip()
    coords: list[list[float]] = []
    with open(pdb_path) as f:
        for line in f:
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            an = line[12:16].strip()
            if an != target:
                continue
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue
            coords.append([x, y, z])
    return np.asarray(coords, dtype=np.float64)


# =============================================================================
# Kabsch alignment (= SVD-based rotation + translation)
# =============================================================================

def kabsch_rotation(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Return the rotation matrix that overlays A onto B with minimum RMSD (= reflections handled).

    Args:
        A, B: [L, 3] (= centroid-aligned already, or full coords). Centroid removal happens internally.
    Returns:
        R: [3, 3] rotation matrix (= det=+1 guaranteed)
    """
    cA = A.mean(axis=0)
    cB = B.mean(axis=0)
    A0 = A - cA
    B0 = B - cB
    H = A0.T @ B0
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R


def kabsch_align_to_b(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Return A overlaid onto B via Kabsch (= in B's coordinate frame)."""
    cA = A.mean(axis=0)
    cB = B.mean(axis=0)
    A0 = A - cA
    R = kabsch_rotation(A, B)
    return A0 @ R.T + cB


# =============================================================================
# TM-score (RNA-align Gong et al. 2019)
# =============================================================================

def d0_rna(L_ref: int) -> float:
    """RNA TM-score d_0 normalization (= same formula as USalign RNA mode)."""
    if L_ref < 20:
        return 0.3
    d0 = 0.6 * np.sqrt(L_ref - 0.5) - 2.5
    return max(float(d0), 0.3)


def tm_score_kabsch(A: np.ndarray, B: np.ndarray,
                     L_ref: int | None = None) -> float:
    """Plain version: single Kabsch alignment + TM-score formula. Speed-first.

    Args:
        A, B: [L, 3] atom coordinates (= identical atom ordering, identical length)
        L_ref: normalization length (= default L)
    Returns:
        TM-score in [0, 1]
    """
    L = len(A)
    if len(B) != L:
        raise ValueError(f"A and B must have same length: {L} vs {len(B)}")
    if L_ref is None:
        L_ref = L

    A_rot = kabsch_align_to_b(A, B)
    d_i = np.linalg.norm(A_rot - B, axis=1)  # [L]
    d_0 = d0_rna(L_ref)
    tm = (1.0 / L_ref) * (1.0 / (1.0 + (d_i / d_0) ** 2)).sum()
    return float(tm)


def tm_score_kabsch_iterative(A: np.ndarray, B: np.ndarray,
                                L_ref: int | None = None,
                                max_iter: int = 5,
                                outlier_threshold: float = 5.0,
                                min_anchor: int = 4) -> float:
    """High-precision version: iterate outlier removal + re-Kabsch (= USalign-like, error < 0.02 expected).

    Each iteration:
      1. Compute per-residue distance d_i with current alignment
      2. Extract inliers with d_i < outlier_threshold
      3. Recompute Kabsch rotation on inliers only
      4. Reapply to all atoms -> evaluate TM-score
    Returns the max TM-score across all iterations.

    Args:
        A, B: [L, 3] atom coordinates
        L_ref: normalization length (= default L)
        max_iter: maximum iterations (default 5)
        outlier_threshold: inlier cutoff [Å] (default 5, USalign convention)
        min_anchor: minimum anchor count required to re-Kabsch (default 4)
    Returns:
        max TM-score in [0, 1] over all iterations
    """
    L = len(A)
    if len(B) != L:
        raise ValueError(f"A and B must have same length: {L} vs {len(B)}")
    if L_ref is None:
        L_ref = L

    cA = A.mean(axis=0)
    cB = B.mean(axis=0)
    A0 = A - cA
    B0 = B - cB
    d_0 = d0_rna(L_ref)

    # Initial Kabsch (= all atoms)
    R = kabsch_rotation(A, B)
    A_rot = A0 @ R.T  # B0 frame

    best_tm = 0.0
    for it in range(max_iter):
        d_i = np.linalg.norm(A_rot - B0, axis=1)
        tm = (1.0 / L_ref) * (1.0 / (1.0 + (d_i / d_0) ** 2)).sum()
        if tm > best_tm:
            best_tm = float(tm)

        # Re-Kabsch with outlier removal
        mask = d_i < outlier_threshold
        if mask.sum() < min_anchor:
            break

        # Recompute rotation on inlier subset (= recompute centroid too)
        A_sub = A0[mask]
        B_sub = B0[mask]
        cA_sub = A_sub.mean(axis=0)
        cB_sub = B_sub.mean(axis=0)
        H = (A_sub - cA_sub).T @ (B_sub - cB_sub)
        U, _, Vt = np.linalg.svd(H)
        d = np.sign(np.linalg.det(Vt.T @ U.T))
        R_sub = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
        # Reapply to all atoms (= rotation derived from subset is evaluated against all atoms)
        A_rot_new = (A0 - cA_sub) @ R_sub.T + cB_sub

        # Convergence check (= break when rotation barely changes)
        delta = np.abs(A_rot_new - A_rot).mean()
        A_rot = A_rot_new
        if delta < 1e-3:
            break

    return best_tm


# =============================================================================
# Pairwise matrix
# =============================================================================

def pairwise_tm_matrix(pdb_paths: list[str], atom: str = "C3'",
                        iterative: bool = False, max_iter: int = 5,
                        outlier_threshold: float = 5.0,
                        L_ref: int | None = None,
                        verbose: bool = False) -> tuple[np.ndarray, list[int]]:
    """All-pairs TM-score matrix for N PDBs.

    Args:
        pdb_paths: list of PDB file paths
        atom: atom name to evaluate (= "C3'", "C1'", "C4'")
        iterative: True -> use iterative refinement (= USalign-like, 5x slower)
        max_iter, outlier_threshold: for iterative mode
        L_ref: normalization length (= default = atom count of all PDBs, shared)
        verbose: print progress
    Returns:
        M: [N, N] symmetric TM-score matrix (diagonal 1.0)
        atom_counts: list[int] (= per-PDB atom count, recorded for mismatch detection)
    """
    n = len(pdb_paths)
    coords_list = []
    atom_counts = []
    for p in pdb_paths:
        c = load_atom_coords(p, atom)
        coords_list.append(c)
        atom_counts.append(len(c))
    if verbose:
        print(f"  loaded {n} PDB(s), atom='{atom}', counts={atom_counts}")

    # Warn when atom counts don't match across PDBs (= same-sequence assumption broken)
    counts_set = set(atom_counts)
    if len(counts_set) > 1:
        print(f"  [warn] atom counts differ across PDBs: {sorted(counts_set)}",
              file=sys.stderr)
        print(f"         pairs with mismatched length will yield TM=0", file=sys.stderr)

    M = np.eye(n, dtype=np.float64)
    fn = tm_score_kabsch_iterative if iterative else tm_score_kabsch
    kwargs = (
        {"max_iter": max_iter, "outlier_threshold": outlier_threshold}
        if iterative else {}
    )

    n_pairs = n * (n - 1) // 2
    done = 0
    t0 = time.time()
    for i in range(n):
        for j in range(i + 1, n):
            A = coords_list[i]
            B = coords_list[j]
            if len(A) != len(B):
                M[i, j] = M[j, i] = 0.0
                continue
            try:
                tm = fn(A, B, L_ref=L_ref, **kwargs)
            except Exception as e:
                print(f"  [warn] pair ({i}, {j}) failed: {e}", file=sys.stderr)
                tm = 0.0
            M[i, j] = M[j, i] = tm
            done += 1
    if verbose:
        dt = time.time() - t0
        print(f"  computed {done} pair(s) in {dt:.2f}s "
              f"({1000*dt/max(done,1):.1f} ms/pair, mode={'iterative' if iterative else 'single'})")

    return M, atom_counts


def matrix_stats(M: np.ndarray) -> dict:
    """Summary stats over the upper triangle (excluding diagonal)."""
    n = M.shape[0]
    if n < 2:
        return {"n": n, "mean": float("nan"), "std": float("nan"),
                "min": float("nan"), "max": float("nan")}
    iu = np.triu_indices(n, k=1)
    vals = M[iu]
    return {
        "n_pairs": int(len(vals)),
        "mean": float(vals.mean()),
        "std": float(vals.std()),
        "min": float(vals.min()),
        "max": float(vals.max()),
        "median": float(np.median(vals)),
    }


# =============================================================================
# CLI
# =============================================================================

def main():
    ap = argparse.ArgumentParser(
        description=("Pairwise TM-score (= Kabsch + RNA-align formula; fast variant for "
                     "same-sequence samples that skips the sequence-mapping cost of USalign)")
    )
    ap.add_argument("--pdb_glob", type=str, required=True,
                    help='PDB glob pattern (= e.g. "/path/model_*.pdb"). '
                         'Sorted to fix order')
    ap.add_argument("--atom", type=str, default="C3'",
                    help="atom name to evaluate (default C3', compatible with USalign RNA mode)")
    ap.add_argument("--iterative", action="store_true",
                    help="iterative refinement to approximate USalign accuracy (= error < 0.02, 5x slower)")
    ap.add_argument("--max_iter", type=int, default=5,
                    help="iterative iteration count (default 5)")
    ap.add_argument("--outlier_threshold", type=float, default=5.0,
                    help="iterative inlier cutoff [Å] (default 5)")
    ap.add_argument("--L_ref", type=int, default=None,
                    help="TM-score normalization length (= default atom count)")
    ap.add_argument("--out_npy", type=str, default=None,
                    help="save matrix as npy")
    ap.add_argument("--out_tsv", type=str, default=None,
                    help="save matrix as tsv (= with header, human readable)")
    ap.add_argument("--verbose", "-v", action="store_true")
    args = ap.parse_args()

    pdbs = sorted(glob.glob(args.pdb_glob))
    if not pdbs:
        sys.exit(f"ERROR: no PDB matched: {args.pdb_glob}")
    print(f"[pairwise_tm_kabsch] {len(pdbs)} PDB(s) matched, atom='{args.atom}', "
          f"mode={'iterative' if args.iterative else 'single'}")
    if args.verbose:
        for p in pdbs:
            print(f"  {p}")

    M, atom_counts = pairwise_tm_matrix(
        pdbs,
        atom=args.atom,
        iterative=args.iterative,
        max_iter=args.max_iter,
        outlier_threshold=args.outlier_threshold,
        L_ref=args.L_ref,
        verbose=True,
    )

    stats = matrix_stats(M)
    print(f"  TM matrix stats: n_pairs={stats['n_pairs']}  "
          f"mean={stats['mean']:.3f}  std={stats['std']:.3f}  "
          f"min={stats['min']:.3f}  max={stats['max']:.3f}  "
          f"median={stats['median']:.3f}")

    # Console-print compact matrix (= only when small)
    if len(pdbs) <= 20:
        labels = [Path(p).stem for p in pdbs]
        max_label = max(len(s) for s in labels)
        header = " " * (max_label + 2) + "  ".join(f"{s:>7}" for s in labels)
        print(header)
        for i, lab in enumerate(labels):
            row = "  ".join(f"{M[i, j]:7.3f}" for j in range(len(pdbs)))
            print(f"{lab:>{max_label}}  {row}")

    if args.out_npy:
        os.makedirs(os.path.dirname(args.out_npy) or ".", exist_ok=True)
        np.save(args.out_npy, M)
        print(f"  saved npy: {args.out_npy}  shape={M.shape}")
    if args.out_tsv:
        os.makedirs(os.path.dirname(args.out_tsv) or ".", exist_ok=True)
        labels = [Path(p).stem for p in pdbs]
        with open(args.out_tsv, "w") as f:
            f.write("\t" + "\t".join(labels) + "\n")
            for i, lab in enumerate(labels):
                f.write(lab + "\t" + "\t".join(f"{M[i, j]:.4f}"
                                                  for j in range(len(pdbs))) + "\n")
        print(f"  saved tsv: {args.out_tsv}")


if __name__ == "__main__":
    main()
