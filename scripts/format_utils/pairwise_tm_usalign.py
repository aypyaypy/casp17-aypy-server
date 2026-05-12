#!/usr/bin/env python3
"""Parallel pairwise TM-score (RNA, C3' default) via USalign.

Use the reference metric of CASP RNA scoring (= USalign with -mol RNA -atom C3') and
run all pairs (= NC2) over N PDBs in parallel via ProcessPoolExecutor. Useful for
sample-diversity evaluation of diffusion-based RNA predictors (= validated on R2308/RNAPro)
and as the input distance matrix for k-medoid clustering.

Validation results (= 2026-05-03, R2309 Protenix 15 models):
  - Pure USalign:           14 sec / 105 pairs (= 16-worker parallel, 800 nt RNA)
  - Hand-rolled Kabsch (kabsch.py): 0.1 sec / 105 pairs but TM ranking diverges greatly
                            (Pearson 0.33, Kendall 0.23) -- impractical
  -> USalign is **slow but trustworthy**, hand-rolled Kabsch is **fast but unreliable**.
  -> This module is recommended for diversity evaluation / production pipeline.

Usage:
  # CLI: glob PDBs and compute pairwise matrix -> npy + tsv
  python pairwise_tm_usalign.py \\
      --pdb_glob "/04/out/R2309/Protenix/clean.bpp/R2309/clean/model_*.pdb" \\
      --atom "C3'" \\
      --n_workers 16 \\
      --out_npy /tmp/r2309_tm.npy \\
      --out_tsv /tmp/r2309_tm.tsv

  # Python module:
  from pairwise_tm_usalign import pairwise_tm_matrix
  M, info = pairwise_tm_matrix(pdb_paths, atom="C3'", n_workers=16)
  # M : [N, N] symmetric TM-score matrix (diagonal 1.0)
  # info: {"aligned_len": [N,N] int, "rmsd": [N,N] float, "elapsed_sec": float}
"""
from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np


# USalign binary: resolves to <repo_root>/vendor/USalign/USalign by default
# (built by setup.sh), overridable via USALIGN_BIN env var.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
USALIGN = os.environ.get("USALIGN_BIN", os.path.join(_REPO_ROOT, "vendor", "USalign", "USalign"))


# =============================================================================
# Single-pair USalign caller
# =============================================================================

def tm_score_usalign(pdb1: str, pdb2: str, atom: str = "C3'",
                      mol: str = "RNA",
                      timeout: int = 1800) -> tuple[float, int, float]:
    """Run USalign for a single pair and extract TM-score / aligned_length / RMSD.

    USalign output example:
        Length of Structure_1: 810 residues
        Length of Structure_2: 810 residues
        Aligned length= 261, RMSD=   8.52, Seq_ID=n_identical/n_aligned= 0.241
        TM-score= 0.25132 (normalized by length of Structure_1: L=810, d0=14.57)
        TM-score= 0.25132 (normalized by length of Structure_2: L=810, d0=14.57)

    Args:
        pdb1, pdb2: PDB file paths
        atom: -atom argument (default "C3'", USalign RNA-mode convention)
        mol: -mol argument (default "RNA")
        timeout: subprocess timeout in seconds
    Returns:
        (tm_score, aligned_length, rmsd). On failure: (0.0, 0, 0.0).
        TM-score is the value normalized by Structure_1; equals _2 when lengths match.
    """
    try:
        r = subprocess.run(
            [USALIGN, "-mol", mol, "-atom", atom, pdb1, pdb2],
            capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return 0.0, 0, 0.0
    except FileNotFoundError:
        return 0.0, 0, 0.0

    tm = None
    aligned_len = 0
    rmsd = 0.0
    for line in r.stdout.splitlines():
        if line.startswith("TM-score=") and tm is None:
            try:
                tm = float(line.split()[1])
            except (ValueError, IndexError):
                pass
        elif line.startswith("Aligned length"):
            # "Aligned length= 261, RMSD=   8.52, Seq_ID=..."
            parts = line.replace(",", "").split()
            try:
                aligned_len = int(parts[2])
                rmsd = float(parts[4])
            except (ValueError, IndexError):
                pass
    if tm is None:
        tm = 0.0
    return float(tm), int(aligned_len), float(rmsd)


# Module-level worker (= ProcessPoolExecutor needs a picklable function)
def _run_one_pair(args_tuple):
    i, j, p1, p2, atom, mol, timeout = args_tuple
    tm, al, rm = tm_score_usalign(p1, p2, atom=atom, mol=mol, timeout=timeout)
    return i, j, tm, al, rm


# =============================================================================
# Pairwise matrix (parallel)
# =============================================================================

def pairwise_tm_matrix(pdb_paths: list[str], atom: str = "C3'",
                        mol: str = "RNA", n_workers: int = 16,
                        timeout: int = 1800, verbose: bool = False
                        ) -> tuple[np.ndarray, dict]:
    """Compute the all-pairs TM-score matrix for N PDBs in parallel.

    Args:
        pdb_paths: list of PDB file paths (= sort recommended for stable output ordering)
        atom: USalign -atom (default "C3'", CASP RNA scoring convention)
        mol: USalign -mol (default "RNA")
        n_workers: ProcessPoolExecutor max_workers (default 16)
        timeout: per-pair subprocess timeout in seconds
        verbose: print progress
    Returns:
        M: [N, N] symmetric TM-score matrix (diagonal 1.0)
        info: dict {
            "aligned_len": [N, N] int,
            "rmsd":         [N, N] float,
            "elapsed_sec":  float,
            "n_pairs":      int,
            "ms_per_pair":  float,
        }
    """
    n = len(pdb_paths)
    if n < 2:
        return np.eye(n, dtype=np.float64), {
            "aligned_len": np.zeros((n, n), dtype=int),
            "rmsd": np.zeros((n, n), dtype=np.float64),
            "elapsed_sec": 0.0, "n_pairs": 0, "ms_per_pair": 0.0,
        }

    pairs = [
        (i, j, pdb_paths[i], pdb_paths[j], atom, mol, timeout)
        for i in range(n) for j in range(i + 1, n)
    ]
    n_pairs = len(pairs)

    M = np.eye(n, dtype=np.float64)
    aligned_M = np.zeros((n, n), dtype=int)
    rmsd_M = np.zeros((n, n), dtype=np.float64)

    t0 = time.time()
    done = 0
    next_log = max(1, n_pairs // 10)
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futures = [ex.submit(_run_one_pair, p) for p in pairs]
        for f in as_completed(futures):
            i, j, tm, al, rm = f.result()
            M[i, j] = M[j, i] = tm
            aligned_M[i, j] = aligned_M[j, i] = al
            rmsd_M[i, j] = rmsd_M[j, i] = rm
            done += 1
            if verbose and (done % next_log == 0 or done == n_pairs):
                dt = time.time() - t0
                eta = dt * (n_pairs - done) / max(done, 1)
                print(f"  [{done}/{n_pairs}] {dt:.1f}s elapsed, eta {eta:.1f}s")

    dt = time.time() - t0
    info = {
        "aligned_len": aligned_M,
        "rmsd": rmsd_M,
        "elapsed_sec": dt,
        "n_pairs": n_pairs,
        "ms_per_pair": 1000.0 * dt / max(n_pairs, 1),
    }
    return M, info


def matrix_stats(M: np.ndarray) -> dict:
    """Summary stats over the upper triangle (excluding diagonal)."""
    n = M.shape[0]
    if n < 2:
        return {"n_pairs": 0, "mean": float("nan"), "std": float("nan"),
                "min": float("nan"), "max": float("nan"), "median": float("nan")}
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
        description=("Parallel pairwise TM-score (RNA, C3') via USalign. "
                     "Same reference metric as CASP scoring. Useful for diversity "
                     "evaluation / k-medoid clustering distance matrix."),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--pdb_glob", type=str, required=True,
                    help='PDB glob pattern (= e.g. "/path/model_*.pdb"). '
                         'Sorted to fix order')
    ap.add_argument("--pdb_list", type=str, default=None,
                    help='PDB path list file (= one path per line). Mutually exclusive with --pdb_glob; '
                         'when given, order is fixed to the file order (= no sort)')
    ap.add_argument("--atom", type=str, default="C3'",
                    help="USalign -atom (CASP RNA scoring convention = C3')")
    ap.add_argument("--mol", type=str, default="RNA",
                    help="USalign -mol")
    ap.add_argument("--n_workers", type=int, default=16,
                    help="parallel worker count (= ProcessPoolExecutor max_workers)")
    ap.add_argument("--timeout", type=int, default=1800,
                    help="per-pair subprocess timeout in seconds")
    ap.add_argument("--out_npy", type=str, default=None,
                    help="save TM matrix as npy")
    ap.add_argument("--out_aux_npz", type=str, default=None,
                    help="save aligned_length / RMSD / labels as npz too")
    ap.add_argument("--out_tsv", type=str, default=None,
                    help="save TM matrix as tsv (= with header, human readable)")
    ap.add_argument("--verbose", "-v", action="store_true")
    args = ap.parse_args()

    # PDB list (= prefer --pdb_list; otherwise glob)
    if args.pdb_list:
        with open(args.pdb_list) as f:
            pdbs = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    else:
        pdbs = sorted(glob.glob(args.pdb_glob))
    if not pdbs:
        sys.exit(f"ERROR: no PDB matched (pdb_glob={args.pdb_glob}, "
                  f"pdb_list={args.pdb_list})")
    for p in pdbs:
        if not os.path.exists(p):
            sys.exit(f"ERROR: PDB not found: {p}")
    if not os.path.exists(USALIGN):
        sys.exit(f"ERROR: USalign binary not found: {USALIGN}")

    print(f"[pairwise_tm_usalign] {len(pdbs)} PDB(s), "
          f"{len(pdbs)*(len(pdbs)-1)//2} pairs, atom='{args.atom}', "
          f"mol={args.mol}, n_workers={args.n_workers}")
    if args.verbose:
        for p in pdbs:
            print(f"  {p}")

    M, info = pairwise_tm_matrix(
        pdbs, atom=args.atom, mol=args.mol,
        n_workers=args.n_workers, timeout=args.timeout, verbose=True,
    )

    print(f"  total: {info['elapsed_sec']:.1f}s, "
          f"{info['ms_per_pair']:.1f} ms/pair")

    stats = matrix_stats(M)
    print(f"  TM stats: n_pairs={stats['n_pairs']}  "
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

    if args.out_aux_npz:
        os.makedirs(os.path.dirname(args.out_aux_npz) or ".", exist_ok=True)
        labels = np.array([Path(p).stem for p in pdbs])
        np.savez(
            args.out_aux_npz,
            tm=M,
            aligned_len=info["aligned_len"],
            rmsd=info["rmsd"],
            labels=labels,
        )
        print(f"  saved npz: {args.out_aux_npz}")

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
