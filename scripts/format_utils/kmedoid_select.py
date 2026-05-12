#!/usr/bin/env python3
"""Top-K selection from multi-seed cifs via structural clustering to ensure fold-mode diversity.

A script that complements / replaces the "sigma ranking" in filter_warp_and_rank. Sigma
(= mean pseudo-pLDDT, etc.) is an indirect proxy via self-consistency and tends to bias
toward dominant-fold collapse. This script **directly extracts fold modes via structural
clustering** and adopts the medoid of each cluster as a representative -- a principled
diverse-pick.

Inputs:
  - <pseudo_plddt_dir>/<tid>/aligned_samples.npy  [N_cif, N_atom, 3]
                                                  (= aligned by iterative_mean_align in
                                                     compute_pseudo_plddt.py)
  - <pseudo_plddt_dir>/<tid>/meta.json            (= cif_paths list, cif index -> source path)
  - <src_dir>/<tid>/clean/model_*.pdb             (= PDBs that passed clean_with_rpr;
                                                     N in model_N.pdb is assumed synced
                                                     with cif index 1:1)

Steps:
  1. Load aligned_samples.npy
  2. Compute pairwise C1' RMSD matrix (= [N_cif, N_cif]) (= numpy-vectorized, ~5 sec)
     - Already aligned, so directly subtract and sqrt(mean(diff^2))
     - Use C1' atoms only (= each atom's atom_name == "C1'")
  3. k-medoid clustering (k=5, PAM algorithm, hand-rolled in numpy, dependency-free)
  4. Sort by cluster member count -> select top-K
  5. Resolve each cluster's medoid index -> cif_paths -> source cif basename -> model_N.pdb in src_dir
  6. Rename-copy as <out_dir>/<tid>/clean/model_<1..K>.pdb
  7. Record cluster size, medoid index, source cif path, pairwise distance stats etc. in
     <out_dir>/<tid>/SLOT_LOG.json

Usage:
  python kmedoid_select.py \\
    --pseudo_plddt_dir /04/out/<tid>/<predictor>/pseudo_plddt \\
    --src_dir /04/out/<tid>/<predictor>/clean \\
    --out_dir /04/out/<tid>/<predictor>/clean_top5 \\
    --target_ids R2307 \\
    --k 5
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


# USalign binary: resolves to <repo_root>/vendor/USalign/USalign by default
# (built by setup.sh), overridable via USALIGN_BIN env var.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
USALIGN = os.environ.get("USALIGN_BIN", os.path.join(_REPO_ROOT, "vendor", "USalign", "USalign"))


def load_aligned_and_meta(pseudo_plddt_dir: str, target_id: str):
    """Load the aligned_samples.npy + meta.json emitted by compute_pseudo_plddt.py.

    Returns:
        aligned: [N_cif, N_atom, 3] (= Kabsch-aligned)
        cif_paths: list[str] (= mapping cif index -> source path)
        atom_names: list[str] (= per-atom name, used for the C1' filter)
        res_ids: list[int]
    """
    tdir = os.path.join(pseudo_plddt_dir, target_id)
    aligned_path = os.path.join(tdir, "aligned_samples.npy")
    meta_path = os.path.join(tdir, "meta.json")
    if not os.path.exists(aligned_path):
        raise FileNotFoundError(
            f"aligned_samples.npy not found: {aligned_path}\n"
            f"Hint: rerun compute_pseudo_plddt.py with the new logic (= aligned-output support)"
        )
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"meta.json not found: {meta_path}")
    aligned = np.load(aligned_path)
    meta = json.load(open(meta_path))
    cif_paths = meta.get("cif_paths") or []
    if len(cif_paths) != aligned.shape[0]:
        raise RuntimeError(
            f"meta.cif_paths len={len(cif_paths)} != aligned rows={aligned.shape[0]}"
        )
    atom_names = meta.get("atom_names") or []
    res_ids = meta.get("atom_to_res_id") or []
    return aligned, cif_paths, atom_names, res_ids


def filter_severe_warp(aligned: np.ndarray, atom_names: list[str],
                          warp_threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """Exclude cifs (= severe warp) whose max connected C1'-C1' distance exceeds threshold.

    Returns:
        keep_mask: [N_cif] bool (= True means keep)
        max_consec: [N_cif] float (= max consecutive C1' distance per cif [Å])
    """
    c1_mask = np.array([an == "C1'" for an in atom_names], dtype=bool)
    if c1_mask.sum() < 2:
        # 0 or 1 C1' present -> keep all (= distance not computable)
        n_cif = aligned.shape[0]
        return np.ones(n_cif, dtype=bool), np.zeros(n_cif, dtype=np.float32)
    coords = aligned[:, c1_mask, :]              # [N_cif, N_c1, 3]
    diff = np.diff(coords, axis=1)                # [N_cif, N_c1-1, 3]
    consec = np.linalg.norm(diff, axis=-1)        # [N_cif, N_c1-1]
    max_consec = consec.max(axis=-1).astype(np.float32)  # [N_cif]
    keep = max_consec <= warp_threshold
    return keep, max_consec


def pairwise_tm_score_c3prime(pdb_paths: list[str]) -> np.ndarray:
    """Pairwise TM-score (C3') via USalign, intended for N=3-5.

    Returns: [N, N] symmetric matrix, diagonal 1.0
    """
    n = len(pdb_paths)
    tm = np.eye(n, dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            r = subprocess.run(
                [USALIGN, "-mol", "RNA", "-atom", "C3'",
                 pdb_paths[i], pdb_paths[j]],
                capture_output=True, text=True,
            )
            for line in r.stdout.splitlines():
                if line.startswith("TM-score="):
                    val = float(line.split()[1])
                    tm[i, j] = tm[j, i] = val
                    break
    return tm


def select_topk_diverse_by_avg_tm(tm_matrix: np.ndarray, k_select: int) -> list[int]:
    """Select top k_select by smallest avg TM (= least similar to others); ties broken by lower index."""
    n = tm_matrix.shape[0]
    if n == 0 or k_select == 0:
        return []
    # avg TM excluding self = (sum - diag) / (n - 1)
    if n == 1:
        return [0]
    avg_tm_others = (tm_matrix.sum(axis=1) - np.diag(tm_matrix)) / (n - 1)
    # Ascending (= more outlier wins); ties broken by lower index
    order = np.lexsort((np.arange(n), avg_tm_others))
    return order[:k_select].tolist()


def compute_pairwise_rmsd_c1prime(aligned: np.ndarray,
                                    atom_names: list[str]) -> np.ndarray:
    """Compute the C1'-only pairwise RMSD matrix [N_cif, N_cif].

    aligned is already in a common frame, so direct coordinate diff is OK (= no Kabsch).
    """
    # C1' atom mask
    c1_mask = np.array([an == "C1'" for an in atom_names], dtype=bool)
    if c1_mask.sum() == 0:
        # Fallback: use all atoms (= safety net when no C1' is found)
        print(f"  [warn] no C1' atom found, fallback to all-atom RMSD")
        c1_mask = np.ones(aligned.shape[1], dtype=bool)
    coords_c1 = aligned[:, c1_mask, :]  # [N_cif, N_c1, 3]
    n_cif = coords_c1.shape[0]
    rmsd = np.zeros((n_cif, n_cif), dtype=np.float32)
    for i in range(n_cif):
        # vectorize over j (broadcast)
        diff = coords_c1[i:i+1] - coords_c1  # [N_cif, N_c1, 3]
        sq = (diff ** 2).sum(axis=-1)        # [N_cif, N_c1]
        msd = sq.mean(axis=-1)                # [N_cif]
        rmsd[i] = np.sqrt(msd)
    # Symmetrize (= safety net for tiny asymmetry from numerical error)
    rmsd = 0.5 * (rmsd + rmsd.T)
    return rmsd


def kmedoid_pam(dist: np.ndarray, k: int, n_init: int = 5,
                 max_iter: int = 100, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Hand-rolled numpy PAM (= Partitioning Around Medoids) algorithm. Dependency-free.

    Args:
        dist:    [N, N] symmetric distance matrix
        k:       number of clusters
        n_init:  number of random restarts (= local-optimum mitigation)
        max_iter: per-init iteration cap
        seed:    RNG seed

    Returns:
        medoid_indices: [k] (= sample index of each cluster's medoid)
        labels:         [N] (= cluster label 0..k-1 per sample)
    """
    n = dist.shape[0]
    if k >= n:
        raise ValueError(f"k={k} >= N={n}; need k < N")
    rng = np.random.default_rng(seed)

    best_total_cost = np.inf
    best_medoids = None
    best_labels = None

    for init in range(n_init):
        # Init: randomly nominate k samples as medoids
        medoids = rng.choice(n, size=k, replace=False)
        for it in range(max_iter):
            # assign each sample to nearest medoid
            d_to_medoids = dist[:, medoids]  # [N, k]
            labels = d_to_medoids.argmin(axis=1)
            total_cost = d_to_medoids[np.arange(n), labels].sum()
            # update: within each cluster, pick the sample with the smallest distance sum as new medoid
            new_medoids = np.copy(medoids)
            for c in range(k):
                in_cluster = np.where(labels == c)[0]
                if len(in_cluster) == 0:
                    continue
                # within-cluster sub-matrix (= row indices = in_cluster, col indices = in_cluster)
                sub = dist[np.ix_(in_cluster, in_cluster)]
                cluster_costs = sub.sum(axis=1)  # distance sum to each candidate medoid
                new_medoids[c] = in_cluster[cluster_costs.argmin()]
            if np.array_equal(new_medoids, medoids):
                break
            medoids = new_medoids
        # Update best by final cost
        d_to = dist[:, medoids]
        final_labels = d_to.argmin(axis=1)
        final_cost = d_to[np.arange(n), final_labels].sum()
        if final_cost < best_total_cost:
            best_total_cost = final_cost
            best_medoids = medoids.copy()
            best_labels = final_labels.copy()
    return best_medoids, best_labels


def cif_path_to_clean_pdb(cif_path: str, src_clean_dir: str, target_id: str,
                            cif_index: int) -> str | None:
    """Resolve the clean PDB path (= <src>/<tid>/clean/model_N.pdb) from a source cif path
    (= /.../seed_S/predictions/<tid>_sample_R_new.cif).

    Assumes cif_paths order is in sync with model_*.pdb naming in clean dir; returns
    model_<cif_index+1>.pdb (= depends on clean_with_rpr's processing order).
    Falls back to basename match when not present.
    """
    # Primary path: model_<cif_index+1>.pdb (= clean_with_rpr's sequential naming)
    candidate_path = os.path.join(src_clean_dir, target_id, "clean",
                                    f"model_{cif_index + 1}.pdb")
    if os.path.exists(candidate_path):
        return candidate_path
    # Fallback: scan model_*.pdb in clean dir in order
    clean_dir = os.path.join(src_clean_dir, target_id, "clean")
    if not os.path.isdir(clean_dir):
        return None
    pdbs = sorted(Path(clean_dir).glob("model_*.pdb"))
    if cif_index < len(pdbs):
        return str(pdbs[cif_index])
    return None


def select_top_k_medoids(medoids: np.ndarray, labels: np.ndarray,
                          dist: np.ndarray, k_select: int) -> list[dict]:
    """Sort by cluster size and select top-K.

    Returns:
        list of dict: each {"cluster_idx", "medoid_idx", "size", "intra_mean_dist"}
        sorted by size desc, then medoid_idx asc (tiebreak).
    """
    k_total = len(medoids)
    info = []
    for c in range(k_total):
        in_cluster = np.where(labels == c)[0]
        size = len(in_cluster)
        if size == 0:
            continue
        # Intra-cluster mean distance (= average distance from medoid to members)
        med = medoids[c]
        intra_mean = float(dist[med, in_cluster].mean())
        info.append({
            "cluster_idx": int(c),
            "medoid_idx": int(med),
            "size": int(size),
            "intra_mean_dist": intra_mean,
            "members": in_cluster.tolist(),
        })
    info.sort(key=lambda x: (-x["size"], x["medoid_idx"]))
    return info[:k_select]


def process_target(target_id: str, pseudo_plddt_dir: str, src_dir: str,
                    out_dir: str, k: int, k_select: int, seed: int,
                    warp_threshold: float, verbose: bool = True) -> dict | None:
    """For one target: warp filter -> algorithm branching by N -> select top-K_select.

    Algorithm branching (= per user spec):
      N == 0:        emit 0 models (= all cifs severely warped)
      N == 1:        keep the single cif as-is (= the only filter-passing cif)
      N == 2:        keep both cifs as-is (= cif index order, k-medoid skipped)
      3 <= N <= 5:   pairwise TM-score (C3') over all pairs; select top K_select (default 2)
                     by smallest avg TM excluding self (= most outlier)
      N > 5:         k-medoid (k=5, PAM) -> medoids of top K_select clusters by size

    Outputs:
      <out_dir>/<tid>/clean/model_<1..n_emitted>.pdb (= 0-K_select files)
      <out_dir>/<tid>/SLOT_LOG.json (= warp filter details + algorithm branch + selection result)
    """
    t0 = time.time()
    try:
        aligned, cif_paths, atom_names, res_ids = load_aligned_and_meta(
            pseudo_plddt_dir, target_id)
    except (FileNotFoundError, RuntimeError) as e:
        print(f"  [skip] {target_id}: {e}")
        return None

    n_cif_input = aligned.shape[0]
    n_atom = aligned.shape[1]

    # === Step 3: warp filter (= drop severe) ===
    keep_mask, max_consec = filter_severe_warp(aligned, atom_names, warp_threshold)
    n_kept = int(keep_mask.sum())
    n_excluded = int((~keep_mask).sum())
    # original_indices: filtered subset index -> recover original cif index
    original_indices = np.where(keep_mask)[0].tolist()
    aligned_kept = aligned[keep_mask]
    cif_paths_kept = [cif_paths[i] for i in original_indices]

    if verbose:
        print(f"  [{target_id}] warp filter (threshold={warp_threshold}A): "
              f"input={n_cif_input}, keep={n_kept}, excluded={n_excluded}")

    # === Step 4: algorithm branching ===
    selected_kept_indices: list[int]   # index list within filtered subset
    algorithm: str
    cluster_info_extra: list[dict] = []

    if n_kept == 0:
        selected_kept_indices = []
        algorithm = "all_severe_warp_excluded"
        if verbose:
            print(f"  [warn] {target_id}: all cif severely warped, n_emitted=0")

    elif n_kept <= 2:
        # N=1 or N=2: keep as-is (= cif index order)
        selected_kept_indices = list(range(n_kept))
        algorithm = "small_n_passthrough"

    elif n_kept <= 5:
        # 3 <= N <= 5: pairwise TM-score (C3') + most outlier
        # Resolve PDB paths (= USalign input)
        kept_pdb_paths = []
        for j, orig_idx in enumerate(original_indices):
            pdb = cif_path_to_clean_pdb(cif_paths[orig_idx], src_dir, target_id, orig_idx)
            if pdb is None or not os.path.exists(pdb):
                print(f"  [warn] {target_id}: clean PDB not found for cif_idx={orig_idx}")
                kept_pdb_paths.append(None)
            else:
                kept_pdb_paths.append(pdb)
        # Drop cifs without PDB
        valid_local = [j for j, p in enumerate(kept_pdb_paths) if p is not None]
        if len(valid_local) < n_kept and verbose:
            print(f"  [warn] {target_id}: {n_kept - len(valid_local)} kept cif lack clean PDB")
        valid_pdbs = [kept_pdb_paths[j] for j in valid_local]
        if len(valid_pdbs) <= 2:
            # N=0,1,2 after PDB resolution -> keep as-is
            selected_kept_indices = valid_local
            algorithm = "small_n_pdb_resolved_passthrough"
        else:
            tm_matrix = pairwise_tm_score_c3prime(valid_pdbs)
            picked_local = select_topk_diverse_by_avg_tm(tm_matrix, k_select=k_select)
            selected_kept_indices = [valid_local[j] for j in picked_local]
            algorithm = f"pairwise_tm_diverse_n{len(valid_pdbs)}"
            if verbose:
                avg_tm_others = (tm_matrix.sum(axis=1) - np.diag(tm_matrix)) / (len(valid_pdbs) - 1)
                for slot_idx, j in enumerate(picked_local, start=1):
                    print(f"    slot {slot_idx}: kept_idx={valid_local[j]} "
                          f"avg_TM_others={avg_tm_others[j]:.3f} (lower = more diverse)")

    else:
        # N > 5: k-medoid (k=5), select top K_select medoids by cluster size
        dist = compute_pairwise_rmsd_c1prime(aligned_kept, atom_names)
        medoids, labels = kmedoid_pam(dist, k=k, seed=seed)
        top_clusters = select_top_k_medoids(medoids, labels, dist, k_select=k_select)
        selected_kept_indices = [info["medoid_idx"] for info in top_clusters]
        cluster_info_extra = top_clusters
        algorithm = f"kmedoid_pam_k{k}"

    # === Step 5: PDB copy + SLOT_LOG ===
    out_clean = os.path.join(out_dir, target_id, "clean")
    os.makedirs(out_clean, exist_ok=True)

    slot_log: list[dict] = []
    n_copied = 0
    for slot_idx, kept_idx in enumerate(selected_kept_indices, start=1):
        orig_idx = original_indices[kept_idx]
        cif_path = cif_paths[orig_idx]
        clean_pdb = cif_path_to_clean_pdb(cif_path, src_dir, target_id, orig_idx)
        slot_record = {
            "slot": slot_idx,
            "cif_index_original": int(orig_idx),
            "cif_index_kept_subset": int(kept_idx),
            "cif_path": cif_path,
            "max_consec_c1": float(max_consec[orig_idx]),
        }
        if cluster_info_extra:
            slot_record["cluster_info"] = cluster_info_extra[slot_idx - 1]
        if clean_pdb is None or not os.path.exists(clean_pdb):
            print(f"  [warn] {target_id} slot {slot_idx}: clean PDB not found "
                  f"(cif_idx={orig_idx})")
            slot_record["clean_pdb_src"] = None
            slot_record["clean_pdb_dst"] = None
            slot_log.append(slot_record)
            continue
        dst_pdb = os.path.join(out_clean, f"model_{slot_idx}.pdb")
        shutil.copy(clean_pdb, dst_pdb)
        n_copied += 1
        slot_record["clean_pdb_src"] = clean_pdb
        slot_record["clean_pdb_dst"] = dst_pdb
        slot_log.append(slot_record)
        if verbose:
            print(f"    slot {slot_idx}: orig_cif_idx={orig_idx} max_consec={max_consec[orig_idx]:.2f}A "
                  f"-> {os.path.basename(dst_pdb)}")

    dt = time.time() - t0
    log = {
        "target_id": target_id,
        "n_cif_input": n_cif_input,
        "n_atom": n_atom,
        "warp_filter": {
            "threshold": float(warp_threshold),
            "n_input": n_cif_input,
            "n_kept": n_kept,
            "n_excluded": n_excluded,
            "max_consec_per_cif": max_consec.tolist(),
        },
        "algorithm": algorithm,
        "k": k,
        "k_select": k_select,
        "seed": seed,
        "n_emitted": n_copied,
        "selected_slots": slot_log,
        "elapsed_sec": dt,
    }
    log_path = os.path.join(out_dir, target_id, "SLOT_LOG.json")
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)
    if verbose:
        print(f"  [{target_id}] done in {dt:.1f}s, n_emitted={n_copied}/{k_select} "
              f"(algorithm={algorithm})")
    return log


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pseudo_plddt_dir", type=str, required=True,
                    help="root of compute_pseudo_plddt.py outputs (= aligned_samples.npy + meta.json)")
    ap.add_argument("--src_dir", type=str, required=True,
                    help="root of clean_with_rpr.sh outputs (= <tid>/clean/model_*.pdb)")
    ap.add_argument("--out_dir", type=str, required=True,
                    help="root for selection outputs (= <tid>/clean/model_<1..K>.pdb + SLOT_LOG.json)")
    ap.add_argument("--target_ids", type=str, default=None,
                    help="comma-separated target_id subset (default: every entry under pseudo_plddt_dir)")
    ap.add_argument("--k", type=int, default=5,
                    help="k for k-medoid clustering (= total medoid count, default 5, applied when N>5)")
    ap.add_argument("--k_select", type=int, default=2,
                    help="final number of slots to keep (= default 2, designed for RNAPro slot allocation)")
    ap.add_argument("--warp_threshold", type=float, default=15.0,
                    help="severe-warp exclusion threshold [Å]; cifs with max consecutive C1' > this are dropped "
                         "(default 15, 0 disables the filter)")
    ap.add_argument("--seed", type=int, default=0,
                    help="kmedoid PAM RNG seed (default 0)")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    pseudo_dir = args.pseudo_plddt_dir
    if not os.path.isdir(pseudo_dir):
        sys.exit(f"ERROR: pseudo_plddt_dir not found: {pseudo_dir}")

    if args.target_ids:
        targets = [t.strip() for t in args.target_ids.split(",") if t.strip()]
    else:
        targets = sorted(p.name for p in Path(pseudo_dir).iterdir()
                          if p.is_dir() and p.name != "ERR")

    print(f"[kmedoid_select] {len(targets)} target(s), k={args.k}, k_select={args.k_select}, "
          f"warp_threshold={args.warp_threshold}A")
    print(f"  pseudo_plddt_dir = {pseudo_dir}")
    print(f"  src_dir          = {args.src_dir}")
    print(f"  out_dir          = {args.out_dir}")

    n_ok = 0
    for tid in targets:
        log = process_target(tid, pseudo_dir, args.src_dir, args.out_dir,
                              k=args.k, k_select=args.k_select, seed=args.seed,
                              warp_threshold=args.warp_threshold,
                              verbose=args.verbose)
        if log is not None:
            n_ok += 1
    print(f"[kmedoid_select] processed {n_ok}/{len(targets)} target(s) successfully")


if __name__ == "__main__":
    main()
