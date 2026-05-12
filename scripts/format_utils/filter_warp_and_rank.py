#!/usr/bin/env python3
"""From a multi-seed * multi-sample PDB pool, select top-K by warp tier + ranking metric
and copy them with renumbering to clean_top5/<tid>/clean/model_<1..K>.pdb.

Design:
  * Assumes the inference stage emits seed=[101..120] * N_sample=5 = 100 cif/target
  * Already expanded as model_1..100.pdb in clean_with_rpr.sh sort order
  * This script:
      1. Computes consecutive C1'-C1' distances and classifies warp tiers
         - OK     : max < warp_threshold (default 15 Å, relaxed from 10 -> 15 on 2026-05-02)
         - mild   : warp_threshold <= max < severe_threshold (default 20 Å)
         - severe : max >= severe_threshold
      2. Obtains the ranking metric
         - Protenix: ranking_score in <work>/output.<pipeline>/<tid>/seed_<S>/predictions/
                     <tid>_summary_confidence_sample_<R>.json
         - RNAPro / RNAPro_assembly: mean of <work>/pseudo_plddt/<tid>/pseudo_plddt_sigma*.npy
                                     (= per-residue mean B-factor equivalent)
         - none: no ranking metric, sort by ascending warp distance (max C1'-C1' asc)
      3. Top-K selection (default K=5):
         - Within OK set: ranking desc (or warp distance asc)
         - Top up shortfall from mild -> severe by warp distance asc (= guarantees 5 models)
      4. Copy chosen PDBs with renumbering to <out_dir>/<tid>/clean/model_<1..K>.pdb
      5. Record sources in <out_dir>/<tid>/SLOT_LOG.json

Usage:
    # Protenix (read ranking_score from JSON)
    python filter_warp_and_rank.py \\
        --src_dir <work>/clean.plain \\
        --out_dir <work>/clean_top5.plain \\
        --ranking_source protenix \\
        --inference_root <work>/output.plain

    # RNAPro (read pseudo-pLDDT mean from npy)
    python filter_warp_and_rank.py \\
        --src_dir <work>/clean \\
        --out_dir <work>/clean_top5 \\
        --ranking_source rnapro \\
        --pseudo_plddt_dir <work>/pseudo_plddt

    # No ranking (sort by warp distance only)
    python filter_warp_and_rank.py \\
        --src_dir <work>/clean \\
        --out_dir <work>/clean_top5 \\
        --ranking_source none
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from glob import glob
from pathlib import Path

import numpy as np

# ===== C1'-C1' distance computation (port of detect_chain_break.py logic) =====


def parse_pdb_c1prime(path: str) -> list[tuple[str, int, tuple[float, float, float]]]:
    """Parse a PDB and return [(chain, resid, (x,y,z))] for C1' atoms only.
    chain ID = col 22, resid = cols 23-26, coords = cols 31-54.
    """
    out = []
    with open(path) as f:
        for line in f:
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            atom = line[12:16].strip()
            if atom != "C1'":
                continue
            try:
                resid = int(line[22:26])
                chain = line[21:22].strip()
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except (ValueError, IndexError):
                continue
            out.append((chain, resid, (x, y, z)))
    return out


def max_c1c1_distance(pdb_path: str) -> float:
    """Return the max C1'-C1' distance among consecutive residues (same chain, sequential resid).
    Skip residues without C1' or chain transitions."""
    c1s = parse_pdb_c1prime(pdb_path)
    if len(c1s) < 2:
        return 0.0
    max_d = 0.0
    for i in range(len(c1s) - 1):
        ch_a, r_a, p_a = c1s[i]
        ch_b, r_b, p_b = c1s[i + 1]
        if ch_a != ch_b or r_b != r_a + 1:
            continue
        d = math.sqrt(sum((p_a[k] - p_b[k]) ** 2 for k in range(3)))
        if d > max_d:
            max_d = d
    return max_d


# ===== Obtain ranking metric =====


def parse_seed_sample_from_clean_pdb(pdb_path: str, src_dir: Path) -> tuple[int, int] | None:
    """Assuming clean_with_rpr.sh numbered files in sort order (seed asc, sample asc) as
    model_1..N, infer (seed, sample) from the model_idx.

    => This is hard to do reliably, so when ranking_source != 'none', the caller passes
    inference_root separately and we sort all cifs there by `seed asc, sample asc` to build
    a correspondence list. This function is unused (kept as a compatibility stub).
    """
    return None


def build_ranking_map_protenix(
    inference_root: Path, target_id: str
) -> list[float] | None:
    """Build a list of ranking_score from the Protenix output dir, indexed by
    model_idx (1-indexed in clean_with_rpr.sh sort order).
    Expected layout:
      <inference_root>/<target_id>/seed_<S>/predictions/<target_id>_summary_confidence_sample_<R>.json
    Sort by the same key as the cifs to match cif order exactly.
    """
    tid_dir = inference_root / target_id
    if not tid_dir.is_dir():
        return None
    cifs = sorted(tid_dir.glob("seed_*/predictions/*_sample_*.cif"))
    if not cifs:
        return None
    scores: list[float] = []
    for cif in cifs:
        # cif: <tid>_sample_<R>.cif -> JSON: <tid>_summary_confidence_sample_<R>.json
        pred_dir = cif.parent
        cif_name = cif.name
        # parse rank index
        # ex: 9G4P_sample_3.cif -> R=3
        try:
            r_idx = int(cif_name.split("_sample_")[-1].split(".")[0])
        except (ValueError, IndexError):
            scores.append(float("nan"))
            continue
        json_path = pred_dir / f"{target_id}_summary_confidence_sample_{r_idx}.json"
        if not json_path.exists():
            scores.append(float("nan"))
            continue
        try:
            with open(json_path) as f:
                d = json.load(f)
            scores.append(float(d.get("ranking_score", float("nan"))))
        except (json.JSONDecodeError, ValueError):
            scores.append(float("nan"))
    return scores


def build_ranking_map_rnapro(
    pseudo_plddt_dir: Path, target_id: str, n_models: int
) -> list[float] | None:
    """For RNAPro / RNAPro_assembly: build a list of model_idx -> mean pLDDT from pseudo-pLDDT npy.
    In the multi-seed case, all samples share the same pseudo-pLDDT (= RMSF computed across all
    100 samples), so all model_idx end up with the same value.

    That means no effective ranking -> within an all-OK tier we fall back to ascending warp distance.
    This function is a hook for future per-sample pseudo-pLDDT support.
    """
    tgt_dir = pseudo_plddt_dir / target_id
    if not tgt_dir.is_dir():
        return None
    # Pick any sigma's pseudo_plddt_sigma*.npy (only one should exist)
    npy_files = list(tgt_dir.glob("pseudo_plddt_sigma*.npy"))
    if not npy_files:
        return None
    try:
        pp = np.load(npy_files[0])
    except (OSError, ValueError):
        return None
    mean_pp = float(np.mean(pp))
    # Same value for all model_idx
    return [mean_pp] * n_models


# ===== top-K selection logic =====


def select_top_k(
    candidates: list[dict],
    k: int,
    warp_threshold: float,
    severe_threshold: float,
) -> list[dict]:
    """candidates: [{model_idx, src_path, max_c1c1, ranking}, ...]
    return: top-K (k entries after sort; output order remains as model_<1..k>)

    Selection order:
      1. tier=OK (max_c1c1 < warp_threshold) sorted by ranking desc (NaN last)
      2. Top up shortfall (still < k) from tier=mild (warp <= max < severe), warp asc
      3. Further top up from tier=severe (max >= severe), warp asc
    """

    def _tier(d: float) -> str:
        if d < warp_threshold:
            return "OK"
        if d < severe_threshold:
            return "mild"
        return "severe"

    for c in candidates:
        c["tier"] = _tier(c["max_c1c1"])

    ok = [c for c in candidates if c["tier"] == "OK"]
    mild = [c for c in candidates if c["tier"] == "mild"]
    severe = [c for c in candidates if c["tier"] == "severe"]

    # OK is sorted by ranking desc (NaN treated as -inf to push to the end)
    def _rank_key(c):
        r = c.get("ranking", float("nan"))
        if r is None or (isinstance(r, float) and math.isnan(r)):
            return -float("inf")
        return r

    ok_sorted = sorted(ok, key=_rank_key, reverse=True)
    mild_sorted = sorted(mild, key=lambda c: c["max_c1c1"])
    severe_sorted = sorted(severe, key=lambda c: c["max_c1c1"])

    selected = []
    for pool in (ok_sorted, mild_sorted, severe_sorted):
        for c in pool:
            if len(selected) >= k:
                break
            selected.append(c)
        if len(selected) >= k:
            break
    return selected


# ===== per-target processing =====


def process_target(
    tid: str,
    src_clean_dir: Path,
    out_dir: Path,
    ranking_source: str,
    inference_root: Path | None,
    pseudo_plddt_dir: Path | None,
    k: int,
    warp_threshold: float,
    severe_threshold: float,
    verbose: bool = False,
) -> dict:
    """Per-target processing. Returns a summary dict."""
    pdbs = sorted(src_clean_dir.glob("model_*.pdb"))
    if not pdbs:
        return {"tid": tid, "status": "no_input", "n_input": 0, "n_selected": 0}

    # warp computation
    candidates = []
    for pdb in pdbs:
        try:
            mi_str = pdb.stem.replace("model_", "")
            model_idx = int(mi_str)
        except ValueError:
            continue
        try:
            max_d = max_c1c1_distance(str(pdb))
        except Exception as e:
            if verbose:
                print(f"  [warn] {tid} {pdb.name}: {e}")
            continue
        candidates.append({
            "model_idx": model_idx,
            "src_path": str(pdb),
            "max_c1c1": max_d,
            "ranking": float("nan"),
        })

    if not candidates:
        return {"tid": tid, "status": "parse_fail", "n_input": len(pdbs), "n_selected": 0}

    # Obtain ranking
    n = len(candidates)
    candidates.sort(key=lambda c: c["model_idx"])
    if ranking_source == "protenix" and inference_root is not None:
        rk = build_ranking_map_protenix(inference_root, tid)
        if rk is not None and len(rk) == n:
            for c, r in zip(candidates, rk):
                c["ranking"] = r
    elif ranking_source == "rnapro" and pseudo_plddt_dir is not None:
        rk = build_ranking_map_rnapro(pseudo_plddt_dir, tid, n)
        if rk is not None and len(rk) == n:
            for c, r in zip(candidates, rk):
                c["ranking"] = r

    # Selection
    selected = select_top_k(candidates, k, warp_threshold, severe_threshold)
    if not selected:
        return {"tid": tid, "status": "no_selected", "n_input": n, "n_selected": 0}

    # Read cif_mapping.jsonl (= the physical mapping model_idx -> src_cif emitted by clean_with_rpr.sh)
    # Inject src_cif_path into each selected entry of SLOT_LOG.json.
    # Missing mapping file (= older clean.<pipeline>/, rnapro family, etc.) -> empty dict, src_cif_path = "".
    cif_map: dict[int, str] = {}
    cif_map_jsonl = src_clean_dir / "cif_mapping.jsonl"
    if cif_map_jsonl.is_file():
        with open(cif_map_jsonl) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    e = json.loads(line)
                    cif_map[int(e["model_idx"])] = str(e.get("src_cif", ""))
                except (json.JSONDecodeError, KeyError, ValueError):
                    continue

    # Output
    tgt_out_clean = out_dir / tid / "clean"
    tgt_out_clean.mkdir(parents=True, exist_ok=True)
    log_entries = []
    for new_idx, c in enumerate(selected, start=1):
        dst = tgt_out_clean / f"model_{new_idx}.pdb"
        shutil.copy(c["src_path"], dst)
        log_entries.append({
            "new_model_idx": new_idx,
            "src_model_idx": c["model_idx"],
            "src_path": c["src_path"],
            "src_cif_path": cif_map.get(c["model_idx"], ""),
            "max_c1c1": c["max_c1c1"],
            "tier": c["tier"],
            "ranking": c["ranking"] if not (isinstance(c["ranking"], float) and math.isnan(c["ranking"])) else None,
        })

    # SLOT_LOG.json
    log_path = out_dir / tid / "SLOT_LOG.json"
    with open(log_path, "w") as f:
        json.dump({
            "target_id": tid,
            "n_input": n,
            "n_selected": len(selected),
            "k": k,
            "warp_threshold": warp_threshold,
            "severe_threshold": severe_threshold,
            "ranking_source": ranking_source,
            "tier_distribution": {
                "OK": sum(1 for c in candidates if c["tier"] == "OK"),
                "mild": sum(1 for c in candidates if c["tier"] == "mild"),
                "severe": sum(1 for c in candidates if c["tier"] == "severe"),
            },
            "selected": log_entries,
        }, f, indent=2)

    if verbose:
        tier_str = ",".join(f"{e['tier']}" for e in log_entries)
        print(f"  [{tid}] in={n} selected={len(selected)} tiers=[{tier_str}]")

    return {
        "tid": tid,
        "status": "ok",
        "n_input": n,
        "n_selected": len(selected),
        "tiers": [e["tier"] for e in log_entries],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src_dir", required=True,
                    help="input clean dir; assumed to contain <tid>/clean/model_*.pdb")
    ap.add_argument("--out_dir", required=True,
                    help="output dir; emits <tid>/clean/model_<1..K>.pdb + SLOT_LOG.json")
    ap.add_argument("--k", type=int, default=5,
                    help="number of models to keep (default 5, per CASP TS 5-model rule)")
    ap.add_argument("--warp_threshold", type=float, default=15.0,
                    help="upper bound C1'-C1' distance [Å] for OK tier (default 15, relaxed from 10 -> 15 on 2026-05-02)")
    ap.add_argument("--severe_threshold", type=float, default=20.0,
                    help="boundary [Å] between mild/severe tiers (default 20)")
    ap.add_argument("--ranking_source", type=str, default="none",
                    choices=["none", "protenix", "rnapro"],
                    help="ranking metric source. protenix: summary_confidence JSON, "
                         "rnapro: pseudo_plddt npy, none: warp distance only")
    ap.add_argument("--inference_root", type=str, default=None,
                    help="for Protenix: <work>/output.<pipeline> dir (where cif and JSON live "
                         "under <tid>/seed_*/predictions/)")
    ap.add_argument("--pseudo_plddt_dir", type=str, default=None,
                    help="for RNAPro: <work>/pseudo_plddt dir")
    ap.add_argument("--target_ids", type=str, default=None,
                    help="comma-separated target subset (default: all targets under src_dir)")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    src_dir = Path(args.src_dir)
    out_dir = Path(args.out_dir)
    if not src_dir.is_dir():
        print(f"ERROR: src_dir not found: {src_dir}", file=sys.stderr)
        sys.exit(1)

    inference_root = Path(args.inference_root) if args.inference_root else None
    pseudo_plddt_dir = Path(args.pseudo_plddt_dir) if args.pseudo_plddt_dir else None

    if args.ranking_source == "protenix" and inference_root is None:
        print("ERROR: --ranking_source protenix requires --inference_root", file=sys.stderr)
        sys.exit(1)

    # Build target list
    if args.target_ids:
        tids = [t.strip() for t in args.target_ids.split(",") if t.strip()]
    else:
        tids = sorted(p.name for p in src_dir.iterdir() if p.is_dir())

    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[filter_warp_and_rank] src={src_dir}")
    print(f"  out={out_dir}")
    print(f"  k={args.k} warp_th={args.warp_threshold} severe_th={args.severe_threshold}")
    print(f"  ranking_source={args.ranking_source}")
    print(f"  targets={len(tids)}")

    results = []
    for tid in tids:
        src_clean = src_dir / tid / "clean"
        if not src_clean.is_dir():
            print(f"  [skip] {tid}: no clean/ subdir")
            continue
        r = process_target(
            tid, src_clean, out_dir,
            ranking_source=args.ranking_source,
            inference_root=inference_root,
            pseudo_plddt_dir=pseudo_plddt_dir,
            k=args.k,
            warp_threshold=args.warp_threshold,
            severe_threshold=args.severe_threshold,
            verbose=args.verbose,
        )
        results.append(r)

    # summary
    n_ok = sum(1 for r in results if r["status"] == "ok")
    n_input_total = sum(r.get("n_input", 0) for r in results)
    print(f"\n[filter_warp_and_rank] processed {len(results)} targets, "
          f"ok={n_ok}, total_input_pdbs={n_input_total}")


if __name__ == "__main__":
    main()
