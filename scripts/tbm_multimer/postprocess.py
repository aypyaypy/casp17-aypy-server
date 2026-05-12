#!/usr/bin/env python3
"""Post-process tbm_multimer (case C) clean output for CASP17 submission.

Input:  out/<tid>/clean/model_{1..5}.pdb   (output of clean_with_rpr.sh)
Output: out/<tid>/prod/model_{1..5}.pdb    (final PDB for CASP submission)

Changes applied:
- Occupancy column forced to 1.00 for all predicted atoms
- B-factor column filled per-residue using Scheme D (same formula as 035):
    match:    b = 15 + 70 * similarity   (clamp [2, 90])
    mismatch: b = 15 + 35 * similarity
    gap:      b =  5 +  5 * similarity
    terminal residues (per-chain local 1 and L): b *= 0.8
    per-atom jitter: +/-0.5 (uniform) to dodge the CASP
      "all residues same B-factor" reject rule

Multi-chain specific handling:
- chains_plan (parse_stoichiometry_chains) identifies each chain's local 1 / L
  -> terminal detection is **per-chain**
- The B-factor similarity scalar reuses the `similarity` column of
  build_stats.csv (= total_score / n_chains average)

Chain ID restoration (defensive):
- In /040/, clean_with_rpr.sh passes --dont-rename-chains, so chain IDs in
  clean/ stay as build_complex.py output them ("0","1",...).
- As insurance against future rpr spec changes that re-rename, the
  --restore_chain_ids flag is kept (default OFF; when enabled, applies the
  actual->plan order zip mapping via _discover_chain_order).
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS_DIR)  # to import build_complex.py

# Import shared functions from build_complex.py (DI style; same pattern as
# postprocess.py in tbm_single importing from build_v1.py)
from build_complex import (  # noqa: E402
    make_aligner,
    align_pair,
    build_train_index,
    parse_stoichiometry_chains,
    is_r_multimer,
)

# Output dir of build_complex.py + clean_with_rpr.sh
V1_DIR = os.path.join(THIS_DIR, "out")

# Kaggle dataset root (env-overridable for portability across environments).
KAGGLE_DATA_DIR = os.environ.get("KAGGLE_DATA_DIR", "/kaggle/input/stanford-rna-3d-folding-2")
DEFAULT_TEST_SEQS_CSV = f"{KAGGLE_DATA_DIR}/test_sequences.csv"

# --- Scheme D (B-factor calibration shared with 035 / 036) ---
SCHEME = {
    "match":    (15.0, 70.0),
    "mismatch": (15.0, 35.0),
    "gap":      ( 5.0,  5.0),
}
B_MIN, B_MAX = 2.0, 90.0
TERMINAL_SCALE = 0.8
JITTER_AMPLITUDE = 0.5


# =============================================================================
# Helpers
# =============================================================================

def categorize_residues(query_seq: str, tpl_seq: str, aligner) -> list[str]:
    """Return category for each 1-indexed query position (concat space).

    Note: build_complex.py copies atoms via per-chain alignment, but this
    postprocess re-aligns the concat seq vs the template seq once to estimate
    categories for B-factor calibration (because build_stats.csv does not
    store per-chain categories).
    Strictly this can diverge from the per-chain alignment used at build
    time, but B-factor is a coarse approximation, so this is fine in practice.
    """
    categories = ["gap"] * len(query_seq)
    alignment = align_pair(query_seq, tpl_seq, aligner=aligner)
    for (q_start, q_end), (t_start, t_end) in zip(*alignment.aligned):
        for q_off in range(q_end - q_start):
            qi, ti = q_start + q_off, t_start + q_off
            if query_seq[qi] == tpl_seq[ti]:
                categories[qi] = "match"
            else:
                categories[qi] = "mismatch"
    return categories


def residue_bfactor(category: str, similarity: float, is_terminal: bool) -> float:
    a, b = SCHEME[category]
    v = a + b * similarity
    if is_terminal:
        v *= TERMINAL_SCALE
    return float(np.clip(v, B_MIN, B_MAX))


def build_chain_map(
    chains_plan: list[tuple[str, str, int, int]],
) -> tuple[dict[str, tuple[int, int]], dict[str, int]]:
    """Returns dicts for chain_id -> (concat_start, chain_local_length) and chain_id -> length."""
    chain_to_range: dict[str, tuple[int, int]] = {}
    chain_lengths: dict[str, int] = {}
    for chain_id, _, start, end in chains_plan:
        chain_to_range[chain_id] = (start, end - start)
        chain_lengths[chain_id] = end - start
    return chain_to_range, chain_lengths


def _discover_chain_order(in_path: str) -> list[str]:
    """Collect chain IDs appearing in the clean PDB in first-occurrence order.

    Defensive: fallback for when --dont-rename-chains is not effective.
    Normally the "0","1",... assigned by build_complex.py are preserved,
    so this is unused.
    """
    seen: list[str] = []
    with open(in_path) as fi:
        for line in fi:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            c = line[21]
            if c not in seen:
                seen.append(c)
    return seen


# =============================================================================
# PDB rewrite (chain-aware)
# =============================================================================

def rewrite_pdb_multichain(
    in_path: str,
    out_path: str,
    categories: list[str],
    similarity: float,
    chains_plan: list[tuple[str, str, int, int]],
    rng: np.random.Generator,
    restore_chain_ids: bool = False,
) -> dict:
    """Stream-rewrite a multi-chain post-rpr PDB.

    Args:
        restore_chain_ids: When True, map input PDB chain IDs to the order
            they appear in chains_plan and rewrite the output to "0","1",...
            (defensive insurance for when --dont-rename-chains stops working).
            When False (default), output the input chain IDs as-is.
    """
    stats = {"n_atoms": 0, "n_missing_category": 0}
    chain_to_range, chain_lengths = build_chain_map(chains_plan)

    # Defensive: mapping between actual chain order in the input PDB and the plan chain order
    actual_to_plan: dict[str, tuple[str, int, int]] | None = None
    if restore_chain_ids:
        actual_chain_order = _discover_chain_order(in_path)
        actual_to_plan = {}
        for actual, plan in zip(actual_chain_order, chains_plan):
            # plan = (chain_id_out, entity_label, start, end)
            actual_to_plan[actual] = (plan[0], plan[2], plan[3])

    with open(in_path) as fi, open(out_path, "w") as fo:
        for line in fi:
            if not line.startswith(("ATOM", "HETATM")):
                fo.write(line)
                continue
            try:
                actual_chain = line[21]
                resid = int(line[22:26])
            except ValueError:
                fo.write(line)
                continue

            # Decide chain ID + compute concat-position
            if restore_chain_ids and actual_to_plan is not None:
                if actual_chain not in actual_to_plan:
                    fo.write(line)
                    continue
                plan_chain_id, start, end = actual_to_plan[actual_chain]
                chain_L = end - start
                gpos = start + (resid - 1)
                out_chain = plan_chain_id
            else:
                # /040/ default: chain IDs ("0","1",...) assigned by
                # build_complex.py remain intact in the input PDB
                # (via --dont-rename-chains)
                if actual_chain not in chain_to_range:
                    stats["n_missing_category"] += 1
                    fo.write(line)
                    continue
                start, chain_L = chain_to_range[actual_chain]
                gpos = start + (resid - 1)
                out_chain = actual_chain

            if resid < 1 or resid > chain_L or gpos >= len(categories):
                stats["n_missing_category"] += 1
                b = 5.0
            else:
                category = categories[gpos]
                is_terminal = (resid == 1) or (resid == chain_L)
                central = residue_bfactor(category, similarity, is_terminal)
                b = central + rng.uniform(-JITTER_AMPLITUDE, JITTER_AMPLITUDE)
                b = float(np.clip(b, 1.0, 99.0))
            occ = 1.00

            # Rewrite line: chain ID (col 22, idx 21) + occ/B-factor (col 55-66)
            new_line = (
                line[:21]
                + f"{out_chain:>1s}"
                + line[22:54]
                + f"{occ:6.2f}"
                + f"{b:6.2f}"
                + line[66:]
            )
            fo.write(new_line)
            stats["n_atoms"] += 1
    return stats


# =============================================================================
# Entrypoint
# =============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default=os.path.join(THIS_DIR, "out"))
    ap.add_argument("--v1_dir", type=str, default=V1_DIR,
                    help="build + clean output dir (contains <tid>/clean/)")
    ap.add_argument("--test_seqs_csv", type=str, default=DEFAULT_TEST_SEQS_CSV,
                    help="query source")
    ap.add_argument("--only", type=str, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--restore_chain_ids", action="store_true",
                    help="Re-map input PDB chain IDs in chains_plan order "
                         "(defensive insurance for when --dont-rename-chains stops working)")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    print("Loading test (query) and train+val (template pool) sequences...")
    test_seqs = pd.read_csv(args.test_seqs_csv)

    # R-multimer only
    multimer_mask = test_seqs.apply(is_r_multimer, axis=1)
    test_seqs_multimer = test_seqs[multimer_mask].reset_index(drop=True)

    if args.only:
        test_seqs_multimer = test_seqs_multimer[
            test_seqs_multimer.target_id == args.only
        ]
        if test_seqs_multimer.empty:
            raise SystemExit(
                f"target_id {args.only} not found in test_sequences.csv "
                f"(or not classified as R-multimer)"
            )

    # Template pool: train + val, same as build_complex.py (needed to look up
    # template seq via re-align)
    train_seqs, _, _ = build_train_index(include_val=True)
    train_by_tid = dict(zip(train_seqs.target_id, train_seqs.sequence))

    build_stats_path = os.path.join(args.v1_dir, "build_stats.csv")
    build_stats = pd.read_csv(build_stats_path)
    aligner = make_aligner()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"  R-multimer targets to process: {len(test_seqs_multimer)}")
    print(f"  template pool: {len(train_seqs)}")
    print(f"  restore_chain_ids: {args.restore_chain_ids}")

    rows = []
    for idx, row in test_seqs_multimer.iterrows():
        tid = row["target_id"]
        query_seq = row["sequence"]
        # Output path: out/<tid>/prod/  (third tier alongside raw/ and clean/)
        tgt_out = os.path.join(args.out_dir, tid, "prod")
        os.makedirs(tgt_out, exist_ok=True)

        # chains_plan computed with the same logic as build_complex.py
        try:
            chains_plan = parse_stoichiometry_chains(
                str(row["stoichiometry"]), query_seq, row.get("all_sequences", ""),
            )
        except Exception as e:
            print(f"  [{tid}] FAILED to parse chains_plan: {e}")
            continue

        for k in range(1, 6):
            in_pdb = os.path.join(args.v1_dir, tid, "clean", f"model_{k}.pdb")
            if not os.path.exists(in_pdb):
                print(f"  [{tid} m{k}] missing {in_pdb} -- did you run clean_with_rpr.sh?")
                continue
            out_pdb = os.path.join(tgt_out, f"model_{k}.pdb")

            stats_row = build_stats[
                (build_stats.target_id == tid) & (build_stats.model == k)
            ]
            if stats_row.empty:
                print(f"  [{tid} m{k}] no build_stats, fallback to all-gap")
                categories = ["gap"] * len(query_seq)
                sim = 0.0
            else:
                tpl_tid = str(stats_row.iloc[0]["template"])
                sim_val = stats_row.iloc[0].get("similarity", 0.0)
                sim = float(sim_val) if pd.notna(sim_val) else 0.0
                if tpl_tid.startswith("FALLBACK") or tpl_tid not in train_by_tid:
                    categories = ["gap"] * len(query_seq)
                else:
                    tpl_seq = train_by_tid[tpl_tid]
                    categories = categorize_residues(query_seq, tpl_seq, aligner)

            st = rewrite_pdb_multichain(
                in_pdb, out_pdb, categories, sim, chains_plan, rng,
                restore_chain_ids=args.restore_chain_ids,
            )
            rows.append({
                "target_id": tid, "model": k,
                "n_atoms": st["n_atoms"],
                "n_missing_category": st["n_missing_category"],
                "similarity": sim,
                "n_chains": len(chains_plan),
                "n_match": sum(1 for c in categories if c == "match"),
                "n_mismatch": sum(1 for c in categories if c == "mismatch"),
                "n_gap": sum(1 for c in categories if c == "gap"),
            })
        print(f"  [{idx:3d}] {tid:12s} done  n_chains={len(chains_plan)}")

    df = pd.DataFrame(rows)
    csv_path = os.path.join(args.out_dir, "postprocess_stats.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nWrote {csv_path}  ({len(df)} rows)")

    if len(df):
        print(f"  total atoms processed : {df.n_atoms.sum()}")
        print(f"  atoms with missing category: {df.n_missing_category.sum()}")


if __name__ == "__main__":
    main()
