#!/usr/bin/env python3
"""Extract C1' coordinates from tbm_multimer multi-chain PDBs and convert to RNAPro template CSV.

Output format (same as kaggle submission.csv):
    ID,resname,resid,x_1,y_1,z_1,x_2,y_2,z_2,...,x_5,y_5,z_5

ID = "<target_id>_<global_resid>" (consecutive numbering across chains, 1-indexed)
resname = canonical (A/C/G/U); modified residues are mapped via rna-tools RESN_TO_BASE
x_K, y_K, z_K = C1' coordinates of the corresponding residue from model_K (K=1..5)

Inputs:
    tbm_root/<tid>/<subdir>/model_{1..5}.pdb (multi-chain RNA, default subdir=clean)
    data_path/test_sequences.csv (all_sequences + stoichiometry source)
Output: submission_tbm.csv

Chain order resolution:
    1. Get entity list in all_sequences FASTA order via resolve_entities(all_seq, stoichiometry)
    2. Map PDB chain block order to entities via sequence matching (3-tier fallback)
    3. Sort chains in entity canonical order, concat residues by resid asc within each chain -> global resid

R-multimer only (M-target / R-monomer use a separate predictor).
On failure, default is warn + skip; --strict_missing for fail-loud.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import OrderedDict as TOrderedDict
from collections import OrderedDict

import pandas as pd

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPTS_DIR = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))  # 01/scripts/

# Make format_utils.entity_utils importable
sys.path.insert(0, SCRIPTS_DIR)
from format_utils.entity_utils import resolve_entities  # noqa: E402

DEFAULT_TBM_ROOT = os.path.join(SCRIPTS_DIR, "tbm_multimer", "out")
DEFAULT_DATA_PATH = "/kaggle/input/stanford-rna-3d-folding-2/"

# Equivalent to rna-tools/rna_pdb_seq2.py::RESN_TO_BASE (CASP rna_pdb_tools bundled dict)
# + additions from MEMO.md (e.g., B8H)
RESN_TO_BASE = {
    "A": "A", "C": "C", "G": "G", "U": "U", "T": "U",
    "DA": "A", "DC": "C", "DG": "G", "DT": "U", "DU": "U",
    "ADE": "A", "CYT": "C", "GUA": "G", "URI": "U", "THY": "U",
    "PSU": "U", "H2U": "U", "5MU": "U", "OMU": "U", "4SU": "U", "BRU": "U",
    "M2G": "G", "1MG": "G", "7MG": "G", "OMG": "G", "2MG": "G", "YYG": "G",
    "5MC": "C", "OMC": "C", "4OC": "C",
    "1MA": "A", "M2A": "A", "I": "A", "6MA": "A", "A2M": "A",
    "B8H": "U",  # 5-bromo-2'-deoxyuridine family -> treat as U (appears in PDB 9ZCC)
}


def canonicalize_resname(resname: str) -> str | None:
    """Convert resname to canonical (A/C/G/U). Returns None for unknown."""
    r = resname.strip().upper()
    return RESN_TO_BASE.get(r)


def parse_pdb_chains(pdb_path: str) -> "TOrderedDict[str, list[tuple[int, str, float, float, float]]]":
    """Parse PDB by chain.

    Returns: OrderedDict[chain_id, list[(resid, resname_canonical, x, y, z)]]
        Preserves chain block occurrence order.
        Modified residues are canonicalized (skip with warn on mapping failure).
    """
    chains: "TOrderedDict[str, list]" = OrderedDict()
    with open(pdb_path) as f:
        for line in f:
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            atom_name = line[12:16].strip()
            if atom_name not in ("C1'", "C1*"):
                continue
            altloc = line[16:17].strip()
            if altloc not in ("", "A", "1"):
                continue
            resname_raw = line[17:20].strip()
            base = canonicalize_resname(resname_raw)
            if base is None:
                continue  # Skip non-RNA / unknown modified (warns are aggregated by caller)
            chain_id = line[21:22].strip() or "_"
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
            chains.setdefault(chain_id, []).append((resid, base, x, y, z))

    # Within each chain, sort by resid asc + dedup (safeguard if PDB is disordered)
    for c in chains:
        seen_resid = set()
        deduped = []
        for row in sorted(chains[c], key=lambda r: r[0]):
            if row[0] in seen_resid:
                continue
            seen_resid.add(row[0])
            deduped.append(row)
        chains[c] = deduped
    return chains


def chain_seq(chain_rows: list) -> str:
    """Canonical sequence (concat) of residues within a chain."""
    return "".join(row[1] for row in chain_rows)


def sequence_identity(a: str, b: str) -> float:
    """Identity over the shortest length without alignment (0..1). Uses min length on length mismatch."""
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    eq = sum(1 for i in range(n) if a[i] == b[i])
    return eq / n


def match_chains_to_entities(
    pdb_chains: "TOrderedDict[str, list]",
    entities: list[dict],
) -> tuple[list[str] | None, str]:
    """Reorder PDB chains to entity canonical order.

    Args:
        pdb_chains: return of parse_pdb_chains() (chain_id -> rows)
        entities: return of resolve_entities() (FASTA order; each dict has seq/entity/count/...)

    Returns:
        (ordered_chain_ids, status_message)
        ordered_chain_ids = list of chain_ids reordered by entity order (those in PDB)
        On failure: (None, "reason").
    """
    # Among entities, expand only RNA (rna / rna.partner) into chain slots.
    # Premise: PDB does not contain protein/DNA (tbm_multimer = builds RNA only)
    rna_slots: list[tuple[int, dict, str]] = []  # (entity_idx, entity, expected_seq)
    for ei, ent in enumerate(entities):
        if ent["entity"] not in ("rna", "rna.partner"):
            continue
        for _ in range(ent["count"]):
            rna_slots.append((ei, ent, ent["seq"]))

    if len(rna_slots) == 0:
        return None, "no RNA entity found in test_sequences.csv row"

    if len(rna_slots) != len(pdb_chains):
        return None, (
            f"chain count mismatch: PDB={len(pdb_chains)} chains "
            f"vs expected_RNA_slots={len(rna_slots)}"
        )

    # Get sequence for each PDB chain
    pdb_seqs = OrderedDict((cid, chain_seq(rows)) for cid, rows in pdb_chains.items())

    # 3-tier matching: assign the best-fitting unassigned chain to each slot
    # tier1: exact match
    # tier2: length match + identity >= 0.95
    # tier3: length +/-5% + identity >= 0.80
    available = list(pdb_seqs.keys())
    ordered: list[str] = []
    failures: list[str] = []

    for slot_idx, (_ei, _ent, expected) in enumerate(rna_slots):
        picked = None
        # tier1 exact
        for cid in available:
            if pdb_seqs[cid] == expected:
                picked = cid
                break
        if picked is None:
            # tier2 length match + identity 95%
            for cid in available:
                seq = pdb_seqs[cid]
                if len(seq) == len(expected) and sequence_identity(seq, expected) >= 0.95:
                    picked = cid
                    break
        if picked is None:
            # tier3 length +/-5% + identity 80%
            for cid in available:
                seq = pdb_seqs[cid]
                if len(expected) == 0:
                    continue
                len_ratio = abs(len(seq) - len(expected)) / max(1, len(expected))
                if len_ratio <= 0.05 and sequence_identity(seq, expected) >= 0.80:
                    picked = cid
                    break

        if picked is None:
            failures.append(
                f"slot {slot_idx} (entity len={len(expected)}): no matching PDB chain"
            )
            break
        ordered.append(picked)
        available.remove(picked)

    if failures:
        return None, "; ".join(failures)
    return ordered, "OK"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tbm_root", type=str, default=DEFAULT_TBM_ROOT,
                    help=f"tbm_multimer/out path (default: {DEFAULT_TBM_ROOT})")
    ap.add_argument("--subdir", type=str, default="clean",
                    help="subdir under <tid>/ (default: clean)")
    ap.add_argument("--data_path", type=str, default=DEFAULT_DATA_PATH,
                    help=f"DATA_PATH for test_sequences.csv (default: {DEFAULT_DATA_PATH})")
    ap.add_argument("--out_csv", type=str, required=True,
                    help="output submission_tbm.csv path")
    ap.add_argument("--target_ids", type=str, default=None,
                    help="comma-separated subset of target_ids (default: all R-multimer in tbm_root)")
    ap.add_argument("--n_models", type=int, default=5,
                    help="number of model_*.pdb (default: 5)")
    ap.add_argument("--strict_missing", action="store_true",
                    help="exit 1 on matching/parse failure (default: warn + skip)")
    args = ap.parse_args()

    tbm_root = Path(args.tbm_root)
    if not tbm_root.is_dir():
        raise SystemExit(f"ERROR: tbm_root not found: {tbm_root}")

    test_csv = os.path.join(args.data_path, "test_sequences.csv")
    if not os.path.isfile(test_csv):
        raise SystemExit(f"ERROR: test_sequences.csv not found: {test_csv}")
    test_df = pd.read_csv(test_csv, dtype={"target_id": str})
    test_df = test_df.set_index("target_id")

    keep_tids = None
    if args.target_ids:
        keep_tids = set(t.strip() for t in args.target_ids.split(",") if t.strip())
        print(f"[extract_c1prime_multi] subset: {len(keep_tids)} target(s) = {sorted(keep_tids)}")

    rows: list[dict] = []
    skipped: list[tuple[str, str]] = []
    processed: list[tuple[str, int, int, int]] = []

    for tid_dir in sorted(tbm_root.iterdir()):
        if not tid_dir.is_dir():
            continue
        tid = tid_dir.name
        if keep_tids is not None and tid not in keep_tids:
            continue

        if tid not in test_df.index:
            skipped.append((tid, f"not in test_sequences.csv"))
            continue
        row = test_df.loc[tid]
        all_seq = row.get("all_sequences", "")
        sto = row.get("stoichiometry", "")
        if not all_seq or pd.isna(all_seq):
            skipped.append((tid, "all_sequences missing"))
            continue
        if not sto or pd.isna(sto):
            skipped.append((tid, "stoichiometry missing"))
            continue

        try:
            entities = resolve_entities(all_seq, sto)
        except Exception as e:
            skipped.append((tid, f"resolve_entities failed: {e}"))
            continue

        # collect 5 model PDBs
        model_chains: list = []
        n_present = 0
        for k in range(1, args.n_models + 1):
            pdb = tid_dir / args.subdir / f"model_{k}.pdb"
            if not pdb.exists():
                model_chains.append(None)
            else:
                parsed = parse_pdb_chains(str(pdb))
                model_chains.append(parsed)
                n_present += 1

        if n_present == 0:
            skipped.append((tid, f"no PDBs under {args.subdir}/"))
            continue

        # reference = first non-None model
        ref = next((m for m in model_chains if m is not None), None)
        if not ref:
            skipped.append((tid, "reference model has 0 chains"))
            continue

        # Sort chains in entity order
        ordered_cids, status = match_chains_to_entities(ref, entities)
        if ordered_cids is None:
            skipped.append((tid, f"chain matching failed: {status}"))
            continue

        # sanity check: same chain order across all models
        # (if each model's chain set matches ref's, the entity-order mapping can be shared)
        ref_cids = set(ref.keys())
        chain_consistent = True
        for k, mc in enumerate(model_chains):
            if mc is None:
                continue
            if set(mc.keys()) != ref_cids:
                chain_consistent = False
                break
        if not chain_consistent:
            skipped.append((tid, "model PDBs have inconsistent chain sets"))
            continue

        # Concat in entity order -> global resid sequential numbering
        global_resid = 0
        # To keep resid index <-> row alignment within the same chain, sort each model's chains too.
        # (resid is per-chain; map ref's per-chain i-th row to each model's same-chain i-th row)
        for cid in ordered_cids:
            ref_chain_rows = ref[cid]
            n_res = len(ref_chain_rows)
            # Confirm row count matches across all models for the same chain
            for k, mc in enumerate(model_chains):
                if mc is None:
                    continue
                if len(mc[cid]) != n_res:
                    chain_consistent = False
                    break
            if not chain_consistent:
                break

            for residx in range(n_res):
                _, base, _, _, _ = ref_chain_rows[residx]
                global_resid += 1
                rec = {
                    "ID": f"{tid}_{global_resid}",
                    "resname": base,
                    "resid": global_resid,
                }
                for k in range(args.n_models):
                    mc = model_chains[k]
                    if mc is None or cid not in mc or residx >= len(mc[cid]):
                        rec[f"x_{k+1}"] = 0.0
                        rec[f"y_{k+1}"] = 0.0
                        rec[f"z_{k+1}"] = 0.0
                    else:
                        _, _, x, y, z = mc[cid][residx]
                        rec[f"x_{k+1}"] = x
                        rec[f"y_{k+1}"] = y
                        rec[f"z_{k+1}"] = z
                rows.append(rec)

        if not chain_consistent:
            # Roll back rows accumulated so far for this tid
            rows = [r for r in rows if not r["ID"].startswith(f"{tid}_")]
            skipped.append((tid, "chain row-count inconsistent across models"))
            continue

        processed.append((tid, len(ordered_cids), global_resid, n_present))
        print(f"  [{tid}] chains={len(ordered_cids)} (order={ordered_cids}) "
              f"residues={global_resid} models={n_present}")

    if not rows:
        msg = "ERROR: no rows extracted"
        if args.strict_missing:
            raise SystemExit(msg)
        else:
            print(msg, file=sys.stderr)

    cols = ["ID", "resname", "resid"]
    for k in range(args.n_models):
        cols += [f"x_{k+1}", f"y_{k+1}", f"z_{k+1}"]
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df[cols]

    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"\n[extract_c1prime_multi] wrote {args.out_csv}: {len(df)} rows "
          f"({len(processed)} target(s) processed)")

    if skipped:
        print(f"\n[extract_c1prime_multi] skipped {len(skipped)} target(s):")
        for tid, reason in skipped:
            print(f"  {tid}: {reason}")
        if args.strict_missing:
            raise SystemExit(f"ERROR: {len(skipped)} target(s) skipped under --strict_missing")


if __name__ == "__main__":
    main()
