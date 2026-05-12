#!/usr/bin/env python
"""BPP eligibility filter + generate BPP .pt with EternaFold + bpp/plain split.

Ported from /039/038.casp_protenix/01/2.prepare_bpp.py for /040/:
- Import resolve_entities from format_utils.entity_utils
- Default test_csv set to ${KAGGLE_DATA_DIR}/test_sequences.csv (KAGGLE_DATA_DIR env var, fallback /kaggle/input/stanford-rna-3d-folding-2)
- Add default behavior of pointing the ARNIEFILE env var at vendor/arnie.conf
- Removed DEBUG paths; turned into a CLI

Pre-requisites:
    bash prepare_input.py has produced protenix_work/inputs/gpu{N}_targets.txt

Output (PROTENIX_WORK_DIR=protenix_work by default):
- bpp_pt/{PDBID}_{eid}.pt          base-pair probability tensor for each BPP-eligible target
- bpp_targets.csv                   list of targets passing the eligibility filter
- inputs/bpp_gpu{N}_targets.txt     per-GPU target list for BPP
- inputs/plain_gpu{N}_targets.txt   per-GPU target list for plain fallback

BPP eligibility (4 conditions, derived from kaggle final notebook):
    A. RNA monomer:        no ";" in stoichiometry + ends with "1"
    B. total entity length: <= 850 (expanded by stoichiometry copy count)
    C. ligand SMILES:      only those in ALLOWED_SMILES (Na+/K+/Mg+2 etc.)
    D. RNA-only (ckpt-side restriction): no protein/DNA partner (when RNA-only fine-tuned ckpt is used)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

# THIS_DIR = scripts/Protenix/src/, SCRIPTS_DIR = scripts/, REPO_ROOT = /01/
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPTS_DIR = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPTS_DIR, ".."))
sys.path.insert(0, SCRIPTS_DIR)
from format_utils.entity_utils import resolve_entities  # noqa: E402

# ARNIEFILE defaults to vendor/arnie.conf
DEFAULT_ARNIE_CONF = os.path.join(REPO_ROOT, "vendor", "arnie.conf")

# Kaggle dataset root (env-overridable for portability across environments).
KAGGLE_DATA_DIR = os.environ.get("KAGGLE_DATA_DIR", "/kaggle/input/stanford-rna-3d-folding-2")
DEFAULT_TEST_CSV = f"{KAGGLE_DATA_DIR}/test_sequences.csv"

# Derived from kaggle final notebook L19-25 (small-molecule set tolerated during Protenix training)
ALLOWED_SMILES = {
    "[Na+]", "[K+]", "[Mg+2]", "[Ca+2]", "[Zn+2]", "[Mn+2]",
    "[Ba+2]", "[Sr+2]", "[Li+]", "[Cs+]", "[Cl-]", "[F-]", "[NH4+]",
    "[O-]P(=O)([O-])[O-]", "[O-]S(=O)(=O)[O-]", "C(CO)O", "C(C(CO)O)O",
    "CC(=O)[O-]", "C(CCNCCCN)CN", "C(CCNCCCN)CNCCCN",
    "[NH3][Co+3]([NH3])([NH3])([NH3])([NH3])[NH3]",
}


def ligand_ok(smiles_str):
    if pd.isna(smiles_str) or str(smiles_str).strip() == "":
        return True
    return all(s.strip() in ALLOWED_SMILES for s in str(smiles_str).split(";") if s.strip())


def is_monomer_row(stoich):
    s = str(stoich)
    return (";" not in s) and (s.strip().endswith("1"))


def entity_total_len(row):
    entities = resolve_entities(row["all_sequences"], str(row["stoichiometry"]))
    return sum(len(e["seq"]) * e["count"] for e in entities)


def has_protein_or_dna(row):
    entities = resolve_entities(row["all_sequences"], str(row["stoichiometry"]))
    return any(e["entity"] in ("protein", "dna") for e in entities)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_csv", type=str,
                        default=DEFAULT_TEST_CSV)
    parser.add_argument("--protenix_work_dir", type=str, default="./protenix_work")
    parser.add_argument("--max_entity_len", type=int, default=1100)
    parser.add_argument("--rna_only_mode", action="store_true", default=True,
                        help="ON by default for the RNA-only fine-tuned ckpt (4959_ema_0.995.pt)")
    parser.add_argument("--no_rna_only", dest="rna_only_mode", action="store_false")
    parser.add_argument("--arniefile", type=str, default=DEFAULT_ARNIE_CONF,
                        help="arnie config path (overrides ARNIEFILE env)")
    parser.add_argument("--target_ids", type=str, default=None,
                        help="comma-separated subset of target_ids (for smoke tests)")
    args = parser.parse_args()

    # Pour the arnie config into the env (before import)
    if args.arniefile and os.path.exists(args.arniefile):
        os.environ["ARNIEFILE"] = args.arniefile
        print(f"[prepare_bpp] ARNIEFILE = {args.arniefile}")
    else:
        print(f"[prepare_bpp] WARNING: arniefile not found: {args.arniefile}")

    PROTENIX_WORK_DIR = args.protenix_work_dir
    BPP_DIR = os.path.join(PROTENIX_WORK_DIR, "bpp_pt")
    INPUT_DIR = os.path.join(PROTENIX_WORK_DIR, "inputs")
    os.makedirs(BPP_DIR, exist_ok=True)

    test_all = pd.read_csv(args.test_csv, dtype={"target_id": str})

    if args.target_ids:
        keep = [t.strip() for t in args.target_ids.split(",") if t.strip()]
        test_all = test_all[test_all["target_id"].isin(keep)].reset_index(drop=True)
        print(f"[prepare_bpp] subset: {len(test_all)} target(s) = {keep}")

    # ----- eligibility filter -----
    is_monomer = test_all["stoichiometry"].apply(is_monomer_row)
    entity_total = test_all.apply(entity_total_len, axis=1)
    is_short = entity_total <= args.max_entity_len
    is_ligand_ok = test_all["ligand_SMILES"].apply(ligand_ok)

    if args.rna_only_mode:
        has_pd = test_all.apply(has_protein_or_dna, axis=1)
        bpp_targets = test_all[is_monomer & is_short & is_ligand_ok & ~has_pd].copy()
        print(f"[prepare_bpp] RNA_ONLY_MODE=True (excluding protein/DNA partner targets)")
        print(f"  with protein/DNA: {has_pd.sum()} targets -> routed to plain fallback")
    else:
        bpp_targets = test_all[is_monomer & is_short & is_ligand_ok].copy()

    print(f"[prepare_bpp] BPP-eligible: {len(bpp_targets)} / {len(test_all)} targets")
    print(f"  bpp_targets: {bpp_targets['target_id'].tolist()}")
    bpp_targets.to_csv(os.path.join(PROTENIX_WORK_DIR, "bpp_targets.csv"), index=False)

    # ----- generate BPP .pt (arnie + EternaFold) -----
    # Defer imports (load after ARNIEFILE is set)
    from arnie.bpps import bpps
    import torch

    print(f"\n[prepare_bpp] Computing BPP for {len(bpp_targets)} targets -> {BPP_DIR}/")
    for _, row in bpp_targets.iterrows():
        target_id = row["target_id"]
        seq = row["sequence"]
        pdb_id = target_id.split("_")[0] if "_" in target_id else target_id
        m = re.search(rf">{re.escape(pdb_id)}_(\d+)\|", str(row["all_sequences"]))
        entity_id = m.group(1) if m else "1"
        pt_path = os.path.join(BPP_DIR, f"{pdb_id.upper()}_{entity_id}.pt")

        if os.path.exists(pt_path):
            print(f"  [skip] {os.path.basename(pt_path)} (exists)")
            continue

        print(f"  Computing: {target_id} (len={len(seq)})", end="", flush=True)
        bpp_np = bpps(seq, package="eternafold")
        bpp_tensor = torch.from_numpy(bpp_np.astype(np.float32))
        torch.save(bpp_tensor, pt_path)
        print(f" -> {os.path.basename(pt_path)} shape={list(bpp_tensor.shape)}")

    print(f"\n[prepare_bpp] Done. BPP files: {sorted(os.listdir(BPP_DIR))}")

    # ----- bpp / plain split (split per-GPU target list) -----
    bpp_ids = set(bpp_targets["target_id"])
    print(f"\n[prepare_bpp] Splitting target lists in {INPUT_DIR}/")
    for path in sorted(glob.glob(f"{INPUT_DIR}/gpu*_targets.txt")):
        m = re.search(r"gpu(\d+)_targets", path)
        if not m:
            continue
        gpu_id = m.group(1)
        lines = [l.strip() for l in open(path) if l.strip()]
        bpp_lines = [t for t in lines if t in bpp_ids]
        plain_lines = [t for t in lines if t not in bpp_ids]

        with open(f"{INPUT_DIR}/bpp_gpu{gpu_id}_targets.txt", "w") as f:
            f.write("\n".join(bpp_lines) + ("\n" if bpp_lines else ""))
        with open(f"{INPUT_DIR}/plain_gpu{gpu_id}_targets.txt", "w") as f:
            f.write("\n".join(plain_lines) + ("\n" if plain_lines else ""))
        print(f"  GPU {gpu_id}: {len(bpp_lines)} BPP, {len(plain_lines)} plain fallback")


if __name__ == "__main__":
    main()
