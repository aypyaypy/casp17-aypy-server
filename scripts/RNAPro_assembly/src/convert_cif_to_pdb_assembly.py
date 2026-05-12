#!/usr/bin/env python3
"""RNAPro_assembly output .cif -> CASP-format PDB conversion (multi-chain support + HETATM drop).

Unlike vanilla RNAPro, RNAPro_assembly performs inference in entity-resolved mode, so the
output cif **already has multi-chain** (chain A, B, ...) structure.
chain order = all_sequences canonical order = entity_utils.resolve_entities() order
(verified via 9G4P smoke test).

Processing:
- Write polymer chains (alphabetic auth_asym_id A,B,...) of input cif **as-is** to PDB
  (renaming to CASP TS numeric chain ID convention is done at Stage 8 = run_add_casp_header.sh)
- Drop non-polymer (ligand / HETATM) (confirmed via 9I9W B2R smoke test that coordinate quality is
  completely broken; see Phase 2 design notes)
- Each chain's residue resid keeps cif's auth_seq_id (RNAPro_assembly is per-chain 1-indexed)

Output layout:
  <out_dir>/<tid>/clean/model_{1..5}.pdb
  <out_dir>/<tid>/chain_types.json    # all chains "rna" (after HETATM drop)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd
from Bio.PDB import MMCIFParser, PDBIO, Select

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPTS_DIR = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))   # 01/scripts/

sys.path.insert(0, SCRIPTS_DIR)
from format_utils.entity_utils import resolve_entities  # noqa: E402

DEFAULT_TEST_CSV = "/kaggle/input/stanford-rna-3d-folding-2/test_sequences.csv"
RNA_RESIDUES = {"A", "C", "G", "U"}


class _RNAPolymerOnly(Select):
    """Keep only RNA polymer chain residues (residue.id[0] == ' ' = ATOM record).
    Drop HETATM (residue.id[0] != ' ')."""

    def __init__(self, allowed_chain_ids: set[str]):
        self.allowed = set(allowed_chain_ids)

    def accept_chain(self, chain):
        return chain.id in self.allowed

    def accept_residue(self, residue):
        if residue.id[0] != " ":
            return False  # HETATM drop
        return residue.resname.strip() in RNA_RESIDUES


def find_sample_cif(pred_dir: str, tid: str, sample_idx: int) -> str | None:
    """Look up sample_K cif (prefer _new.cif)."""
    for suffix in ("_new.cif", ".cif"):
        p = os.path.join(pred_dir, f"{tid}_sample_{sample_idx}{suffix}")
        if os.path.exists(p):
            return p
    return None


def convert_one(cif_path: str, out_pdb: str) -> tuple[list[str], int]:
    """cif -> PDB single-file conversion. Keep RNA polymer chains only, drop HETATM.

    Returns: (chain_ids, n_rna_residues)
    """
    parser = MMCIFParser(QUIET=True)
    structure = parser.get_structure("x", cif_path)
    model = next(structure.get_models())

    # Keep only RNA polymer chains: adopt if even 1 RNA residue exists
    rna_chain_ids: list[str] = []
    n_rna_res = 0
    for chain in list(model):
        rna_residues = [r for r in chain
                        if r.id[0] == " " and r.resname.strip() in RNA_RESIDUES]
        if rna_residues:
            rna_chain_ids.append(chain.id)
            n_rna_res += len(rna_residues)

    if not rna_chain_ids:
        raise RuntimeError(f"no RNA chain in {cif_path}")

    io = PDBIO()
    io.set_structure(structure)
    io.save(out_pdb, select=_RNAPolymerOnly(set(rna_chain_ids)))
    return rna_chain_ids, n_rna_res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rnapro_out", type=str, required=True,
                    help="RNAPro_assembly output dir (cif input root)")
    ap.add_argument("--test_csv", type=str, default=DEFAULT_TEST_CSV,
                    help=f"test_sequences.csv (for chain order verification, default: {DEFAULT_TEST_CSV})")
    ap.add_argument("--out_dir", type=str, required=True,
                    help="PDB output root (= clean/<tid>/clean/model_K.pdb)")
    ap.add_argument("--seed", type=int, default=None,
                    help="(deprecated) ignored in multi-seed support version. Auto-enumerates all seed_*/.")
    ap.add_argument("--only", type=str, default=None,
                    help="target_id to process (default: all under rnapro_out)")
    ap.add_argument("--n_models", type=int, default=None,
                    help="(deprecated) for multi-seed, all sample numbers across seeds are adopted.")
    args = ap.parse_args()

    if not os.path.isdir(args.rnapro_out):
        raise SystemExit(f"ERROR: rnapro_out not found: {args.rnapro_out}")
    if not os.path.isfile(args.test_csv):
        raise SystemExit(f"ERROR: test_csv not found: {args.test_csv}")

    df = pd.read_csv(args.test_csv, dtype={"target_id": str}).set_index("target_id")

    # Enumerate target dirs under rnapro_out
    targets: list[str] = []
    for p in sorted(Path(args.rnapro_out).iterdir()):
        if not p.is_dir() or p.name in ("ERR",):
            continue
        if args.only and p.name != args.only:
            continue
        if p.name not in df.index:
            print(f"  [skip] {p.name}: not in test_sequences.csv", file=sys.stderr)
            continue
        targets.append(p.name)

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Converting {len(targets)} target(s) -> {args.out_dir}")

    n_failed = 0
    for tid in targets:
        # multi-seed support: enumerate all <rnapro_out>/<tid>/seed_*/
        tgt_root = os.path.join(args.rnapro_out, tid)
        seed_dirs = []
        if os.path.isdir(tgt_root):
            for entry in sorted(os.listdir(tgt_root)):
                if entry.startswith("seed_") and os.path.isdir(
                        os.path.join(tgt_root, entry, "predictions")):
                    seed_dirs.append(os.path.join(tgt_root, entry))
        if not seed_dirs:
            print(f"  [skip] {tid}: no seed_*/predictions/ dir")
            n_failed += 1
            continue

        # Expected chain count: total RNA + RNA.partner count from resolve_entities()
        row = df.loc[tid]
        try:
            entities = resolve_entities(row["all_sequences"], row["stoichiometry"])
            expected_chains = sum(e["count"] for e in entities
                                   if e["entity"] in ("rna", "rna.partner"))
        except Exception as e:
            print(f"  [warn] {tid}: resolve_entities failed: {e}, skipping expected_chains check")
            expected_chains = None

        out_tid_dir = os.path.join(args.out_dir, tid, "clean")
        os.makedirs(out_tid_dir, exist_ok=True)

        n_written = 0
        all_chain_ids: list[str] = []
        global_idx = 1  # multi-seed x multi-template global index (seed asc, sample asc)
        for seed_dir in seed_dirs:
            pred_dir = os.path.join(seed_dir, "predictions")
            # Enumerate this seed's full set of sample numbers (args.n_models ignored -> all cifs adopted)
            indices: set[int] = set()
            prefix = f"{tid}_sample_"
            for fname in os.listdir(pred_dir):
                if not fname.startswith(prefix):
                    continue
                rest = fname[len(prefix):]
                for sfx in ("_new.cif", ".cif"):
                    if rest.endswith(sfx):
                        token = rest[:-len(sfx)]
                        if token.isdigit():
                            indices.add(int(token))
                        break
            for k in sorted(indices):
                cif = find_sample_cif(pred_dir, tid, k)
                if cif is None:
                    continue
                out_pdb = os.path.join(out_tid_dir, f"model_{global_idx}.pdb")
                try:
                    chain_ids, n_res = convert_one(cif, out_pdb)
                except Exception as e:
                    print(f"  [fail] {tid} {os.path.basename(seed_dir)}/sample_{k}: {e}",
                          file=sys.stderr)
                    continue
                if not all_chain_ids:
                    all_chain_ids = chain_ids
                n_written += 1
                global_idx += 1

        if n_written == 0:
            print(f"  [fail] {tid}: 0 PDBs written")
            n_failed += 1
            continue

        # chain count sanity check (warn-only, re-verified at Stage 9 format_check)
        if expected_chains is not None and len(all_chain_ids) != expected_chains:
            print(f"  [warn] {tid}: chain count mismatch "
                  f"(PDB={len(all_chain_ids)} vs expected_RNA={expected_chains}, "
                  f"chains={all_chain_ids})")

        # chain_types.json (all RNA, after HETATM drop)
        chain_types = {cid: "rna" for cid in all_chain_ids}
        with open(os.path.join(args.out_dir, tid, "chain_types.json"), "w") as f:
            json.dump(chain_types, f, indent=2)

        print(f"  [ok]   {tid}: {n_written} models, chains={all_chain_ids}")

    if n_failed:
        print(f"\n{n_failed} target(s) failed", file=sys.stderr)
        sys.exit(1 if n_failed == len(targets) else 0)


if __name__ == "__main__":
    main()
