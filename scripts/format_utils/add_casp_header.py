#!/usr/bin/env python3
"""Add CASP17 TS header to src_dir/model_{1..5}.pdb -> output to out_dir/model_{1..5}.pdb.

Predictor-agnostic thin CLI. Each predictor (tbm_single / protenix / rnapro / ...)
emits prod/model_{1..5}.pdb and then calls this CLI to format it for CASP submission.

Inputs:
  --target           : CASP target ID (e.g. "8ZNQ", "R0001", "M0001")
  --src_dir          : dir containing 5 model_{1..5}.pdb files (predictor's final output)
  --out_dir          : destination for header-prepended PDBs (e.g. out/<tid>/casp_submission/)
  --pipeline         : key for METHOD line selection (tbm_single | tbm_multi | protenix_plain |
                       protenix_bpp | rnapro_concat | rnapro_assembly)
  --category         : R-monomer | R-multimer | M-target
  [--build_stats]    : TBM-only csv for PARENT lookup (omit -> all PARENT=N/A)
  [--author]         : AUTHOR field (default: KAGGLE2_AYPY_HHMI)
  [--rna_chain]      : R-monomer only; force-overwrite all chain IDs to the given single char
                       (e.g. --rna_chain 0)
  [--chain_remap]    : R-multimer / M-target only; explicit chain mapping
                       (e.g. --chain_remap A=0,B=1,C=2)
                       Mutually exclusive with --rna_chain. To preserve protein chains in
                       M-targets, map them explicitly to themselves (e.g. --chain_remap A=A,B=B,C=0,D=1)

Outputs:
  <out_dir>/model_{1..5}.pdb  (5 separate files with CASP TS headers)

Per-PDB structure:
  PFRMAT TS
  TARGET <target_id>
  AUTHOR <author>
  METHOD ... (multiple lines)
  MODEL  <k>
  PARENT <N/A | template_pdb_id>
  ATOM  ...
  ...
  TER
  END

CASP rule: RNA chain IDs must be numeric (0,1,2,...), protein alphabetic (A,B,C,...).
This CLI delegates conformance to the caller (predictor wrapper) and rewrites chain IDs
based on --rna_chain / --chain_remap.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
from casp_header import write_casp_model, DEFAULT_AUTHOR  # noqa: E402


def _get_tbm_parent(
    tid: str,
    model_index: int,
    build_stats_csv: str | None,
) -> str:
    """Look up the TBM template PDB ID from build_stats.csv.

    rules_format.md L211: "Code must match a current PDB entry, otherwise rejected"
    -> Replace FALLBACK_* / missing rows with "N/A".
    """
    if not build_stats_csv or not os.path.exists(build_stats_csv):
        return "N/A"
    df = pd.read_csv(build_stats_csv)
    row = df[(df.target_id == tid) & (df.model == model_index)]
    if row.empty:
        return "N/A"
    template = str(row.iloc[0]["template"]).strip()
    if template.upper().startswith("FALLBACK"):
        return "N/A"
    # NMR-expanded forms like "9LJN.1" are reduced to the bare PDB ID
    base = template.split(".")[0].upper()
    return base or "N/A"


def _build_chain_remap(
    rna_chain: str | None,
    chain_remap_str: str | None,
):
    """Build a chain rewrite callable from `--rna_chain` / `--chain_remap` arguments.

    Returns None when both are None (chain column is left untouched). Specifying both is an error.
    """
    if rna_chain is not None and chain_remap_str is not None:
        raise SystemExit("--rna_chain and --chain_remap are mutually exclusive")

    if rna_chain is not None:
        if len(rna_chain) != 1:
            raise SystemExit(f"--rna_chain must be 1 char, got: {rna_chain!r}")
        const_value = rna_chain
        return lambda _orig: const_value

    if chain_remap_str is not None:
        mapping: dict[str, str] = {}
        for kv in chain_remap_str.split(","):
            kv = kv.strip()
            if not kv:
                continue
            if "=" not in kv:
                raise SystemExit(f"--chain_remap element must be in 'A=0' form, got: {kv!r}")
            k, v = kv.split("=", 1)
            k, v = k.strip(), v.strip()
            if len(k) != 1 or len(v) != 1:
                raise SystemExit(
                    f"--chain_remap key/value must be 1 char, got: {k!r}={v!r}"
                )
            mapping[k] = v
        return lambda orig: mapping.get(orig, orig)

    return None


def _build_method_lines(pipeline: str, category: str) -> list[str]:
    """Return the METHOD field text (multiple lines allowed). Fixed wording per pipeline."""
    lines = [
        f"Ensemble pipeline for CASP17 RNA ({category})",
        f"This model slot source: {pipeline}",
    ]
    if pipeline == "protenix_bpp":
        lines.append("Protenix v1.0 with BPP (base-pairing-probability) fine-tuned checkpoint")
    elif pipeline == "protenix_plain":
        lines.append("Protenix v1.0 (plain, no BPP)")
    elif pipeline == "rnapro_concat":
        lines.append("RNAPro (kaggle alltom, O2p+pseudo-pLDDT fixed)")
    elif pipeline == "rnapro_assembly":
        lines.append("RNAPro assembly (entity-resolved, glycosidic bond fixed)")
    elif pipeline == "tbm_single":
        lines.append("Template-based modeling (single-chain, Scheme D B-factor calibration)")
    elif pipeline == "tbm_multi":
        lines.append("Template-based modeling (multi-chain complex template)")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--target", required=True, help="CASP target ID")
    ap.add_argument("--src_dir", required=True,
                    help="dir containing 5 model_{1..5}.pdb files (predictor's final output)")
    ap.add_argument("--out_dir", required=True,
                    help="destination for header-prepended PDBs")
    ap.add_argument("--pipeline", required=True,
                    choices=["tbm_single", "tbm_multi", "protenix_plain",
                             "protenix_bpp", "rnapro_concat", "rnapro_assembly"],
                    help="key for METHOD line selection")
    ap.add_argument("--category", required=True,
                    choices=["R-monomer", "R-multimer", "R-multimer-hetero",
                             "M-target"])
    ap.add_argument("--build_stats", type=str, default=None,
                    help="TBM-only csv for PARENT lookup (omit -> all N/A)")
    ap.add_argument("--author", type=str, default=DEFAULT_AUTHOR)
    # chain ID rewrite (CASP rule: RNA = numeric, protein = alphabetic)
    ap.add_argument("--rna_chain", type=str, default=None,
                    help="R-monomer only: force all chain IDs to a single char (e.g. 0)")
    ap.add_argument("--chain_remap", type=str, default=None,
                    help="R-multimer / M-target only: chain mapping (e.g. A=0,B=1,C=2)")
    args = ap.parse_args()

    src_dir = Path(args.src_dir)
    out_dir = Path(args.out_dir)
    if not src_dir.is_dir():
        raise SystemExit(f"src_dir not found: {src_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    method_lines = _build_method_lines(args.pipeline, args.category)
    chain_remap_fn = _build_chain_remap(args.rna_chain, args.chain_remap)

    chain_msg = ""
    if args.rna_chain is not None:
        chain_msg = f"  rna_chain={args.rna_chain!r}"
    elif args.chain_remap is not None:
        chain_msg = f"  chain_remap={args.chain_remap!r}"

    print(f"[add_casp_header] target={args.target}  pipeline={args.pipeline}  "
          f"category={args.category}  author={args.author}{chain_msg}")

    n_written = 0
    for k in range(1, 6):
        src_pdb = src_dir / f"model_{k}.pdb"
        if not src_pdb.exists():
            print(f"  [m{k}] missing {src_pdb} - skip")
            continue

        # PARENT decision: TBM pipelines look up build_stats.csv, others use N/A
        if args.pipeline.startswith("tbm_"):
            parent = _get_tbm_parent(args.target, k, args.build_stats)
        else:
            parent = "N/A"

        out_pdb = out_dir / f"model_{k}.pdb"
        write_casp_model(
            src_pdb_path=str(src_pdb),
            out_pdb_path=str(out_pdb),
            target_id=args.target,
            model_index=k,
            source_pipeline=args.pipeline,
            category=args.category,
            parent=parent,
            method_lines=method_lines,
            author=args.author,
            chain_remap=chain_remap_fn,
        )
        print(f"  [m{k}] parent={parent}  ->  {out_pdb}")
        n_written += 1

    print(f"[add_casp_header] wrote {n_written}/5 models to {out_dir}")


if __name__ == "__main__":
    main()
