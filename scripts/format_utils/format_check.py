#!/usr/bin/env python3
"""Apply format_check.py to casp_submission/model_{1..5}.pdb (CASP pre-submission validation).

Steps:
  1. Get the target's RNA chain sequences from test_sequences.csv (entity_utils.resolve_entities)
  2. Build a FASTA assigning numeric chain IDs (0, 1, 2, ...) to each RNA chain
  3. Generate a reference PDB with rna_puzzles_format.py (zero coords, 5 MODELs)
  4. Run format_check.py against each model.pdb (Biopython dependency)

External OSS tools (subprocess invocation):
  - rna_puzzles_format.py : Miao Zhichao (IBMC/CNRS) 2013, generates the reference PDB
  - format_check.py       : Miao Zhichao (IBMC/CNRS) 2016, checks for missing atoms
  Both are referenced by default from /040/01/vendor/RNA-Puzzzles_format/
  (overridable via CLI).

Inputs (CLI args):
  --target              : CASP target ID
  --src_dir             : casp_submission dir (containing 5 model_{1..5}.pdb files)
  --out_dir             : destination for intermediate files + format_check.json
                          (default: parent of src_dir)
  --test_csv            : test_sequences.csv (used to extract RNA chains)
                          default: ${KAGGLE_DATA_DIR}/test_sequences.csv (env override)
  [--rna_puzzles_format_py] : default = vendor/RNA-Puzzzles_format/rna_puzzles_format.py
  [--format_check_py]       : default = vendor/RNA-Puzzzles_format/format_check.py
  [--template]              : pass a pre-existing reference PDB directly (CASP server delivery)

Outputs:
  <out_dir>/<tid>_rna.fasta            (intermediate: RNA-Puzzles-style FASTA)
  <out_dir>/<tid>_template.pdb         (intermediate: zero-coord reference PDB)
  <out_dir>/format_check.json          (* pass/fail result + error details)
  <src_dir>/model_K.pdb.format_check.txt (only on fail; missing-atom details)

Notes:
  - format_check.py only checks "is the atom present"; coordinate validity, stereo, distances are not inspected.
  - All atoms fail when the reference's chain IDs do not match the prediction PDB's chain IDs.
    For R-monomer, run add_casp_header.py with --rna_chain "0" to force chain="0", and this CLI
    generates a chain_id "0" reference -> they line up.
  - exit 0 even when all_pass=False (check format_check.json for details; the caller is responsible
    for the actual CASP submission).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
from entity_utils import resolve_entities  # noqa: E402

# OSS tool default paths (assumed to live under vendor/, self-contained)
_REPO_DIR = THIS_DIR.parent.parent / "vendor" / "RNA-Puzzzles_format"
DEFAULT_RNA_PUZZLES_FORMAT_PY = str(_REPO_DIR / "rna_puzzles_format.py")
DEFAULT_FORMAT_CHECK_PY = str(_REPO_DIR / "format_check.py")

# Kaggle dataset root (env-overridable for portability across environments).
KAGGLE_DATA_DIR = os.environ.get("KAGGLE_DATA_DIR", "/kaggle/input/stanford-rna-3d-folding-2")
DEFAULT_TEST_CSV = f"{KAGGLE_DATA_DIR}/test_sequences.csv"


def _extract_rna_chains(row: pd.Series) -> list[dict]:
    """Expand the RNA entities of one test_sequences.csv row (one entry per chain copy).

    Returns: [{"chain_id": "0", "sequence": "ACGU..."}, ...]
    """
    entities = resolve_entities(row["all_sequences"], str(row["stoichiometry"]))
    chain_list = []
    chain_idx = 0
    for e in entities:
        if e["entity"] not in ("rna", "rna.partner"):
            continue
        for _ in range(e["count"]):
            chain_list.append({
                "chain_id": str(chain_idx),
                "sequence": e["seq"],
            })
            chain_idx += 1
    return chain_list


def _write_fasta(chains: list[dict], fasta_path: Path) -> None:
    """Write a FASTA for rna_puzzles_format.py.

    rna_puzzles_format.py's readfasta interprets the header as `>name chain length`
    (3 tokens, lines 150-155). We use chain_id as the chain field.

    Format:
        >RNA1 0 30
        ACGU...
        >RNA2 1 50
        ACGU...
    """
    with open(fasta_path, "w") as f:
        for i, c in enumerate(chains, 1):
            f.write(f">RNA{i} {c['chain_id']} {len(c['sequence'])}\n")
            f.write(c["sequence"] + "\n")


def _generate_template(
    fasta_path: Path,
    template_pdb: Path,
    rna_puzzles_format_py: str,
) -> None:
    """Generate a reference PDB (5-MODEL variant) with rna_puzzles_format.py."""
    with open(template_pdb, "w") as fo:
        proc = subprocess.run(
            ["python3", rna_puzzles_format_py, str(fasta_path), "5"],
            stdout=fo,
            stderr=subprocess.PIPE,
            text=True,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"rna_puzzles_format.py failed: {proc.stderr}")


def _run_format_check(
    model_pdb: Path,
    template_pdb: Path,
    format_check_py: str,
) -> tuple[bool, str]:
    """Run format_check.py and return pass / fail.

    format_check.py prints "Congratulations!" or "Format error!" to stdout.
    On fail it writes error logs to {model_pdb}.format_check.txt (created outside this CLI).
    """
    proc = subprocess.run(
        ["python3", format_check_py, str(model_pdb), str(template_pdb)],
        capture_output=True,
        text=True,
    )
    passed = "Congratulations" in proc.stdout
    return passed, proc.stdout + proc.stderr


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--target", required=True, help="CASP target ID")
    ap.add_argument("--src_dir", required=True,
                    help="casp_submission dir (containing 5 model_{1..5}.pdb files)")
    ap.add_argument("--out_dir", type=str, default=None,
                    help="destination for intermediate files + format_check.json (default: parent of src_dir)")
    ap.add_argument("--test_csv", type=str, default=DEFAULT_TEST_CSV)
    ap.add_argument("--rna_puzzles_format_py", type=str,
                    default=DEFAULT_RNA_PUZZLES_FORMAT_PY,
                    help=f"default: {DEFAULT_RNA_PUZZLES_FORMAT_PY}")
    ap.add_argument("--format_check_py", type=str,
                    default=DEFAULT_FORMAT_CHECK_PY,
                    help=f"default: {DEFAULT_FORMAT_CHECK_PY}")
    ap.add_argument("--template", type=str, default=None,
                    help="reference PDB supplied by CASP (skip generation when given)")
    args = ap.parse_args()

    src_dir = Path(args.src_dir)
    if not src_dir.is_dir():
        raise SystemExit(f"src_dir not found: {src_dir}")
    out_dir = Path(args.out_dir) if args.out_dir else src_dir.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    # Validate OSS tool paths (early fail to catch CLI typos)
    for label, p in [("rna_puzzles_format_py", args.rna_puzzles_format_py),
                     ("format_check_py", args.format_check_py)]:
        if not Path(p).exists():
            raise SystemExit(f"--{label}: not found at {p}")

    # Generate template, or use the path supplied
    if args.template:
        template_pdb = Path(args.template)
        if not template_pdb.exists():
            raise SystemExit(f"template not found: {template_pdb}")
    else:
        df = pd.read_csv(args.test_csv)
        match = df[df.target_id == args.target]
        if match.empty:
            raise SystemExit(f"target {args.target} not in {args.test_csv}")
        row = match.iloc[0]
        chains = _extract_rna_chains(row)
        if not chains:
            raise SystemExit(f"no RNA chain found for {args.target}")
        fasta_path = out_dir / f"{args.target}_rna.fasta"
        _write_fasta(chains, fasta_path)
        template_pdb = out_dir / f"{args.target}_template.pdb"
        _generate_template(fasta_path, template_pdb, args.rna_puzzles_format_py)
        print(f"[format_check] template generated: {template_pdb}")

    # Format-check each model
    results = {}
    all_pass = True
    for k in range(1, 6):
        model_pdb = src_dir / f"model_{k}.pdb"
        if not model_pdb.exists():
            results[f"model_{k}"] = {"present": False, "passed": False, "log": "file missing"}
            all_pass = False
            print(f"[format_check] model_{k}: MISSING")
            continue

        passed, log = _run_format_check(model_pdb, template_pdb, args.format_check_py)
        results[f"model_{k}"] = {
            "present": True,
            "passed": passed,
            "log": log.strip()[:500],
        }
        if not passed:
            all_pass = False
            fc_txt = Path(str(model_pdb) + ".format_check.txt")
            if fc_txt.exists():
                err_detail = fc_txt.read_text()[:500]
                results[f"model_{k}"]["error_detail"] = err_detail
        status = "PASS" if passed else "FAIL"
        print(f"[format_check] model_{k}: {status}")

    # Result JSON
    out_json = out_dir / "format_check.json"
    out_json.write_text(json.dumps({
        "target_id": args.target,
        "all_pass": all_pass,
        "template_pdb": str(template_pdb),
        "results": results,
    }, indent=2, ensure_ascii=False))
    print(f"[format_check] Wrote {out_json}  (all_pass={all_pass})")
    # exit 0 even when all_pass=False (check format_check.json for details)


if __name__ == "__main__":
    main()
