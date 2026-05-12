#!/usr/bin/env python
"""High-level orchestrator for the Protenix predictor (Python version of build_pred.sh).

Functionally equivalent to build_pred.sh. Coexists for argparse-based CLI clarity
and to enable future extensions (retry / aggregation reports / dynamic GPU allocation, etc.).

Usage:
    python build_pred.py
    python build_pred.py --test_csv /path/to/test_sequences.csv
    python build_pred.py --target_ids 9OBM,9G4Q --n_sample 1
    python build_pred.py --skip_bpp                 # plain only
    python build_pred.py --skip_plain               # bpp only
    python build_pred.py --protenix_work /some/dir  # override output destination

Stages:
    Stage 1   : src/prepare_input.py
    Stage 2   : src/prepare_bpp.py        (skipped with --skip_bpp)
    Stage 3a  : src/run_plain.sh          (skipped with --skip_plain)
    Stage 3b  : src/run_bpp.sh            (skipped with --skip_bpp)
"""
from __future__ import annotations

import argparse
import csv
import os
import shlex
import subprocess
import sys
import time

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(THIS_DIR, "src")

DEFAULT_TEST_CSV = "/kaggle/input/stanford-rna-3d-folding-2/test_sequences.csv"


def _build_msa_canonical(args) -> str:
    """Place --msa_path (= direct file specification) as a symlink at
    <protenix_work>/_msa_canonical/<pdb_id>.MSA.fasta so that prepare_input.py
    can read it via a directory.

    Single-target only (= used when test_csv has exactly 1 row).
    Returns: canonical msa_dir path
    """
    if not os.path.exists(args.msa_path):
        sys.exit(f"ERROR: --msa_path file not found: {args.msa_path}")
    with open(args.test_csv) as f:
        rows = list(csv.DictReader(f))
    if args.target_ids:
        keep = set(t.strip() for t in args.target_ids.split(","))
        rows = [r for r in rows if r["target_id"] in keep]
    if len(rows) != 1:
        sys.exit(
            f"ERROR: --msa_path requires exactly 1 target row in test_csv "
            f"(got {len(rows)} after target_ids filter). "
            f"For multi-target use --msa_dir <DIR>"
        )
    tid = rows[0]["target_id"]
    pdb_id = tid.split("_")[0].upper()
    canonical = os.path.join(os.path.abspath(args.protenix_work), "_msa_canonical")
    os.makedirs(canonical, exist_ok=True)
    link = os.path.join(canonical, f"{pdb_id}.MSA.fasta")
    if os.path.lexists(link):
        os.remove(link)
    os.symlink(os.path.abspath(args.msa_path), link)
    print(f"[--msa_path bridge] {args.msa_path} -> {link}")
    return canonical


def run_stage(name: str, cmd: list[str], extra_env: dict | None = None) -> None:
    """Run one stage. Exit on failure (equivalent to set -e)."""
    print(f"\n==> {name}")
    print(f"    $ {' '.join(shlex.quote(x) for x in cmd)}")
    if extra_env:
        for k, v in extra_env.items():
            print(f"    env: {k}={v}")
    env = os.environ.copy()
    if extra_env:
        env.update({k: str(v) for k, v in extra_env.items()})
    t0 = time.time()
    rc = subprocess.run(cmd, env=env).returncode
    dt = time.time() - t0
    if rc != 0:
        print(f"\nERROR: {name} failed (exit {rc}, {dt:.0f}s)", file=sys.stderr)
        sys.exit(rc)
    print(f"    [{name}] OK ({dt:.0f}s)")


def main():
    parser = argparse.ArgumentParser(
        description="Protenix predictor orchestrator (Python version of build_pred.sh)"
    )
    parser.add_argument("--test_csv", type=str, default=DEFAULT_TEST_CSV,
                        help=f"test_sequences.csv path (default: {DEFAULT_TEST_CSV})")
    parser.add_argument("--protenix_work", type=str,
                        default=os.path.join(THIS_DIR, "protenix_work"),
                        help="protenix_work directory (default: <build_pred.py dir>/protenix_work)")
    parser.add_argument("--n_sample", type=int, default=5,
                        help="number of models (each of plain/bpp, default 5)")
    parser.add_argument("--n_gpu", type=int, default=1,
                        help="number of GPUs (distribute targets via LPT, default 1)")
    parser.add_argument("--seeds", type=str,
                        default="101,102,103,104,105,106,107,108,109,110,"
                                "111,112,113,114,115,116,117,118,119,120",
                        help="seeds (comma-separated, default 20 seeds 101..120). "
                             "Each seed produces --n_sample structures; N_seed * N_sample structures are generated in total.")
    parser.add_argument("--skip_plain", action="store_true",
                        help="skip plain Protenix stage (bpp only)")
    parser.add_argument("--skip_bpp", action="store_true",
                        help="skip BPP-Protenix stage + bpp/plain split (plain only)")
    parser.add_argument("--target_ids", type=str, default=None,
                        help="comma-separated subset of target_ids (for smoke testing)")
    parser.add_argument("--msa_dir", type=str, default=None,
                        help="MSA dir override (default: prepare_input.py default = ${KAGGLE_DATA_DIR}/MSA). "
                             "Assumes <pdb_id>.MSA.fasta files are placed directly under the dir; for multi-target use.")
    parser.add_argument("--msa_path", type=str, default=None,
                        help="Specify MSA fasta file directly (= for single-target; mutually exclusive with --msa_dir). "
                             "Symlinked as <protenix_work>/_msa_canonical/<pdb_id>.MSA.fasta "
                             "and passed to prepare_input.py via that directory.")
    # Dynamic override of chunk-related configs (= plain branch only; not passed to BPP by design)
    # When unset, protenix_plain.py uses the vanilla defaults from configs_base.py (= backward compatible)
    parser.add_argument("--chunk_size", type=int, default=None,
                        help="Override infer_setting.chunk_size (default: configs_base = 256). "
                             "Smaller values save VRAM peak with a slight speed reduction. "
                             "Applied to plain branch only; not passed to bpp.")
    parser.add_argument("--dynamic_chunk_size", type=str, default=None,
                        choices=["True", "False"],
                        help="Override infer_setting.dynamic_chunk_size (default: configs_base = True). "
                             "Setting False keeps chunking always ON even for L<=1024, with large VRAM savings. "
                             "Applied to plain branch only; not passed to bpp.")
    parser.add_argument("--sample_diffusion_chunk_size", type=int, default=None,
                        help="Override infer_setting.sample_diffusion_chunk_size "
                             "(default: configs_base = 5). "
                             "Setting 1 serializes sample parallelism, reducing diffusion stage memory to 1/5. "
                             "Applied to plain branch only; not passed to bpp.")
    # Protein MSA fetch behavior (= forwarded to prepare_input.py for M-targets)
    parser.add_argument("--protein_msa_mode", type=str, default="protenix",
                        choices=["protenix", "colabfold", "dummy"],
                        help="Protein MSA mode for M-targets (default: protenix). "
                             "'dummy' for offline or fast smoke testing.")
    parser.add_argument("--protein_msa_timeout", type=int, default=3600,
                        help="Per-chain timeout in seconds for protein MSA fetch (default: 3600).")
    args = parser.parse_args()

    if not os.path.exists(args.test_csv):
        print(f"ERROR: test_csv not found: {args.test_csv}", file=sys.stderr)
        sys.exit(1)

    os.makedirs(args.protenix_work, exist_ok=True)

    # Mutual-exclusion check between --msa_path / --msa_dir + bridge construction
    if args.msa_path and args.msa_dir:
        sys.exit("ERROR: --msa_path and --msa_dir are mutually exclusive")
    if args.msa_path:
        args.msa_dir = _build_msa_canonical(args)

    print("=" * 50)
    print("Protenix build_pred orchestrator (py)")
    print(f"  TEST_CSV       = {args.test_csv}")
    print(f"  PROTENIX_WORK  = {args.protenix_work}")
    print(f"  N_SAMPLE       = {args.n_sample}")
    print(f"  N_GPU          = {args.n_gpu}")
    print(f"  SEEDS          = {args.seeds}")
    print(f"  SKIP_PLAIN     = {args.skip_plain}")
    print(f"  SKIP_BPP       = {args.skip_bpp}")
    print(f"  TARGET_IDS     = {args.target_ids or '(all)'}")
    print("=" * 50)

    subset = ["--target_ids", args.target_ids] if args.target_ids else []

    # ---- Stage 1: prepare_input ----
    msa_args = ["--msa_dir", args.msa_dir] if args.msa_dir else []
    pmsa_args = [
        "--protein_msa_mode", args.protein_msa_mode,
        "--protein_msa_timeout", str(args.protein_msa_timeout),
    ]
    run_stage(
        "Stage 1: prepare_input.py",
        [sys.executable, os.path.join(SRC, "prepare_input.py"),
         "--test_csv", args.test_csv,
         "--protenix_work_dir", args.protenix_work,
         "--n_gpu", str(args.n_gpu),
         *msa_args,
         *pmsa_args,
         *subset],
    )

    # ---- Stage 2: prepare_bpp ----
    if not args.skip_bpp:
        run_stage(
            "Stage 2: prepare_bpp.py",
            [sys.executable, os.path.join(SRC, "prepare_bpp.py"),
             "--test_csv", args.test_csv,
             "--protenix_work_dir", args.protenix_work,
             *subset],
        )

    # ---- Stage 3a: plain ----
    if not args.skip_plain:
        # bpp split done in Stage 2 -> plain uses plain_gpu list; uses gpu list when skipped
        target_list_prefix = "gpu" if args.skip_bpp else "plain_gpu"
        plain_env: dict = {
            "INPUT_DIR": os.path.join(args.protenix_work, "inputs"),
            "OUTPUT_DIR": os.path.join(args.protenix_work, "output.plain"),
            "N_SAMPLE": args.n_sample,
            "SEEDS": args.seeds,
            "TARGET_LIST_PREFIX": target_list_prefix,
        }
        # chunk overrides (= plain branch only; protenix-bpp is not touched by design)
        if args.chunk_size is not None:
            plain_env["PROTENIX_CHUNK_SIZE"] = args.chunk_size
        if args.dynamic_chunk_size is not None:
            plain_env["PROTENIX_DYNAMIC_CHUNK_SIZE"] = args.dynamic_chunk_size
        if args.sample_diffusion_chunk_size is not None:
            plain_env["PROTENIX_SAMPLE_DIFFUSION_CHUNK_SIZE"] = args.sample_diffusion_chunk_size
        run_stage(
            "Stage 3a: run_plain.sh",
            ["bash", os.path.join(SRC, "run_plain.sh")],
            extra_env=plain_env,
        )

    # ---- Stage 3b: bpp ----
    if not args.skip_bpp:
        run_stage(
            "Stage 3b: run_bpp.sh",
            ["bash", os.path.join(SRC, "run_bpp.sh")],
            extra_env={
                "INPUT_DIR": os.path.join(args.protenix_work, "inputs"),
                "OUTPUT_DIR": os.path.join(args.protenix_work, "output.bpp"),
                "BPP_DIR": os.path.join(args.protenix_work, "bpp_pt"),
                "N_SAMPLE": args.n_sample,
                "SEEDS": args.seeds,
            },
        )

    print()
    print("=" * 50)
    print("build_pred.py: completed")
    print(f"  plain cif: {args.protenix_work}/output.plain/<tid>/seed_<S>/predictions/<tid>_sample_<R>.cif")
    print(f"  bpp   cif: {args.protenix_work}/output.bpp/<tid>/seed_<S>/predictions/<tid>_sample_<R>.cif")
    print("=" * 50)


if __name__ == "__main__":
    main()
