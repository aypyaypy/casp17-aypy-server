#!/usr/bin/env python3
"""High-level orchestrator for the RNAPro predictor (Stage 1-9).

Runs vanilla RNAPro (NVIDIA-Digital-Bio/RNAPro) self-contained under /040/01.
Only R-monomer is supported (R-multimer / M-target are intended for a separate
fork = scripts/RNAPro_assembly/, not yet implemented).

Inputs:
- DATA_PATH (default /kaggle/input/stanford-rna-3d-folding-2/) containing:
    test_sequences.csv  (target list)
    MSA/                (per-target MSA fasta)
- scripts/tbm_single/out/<tid>/<subdir>/model_{1..5}.pdb  (TBM template)

Stages:
    1. extract_c1prime.py     tbm_single PDB -> submission_tbm.csv (C1' only)
    2. templates.pt conversion submission_tbm.csv -> templates.pt
    3. 02_split_test_csv.py    DATA_PATH/test_sequences.csv -> gpu*_sequences.csv
    3.5 post-filter            when --target_ids is given, subset gpu*_sequences.csv
    4. rnapro_inference_parallel.sh  RNAPro inference body -> output/<tid>/seed_42/...
    5. fix_o2prime.py          O2' coordinate repair (RNAPro ckpt bug workaround)
    6. compute_pseudo_plddt.py + inject_bfactor_pseudoplddt.py  pseudo-pLDDT
                               compute + B-factor injection -> output_bfac/...
    7. clean_with_rpr.sh       cif -> PDB conversion + rna_pdb_tools rpr -> clean/...
    8. run_add_casp_header.sh  CASP TS header + chain "0" -> casp_submission/...
    9. run_format_check.sh     verify with format_check.py

Outputs:
    rnapro_work/
    |-- submission_tbm.csv     (Stage 1)
    |-- templates.pt           (Stage 2)
    |-- rnapro_split/          (Stage 3)
    |-- output/                (Stage 4 raw cif)
    |-- output_fixed/          (Stage 5 O2'-repaired cif)
    |-- pseudo_plddt/          (Stage 6 intermediate: rmsf_per_atom.npy)
    |-- output_bfac/           (Stage 6 B-factor-injected cif)
    |-- clean/<tid>/clean/model_{1..5}.pdb         (Stage 7)
    `-- casp_submission/<tid>/model_{1..5}.pdb     (Stage 8 + format_check.json)

Usage:
    python build_pred.py
    python build_pred.py --target_ids 9OBM,9CFN
    python build_pred.py --data_path /custom/data --rnapro_work /custom/work

Environment:
    vendor/RNAPro is auto-added to PYTHONPATH (Stage 4 only); runs under the
    casp-aypy conda env.
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import shlex
import shutil
import subprocess
import sys
import time

import pandas as pd

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(THIS_DIR, "src")
SCRIPTS_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))      # 01/scripts/
REPO_ROOT = os.path.abspath(os.path.join(SCRIPTS_DIR, ".."))     # 01/

DEFAULT_DATA_PATH = "/kaggle/input/stanford-rna-3d-folding-2/"
DEFAULT_TBM_ROOT = os.path.join(SCRIPTS_DIR, "tbm_single", "out")
DEFAULT_RNAPRO_ROOT = os.path.join(REPO_ROOT, "vendor", "RNAPro")
DEFAULT_CHECKPOINT_PATH = os.path.join(REPO_ROOT, "checkpoint", "RNAPro",
                                        "rnapro-private-best-500m.ckpt")
DEFAULT_RIBONANZA_PATH = os.path.join(REPO_ROOT, "vendor", "ribonanzanet2")


def _build_input_canonical(test_csv: str, msa_path: str, rnapro_work: str,
                             target_ids: str | None) -> str:
    """Bridge --test_csv + --msa_path (= direct file specification) into the
    directory layout expected at <rnapro_work>/_input_canonical/
    (= test_sequences.csv + MSA/<tid>.MSA.fasta) via symlinks. Allows internal
    stages (= 02_split_test_csv.py / rnapro_inference_parallel.sh / format_check
    etc.) to satisfy their directory expectations without modification.

    Single-target only (= use when test_csv has exactly 1 row).
    Returns: canonical data_path (= <rnapro_work>/_input_canonical)
    """
    if not os.path.isfile(test_csv):
        sys.exit(f"ERROR: --test_csv not found: {test_csv}")
    if not os.path.isfile(msa_path):
        sys.exit(f"ERROR: --msa_path not found: {msa_path}")
    with open(test_csv) as f:
        rows = list(csv.DictReader(f))
    if target_ids:
        keep = set(t.strip() for t in target_ids.split(","))
        rows = [r for r in rows if r["target_id"] in keep]
    if len(rows) != 1:
        sys.exit(
            f"ERROR: --test_csv + --msa_path requires exactly 1 target row "
            f"(got {len(rows)} after target_ids filter). "
            f"For multi-target use --data_path <DIR>"
        )
    tid = rows[0]["target_id"]
    canonical = os.path.join(os.path.abspath(rnapro_work), "_input_canonical")
    msa_subdir = os.path.join(canonical, "MSA")
    os.makedirs(msa_subdir, exist_ok=True)
    csv_link = os.path.join(canonical, "test_sequences.csv")
    msa_link = os.path.join(msa_subdir, f"{tid}.MSA.fasta")
    for link, src in [(csv_link, test_csv), (msa_link, msa_path)]:
        if os.path.lexists(link):
            os.remove(link)
        os.symlink(os.path.abspath(src), link)
    print(f"[--test_csv + --msa_path bridge]")
    print(f"  canonical : {canonical}")
    print(f"  test_csv  : {csv_link} -> {test_csv}")
    print(f"  MSA       : {msa_link} -> {msa_path}")
    return canonical


def run_stage(name: str, cmd: list[str], extra_env: dict | None = None,
              cwd: str | None = None) -> None:
    print(f"\n==> {name}")
    print(f"    $ {' '.join(shlex.quote(x) for x in cmd)}")
    if cwd:
        print(f"    cwd: {cwd}")
    if extra_env:
        for k, v in extra_env.items():
            print(f"    env: {k}={v}")
    env = os.environ.copy()
    if extra_env:
        env.update({k: str(v) for k, v in extra_env.items()})
    t0 = time.time()
    rc = subprocess.run(cmd, env=env, cwd=cwd).returncode
    dt = time.time() - t0
    if rc != 0:
        print(f"\nERROR: {name} failed (exit {rc}, {dt:.0f}s)", file=sys.stderr)
        sys.exit(rc)
    print(f"    [{name}] OK ({dt:.0f}s)")


def post_filter_gpu_csv(split_dir: str, keep_target_ids: list[str]) -> None:
    """Keep only rows in keep_target_ids from gpu*_sequences.csv (in-place)."""
    keep = set(keep_target_ids)
    for f in sorted(glob.glob(os.path.join(split_dir, "gpu*_sequences.csv"))):
        df = pd.read_csv(f, dtype={"target_id": str})
        before = len(df)
        df = df[df["target_id"].isin(keep)]
        df.to_csv(f, index=False)
        print(f"    post-filter {os.path.basename(f)}: {before} -> {len(df)} rows")


def assert_outputs(stage_name: str, root_dir: str, glob_patterns: list[str],
                   expected_target_ids: set[str] | None = None) -> None:
    """Validate the stage output dir; raise an error if no cif/pdb files exist
    for a target.

    Used to detect silent failures where e.g. inference.py swallows errors in
    try/except and returns exit 0.

    Args:
        stage_name: stage name for error messages
        root_dir: root to inspect (e.g., output_bfac/)
        glob_patterns: file search via root_dir/<tid>/<glob_pattern> (multiple OK)
        expected_target_ids: expected set of target_ids (None => all targets in root_dir)
    """
    if not os.path.isdir(root_dir):
        sys.exit(f"\nERROR ({stage_name}): output dir not found: {root_dir}")

    found = {}
    for tid_dir in sorted(os.listdir(root_dir)):
        full = os.path.join(root_dir, tid_dir)
        if not os.path.isdir(full):
            continue
        # Dirs like ERR/ are not targets
        if tid_dir == "ERR":
            continue
        n_files = 0
        for pat in glob_patterns:
            n_files += len(glob.glob(os.path.join(full, pat)))
        found[tid_dir] = n_files

    if expected_target_ids is not None:
        missing = expected_target_ids - set(found.keys())
        zero = {t for t, n in found.items() if n == 0 and t in expected_target_ids}
        if missing or zero:
            print(f"\nERROR ({stage_name}): expected outputs missing", file=sys.stderr)
            if missing:
                print(f"  missing target dirs: {sorted(missing)}", file=sys.stderr)
            if zero:
                print(f"  empty target dirs (no matching files): {sorted(zero)}",
                      file=sys.stderr)
            print(f"  root_dir={root_dir}  patterns={glob_patterns}", file=sys.stderr)
            sys.exit(1)
    else:
        if not found or all(n == 0 for n in found.values()):
            print(f"\nERROR ({stage_name}): no targets produced output", file=sys.stderr)
            print(f"  root_dir={root_dir}  patterns={glob_patterns}", file=sys.stderr)
            sys.exit(1)
        empty = [t for t, n in found.items() if n == 0]
        if empty:
            print(f"\nWARNING ({stage_name}): targets with no output: {empty}")


def expected_target_ids(test_csv: str, target_ids_arg: str | None) -> set[str]:
    """Return the expected target_ids for validation.
    When --target_ids is given, return those; otherwise return all rows in test_csv.
    """
    if target_ids_arg:
        return {t.strip() for t in target_ids_arg.split(",") if t.strip()}
    df = pd.read_csv(test_csv, dtype={"target_id": str})
    return set(df["target_id"].astype(str))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data_path", type=str, default=DEFAULT_DATA_PATH,
                    help=f"DATA_PATH (= dir expected to contain test_sequences.csv + "
                         f"MSA/<tid>.MSA.fasta, for multi-target, default: {DEFAULT_DATA_PATH}). "
                         f"Mutually exclusive with --test_csv + --msa_path.")
    ap.add_argument("--test_csv", type=str, default=None,
                    help="Direct path to test_sequences.csv (= for single-target use, "
                         "must be paired with --msa_path, mutually exclusive with --data_path). "
                         "Bridged via symlinks under <rnapro_work>/_input_canonical/.")
    ap.add_argument("--msa_path", type=str, default=None,
                    help="Direct path to MSA fasta file (= for single-target use, must be paired with --test_csv).")
    ap.add_argument("--tbm_root", type=str, default=DEFAULT_TBM_ROOT,
                    help=f"output root of tbm_single (default: {DEFAULT_TBM_ROOT})")
    ap.add_argument("--tbm_subdir", type=str, default="clean",
                    help="subdir under tbm_root/<tid>/ (default: clean)")
    ap.add_argument("--rnapro_work", type=str,
                    default=os.path.join(THIS_DIR, "rnapro_work"),
                    help="working dir (default: <build_pred.py dir>/rnapro_work)")
    ap.add_argument("--rnapro_root", type=str, default=DEFAULT_RNAPRO_ROOT,
                    help="vendor/RNAPro path (added to PYTHONPATH)")
    ap.add_argument("--checkpoint_path", type=str, default=DEFAULT_CHECKPOINT_PATH,
                    help="RNAPro ckpt path")
    ap.add_argument("--ribonanza_path", type=str, default=DEFAULT_RIBONANZA_PATH,
                    help="RibonanzaNet2 ckpt dir")
    ap.add_argument("--n_templates_inf", type=int, default=5,
                    help="samples per template (default: 5; 1 seed x 5 templates = 5 cif/seed)")
    ap.add_argument("--seeds", type=str,
                    default="101,102,103,104,105,106,107,108,109,110,"
                            "111,112,113,114,115,116,117,118,119,120",
                    help="seeds (comma-separated, default 20 seeds 101..120). "
                         "1 seed x N_TEMPLATES_INF cif generated -> 20 x 5 = 100 cif/target total")
    ap.add_argument("--target_ids", type=str, default=None,
                    help="comma-separated subset of target_ids (default: all)")
    ap.add_argument("--strict_missing", action="store_true",
                    help="In Stage 4, exit if any test_csv target is missing (default: warn-only). "
                         "RNAPro silently skips some targets due to MAX_LEN=1000 etc., so the "
                         "default is warn and continue with the remaining targets. "
                         "Stages 6/7/8 are always warn-only to avoid cascading failures.")
    args = ap.parse_args()

    # Mutually exclusive check between --test_csv + --msa_path (= direct file) and --data_path (= dir) + bridge
    if (args.test_csv is None) != (args.msa_path is None):
        sys.exit("ERROR: --test_csv and --msa_path must be specified together")
    if args.test_csv and args.msa_path:
        if args.data_path != DEFAULT_DATA_PATH:
            sys.exit("ERROR: --data_path and --test_csv/--msa_path are mutually exclusive")
        os.makedirs(args.rnapro_work, exist_ok=True)
        args.data_path = _build_input_canonical(
            args.test_csv, args.msa_path, args.rnapro_work, args.target_ids,
        )

    # ===== input check =====
    test_csv = os.path.join(args.data_path, "test_sequences.csv")
    msa_dir = os.path.join(args.data_path, "MSA")
    if not os.path.isfile(test_csv):
        sys.exit(f"ERROR: test_sequences.csv not found under DATA_PATH: {test_csv}")
    if not os.path.isdir(msa_dir):
        sys.exit(f"ERROR: MSA dir not found under DATA_PATH: {msa_dir}")
    if not os.path.isdir(args.tbm_root):
        sys.exit(f"ERROR: tbm_root not found: {args.tbm_root} (run tbm_single first)")
    if not os.path.isfile(args.checkpoint_path):
        sys.exit(f"ERROR: RNAPro ckpt not found: {args.checkpoint_path}")
    if not os.path.isdir(args.ribonanza_path):
        sys.exit(f"ERROR: RibonanzaNet2 dir not found: {args.ribonanza_path}")
    if not os.path.isdir(args.rnapro_root):
        sys.exit(f"ERROR: RNAPro repo not found: {args.rnapro_root}")

    # Stage 2 (convert_templates_to_pt_files.py) is run with cwd=rnapro_root, so
    # relative paths would fail to find submission_tbm.csv etc. Resolve all paths
    # to absolute up front.
    os.makedirs(args.rnapro_work, exist_ok=True)
    work = os.path.abspath(args.rnapro_work)
    args.rnapro_work = work
    args.tbm_root = os.path.abspath(args.tbm_root)
    submission_tbm_csv = os.path.join(work, "submission_tbm.csv")
    templates_pt = os.path.join(work, "templates.pt")
    split_dir = os.path.join(work, "rnapro_split")
    output_dir = os.path.join(work, "output")
    output_fixed_dir = os.path.join(work, "output_fixed")
    pseudo_plddt_dir = os.path.join(work, "pseudo_plddt")
    output_bfac_dir = os.path.join(work, "output_bfac")

    print("=" * 50)
    print("RNAPro build_pred orchestrator")
    print(f"  DATA_PATH        = {args.data_path}")
    print(f"  TBM_ROOT         = {args.tbm_root} (subdir={args.tbm_subdir})")
    print(f"  RNAPRO_WORK      = {work}")
    print(f"  RNAPRO_ROOT      = {args.rnapro_root}")
    print(f"  CHECKPOINT_PATH  = {args.checkpoint_path}")
    print(f"  RIBONANZA_PATH   = {args.ribonanza_path}")
    print(f"  N_TEMPLATES_INF  = {args.n_templates_inf}")
    print(f"  SEEDS            = {args.seeds}")
    print(f"  TARGET_IDS       = {args.target_ids or '(all)'}")
    print("=" * 50)

    target_ids_arg = ["--target_ids", args.target_ids] if args.target_ids else []

    # ===== Stage 1: extract C1' from tbm_single -> submission_tbm.csv =====
    run_stage(
        "Stage 1: extract_c1prime.py (tbm_single -> submission_tbm.csv)",
        [sys.executable, os.path.join(SRC, "extract_c1prime.py"),
         "--tbm_root", args.tbm_root,
         "--subdir", args.tbm_subdir,
         "--out_csv", submission_tbm_csv,
         "--n_models", str(args.n_templates_inf),
         *target_ids_arg],
    )

    # ===== Stage 2: templates.pt conversion (submission_tbm.csv -> templates.pt) =====
    run_stage(
        "Stage 2: convert_templates_to_pt_files.py (submission_tbm.csv -> templates.pt)",
        [sys.executable,
         os.path.join(args.rnapro_root, "preprocess", "convert_templates_to_pt_files.py"),
         "--input_csv", submission_tbm_csv,
         "--output_name", templates_pt,
         "--max_n", str(args.n_templates_inf + 1)],
        cwd=args.rnapro_root,
    )

    # ===== Stage 3: 02_split_test_csv.py (DATA_PATH/test_sequences.csv -> gpu*_sequences.csv) =====
    run_stage(
        "Stage 3: 02_split_test_csv.py (split test_sequences.csv across GPUs)",
        [sys.executable, os.path.join(SRC, "02_split_test_csv.py")],
        extra_env={
            "DATA_PATH": args.data_path,
            "SPLIT_DIR": split_dir,
            "MAX_LEN": "1000",
        },
    )

    # ===== Stage 3.5: post-filter gpu*_sequences.csv if --target_ids =====
    if args.target_ids:
        keep = [t.strip() for t in args.target_ids.split(",") if t.strip()]
        print(f"\n==> Stage 3.5: post-filter gpu*_sequences.csv ({len(keep)} target(s))")
        post_filter_gpu_csv(split_dir, keep)

    # ===== Stage 4: rnapro_inference_parallel.sh (RNAPro inference body) =====
    run_stage(
        "Stage 4: rnapro_inference_parallel.sh (RNAPro inference)",
        ["bash", os.path.join(args.rnapro_root, "rnapro_inference_parallel.sh")],
        extra_env={
            "PYTHONPATH": f"{args.rnapro_root}:{os.environ.get('PYTHONPATH', '')}",
            "SPLIT_DIR": split_dir,
            "DUMP_DIR": output_dir,
            "CHECKPOINT_PATH": args.checkpoint_path,
            "TEMPLATE_DATA": templates_pt,
            "RNA_MSA_DIR": msa_dir,
            "RIBONANZA_PATH": args.ribonanza_path,
            "N_TEMPLATES_INF": str(args.n_templates_inf),
            "SEEDS": args.seeds,
        },
        cwd=args.rnapro_root,
    )
    # silent-fail detection: rnapro_inference_parallel.sh is known (verified in test runs)
    # to swallow FileNotFoundError etc. inside inference.py via try/except and return exit 0.
    # Check that each target produced cif files, and stop if empty.
    # Default is warn-only (RNAPro is expected to skip targets due to MAX_LEN etc.);
    # only --strict_missing exits when targets in test_csv are missing.
    expected_tids = expected_target_ids(test_csv, args.target_ids)
    assert_outputs(
        "Stage 4 (RNAPro inference)",
        output_dir,
        ["seed_*/predictions/*_sample_*.cif"],
        expected_target_ids=expected_tids if args.strict_missing else None,
    )

    # ===== Stage 5: fix_o2prime.py (O2' coordinate repair) =====
    run_stage(
        "Stage 5: fix_o2prime.py (O2' coordinate repair)",
        [sys.executable, os.path.join(SRC, "fix_o2prime.py"),
         "--rnapro_out", output_dir,
         "--fixed_out", output_fixed_dir],
    )

    # ===== Stage 6a: compute_pseudo_plddt.py =====
    run_stage(
        "Stage 6a: compute_pseudo_plddt.py (RMSF -> pseudo-pLDDT)",
        [sys.executable, os.path.join(SRC, "compute_pseudo_plddt.py"),
         "--rnapro_out", output_dir,
         "--out_dir", pseudo_plddt_dir,
         "--sigma0", "10.0"],
    )

    # ===== Stage 6b: inject_bfactor_pseudoplddt.py =====
    run_stage(
        "Stage 6b: inject_bfactor_pseudoplddt.py (B-factor <- pseudo-pLDDT)",
        [sys.executable, os.path.join(SRC, "inject_bfactor_pseudoplddt.py"),
         "--fixed_dir", output_fixed_dir,
         "--pseudo_dir", pseudo_plddt_dir,
         "--out_dir", output_bfac_dir,
         "--sigma0", "10.0"],
    )
    # Stage 6 onward is fixed at warn-only to avoid cascading failures (if Stage 4 had
    # missing targets they will obviously also be missing here, which is not a Stage 6 bug).
    assert_outputs(
        "Stage 6 (fix_o2prime + inject_bfactor)",
        output_bfac_dir,
        ["seed_*/predictions/*_sample_*.cif"],
        expected_target_ids=None,
    )

    # ===== Stage 7: clean_with_rpr.sh (cif -> PDB + rpr) =====
    # Propagate DATA_PATH: convert_cif_to_pdb_rnapro.py (called inside clean_with_rpr.sh)
    # reads --test_csv $DATA_PATH/test_sequences.csv, so pass DATA_PATH override.
    run_stage(
        "Stage 7: clean_with_rpr.sh (cif -> PDB + RNA-Puzzles rpr)",
        ["bash", os.path.join(THIS_DIR, "clean_with_rpr.sh"), work],
        extra_env={"DATA_PATH": args.data_path},
    )
    assert_outputs(
        "Stage 7 (clean_with_rpr)",
        os.path.join(work, "clean"),
        ["clean/model_*.pdb"],
        expected_target_ids=None,
    )

    # ===== Stage 7.5: kmedoid_select (multi-seed ~100 cif -> top-K by structural cluster) =====
    # For ~100 PDBs generated from multi-seed x multi-template, run k-medoid clustering (k=5)
    # on pairwise C1' RMSD over aligned_samples and select medoids of the top-K=5 largest
    # clusters. Replaces the old "sigma alone" sort in filter_warp_and_rank (= avoids
    # dominant fold collapse, ensures principled fold-mode diversity). Output dir name
    # clean_top5 is kept for downstream compatibility.
    kmedoid_cli = os.path.join(THIS_DIR, "..", "format_utils", "kmedoid_select.py")
    run_stage(
        "Stage 7.5: kmedoid_select.py (multi-seed -> top-5 medoid by pairwise C1' RMSD)",
        [sys.executable, kmedoid_cli,
         "--pseudo_plddt_dir", pseudo_plddt_dir,
         "--src_dir", os.path.join(work, "clean"),
         "--out_dir", os.path.join(work, "clean_top5"),
         "--k", "5",
         "--verbose"],
    )
    assert_outputs(
        "Stage 7.5 (kmedoid_select)",
        os.path.join(work, "clean_top5"),
        ["clean/model_*.pdb"],
        expected_target_ids=None,
    )

    # ===== Stage 8: run_add_casp_header.sh (CASP TS header + chain '0') =====
    # multi-seed: switch input to clean_top5/<tid>/clean/model_<1..5>.pdb
    run_stage(
        "Stage 8: run_add_casp_header.sh (CASP TS header + chain '0')",
        ["bash", os.path.join(THIS_DIR, "run_add_casp_header.sh"), work],
        extra_env={"CLEAN_DIR_NAME": "clean_top5"},
    )
    assert_outputs(
        "Stage 8 (run_add_casp_header)",
        os.path.join(work, "casp_submission"),
        ["model_*.pdb"],
        expected_target_ids=None,
    )

    # ===== Stage 9: run_format_check.sh (format_check verify) =====
    # Forward TEST_CSV so the inner format_check.py uses the caller-supplied csv
    # (which contains CASP17 target rows) rather than its kaggle default.
    run_stage(
        "Stage 9: run_format_check.sh (RNA-Puzzles format_check verify)",
        ["bash", os.path.join(THIS_DIR, "run_format_check.sh"), work],
        extra_env={"TEST_CSV": test_csv},
    )

    print()
    print("=" * 50)
    print("RNAPro build_pred: completed")
    print(f"  cif inference: {output_bfac_dir}/<tid>/seed_42/predictions/<tid>_sample_K.cif")
    print(f"  CASP PDB:     {work}/casp_submission/<tid>/model_K.pdb")
    print(f"  format_check: {work}/casp_submission/<tid>/format_check.json")
    print("=" * 50)


if __name__ == "__main__":
    main()
