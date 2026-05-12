#!/usr/bin/env python3
"""High-level orchestrator (Stage 1-9) for the RNAPro_assembly predictor.

R-multimer (multiple RNA chains) only. R-monomer is in scripts/RNAPro/, M-target uses a separate predictor.
Uses the RNAPro_assembly fork (= aypyaypy/rnapro-assembly, entity-resolved inference variant).

Inputs:
- Under DATA_PATH (default /kaggle/input/stanford-rna-3d-folding-2/):
    test_sequences.csv  (target list + all_sequences/stoichiometry)
    MSA/                (per-target MSA fasta)
- scripts/tbm_multimer/out/<tid>/<subdir>/model_{1..5}.pdb (multi-chain RNA, subdir=clean default)

Stages:
    1. extract_c1prime_multi.py  tbm_multimer PDB -> submission_tbm.csv (per-chain concat)
    2. convert_templates_to_pt_files.py  submission_tbm.csv -> templates.pt
    3. 02_split_test_csv.py      DATA_PATH/test_sequences.csv -> gpu*_sequences.csv
    3.5 post-filter              when --target_ids is specified, subset gpu*_sequences.csv
    4. rnapro_inference_parallel.sh (ENTITY_RESOLVED=1)  RNAPro_assembly inference
    5. fix_o2prime.py            O2' coordinate repair (RNAPro ckpt bug workaround)
    5.5 fix_glycosidic.py        N-fix: glycosidic bond + base atom repair (assembly-specific)
    6. compute_pseudo_plddt.py + inject_bfactor_pseudoplddt.py  pseudo-pLDDT
                                  computation + B-factor injection -> output_bfac/
    7. clean_with_rpr.sh         cif -> PDB (multi-chain, HETATM drop) + rpr
    8. run_add_casp_header.sh    CASP TS header + chain remap (alphabetic -> numeric)
    9. run_format_check.sh       verify with format_check.py

Outputs:
    rnapro_assembly_work/
    +-- submission_tbm.csv     (Stage 1)
    +-- templates.pt           (Stage 2)
    +-- rnapro_split/          (Stage 3)
    +-- output/                (Stage 4 raw cif)
    +-- output_fixed/          (Stage 5 O2'-repaired cif)
    +-- output_fixed_glyco/    (Stage 5.5 glycosidic-bond-repaired cif)
    +-- pseudo_plddt/          (Stage 6 intermediate: rmsf_per_atom.npy)
    +-- output_bfac/           (Stage 6 B-factor-injected cif)
    +-- clean/<tid>/clean/model_{1..5}.pdb        (Stage 7, alphabetic chain ID)
    +-- casp_submission/<tid>/model_{1..5}.pdb    (Stage 8, numeric chain ID + format_check.json)

Usage:
    python build_pred.py
    python build_pred.py --target_ids 9G4P
    python build_pred.py --target_ids 9G4P,9G4Q,9I9W,9JGM,9WHV
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import shlex
import subprocess
import sys
import time

import pandas as pd

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(THIS_DIR, "src")
SCRIPTS_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))      # 01/scripts/
REPO_ROOT = os.path.abspath(os.path.join(SCRIPTS_DIR, ".."))     # 01/

DEFAULT_DATA_PATH = "/kaggle/input/stanford-rna-3d-folding-2/"
DEFAULT_TBM_ROOT = os.path.join(SCRIPTS_DIR, "tbm_multimer", "out")
DEFAULT_RNAPRO_ROOT = os.path.join(REPO_ROOT, "vendor", "RNAPro_assembly")
# RNAPro_assembly fork shares the same ckpt (same file as vanilla RNAPro)
DEFAULT_CHECKPOINT_PATH = os.path.join(REPO_ROOT, "checkpoint", "RNAPro",
                                        "rnapro-private-best-500m.ckpt")
DEFAULT_RIBONANZA_PATH = os.path.join(REPO_ROOT, "vendor", "ribonanzanet2")


def _build_input_canonical(test_csv: str, msa_path: str, work_dir: str,
                             target_ids: str | None) -> str:
    """Bridge --test_csv + --msa_path (= file paths) into a <work_dir>/_input_canonical/ dir
    structure (= test_sequences.csv + MSA/<tid>.MSA.fasta) via symlinks.
    Satisfies the dir-based expectation without modifying internal stages. Single-target only.
    Returns: canonical data_path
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
            f"For multi-target, use --data_path <DIR>"
        )
    tid = rows[0]["target_id"]
    canonical = os.path.join(os.path.abspath(work_dir), "_input_canonical")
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
    """Validate stage output dir. Same logic as RNAPro/build_pred.py (warn-only by default)."""
    if not os.path.isdir(root_dir):
        sys.exit(f"\nERROR ({stage_name}): output dir not found: {root_dir}")

    found = {}
    for tid_dir in sorted(os.listdir(root_dir)):
        full = os.path.join(root_dir, tid_dir)
        if not os.path.isdir(full):
            continue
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


def expected_target_ids_from_split(split_dir: str) -> set[str]:
    """Collect and return all target_ids from the Stage 3 outputs (gpu*_sequences.csv)."""
    tids: set[str] = set()
    for f in sorted(glob.glob(os.path.join(split_dir, "gpu*_sequences.csv"))):
        df = pd.read_csv(f, dtype={"target_id": str})
        tids.update(df["target_id"].astype(str))
    return tids


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data_path", type=str, default=DEFAULT_DATA_PATH,
                    help=f"DATA_PATH (= dir containing test_sequences.csv + MSA/<tid>.MSA.fasta, "
                         f"for multi-target, default: {DEFAULT_DATA_PATH}). "
                         f"Mutually exclusive with --test_csv + --msa_path.")
    ap.add_argument("--test_csv", type=str, default=None,
                    help="Direct test_sequences.csv path (= for single-target, "
                         "must be paired with --msa_path, mutually exclusive with --data_path).")
    ap.add_argument("--msa_path", type=str, default=None,
                    help="Direct MSA fasta file path (= for single-target, must be paired with --test_csv).")
    ap.add_argument("--tbm_root", type=str, default=DEFAULT_TBM_ROOT,
                    help=f"tbm_multimer/out path (default: {DEFAULT_TBM_ROOT})")
    ap.add_argument("--tbm_subdir", type=str, default="clean",
                    help="subdir under tbm_root/<tid>/ (default: clean)")
    ap.add_argument("--rnapro_assembly_work", type=str,
                    default=os.path.join(THIS_DIR, "rnapro_assembly_work"),
                    help="work dir (default: <build_pred.py dir>/rnapro_assembly_work)")
    ap.add_argument("--rnapro_root", type=str, default=DEFAULT_RNAPRO_ROOT,
                    help="vendor/RNAPro_assembly path (added to PYTHONPATH)")
    ap.add_argument("--checkpoint_path", type=str, default=DEFAULT_CHECKPOINT_PATH,
                    help="RNAPro ckpt path (shared with vanilla RNAPro)")
    ap.add_argument("--ribonanza_path", type=str, default=DEFAULT_RIBONANZA_PATH,
                    help="RibonanzaNet2 ckpt dir")
    ap.add_argument("--n_templates_inf", type=int, default=5,
                    help="number of samples per template (default: 5, 1 seed x 5 templates -> 5 cif/seed)")
    ap.add_argument("--seeds", type=str,
                    default="101,102,103,104,105,106,107,108,109,110,"
                            "111,112,113,114,115,116,117,118,119,120",
                    help="seeds (comma-separated, default 20 seeds 101..120). "
                         "1 seed x N_TEMPLATES_INF cif -> total 20 x 5 = 100 cif/target")
    ap.add_argument("--target_ids", type=str, default=None,
                    help="comma-separated subset (default: all R-multimer in tbm_root)")
    ap.add_argument("--strict_missing", action="store_true",
                    help="exit when missing detected at Stage 4 (default: warn-only)")
    args = ap.parse_args()

    # Mutual exclusivity check + bridge for --test_csv + --msa_path (= file paths) vs --data_path (= dir)
    if (args.test_csv is None) != (args.msa_path is None):
        sys.exit("ERROR: --test_csv and --msa_path must be specified together")
    if args.test_csv and args.msa_path:
        if args.data_path != DEFAULT_DATA_PATH:
            sys.exit("ERROR: --data_path and --test_csv/--msa_path are mutually exclusive")
        os.makedirs(args.rnapro_assembly_work, exist_ok=True)
        args.data_path = _build_input_canonical(
            args.test_csv, args.msa_path, args.rnapro_assembly_work, args.target_ids,
        )

    # ===== input check =====
    test_csv = os.path.join(args.data_path, "test_sequences.csv")
    msa_dir = os.path.join(args.data_path, "MSA")
    if not os.path.isfile(test_csv):
        sys.exit(f"ERROR: test_sequences.csv not found: {test_csv}")
    if not os.path.isdir(msa_dir):
        sys.exit(f"ERROR: MSA dir not found: {msa_dir}")
    if not os.path.isdir(args.tbm_root):
        sys.exit(f"ERROR: tbm_root not found: {args.tbm_root}")
    if not os.path.isfile(args.checkpoint_path):
        sys.exit(f"ERROR: ckpt not found: {args.checkpoint_path}")
    if not os.path.isdir(args.ribonanza_path):
        sys.exit(f"ERROR: RibonanzaNet2 not found: {args.ribonanza_path}")
    if not os.path.isdir(args.rnapro_root):
        sys.exit(f"ERROR: RNAPro_assembly not found: {args.rnapro_root}")
    parallel_sh = os.path.join(args.rnapro_root, "rnapro_inference_parallel.sh")
    if not os.path.isfile(parallel_sh):
        sys.exit(f"ERROR: rnapro_inference_parallel.sh not found: {parallel_sh}")

    # Stage 2 (convert_templates_to_pt_files.py) changes cwd to rnapro_root,
    # so relative paths would lose track of submission_tbm.csv. Convert to abspath at startup.
    os.makedirs(args.rnapro_assembly_work, exist_ok=True)
    work = os.path.abspath(args.rnapro_assembly_work)
    args.rnapro_assembly_work = work
    args.tbm_root = os.path.abspath(args.tbm_root)
    submission_tbm_csv = os.path.join(work, "submission_tbm.csv")
    templates_pt = os.path.join(work, "templates.pt")
    split_dir = os.path.join(work, "rnapro_split")
    output_dir = os.path.join(work, "output")
    output_fixed_dir = os.path.join(work, "output_fixed")
    output_fixed_glyco_dir = os.path.join(work, "output_fixed_glyco")
    pseudo_plddt_dir = os.path.join(work, "pseudo_plddt")
    output_bfac_dir = os.path.join(work, "output_bfac")

    print("=" * 50)
    print("RNAPro_assembly build_pred orchestrator (Stage 1-9)")
    print(f"  DATA_PATH        = {args.data_path}")
    print(f"  TBM_ROOT         = {args.tbm_root} (subdir={args.tbm_subdir})")
    print(f"  RNAPRO_ASM_WORK  = {work}")
    print(f"  RNAPRO_ROOT      = {args.rnapro_root}")
    print(f"  CHECKPOINT_PATH  = {args.checkpoint_path}")
    print(f"  RIBONANZA_PATH   = {args.ribonanza_path}")
    print(f"  N_TEMPLATES_INF  = {args.n_templates_inf}")
    print(f"  TARGET_IDS       = {args.target_ids or '(all)'}")
    print("=" * 50)

    target_ids_arg = ["--target_ids", args.target_ids] if args.target_ids else []

    # ===== Stage 1: extract_c1prime_multi.py =====
    run_stage(
        "Stage 1: extract_c1prime_multi.py (tbm_multimer multi-chain -> submission_tbm.csv)",
        [sys.executable, os.path.join(SRC, "extract_c1prime_multi.py"),
         "--tbm_root", args.tbm_root,
         "--subdir", args.tbm_subdir,
         "--data_path", args.data_path,
         "--out_csv", submission_tbm_csv,
         "--n_models", str(args.n_templates_inf),
         *(["--strict_missing"] if args.strict_missing else []),
         *target_ids_arg],
    )

    # ===== Stage 2: templates.pt conversion =====
    # convert_templates_to_pt_files.py depends only on numpy/pandas/torch/tqdm (no rnapro module needed).
    # Calling vanilla RNAPro's identical script directly removes the need for preprocess/ symlinks on the RNAPro_assembly side.
    vanilla_preprocess = os.path.join(REPO_ROOT, "vendor", "RNAPro", "preprocess",
                                       "convert_templates_to_pt_files.py")
    run_stage(
        "Stage 2: convert_templates_to_pt_files.py (submission_tbm.csv -> templates.pt)",
        [sys.executable, vanilla_preprocess,
         "--input_csv", submission_tbm_csv,
         "--output_name", templates_pt,
         "--max_n", str(args.n_templates_inf + 1)],
    )

    # ===== Stage 3: 02_split_test_csv.py =====
    run_stage(
        "Stage 3: 02_split_test_csv.py (split test_sequences.csv across GPUs)",
        [sys.executable, os.path.join(SRC, "02_split_test_csv.py")],
        extra_env={
            "DATA_PATH": args.data_path,
            "SPLIT_DIR": split_dir,
            "MAX_LEN": "1000",
        },
    )

    # ===== Stage 3.5: post-filter =====
    if args.target_ids:
        keep = [t.strip() for t in args.target_ids.split(",") if t.strip()]
        print(f"\n==> Stage 3.5: post-filter gpu*_sequences.csv ({len(keep)} target(s))")
        post_filter_gpu_csv(split_dir, keep)

    # ===== Stage 4: rnapro_inference_parallel.sh (ENTITY_RESOLVED=1) =====
    run_stage(
        "Stage 4: rnapro_inference_parallel.sh (RNAPro_assembly inference, entity-resolved)",
        ["bash", parallel_sh],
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
            "ENTITY_RESOLVED": "1",
        },
        cwd=args.rnapro_root,
    )
    # silent-fail detection (take expected from post-filtered split)
    expected_tids = expected_target_ids_from_split(split_dir)
    assert_outputs(
        "Stage 4 (RNAPro_assembly inference)",
        output_dir,
        ["seed_*/predictions/*_sample_*.cif", "**/seed_*/predictions/*_sample_*.cif"],
        expected_target_ids=expected_tids if args.strict_missing else None,
    )

    # ===== Stage 5: fix_o2prime.py (O2' coordinate repair) =====
    run_stage(
        "Stage 5: fix_o2prime.py (O2' coordinate repair)",
        [sys.executable, os.path.join(SRC, "fix_o2prime.py"),
         "--rnapro_out", output_dir,
         "--fixed_out", output_fixed_dir],
    )

    # ===== Stage 5.5: fix_glycosidic.py (assembly-specific N-fix) =====
    run_stage(
        "Stage 5.5: fix_glycosidic.py (glycosidic bond + base atom repair)",
        [sys.executable, os.path.join(SRC, "fix_glycosidic.py"),
         "--src", output_fixed_dir,
         "--dst", output_fixed_glyco_dir],
    )

    # ===== Stage 6a: compute_pseudo_plddt.py =====
    # Input is glyco-fixed cif (5 samples share the same atom order, so RMSF can be computed via Kabsch)
    run_stage(
        "Stage 6a: compute_pseudo_plddt.py (RMSF -> pseudo-pLDDT)",
        [sys.executable, os.path.join(SRC, "compute_pseudo_plddt.py"),
         "--rnapro_out", output_fixed_glyco_dir,
         "--out_dir", pseudo_plddt_dir,
         "--sigma0", "10.0"],
    )

    # ===== Stage 6b: inject_bfactor_pseudoplddt.py =====
    run_stage(
        "Stage 6b: inject_bfactor_pseudoplddt.py (B-factor <- pseudo-pLDDT)",
        [sys.executable, os.path.join(SRC, "inject_bfactor_pseudoplddt.py"),
         "--fixed_dir", output_fixed_glyco_dir,
         "--pseudo_dir", pseudo_plddt_dir,
         "--out_dir", output_bfac_dir,
         "--sigma0", "10.0"],
    )
    # From Stage 6 onward, fixed warn-only to avoid cascade propagation (if Stage 4 has missing,
    # then naturally missing here too -- not a Stage 6 bug)
    assert_outputs(
        "Stage 6 (fix_o2prime + fix_glycosidic + inject_bfactor)",
        output_bfac_dir,
        ["seed_*/predictions/*_sample_*.cif"],
        expected_target_ids=None,
    )

    # ===== Stage 7: clean_with_rpr.sh (cif -> multi-chain PDB + rpr, HETATM drop) =====
    run_stage(
        "Stage 7: clean_with_rpr.sh (cif -> multi-chain PDB + RNA-Puzzles rpr)",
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
    # Replaces the old filter_warp_and_rank's sigma-alone sort (= ensures fold mode diversity for R-multimer too).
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

    # ===== Stage 8: run_add_casp_header.sh (CASP TS header + chain remap A->0,B->1,...) =====
    # multi-seed: input clean_top5/<tid>/clean/model_<1..5>.pdb
    run_stage(
        "Stage 8: run_add_casp_header.sh (CASP TS header + alphabetic->numeric chain remap)",
        ["bash", os.path.join(THIS_DIR, "run_add_casp_header.sh"), work],
        extra_env={"CLEAN_DIR_NAME": "clean_top5"},
    )
    assert_outputs(
        "Stage 8 (run_add_casp_header)",
        os.path.join(work, "casp_submission"),
        ["model_*.pdb"],
        expected_target_ids=None,
    )

    # ===== Stage 9: run_format_check.sh =====
    run_stage(
        "Stage 9: run_format_check.sh (RNA-Puzzles format_check verify)",
        ["bash", os.path.join(THIS_DIR, "run_format_check.sh"), work],
        extra_env={"DATA_PATH": args.data_path},
    )

    print()
    print("=" * 50)
    print("RNAPro_assembly build_pred: completed")
    print(f"  cif inference: {output_bfac_dir}/<tid>/seed_42/predictions/<tid>_sample_K_new.cif")
    print(f"  CASP PDB:     {work}/casp_submission/<tid>/model_K.pdb")
    print(f"  format_check: {work}/casp_submission/<tid>/format_check.json")
    print("=" * 50)


if __name__ == "__main__":
    main()
