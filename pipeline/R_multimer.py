# %%
import numpy as np;import pandas as pd
import os, sys
import glob
from pathlib import Path
import argparse

parser = argparse.ArgumentParser(description='R monomer pipeline')
parser.add_argument('--target_id', "-ti", type=str, default="R2306", help='Target ID')
parser.add_argument('--NUM_SEEDS', "--num_seeds", "-ns", type=int, default=20, help='Number of seeds')
parser.add_argument('--MSA_path', "-mp", type=str, default=None, help='MSA path')
parser.add_argument('--TEST_SEQS_CSV', "-tsc", type=str, default=None, help='Test sequences CSV')
parser.add_argument('--skip_rnapro', action='store_true', default=False, help='Skip RNAPro')
parser.add_argument('--skip_protenix', action='store_true', default=False, help='Skip Protenix')
parser.add_argument('--skip_tbm', action='store_true', default=False,
                    help='Skip TBM_multi stage (= no point when RNAPro is also skipped; '
                         'required for M-target where build_complex.py would exit anyway)')
# Protenix chunk override (= forwarded from run_inference.py, passed through to build_pred.py)
parser.add_argument('--chunk_size', type=int, default=None,
                    help='Protenix infer_setting.chunk_size override')
parser.add_argument('--dynamic_chunk_size', type=str, default=None, choices=[None, 'True', 'False'],
                    help='Protenix infer_setting.dynamic_chunk_size override')
parser.add_argument('--sample_diffusion_chunk_size', type=int, default=None,
                    help='Protenix infer_setting.sample_diffusion_chunk_size override')
args = parser.parse_args()

# Chunk override string passed to build_pred.py (= flags added only when args are specified)
_chunk_flags = []
if args.chunk_size is not None:
    _chunk_flags.append(f"--chunk_size {args.chunk_size}")
if args.dynamic_chunk_size is not None:
    _chunk_flags.append(f"--dynamic_chunk_size {args.dynamic_chunk_size}")
if args.sample_diffusion_chunk_size is not None:
    _chunk_flags.append(f"--sample_diffusion_chunk_size {args.sample_diffusion_chunk_size}")
PROTENIX_CHUNK_ARGS = " ".join(_chunk_flags)


target_id = args.target_id
NUM_SEEDS = args.NUM_SEEDS
TEST_SEQS_CSV = args.TEST_SEQS_CSV
MSA_path = args.MSA_path

seeds = ",".join([str(i) for i in range(101,101+NUM_SEEDS)])
print(f"{seeds = }\n")

REPO_DIR = str(Path(__file__).parent.parent)
# REPO_DIR = str(Path(REPO_DIR).absolute())

OUT_DIR = f"{REPO_DIR}/out/{target_id}"
os.makedirs(OUT_DIR, exist_ok=True)
print(f"target_id={target_id}\nTEST_SEQS_CSV={TEST_SEQS_CSV}\nOUT_DIR={OUT_DIR}")


# %%
# TBM (multimer)

TBM_OUT_DIR = f"{OUT_DIR}/TBM_multi"
os.makedirs(TBM_OUT_DIR, exist_ok=True)

if not args.skip_tbm:
    ### step1: build_complex.py (multi-chain alignment + dimer construction)
    command = f"""python {REPO_DIR}/scripts/tbm_multimer/build_complex.py \
            --only {target_id} \
            --test_seqs_csv {TEST_SEQS_CSV} \
            --out_dir {TBM_OUT_DIR} \
            --exclude_self 'False'"""
    os.system(command)

    ### step2: clean_with_rpr.sh (rna-tools rpr formatting)
    command = f"""bash {REPO_DIR}/scripts/tbm_multimer/clean_with_rpr.sh {TBM_OUT_DIR}"""
    os.system(command)

    ### step3: postprocess.py (inject pseudo-pLDDT into B-factor)
    command = f"""python {REPO_DIR}/scripts/tbm_multimer/postprocess.py \
            --only {target_id} \
            --test_seqs_csv {TEST_SEQS_CSV} \
            --v1_dir {TBM_OUT_DIR} \
            --out_dir {TBM_OUT_DIR}"""
    os.system(command)

    ### step4: run_add_casp_header.sh (CASP TS header + chain numeric remap)
    command = f"""bash {REPO_DIR}/scripts/tbm_multimer/run_add_casp_header.sh {TBM_OUT_DIR}"""
    os.system(command)

    ### step5: format_check.py
    command = f"""python {REPO_DIR}/scripts/format_utils/format_check.py \
            --target {target_id} \
            --src_dir {TBM_OUT_DIR}/{target_id}/casp_submission \
            --out_dir {TBM_OUT_DIR}/{target_id} \
            --test_csv {TEST_SEQS_CSV}"""
    os.system(command)
else:
    print("[R_multimer] skip_tbm=True -> TBM_multi stage skipped (= M-target or RNAPro skipped)")

### TBM quality check (= verify not all wiped out by INSUFFICIENT_ANCHORS / FALLBACK_*)
# Valid if at least one non-FALLBACK_* exists in the template column of build_stats.csv.
# Gracefully handle the missing-csv case (= TBM was skipped, or build_complex.py exited
# early because the target is not classified as RNA-only multimer, e.g. M-target).
build_stats_csv = f"{TBM_OUT_DIR}/build_stats.csv"
if os.path.exists(build_stats_csv):
    build_stats = pd.read_csv(build_stats_csv)
    valid_models = build_stats[~build_stats["template"].astype(str).str.startswith("FALLBACK")]
    print(f"\n[TBM check] {len(valid_models)}/{len(build_stats)} model(s) with valid template")
    TBM_OK = len(valid_models) > 0
    print(f"TBM_OK = {TBM_OK}")
    print(f"  templates: {build_stats['template'].tolist()}")
else:
    print(f"\n[TBM check] {build_stats_csv} not found (= TBM skipped or M-target) -> TBM_OK=False")
    TBM_OK = False

# %%
# RNAPro_assembly (entity-resolved inference for R-multimer, = the RNAPro counterpart in the R-monomer notebook)
n_tbm_pdbs = len(glob.glob(f"{OUT_DIR}/TBM_multi/{target_id}/clean/model_*.pdb"))
print(f"TBM_multi PDBs found: {n_tbm_pdbs}")

if n_tbm_pdbs > 0 and not args.skip_rnapro:
    RNAPRO_OUT_DIR = f"{OUT_DIR}/RNAPro_assembly"
    os.makedirs(RNAPRO_OUT_DIR, exist_ok=True)

    # # Note: even if TBM is wiped out (= all FALLBACK), RNAPro_assembly still runs from MSA + sequence.
    # # extract_c1prime_multi in Stage 1 of build_pred.py fills with (0,0,0),
    # # so pass at least 1 for n_templates_inf (= inference still runs even with 1 fake template).
    # if n_tbm_pdbs == 0:
    #     print("! TBM_multi produced 0 PDBs; RNAPro_assembly will run with (0,0,0) template prior")
    #     n_tbm_pdbs = 1

    ### step1: RNAPro_assembly build_pred.py (Stages 1-9; Stage 9 always fails on default test_csv)
    command = f"""python {REPO_DIR}/scripts/RNAPro_assembly/build_pred.py \
            --target_ids {target_id} \
            --test_csv {TEST_SEQS_CSV} \
            --msa_path {MSA_path} \
            --rnapro_assembly_work {RNAPRO_OUT_DIR} \
            --tbm_root {OUT_DIR}/TBM_multi \
            --tbm_subdir clean \
            --n_templates_inf {n_tbm_pdbs} \
            --seeds {seeds}"""
    ret = os.system(command)
    # Stage 9 (format_check) always fails on default test_csv; verify directly in step2

    ### step2: format_check (same idiom as R-monomer notebook)
    command = f"""python {REPO_DIR}/scripts/format_utils/format_check.py \
            --target {target_id} \
            --src_dir {RNAPRO_OUT_DIR}/casp_submission/{target_id} \
            --out_dir {RNAPRO_OUT_DIR}/casp_submission/{target_id} \
            --test_csv {TEST_SEQS_CSV}"""
    os.system(command)
elif not args.skip_rnapro:
    print("TBM produced 0 PDBs — cannot run RNAPro_assembly")
elif args.skip_rnapro:
    print("RNAPro_assembly skipped")

# %%
# Protenix (--skip_bpp because R-multimer; plain branch only)

PROTENIX_OUT_DIR = f"{OUT_DIR}/Protenix"
os.makedirs(PROTENIX_OUT_DIR, exist_ok=True)

### step1: Protenix build_pred.py (= run only the plain branch via --skip_bpp)
# R-multimer (stoichiometry "A:2") is auto-routed to the plain branch by the
# eligibility filter in prepare_bpp, but skip explicitly for efficiency
# chunk override: append PROTENIX_CHUNK_ARGS forwarded from run_inference.py at the end
# (= the old hardcoded "--chunk_size 64 --dynamic_chunk_size False --sample_diffusion_chunk_size 1"
#    is now replaced by the dynamic-decision flow in run_inference.py's build_chunk_args())
command = f"""python {REPO_DIR}/scripts/Protenix/build_pred.py \
        --target_ids {target_id} \
        --test_csv {TEST_SEQS_CSV} \
        --msa_path {MSA_path} \
        --protenix_work {PROTENIX_OUT_DIR} \
        --seeds {seeds} \
        --skip_bpp \
        {PROTENIX_CHUNK_ARGS}"""
print(command)
ret = os.system(command)

# %%
def detect_protenix_pipeline(protenix_work_dir: str, target_id: str) -> str:
    """Detect which Protenix pipeline was used based on which output.{bpp,plain}/ contains cif files."""
    bpp_cifs   = glob.glob(f"{protenix_work_dir}/output.bpp/{target_id}/seed_*/predictions/*.cif")
    plain_cifs = glob.glob(f"{protenix_work_dir}/output.plain/{target_id}/seed_*/predictions/*.cif")
    if bpp_cifs and not plain_cifs:
        return "bpp"
    if plain_cifs and not bpp_cifs:
        return "plain"
    raise ValueError(
        f"Cannot determine Protenix pipeline for {target_id} "
        f"(bpp={len(bpp_cifs)}, plain={len(plain_cifs)})"
    )

pipeline = detect_protenix_pipeline(PROTENIX_OUT_DIR, target_id)
print(f"{pipeline = }\n")  # should always be "plain" since this is R-multimer


### step2: clean_with_rpr.sh
command = f"""PIPELINES={pipeline} bash {REPO_DIR}/scripts/Protenix/clean_with_rpr.sh {PROTENIX_OUT_DIR}"""
print(command)
ret = os.system(command)

### step3: filter_topk.sh
command = f"""PIPELINES={pipeline} bash {REPO_DIR}/scripts/Protenix/filter_topk.sh {PROTENIX_OUT_DIR}"""
print(command)
ret = os.system(command)

### step4: run_add_casp_header.sh (= auto chain remap for R-multimer-homo / R-multimer-hetero / M-target)
# When TEST_CSV is passed, canonical_chain_mapping.py derives the auth -> CASP chain ID mapping
# from the order entities appear in the FASTA (= resolves Layer 2).
command = (
    f"PIPELINES={pipeline} TEST_CSV={TEST_SEQS_CSV} "
    f"bash {REPO_DIR}/scripts/Protenix/run_add_casp_header.sh {PROTENIX_OUT_DIR}"
)
print(command)
ret = os.system(command)

### step5: format_check
command = f"""python {REPO_DIR}/scripts/format_utils/format_check.py \
        --target {target_id} \
        --src_dir {PROTENIX_OUT_DIR}/casp_submission.{pipeline}/{target_id} \
        --out_dir {PROTENIX_OUT_DIR}/casp_submission.{pipeline}/{target_id} \
        --test_csv {TEST_SEQS_CSV}"""
print(command)
os.system(command)


