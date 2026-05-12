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
                    help='Skip TBM_single stage (= no point when RNAPro is also skipped, '
                         'since TBM is only used as a RNAPro prior)')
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

# target_id = args.target_id
# NUM_SEEDS = args.NUM_SEEDS

# target_id = "R2314"
# NUM_SEEDS = 1

# TEST_SEQS_CSV = f"/rna/casp17/prediction/R2314/input/test_sequences.csv"
# MSA_path = "/rna/casp17/target_data/organizer_shipment/R2314_input/R2314.MSA.fasta"

target_id = args.target_id
NUM_SEEDS = args.NUM_SEEDS
TEST_SEQS_CSV = args.TEST_SEQS_CSV
MSA_path = args.MSA_path

seeds = ",".join([str(i) for i in range(101,101+NUM_SEEDS)])
print(f"{seeds = }\n")

# %%
REPO_DIR = str(Path(__file__).parent.parent)
# REPO_DIR = str(Path(REPO_DIR).absolute())

OUT_DIR = f"{REPO_DIR}/out/{target_id}"
os.makedirs(OUT_DIR, exist_ok=True)
print(f"target_id={target_id}\nTEST_SEQS_CSV={TEST_SEQS_CSV}\nMSA_path={MSA_path}\nOUT_DIR={OUT_DIR}")


# %%
# TBM

TBM_OUT_DIR = f"{OUT_DIR}/TBM_single"
os.makedirs(TBM_OUT_DIR, exist_ok=True)

if not args.skip_tbm:
    ### step1
    command = f"""python {REPO_DIR}/scripts/tbm_single/build_v1.py \
            --only {target_id} \
            --test_seqs_csv {TEST_SEQS_CSV} \
            --out_dir {TBM_OUT_DIR} \
            --exclude_self 'False'"""
    os.system(command)

    ### step2
    command = f"""python {REPO_DIR}/scripts/tbm_single/clean_with_rpr.py \
            --input_dir {TBM_OUT_DIR}"""
    os.system(command)

    ### step3
    command = f"""python {REPO_DIR}/scripts/tbm_single/postprocess.py \
            --only {target_id} \
            --test_seqs_csv {TEST_SEQS_CSV} \
            --v1_dir {TBM_OUT_DIR} \
            --out_dir {TBM_OUT_DIR}"""
    os.system(command)

    ### step4
    command = f"""bash {REPO_DIR}/scripts/tbm_single/run_add_casp_header.sh {TBM_OUT_DIR}"""
    os.system(command)

    ### step5
    command = f"""python {REPO_DIR}/scripts/format_utils/format_check.py \
            --target {target_id} \
            --src_dir {TBM_OUT_DIR}/{target_id}/casp_submission \
            --out_dir {TBM_OUT_DIR}/{target_id} \
            --test_csv {TEST_SEQS_CSV}"""
    os.system(command)
else:
    print("[R_monomer] skip_tbm=True -> TBM_single stage skipped (= RNAPro skipped, no consumer)")

# %%
# RNAPro

n_tbm_pdbs = len(glob.glob(f"{OUT_DIR}/TBM_single/{target_id}/clean/model_*.pdb"))
if n_tbm_pdbs > 0 and not args.skip_rnapro:
    print(f"TBM PDBs found: {n_tbm_pdbs}")

    RNAPRO_OUT_DIR = f"{OUT_DIR}/RNAPro"
    os.makedirs(RNAPRO_OUT_DIR, exist_ok=True)
    # NUM_SEEDS = 20

    ### step1: RNAPro build_pred.py (Stages 1-9; Stage 9 fails but 1-8 complete)
    # New scheme: specify files directly with --test_csv + --msa_path (= from /05)
    command = f"""python {REPO_DIR}/scripts/RNAPro/build_pred.py \
            --target_ids {target_id} \
            --test_csv {TEST_SEQS_CSV} \
            --msa_path {MSA_path} \
            --rnapro_work {RNAPRO_OUT_DIR} \
            --tbm_root {OUT_DIR}/TBM_single \
            --tbm_subdir clean \
            --n_templates_inf {n_tbm_pdbs} \
            --seeds {seeds}"""
    ret = os.system(command)
    # Tolerate Stage 9 (format_check) failing on the default test_csv (= ret=256 etc.)
    # The casp_submission PDBs from 1-8 are already generated, so step2 re-runs format_check directly

    ### step2: format_check (same idiom as TBM step5)
    command = f"""python {REPO_DIR}/scripts/format_utils/format_check.py \
            --target {target_id} \
            --src_dir {RNAPRO_OUT_DIR}/casp_submission/{target_id} \
            --out_dir {RNAPRO_OUT_DIR}/casp_submission/{target_id} \
            --test_csv {TEST_SEQS_CSV}"""
    os.system(command)
elif not args.skip_rnapro:
    print("TBM produced 0 PDBs — cannot run RNAPro")
elif args.skip_rnapro:
    print("RNAPro skipped")

# %%
OUT_DIR

# %%
# Protenix
PROTENIX_OUT_DIR = f"{OUT_DIR}/Protenix"
os.makedirs(PROTENIX_OUT_DIR, exist_ok=True)

### step1: Protenix build_pred.py (= bpp/plain auto split + all stages)
# New scheme: specify file directly with --msa_path (= from /05)
# chunk override: append PROTENIX_CHUNK_ARGS forwarded from run_inference.py at the end
command = f"""python {REPO_DIR}/scripts/Protenix/build_pred.py \
        --target_ids {target_id} \
        --test_csv {TEST_SEQS_CSV} \
        --msa_path {MSA_path} \
        --protenix_work {PROTENIX_OUT_DIR} \
        --seeds {seeds} \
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
# pipeline = "plain"
print(f"{pipeline = }\n")

# ### step2: clean_with_rpr.sh (= process only the detected pipeline)
command = f"""PIPELINES={pipeline} bash {REPO_DIR}/scripts/Protenix/clean_with_rpr.sh {PROTENIX_OUT_DIR}"""
print(command)
ret = os.system(command)

# %%
bpp_paths = glob.glob(f"{PROTENIX_OUT_DIR}/clean.bpp/{target_id}/clean/*.pdb")
bpp_paths = sorted(bpp_paths, key=lambda x: int(x.split("_")[-1].split(".")[0]))
bpp_paths

plain_paths = glob.glob(f"{PROTENIX_OUT_DIR}/clean.plain/{target_id}/clean/model_*.pdb")
plain_paths = sorted(plain_paths, key=lambda x: int(x.split("_")[-1].split(".")[0]))
plain_paths

paths = bpp_paths + plain_paths
paths

# %%
# /rna/exp/040.casp_ens_v2/04/scripts/format_utils/filter_warp_and_rank.py
sys.path.append(f"{REPO_DIR}/scripts/format_utils")
from filter_warp_and_rank import max_c1c1_distance
max_c1c1_distance(paths[0])

max_c1c1_dist_list = [max_c1c1_distance(p) for p in paths]
max_c1c1_dist_list

# # %%
# from pairwise_tm_usalign import pairwise_tm_matrix
# mat = pairwise_tm_matrix(paths)

# # %%
# df_mat = pd.DataFrame(mat[0])
# df_mat

# %%
### step3: filter_topk.sh
command = f"""PIPELINES={pipeline} bash {REPO_DIR}/scripts/Protenix/filter_topk.sh {PROTENIX_OUT_DIR}"""
print(command)
ret = os.system(command)

### step4: run_add_casp_header.sh
command = f"""PIPELINES={pipeline} bash {REPO_DIR}/scripts/Protenix/run_add_casp_header.sh {PROTENIX_OUT_DIR}"""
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

# %%
# step5.5: append LG block (= run only on ligand-containing targets, e.g. R2314)
import csv, json

df_test = pd.read_csv(TEST_SEQS_CSV)
_ligand = df_test["ligand_SMILES"].values[0]
HAS_LIGAND = bool(_ligand and str(_ligand) != "nan" and str(_ligand).strip() != "")
print(f"HAS_LIGAND = {HAS_LIGAND}")

if HAS_LIGAND:
    # Reference src_cif_path directly from SLOT_LOG.json (= robust)
    slot_log_path = f"{PROTENIX_OUT_DIR}/clean_top5.{pipeline}/{target_id}/SLOT_LOG.json"
    slot_log = json.load(open(slot_log_path))

    # ligand info (= assume single ligand)
    with open(TEST_SEQS_CSV) as f:
        row = next(iter(csv.DictReader(f)))
    ligand_smiles = row["ligand_SMILES"].split(";")[0].strip()
    ligand_name = row["ligand_ids"].split(";")[0].strip()
    print(f"  ligand: {ligand_name}, SMILES={ligand_smiles}")

    ts_dir = f"{PROTENIX_OUT_DIR}/casp_submission.{pipeline}/{target_id}"
    lg_dir = f"{PROTENIX_OUT_DIR}/casp_submission.lg.{pipeline}/{target_id}"
    os.makedirs(lg_dir, exist_ok=True)

    for entry in slot_log["selected"]:
        new_idx = entry["new_model_idx"]
        cif_path = entry["src_cif_path"]
        if not cif_path or not os.path.isfile(cif_path):
            print(f"  ! slot {new_idx}: src_cif_path missing -- skip")
            continue
        ts_pdb = f"{ts_dir}/model_{new_idx}.pdb"
        lg_pdb = f"{lg_dir}/model_{new_idx}.pdb"
        command = (
            f"python {REPO_DIR}/scripts/format_utils/append_lg_block.py "
            f"--ts_pdb {ts_pdb} --cif {cif_path} "
            f"--ligand_smiles '{ligand_smiles}' "
            f"--ligand_id 0 --ligand_name {ligand_name} "
            f"--output_pdb {lg_pdb} "
            f"--extra_method 'Ligand pose prediction ({ligand_name}, pose only)'"
        )
        os.system(command)
    print(f"\nLG submission ready: {lg_dir}")
else:
    print("HAS_LIGAND=False -- LG submission skipped (= TS only target)")


# # %%
# import py3Dmol, re

# lg_path = f"{PROTENIX_OUT_DIR}/casp_submission.lg.plain/{target_id}/model_2.pdb"
# with open(lg_path) as f:
#     text = f.read()

# # Extract RNA part (= up to just before the LIGAND record)
# rna_text = text.split("\nLIGAND ")[0] + "\nEND\n"

# # Extract MDL block (= from "<ligand_name>\n     RDKit ..." up to "M  END")
# m = re.search(r"\nLIGAND \d+ \S+\n(.+?M  END)", text, re.DOTALL)
# mdl_text = m.group(1) if m else ""

# view = py3Dmol.view(width=900, height=700)
# view.addModel(rna_text, "pdb")
# view.addModel(mdl_text, "mol")  # MDL block (= V2000 sdf compatible)
# view.setStyle({"model": 0}, {"cartoon": {"color": "spectrum"}})
# view.setStyle({"model": 1}, {"stick": {"colorscheme": "yellowCarbon"},
#                             "sphere": {"scale": 0.25}})
# view.zoomTo()
# view.show()


