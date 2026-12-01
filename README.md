# CASP17 RNA Ensemble Pipeline

A 2-way ensemble inference pipeline for the CASP17 RNA category, submitting
up to 5 models per target in CASP TS format.

Registered server name: **`KAGGLE2_AYPY_HHMI`**

## Overview

`pipeline/run_inference.py` classifies each target into one of four categories
(auto-derived from the `all_sequences` FASTA in `test_sequences.csv`, not from
`stoichiometry` which only reports RNA chains and misses partners), then
routes inference to two pipelines whose outputs fill the 5 submission slots.

### Target categories

- **R-monomer**: a single RNA chain, no protein/DNA partner.
- **R-multimer-homo**: multiple copies of a single RNA sequence (homo-dimer,
  homo-trimer, …).
- **R-multimer-hetero**: multiple RNA chains of different sequences.
- **M-target**: an RNA chain plus protein and/or DNA partner(s). The dispatcher uses partner presence rather
  than the target-ID prefix so it also picks up M-like rows that arrive
  without the prefix.

Any category may additionally carry a small-molecule ligand. Ligand presence
steers BPP eligibility (Protenix BPP requires a ligand-free RNA monomer) and
forces a RNAPro skip (the RNAPro stack does not model ligands).

### Routing table

| Category               | Protenix (slots 1–3)               | RNAPro (slots 4–5) |
| ---------------------- | ---------------------------------- | ------------------ |
| R-monomer              | BPP top-3 (eligible) / plain top-3 | normal top-2       |
| R-multimer-homo        | plain top-3                        | assembly top-2     |
| R-multimer-hetero      | plain top-3                        | assembly top-2     |
| M-target               | plain top-5                        | skipped            |
| target with ligand     | plain top-5                        | skipped            |
| target > VRAM envelope | plain top-5                        | skipped            |

Fallback: insufficient RNAPro emits → backfilled with Protenix top-4/5.
TBM is computed for RNAPro priors and diagnostic only, never submitted.

Final output: `out/<target_id>/casp_submit/model_{1..5}.pdb` + `slot_mapping.json`

## Prerequisites

- OS: Linux (tested on Ubuntu 22.04)
- Conda / Miniconda (must run `setup.sh` from the `base` env)
- NVIDIA GPU + CUDA 12.6 driver
  - Tested: RTX 4090 (24 GB). Target envs: L4 (24 GB), A100 (80 GB), RTX PRO 6000 (96 GB)
- Disk: ~20 GB (vendor ≈ 1.5 GB, checkpoint ≈ 8 GB, conda env ≈ 10 GB)
- Input data mounted at **`/kaggle/input/stanford-rna-3d-folding-2/`**
  (override with `KAGGLE_DATA_DIR`):
  - `test_sequences.csv` — CASP target list
  - `MSA/<TID>.MSA.fasta` — precomputed MSAs
  - `PDB_RNA/` — template pool for TBM
  - `train_sequences.csv` / `validation_sequences.csv` / `validation_labels.csv`
    — TBM template-pool construction
- Kaggle CLI + `~/.kaggle/kaggle.json` (`chmod 600`)
- Dataset access:
  - `theoviel/rnapro-src`
  - `jaejohn/rnapro-ccd-cache`
  - `shujun717/ribonanzanet2`
  - `aypyaypy/{protenix-v1-common, protenix-v1-bpp, protenix-base-v1-ckpt,
    rna3dii-028-23-ema4959, rnapro-assembly, eternafold}`

## Setup

```bash
cd /path/to/repo
bash setup.sh    # ~15 min on first run, idempotent
```

`setup.sh` runs 2 phases:

**Phase 1 — Vendor + checkpoint download**
- Protenix v1.0.0 (git clone, tag pinned)
- protenix-bpp (kaggle, private)
- rna-tools (git clone, commit `2667bd7e`)
- RNAPro source ckpt + ccd_cache (kaggle)
- RibonanzaNet2 (kaggle models)
- Protenix base + BPP checkpoints (kaggle)
- RNAPro_assembly + auto-apply `PATCHES/` (kaggle)
- EternaFold pre-built binaries (kaggle; auto `chmod +x contrafold`)
- USalign (git clone + `make USalign`)

**Phase 2 — Conda env `casp-aypy`**
- `conda create -n casp-aypy python=3.12 -y`
- `pip install torch==2.7.1 --index-url=...cu126`
- `pip install -r requirements.txt` (Protenix + RNAPro deps + cuequivariance + arnie)
- `conda install -c bioconda hmmer=3.4`
- `pip install -e vendor/RNAPro --no-deps`
- `pip install -e vendor/rna-tools`

Override via env vars:
- `ENV_NAME=my-env bash setup.sh` — alternate env name
- `CUDA_WHEEL=cu124 bash setup.sh` — CUDA 12.4 wheel

## Usage

Single target per invocation:

```bash
conda activate casp-aypy
python pipeline/run_inference.py \
    --target_id R2301 \
    --test_csv /kaggle/input/stanford-rna-3d-folding-2/test_sequences.csv \
    --msa_path /kaggle/input/stanford-rna-3d-folding-2/MSA/R2301.MSA.fasta
```

Output: `out/R2301/casp_submit/model_{1..5}.pdb` + `slot_mapping.json`

For multiple targets, loop server-side:
```bash
for tid in R2301 R2302 R2303; do
    python pipeline/run_inference.py --target_id "$tid" \
        --test_csv "$TEST_CSV" --msa_path "$MSA_DIR/${tid}.MSA.fasta"
done
```

**Note on throughput**: Default `--num_seeds 20` (= 100 cifs per target via
20 seeds × 5 samples) gives broader sampling than the previous delivery.
Throughput on 24 GB: ~3 min (100 nt R-monomer) up to ~30 min (~1100 nt).
To reduce wall time, override with e.g. `--num_seeds 5`.

## Protein MSA (M-targets)

For M-targets (RNA + protein/DNA), `prepare_input.py` fetches each protein
chain's MSA at runtime via the Protenix MMseqs2 service
(`https://protenix-server.com/api/msa`, ByteDance-operated). The endpoint
is overridable through the `MMSEQS_SERVICE_HOST_URL` env var.

Behavior:

- Per-chain wall-clock cap **`--protein_msa_timeout 3600`** (default 1 hour).
  On timeout / network error the script falls back to a query-only dummy
  a3m so inference still completes (the vanilla Protenix MSA path has no
  timeout and retries indefinitely, which is fatal for server operation).
- **`--protein_msa_mode {protenix,colabfold,dummy}`** (default `protenix`).
  Both `protenix` and `colabfold` hit the same endpoint above and differ
  only in query strategy.

## GPU memory tier

`run_inference.py` auto-computes routing based on `--vram_gb` (default 24):

**Protenix chunk override**
- R-monomer ≤ 850 nt: no chunking
- R-monomer 851–1500 nt: `chunk_size=128, dynamic_chunk_size=False, sample_diffusion_chunk_size=1`
- R-monomer > 1500 nt: `chunk_size=64, ...`
- R-multimer / M-target ≤ 700 nt: no chunking
- R-multimer / M-target > 700 nt: `sample_diffusion_chunk_size=1`
  (chunk_size override is marginal for these)

**RNAPro skip rules** (OR)
- Has protein/DNA partner → skip
- Has ligand → skip
- `n_token > rnapro_token_limit` (= default 550 for 24 GB) → skip
- `--vram_gb 80+` disables only the envelope rule (partner/ligand always skipped)

```bash
# A100 / PRO 6000 (80–96 GB):
python pipeline/run_inference.py --target_id R2320 \
    --test_csv ... --msa_path ... \
    --vram_gb 80
```

## Directory layout

```
./
├── README.md                    (this file)
├── setup.sh                     vendor/ + checkpoint/ + conda env setup
├── requirements.txt             pinned Python deps for casp-aypy
├── pipeline/
│   ├── run_inference.py         high-level dispatcher (classify + chunk + skip + 5-slot)
│   ├── R_monomer.py             R-monomer driver (TBM → RNAPro → Protenix BPP/plain)
│   └── R_multimer.py            R-multimer / M-target driver (plain Protenix)
├── scripts/
│   ├── input_parser/            test_sequences.csv preprocessing
│   ├── msa_search/              optional self-built MSA (nhmmer wrapper)
│   ├── tbm_single/              TBM for R-monomer (RNAPro prior; diagnostic)
│   ├── tbm_multimer/            TBM for R-multimer (diagnostic)
│   ├── RNAPro/                  RNAPro driver (concat)
│   ├── RNAPro_assembly/         RNAPro_assembly driver (multimer)
│   ├── Protenix/                Protenix BPP + plain
│   └── format_utils/            CASP format check, casp-header, kmedoid + USalign, etc.
├── vendor/                      external dependencies (populated by setup.sh)
│   ├── Protenix.1.0.0/          git clone bytedance/Protenix @ v1.0.0
│   ├── protenix-bpp/            kaggle aypyaypy/protenix-v1-bpp
│   ├── rna-tools/               git clone mmagnus/rna-tools (commit pinned)
│   ├── RNAPro/                  source git-tracked + release_data via kaggle
│   ├── RNAPro_assembly/         kaggle + auto-apply PATCHES/
│   ├── ribonanzanet2/           kaggle models
│   ├── EternaFold/              kaggle pre-built + chmod +x
│   ├── USalign/                 git clone pylelab/USalign + make build
│   ├── RNA-Puzzzles_format/     inline commit (Python 3 patched)
│   └── arnie.conf               auto-generated by setup.sh
├── checkpoint/                  model checkpoints (= setup.sh from kaggle; git-ignored)
│   ├── protenix-v1/             Protenix base ckpt (~6 GB)
│   ├── protenix-bpp/            BPP-finetune delta ckpt (~1.5 GB)
│   └── RNAPro/                  500M ckpt (~500 MB)
└── out/                         per-target inference output (git-ignored)
    └── <target_id>/
        ├── casp_submit/
        │   ├── model_{1..5}.pdb           (= final, ready for upload)
        │   └── slot_mapping.json          (= source tracking)
        ├── TBM_single/                    (= diagnostic, not submitted)
        ├── RNAPro/ or RNAPro_assembly/
        └── Protenix/                      (= bpp + plain, casp_submission.{bpp,plain}/)
```

## Env vars

| Var | Default | Description |
|---|---|---|
| `ENV_NAME` | `casp-aypy` | conda env name (= setup.sh) |
| `CUDA_WHEEL` | `cu126` | torch CUDA wheel selector (= setup.sh) |
| `KAGGLE_DATA_DIR` | `/kaggle/input/stanford-rna-3d-folding-2` | input data root |
| `USALIGN_BIN` | `<repo>/vendor/USalign/USalign` | USalign binary override |
| `ARNIEFILE` | `<repo>/vendor/arnie.conf` | auto-set by `prepare_bpp.py` |

## Troubleshooting

### `bash setup.sh` pip install fails on CUDA mismatch
```bash
CUDA_WHEEL=cu124 bash setup.sh
```

### `EternaFold/src/contrafold: Permission denied`
Kaggle zip strips POSIX permission to 644. `setup.sh` restores it
automatically; manual fix:
```bash
chmod +x vendor/EternaFold/src/contrafold
```

### format_check FAIL on a single target
Inspect `out/<tid>/Protenix/casp_submission.bpp/<tid>/format_check.json`
→ `error_detail`. Most common cause: Protenix chain-count mismatch
(M-target / R-multimer-hetero `auth` → canonical mapping issue).

### `~/.kaggle/kaggle.json permission` warning
```bash
chmod 600 ~/.kaggle/kaggle.json
```

### Rebuild `vendor/` + `checkpoint/` from scratch
```bash
rm -rf vendor/{Protenix.1.0.0,protenix-bpp,rna-tools,RNAPro_assembly,ribonanzanet2,EternaFold,USalign,arnie.conf}
rm -rf vendor/RNAPro/release_data
rm -rf checkpoint/{protenix-v1,protenix-bpp,RNAPro}
bash setup.sh
```

## References

- CASP17 official: https://predictioncenter.org/casp17/
- Protenix: https://github.com/bytedance/Protenix
- RNAPro (Kaggle public): https://kaggle.com/datasets/theoviel/rnapro-src
- US-align: https://github.com/pylelab/USalign
- CASP16 RNA assessment: Kretsch et al. 2025, *Proteins*

## License

The code in this repository is released under the Apache License 2.0
(see `LICENSE`). Bundled and downloaded third-party software keeps its own
license; see `THIRD_PARTY_LICENSES.md`.

## Contact

GitHub: `aypyaypy`
