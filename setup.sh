#!/usr/bin/env bash
# Set up vendor/ + checkpoint/ + conda env (casp-aypy) for the CASP17 server pipeline.
# Idempotent: re-running this script is safe (existing dirs / env are skipped).
#
# Requires:
#   - conda (miniconda or anaconda)
#   - kaggle CLI + ~/.kaggle/kaggle.json with Collaborator access to the
#     following private datasets:
#       aypyaypy/{protenix-v1-bpp, rna3dii-028-23-ema4959, rnapro-assembly,
#                 protenix-v1-common, protenix-base-v1-ckpt, eternafold}
#
# Usage:
#   bash setup.sh                          # default ENV_NAME=casp-aypy, CUDA_WHEEL=cu126
#   ENV_NAME=my-env bash setup.sh          # alternate env name
#   CUDA_WHEEL=cu124 bash setup.sh         # alternate CUDA wheel
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

ENV_NAME="${ENV_NAME:-casp-aypy}"
CUDA_WHEEL="${CUDA_WHEEL:-cu126}"

# === Pre-flight: kaggle CLI + credential check ==============================
if ! command -v kaggle >/dev/null 2>&1; then
    echo "Installing kaggle CLI via pip install --user..."
    pip install --user --quiet kaggle
    export PATH="$HOME/.local/bin:$PATH"
fi
if [ ! -f "$HOME/.kaggle/kaggle.json" ]; then
    echo "ERROR: ~/.kaggle/kaggle.json missing. Get a token from https://www.kaggle.com/settings" >&2
    exit 1
fi

# === Step 1: Vendor source / data downloads =================================
# Protenix v1 vanilla source + common assets
[ -d vendor/Protenix.1.0.0 ] || git clone --branch v1.0.0 --depth 1 \
    https://github.com/bytedance/Protenix vendor/Protenix.1.0.0
mkdir -p vendor/Protenix.1.0.0/common
kaggle datasets download aypyaypy/protenix-v1-common -p vendor/Protenix.1.0.0/common --unzip

# BPP-Protenix source (private kaggle dataset; collaborator access required)
mkdir -p vendor/protenix-bpp
kaggle datasets download aypyaypy/protenix-v1-bpp -p vendor/protenix-bpp --unzip

# rna-tools (pin commit for stability; .gitignore excludes the dir from this repo)
if [ ! -d vendor/rna-tools ]; then
    git clone https://github.com/mmagnus/rna-tools vendor/rna-tools
    (cd vendor/rna-tools && git checkout 2667bd7eaec9695b27912221206f55a9a5a7e2e2)
fi

# Checkpoints (Protenix base + BPP variant)
mkdir -p checkpoint/protenix-v1
kaggle datasets download aypyaypy/protenix-base-v1-ckpt -p checkpoint/protenix-v1 --unzip
mkdir -p checkpoint/protenix-bpp
kaggle datasets download aypyaypy/rna3dii-028-23-ema4959 -p checkpoint/protenix-bpp --unzip

# RNAPro: source itself is git-tracked under vendor/RNAPro/. Only the ckpt
# (theoviel/rnapro-src) and CCD cache (jaejohn/rnapro-ccd-cache) come from kaggle.
mkdir -p vendor/RNAPro_src
kaggle datasets download theoviel/rnapro-src -p vendor/RNAPro_src --unzip
mkdir -p checkpoint/RNAPro
[ -f vendor/RNAPro_src/rnapro-private-best-500m.ckpt ] && \
    mv vendor/RNAPro_src/rnapro-private-best-500m.ckpt checkpoint/RNAPro/
rm -rf vendor/RNAPro_src

mkdir -p vendor/RNAPro/release_data
kaggle datasets download jaejohn/rnapro-ccd-cache -p vendor/RNAPro/release_data --unzip

# Ribonanzanet2 (kaggle model; tarball)
mkdir -p vendor/ribonanzanet2
pushd vendor/ribonanzanet2 > /dev/null
kaggle models instances versions download shujun717/ribonanzanet2/pyTorch/alpha/1
tar -xzf ribonanzanet2.tar.gz
rm -f ribonanzanet2.tar.gz
popd > /dev/null

# RNAPro_assembly + auto-apply tracked PATCHES
mkdir -p vendor/RNAPro_assembly
kaggle datasets download aypyaypy/rnapro-assembly -p vendor/RNAPro_assembly --unzip
if [ -d vendor/RNAPro_assembly/PATCHES ]; then
    pushd vendor/RNAPro_assembly > /dev/null
    for p in PATCHES/*.patch; do
        [ -f "$p" ] || continue
        patch -p1 --forward < "$p" || echo "  (skip: already applied or hunks failed: $p)"
    done
    popd > /dev/null
fi

# EternaFold (pre-built binaries via kaggle dataset; arnie reads the path below)
mkdir -p vendor/EternaFold
kaggle datasets download aypyaypy/eternafold -p vendor/EternaFold --unzip
# Restore execute bit on the contrafold binary (kaggle zip download strips it to 644)
[ -f vendor/EternaFold/src/contrafold ] && chmod +x vendor/EternaFold/src/contrafold
ETERNAFOLD_DIR_ABS="$(cd vendor/EternaFold && pwd)"
cat > vendor/arnie.conf <<EOF
eternafold: ${ETERNAFOLD_DIR_ABS}/src
TMP: /tmp
EOF

# USalign (build from source; used by kmedoid_select for pairwise TM-score)
if [ ! -x vendor/USalign/USalign ]; then
    if [ ! -d vendor/USalign/.git ]; then
        rm -rf vendor/USalign
        git clone --depth 1 https://github.com/pylelab/USalign.git vendor/USalign
    fi
    (cd vendor/USalign && make USalign)
fi

# === Step 2: Conda env (casp-aypy) ==========================================
if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    conda create -n "$ENV_NAME" python=3.12 -y
fi

# PyTorch 2.7.1 (CUDA wheel, must match cuequivariance ABI in requirements.txt)
conda run --no-capture-output -n "$ENV_NAME" pip install \
    "torch==2.7.1" "torchvision==0.22.1" "torchaudio==2.7.1" \
    --index-url "https://download.pytorch.org/whl/${CUDA_WHEEL}"

# Protenix + RNAPro deps + cuequivariance + arnie (all pinned in requirements.txt)
conda run --no-capture-output -n "$ENV_NAME" pip install -r requirements.txt

# HMMER (for Protenix MSA preparation)
conda install -n "$ENV_NAME" -c bioconda "hmmer=3.4" -y

# Editable installs (--no-deps for RNAPro since deps are in requirements.txt above)
conda run --no-capture-output -n "$ENV_NAME" pip install -e vendor/RNAPro --no-deps
conda run --no-capture-output -n "$ENV_NAME" pip install -e vendor/rna-tools

echo ""
echo "setup.sh done. Activate the env with: conda activate $ENV_NAME"
echo "Smoke test:"
echo "  python pipeline/run_inference.py --target_id R2301 \\"
echo "      --test_csv <test_sequences.csv> --msa_path <R2301.MSA.fasta> -ns 1"
