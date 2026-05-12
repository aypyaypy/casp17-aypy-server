#!/bin/bash
# Script that applies multi-seed support patches locally after the RNAPro_assembly kaggle DL.
# The kaggle dataset (aypyaypy/rnapro-assembly) is distributed with seed=42 hardcoded,
# so the following 2 files need to be modified to enable multi-seed inference:
#
#   1. vendor/RNAPro_assembly/rnapro_inference_parallel.sh
#      Change SEED=42 hardcode -> SEEDS env override
#   2. vendor/RNAPro_assembly/runner/inference.py
#      Change seed_42 hardcode in cif rename within run_ptx() -> support all configs.seeds
#
# Usage:
#   bash scripts/RNAPro_assembly/PATCHES/apply_post_kaggle_dl.sh
#
# Idempotency: detects whether already applied via grep, and only patches if not yet applied.

set -euo pipefail

THIS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$THIS_DIR/../../.." && pwd)"
ASM_ROOT="$REPO_ROOT/vendor/RNAPro_assembly"

if [ ! -d "$ASM_ROOT" ]; then
    echo "ERROR: vendor/RNAPro_assembly/ not found ($ASM_ROOT)"
    echo "Run 'kaggle datasets download aypyaypy/rnapro-assembly' first via setup.sh"
    exit 1
fi

# ===== Patch 1: rnapro_inference_parallel.sh =====
PARALLEL_SH="$ASM_ROOT/rnapro_inference_parallel.sh"
if grep -q '^SEEDS=' "$PARALLEL_SH"; then
    echo "[skip] $PARALLEL_SH already patched (SEEDS env var detected)"
else
    sed -i.orig \
        -e 's/^SEED=42$/# multi-seed support\nSEEDS="${SEEDS:-42}"/' \
        -e 's/^N_SAMPLE=1$/N_SAMPLE="${N_SAMPLE:-1}"/' \
        -e 's/--seeds \${SEED} /--seeds ${SEEDS} /' \
        "$PARALLEL_SH"
    echo "[patched] $PARALLEL_SH (SEED -> SEEDS env)"
fi

# ===== Patch 2: multi-seed rename in run_ptx of runner/inference.py =====
INFERENCE_PY="$ASM_ROOT/runner/inference.py"
if grep -q "multi-seed support: all seeds in configs.seeds" "$INFERENCE_PY"; then
    echo "[skip] $INFERENCE_PY already patched"
else
    python3 <<'PYEOF'
import re
p = "/wd8tb/kaggle/08_RNA-3D-II/exp/040.casp_ens_v2/02/vendor/RNAPro_assembly/runner/inference.py"
with open(p) as f:
    src = f.read()

old = '''    infer_predict(runner, configs)

    cif_file_path = (
        f"{configs.dump_dir}/{target_id}/seed_42/predictions/{target_id}_sample_0.cif"
    )
    cif_new_path = f"{configs.dump_dir}/{target_id}/seed_42/predictions/{target_id}_sample_{template_idx}_new.cif"
    shutil.copy(cif_file_path, cif_new_path)
    coord = extract_c1_coordinates(cif_file_path)'''

new = '''    infer_predict(runner, configs)

    # multi-seed support: all seeds in configs.seeds; rename-copy sample_0.cif to
    # sample_<template_idx>_new.cif (independently under each seed_dir). Removes seed_42 hardcode.
    seeds = list(configs.seeds) if configs.seeds else [42]
    primary_coord = None
    for seed in seeds:
        cif_file_path = (
            f"{configs.dump_dir}/{target_id}/seed_{seed}/predictions/{target_id}_sample_0.cif"
        )
        cif_new_path = (
            f"{configs.dump_dir}/{target_id}/seed_{seed}/predictions/"
            f"{target_id}_sample_{template_idx}_new.cif"
        )
        if os.path.exists(cif_file_path):
            shutil.copy(cif_file_path, cif_new_path)
            if primary_coord is None:
                primary_coord = extract_c1_coordinates(cif_file_path)

    coord = primary_coord'''

if old not in src:
    raise SystemExit("ERROR: expected old block not found in inference.py - aborting patch")
with open(p, "w") as f:
    f.write(src.replace(old, new))
print(f"[patched] {p} (run_ptx multi-seed rename)")
PYEOF
fi

echo ""
echo "[apply_post_kaggle_dl] done"
