#!/usr/bin/env python3
"""Greedy partition split of test_sequences.csv across the number of GPUs.

Logic extracted from notebook cell 62. Each target's cost = len(sequence)^2 (0 if it
exceeds max_len), and a greedy assignment minimizes the maximum cost across GPUs.

Output: ${SPLIT_DIR}/gpu{0..N-1}_sequences.csv
"""
from __future__ import annotations

import os
import subprocess

import pandas as pd

# === Settings (overridable via env vars) ===============================
DATA_PATH = os.environ.get('DATA_PATH', '/kaggle/input/stanford-rna-3d-folding-2/')
SPLIT_DIR = os.environ.get('SPLIT_DIR', os.path.abspath('./rnapro_split'))
MAX_LEN = int(os.environ.get('MAX_LEN', '1000'))
DEBUG = os.environ.get('DEBUG', '0') == '1'
# =======================================================================


def detect_n_gpu() -> int:
    try:
        r = subprocess.run(["nvidia-smi", "--list-gpus"], capture_output=True, text=True, check=True)
        return len([ln for ln in r.stdout.strip().split("\n") if ln.strip()])
    except Exception:
        return 1


def main():
    n_gpu = int(os.environ.get('N_GPU', detect_n_gpu()))
    print(f"[split] N_GPU={n_gpu}  SPLIT_DIR={SPLIT_DIR}  MAX_LEN={MAX_LEN}")

    # dtype={'target_id': str}: prevents '9E74' from being misinferred as float 9e+74 in a 1-row CSV
    df = pd.read_csv(os.path.join(DATA_PATH, "test_sequences.csv"), dtype={'target_id': str})
    if DEBUG:
        tmp1 = df[df.target_id == "9QZJ"].reset_index(drop=True)
        tmp2 = df.head(1)
        df = pd.concat([tmp1, tmp2]).reset_index(drop=True)

    df["_seq_len"] = df["sequence"].str.len()
    df_sorted = df.sort_values("_seq_len", ascending=False).reset_index(drop=True)

    gpu_costs = [0.0] * n_gpu
    gpu_indices = [[] for _ in range(n_gpu)]
    for idx, row in df_sorted.iterrows():
        seq_len = row["_seq_len"]
        cost = seq_len * seq_len if seq_len <= MAX_LEN else 0
        min_gpu = min(range(n_gpu), key=lambda g: gpu_costs[g])
        gpu_costs[min_gpu] += cost
        gpu_indices[min_gpu].append(idx)

    os.makedirs(SPLIT_DIR, exist_ok=True)
    for gpu_id in range(n_gpu):
        indices = gpu_indices[gpu_id]
        gpu_df = df_sorted.loc[indices].sort_values("_seq_len", ascending=True).drop(columns=["_seq_len"])
        csv_path = os.path.join(SPLIT_DIR, f"gpu{gpu_id}_sequences.csv")
        gpu_df.to_csv(csv_path, index=False)
        print(f"[split] GPU {gpu_id}: {len(gpu_df)} targets (cost={gpu_costs[gpu_id]:.0f}) -> {csv_path}")

    if n_gpu > 1 and max(gpu_costs) > 0:
        balance = min(gpu_costs) / max(gpu_costs) * 100
        print(f"[split] Load balance: {balance:.1f}%")


if __name__ == "__main__":
    main()
