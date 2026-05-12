#!/usr/bin/env python
"""BPP-Protenix CLI wrapper (import via PYTHONPATH).

The protenix-bpp body is imported via PYTHONPATH from vendor/protenix-bpp/.
Unlike plain Protenix, the BPP-Protenix CLI accepts `--load_checkpoint_path`,
so the ckpt path is passed in as a CLI argument from the caller (run_bpp.sh).

Usage (compatible with `protenix pred ...` arguments + bpp-related options):
    python protenix_bpp.py pred -i input.json -o out_dir \
        -n protenix_base_20250630_v1.0.0 \
        --load_checkpoint_path /01/checkpoint/protenix-bpp/4959_ema_0.995.pt \
        --use_bpp true --bpp_dir /path/to/bpp_pt --bpp_n_bins 20 --bpp_n_blocks 0
"""
import os
import sys

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", "..", ".."))  # /01/
PROTENIX_BPP_ROOT = os.path.join(REPO_ROOT, "vendor", "protenix-bpp")

sys.path.insert(0, PROTENIX_BPP_ROOT)
os.environ.setdefault("PROTENIX_ROOT_DIR", PROTENIX_BPP_ROOT)

from runner.batch_inference import protenix_cli  # noqa: E402

if __name__ == "__main__":
    protenix_cli()
