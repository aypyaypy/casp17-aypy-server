#!/usr/bin/env python
"""Plain Protenix.1.0.0 CLI wrapper (import via PYTHONPATH + custom ckpt path
injection + dynamic env-var override of chunk-related configs).

The Protenix body is not pip-installed; instead, vendor/Protenix.1.0.0 is
inserted at the head of sys.path and imported (a design that avoids dependency
conflicts with RNAPro).

Because the user's ckpt layout is custom (`01/checkpoint/protenix-v1/<model>.pt`)
and the plain Protenix CLI does not expose `--load_checkpoint_dir`, this wrapper
overrides `inference_configs["load_checkpoint_dir"]`.

In addition, Protenix's `infer_setting.{chunk_size, dynamic_chunk_size,
sample_diffusion_chunk_size}` cannot be overridden via CLI / env var (= they are
dead arguments). To control them dynamically, this wrapper performs **dict
mutation that exploits import order**. vendor/Protenix.1.0.0/ is kept
vanilla (= configs_base.py untouched).

Env vars (= optional; the vanilla defaults from configs_base.py are used when absent):
    PROTENIX_CHUNK_SIZE                  : int (default 256)
    PROTENIX_DYNAMIC_CHUNK_SIZE          : "True"/"False" (default True)
    PROTENIX_SAMPLE_DIFFUSION_CHUNK_SIZE : int (default 5)

Usage (compatible with `protenix pred ...` arguments):
    python protenix_plain.py pred -i input.json -o out_dir -n protenix_base_20250630_v1.0.0 ...

    # When overriding chunk-related configs via env vars (= equivalent to the kaggle 16GB setting):
    PROTENIX_CHUNK_SIZE=128 PROTENIX_DYNAMIC_CHUNK_SIZE=False \\
    PROTENIX_SAMPLE_DIFFUSION_CHUNK_SIZE=1 \\
        python protenix_plain.py pred ...
"""
import os
import sys

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", "..", ".."))  # /01/
PROTENIX_ROOT = os.path.join(REPO_ROOT, "vendor", "Protenix.1.0.0")
CKPT_DIR = os.path.join(REPO_ROOT, "checkpoint", "protenix-v1")

sys.path.insert(0, PROTENIX_ROOT)
os.environ.setdefault("PROTENIX_ROOT_DIR", PROTENIX_ROOT)

# Inject the custom ckpt dir layout into inference_configs
# (must override before parse_configs; consumed at batch_inference.py L325-327)
from configs.configs_inference import inference_configs  # noqa: E402

inference_configs["load_checkpoint_dir"] = CKPT_DIR

# === env-var override of chunk-related configs ===
# Without touching the vanilla repo's configs/configs_base.py, mutate the dict object
# so that the post-mutation values are reflected at batch_inference.py L325 (=
# {**configs_base, ...} spread).
# Import order: this wrapper imports + mutates configs_base first, then runner.batch_inference
# imports later (= referencing the same dict object).
from configs.configs_base import configs as configs_base  # noqa: E402

_chunk_overrides = []

_cs = os.environ.get("PROTENIX_CHUNK_SIZE")
if _cs is not None:
    try:
        configs_base["infer_setting"]["chunk_size"] = int(_cs)
        _chunk_overrides.append(f"chunk_size={_cs}")
    except ValueError:
        sys.exit(f"ERROR: PROTENIX_CHUNK_SIZE must be int, got: {_cs!r}")

_dyn = os.environ.get("PROTENIX_DYNAMIC_CHUNK_SIZE")
if _dyn is not None:
    if _dyn.lower() not in ("true", "false"):
        sys.exit(
            f"ERROR: PROTENIX_DYNAMIC_CHUNK_SIZE must be 'True'/'False', got: {_dyn!r}"
        )
    configs_base["infer_setting"]["dynamic_chunk_size"] = (_dyn.lower() == "true")
    _chunk_overrides.append(f"dynamic_chunk_size={_dyn}")

_sd = os.environ.get("PROTENIX_SAMPLE_DIFFUSION_CHUNK_SIZE")
if _sd is not None:
    try:
        configs_base["infer_setting"]["sample_diffusion_chunk_size"] = int(_sd)
        _chunk_overrides.append(f"sample_diffusion_chunk_size={_sd}")
    except ValueError:
        sys.exit(
            f"ERROR: PROTENIX_SAMPLE_DIFFUSION_CHUNK_SIZE must be int, got: {_sd!r}"
        )

if _chunk_overrides:
    print(
        f"[protenix_plain.py] configs_base.infer_setting override: "
        f"{', '.join(_chunk_overrides)}",
        file=sys.stderr,
    )

from runner.batch_inference import protenix_cli  # noqa: E402

if __name__ == "__main__":
    protenix_cli()
