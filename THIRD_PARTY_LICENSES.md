# Third-party software bundled

This repository distributes upstream OSS via two channels:

- **In-tree**: directly committed under `vendor/` (visible in this git repo).
- **Setup-time**: fetched on demand by `setup.sh` (git clone or kaggle
  dataset / model download).

License terms, copyrights, and modification records are listed below.
Third-party model weights downloaded into `checkpoint/` are governed by the
license of the originating kaggle dataset; see the dataset page for each.

---

## In-tree bundled (committed under `vendor/`)

### `vendor/RNA-Puzzzles_format/`

- **License**: GNU General Public License v2 (see `vendor/RNA-Puzzzles_format/LICENSE`)
- **Copyright**: (c) 2013, 2015 IBMC, CNRS — Miao Zhichao
- **Upstream**: https://github.com/RNA-Puzzles/RNA-Puzzzles_format
- **Bundled at upstream commit**: `a117bb8` (`Update README.md`)
- **Modifications**:
  - Python 3 syntax compatibility (`print stmt`→`print()`, `xrange`→`range`,
    `file()`→`open()`)
  - Bugfix: cytosine N4 atom element column `O` (oxygen) → `N` (nitrogen)
  - Per-file modification notices added to `format_check.py` and
    `rna_puzzles_format.py` headers (GPL v2 §2(a) compliance)
  - Patch records preserved at `vendor/RNA-Puzzzles_format/PATCHES/`
  - Upstream `.git/` retained as `.git.obsolete` (parent git ignores it via
    `**/*.obsolete` rule); rename back to `.git` to use upstream remote.
- **Used as**: subprocess CLI for CASP TS pre-submission format check
  (called by `scripts/format_utils/format_check.py`)
- **Linkage**: subprocess invocation only — not linked or imported into
  this project's Python code (FSF subprocess interpretation).

### `vendor/RNAPro/`

- **License**: Apache License 2.0 (see `vendor/RNAPro/LICENSE`)
- **Copyright**: (c) 2026 NVIDIA Corporation & Affiliates;
  (c) 2024 ByteDance and/or its affiliates
- **Upstream**: kaggle public dataset `theoviel/rnapro-src`
  (https://www.kaggle.com/datasets/theoviel/rnapro-src)
- **Modifications**:
  - Local patches under `vendor/RNAPro/PATCHES/` (e.g.
    `001-add-rnapro_inference_parallel.patch` introducing
    `rnapro_inference_parallel.sh` for multi-GPU dispatch)
  - Inline `runner/inference.py` dtype fix applied during `setup.sh`
    (`pd.read_csv(..., dtype={'target_id': str})` for numeric-looking target IDs)
- **Used as**: imported as a Python package via
  `pip install -e vendor/RNAPro --no-deps` and invoked through its
  own `runner/inference.py`.

### `vendor/RNAPro_assembly/PATCHES/`

- **License**: Apache License 2.0 (same as upstream `RNAPro_assembly`)
- **Scope**: Only the `PATCHES/*.patch` files are committed in-tree; the
  rest of `vendor/RNAPro_assembly/` is fetched at setup time and these
  patches are auto-applied by `setup.sh`.
- **Upstream basis**: kaggle dataset `aypyaypy/rnapro-assembly`
- **Authored by**: aypyaypy

---

## Fetched at setup time (not committed to this repo)

The following are downloaded by `setup.sh` (`git clone` or
`kaggle datasets download` / `kaggle models instances versions download`)
and ship with their own LICENSE files inside the downloaded tree.

### `vendor/Protenix.1.0.0/` — Apache License 2.0

- **Source**: `git clone --branch v1.0.0 --depth 1 https://github.com/bytedance/Protenix`
- **Copyright**: (c) 2025 ByteDance Ltd. and/or its affiliates
- **Used as**: Python package imported via `PYTHONPATH` (no `pip install`),
  driven through `runner.batch_inference`.

### `vendor/protenix-bpp/` — Apache License 2.0

- **Source**: kaggle private dataset `aypyaypy/protenix-v1-bpp`
  (https://www.kaggle.com/datasets/aypyaypy/protenix-v1-bpp)
- **Authored by**: Atsushi Yoshizawa (`aypyaypy`,
  https://github.com/aypyaypy) — see `vendor/protenix-bpp/NOTICE`.
- **Derived from**: Protenix v1.0 by ByteDance Ltd. and/or its affiliates
  (Apache 2.0, https://github.com/bytedance/Protenix).
- **Modifications by Atsushi Yoshizawa**:
  - Base-pair-probability (BPP) feature injection layers
    (Linear / Binning / Pairformer variants)
  - RNA-only fine-tuning protocol
  - Per-file modification headers added
    (`# Modifications copyright (c) 2026 Atsushi Yoshizawa (https://github.com/aypyaypy)`),
    Apache 2.0 §4(b) compliance — see commit `d5cf11c` in the internal /05
    history.
- **Used as**: Python package imported via `PYTHONPATH`.

### `vendor/rna-tools/` — GNU General Public License v3

- **Source**: `git clone https://github.com/mmagnus/rna-tools` (pinned at
  commit `2667bd7eaec9695b27912221206f55a9a5a7e2e2`)
- **Copyright**: (c) Marcin Magnus and contributors
- **Used as**: subprocess CLI (`vendor/rna-tools/rna_tools/rna_pdb_tools.py`)
  for RNA-Puzzles `rpr` formatting. The `rna_tools` Python package is
  additionally `pip install -e`-ed so that its own dependencies (e.g.
  `progressbar2`) install cleanly, but this project's source code does
  not `import rna_tools` directly.
- **Linkage**: subprocess invocation only — Apache 2.0 / GPL v3
  separation maintained at the executable boundary (FSF subprocess
  interpretation).

### `vendor/EternaFold/` — BSD 3-Clause License

- **Source**: kaggle private dataset `aypyaypy/eternafold` (= pre-built
  binaries; upstream `https://github.com/eternagame/EternaFold`)
- **Copyright**: (c) 2020-2022 The Board of Trustees of the Leland Stanford
  Junior University
- **License file**: `vendor/EternaFold/parameters/LICENSE` (after setup)
- **Used as**: subprocess invocation of `contrafold` via the `arnie` library
  for base-pair probability computation. `setup.sh` restores the execute
  bit on `contrafold` (kaggle zip strips POSIX permissions to 644).

### `vendor/USalign/` — Custom permissive (Zhang Lab)

- **Source**: `git clone --depth 1 https://github.com/pylelab/USalign` + `make USalign`
- **Copyright**: Zhang Lab (Chengxin Zhang et al.); see `vendor/USalign/LICENSE`
- **Citation requirement** (per LICENSE):
  - Chengxin Zhang, Lydia Freddolino, Yang Zhang (2026) *Nat Protoc.* 21, 517-541
  - Chengxin Zhang, Morgan Shine, Anna Marie Pyle, Yang Zhang (2022) *Nat Methods.* 19(9), 1109-1115
  - Chengxin Zhang, Anna Marie Pyle (2022) *iScience.* 25(10), 105218
- **License terms**: "Permission to use, copy, modify, and distribute this
  program for any purpose, with or without fee, is hereby granted, provided
  that the notices on the head, the reference information, and this
  copyright notice appear in all copies or substantial portions of the
  Software. It is provided 'as is' without express or implied warranty."
- **Used as**: subprocess CLI for pairwise C3' TM-score computation
  (`scripts/format_utils/kmedoid_select.py`,
  `scripts/format_utils/pairwise_tm_usalign.py`).

### `vendor/ribonanzanet2/` — License not explicitly stated

- **Source**: kaggle model `shujun717/ribonanzanet2/pyTorch/alpha/1`
  (https://www.kaggle.com/models/shujun717/ribonanzanet2)
- **Files distributed**: `Network.py`, `dropout.py`, `pairwise.yaml`,
  `pytorch_model_fsdp.bin` (model weights, ~395 MB)
- **License**: The kaggle model page does not ship a LICENSE file. Refer to
  the kaggle model page for the current license declaration; treat use as
  restricted to whatever terms the uploader has declared there.

### `vendor/RNAPro_assembly/` (excluding the in-tree `PATCHES/`) — Apache License 2.0

- **Source**: kaggle private dataset `aypyaypy/rnapro-assembly`
- **Copyright**: (c) 2026 NVIDIA Corporation & Affiliates;
  (c) 2024 ByteDance and/or its affiliates; modifications by aypyaypy.
- **Modifications**: `PATCHES/*.patch` (committed in-tree) are applied
  automatically by `setup.sh` to inject assembly-pipeline support.

---

## Model checkpoints (under `checkpoint/`)

The following kaggle datasets ship model weights that are downloaded by
`setup.sh`. Each kaggle dataset page documents its own license terms.

- `checkpoint/protenix-v1/protenix_base_20250630_v1.0.0.pt`:
  kaggle `aypyaypy/protenix-base-v1-ckpt` (base Protenix v1.0.0 checkpoint)
- `checkpoint/protenix-bpp/4959_ema_0.995.pt`:
  kaggle `aypyaypy/rna3dii-028-23-ema4959` (BPP-conditioned finetune ckpt)
- `checkpoint/RNAPro/rnapro-private-best-500m.ckpt`:
  extracted from kaggle `theoviel/rnapro-src`
- `vendor/RNAPro/release_data/ccd_cache/`:
  kaggle `jaejohn/rnapro-ccd-cache` (RDKit CCD cache for RNAPro inference)

---

## License compatibility notes

This project's own code (`pipeline/`, `scripts/`, `setup.sh`,
`requirements.txt`, `README.md`, etc.) is intended to be released under the
Apache License 2.0 (see `LICENSE` at repo root when present).

- **GPL v2** (`vendor/RNA-Puzzzles_format/`) and **GPL v3**
  (`vendor/rna-tools/`) are invoked only via subprocess (separate
  process boundary). Apache 2.0 source in this repo neither `import`s nor
  statically links these GPL trees, so the GPL copyleft boundary is not
  crossed (FSF subprocess interpretation; GPL v2 §2 final paragraph).
- All other in-tree / setup-time dependencies (`Protenix.1.0.0`,
  `protenix-bpp`, `RNAPro`, `RNAPro_assembly`, `EternaFold`, `USalign`)
  use permissive licenses (Apache 2.0 / BSD 3-Clause / Zhang-Lab
  permissive) that are compatible with Apache 2.0 redistribution.
- `vendor/ribonanzanet2/` lacks an explicit LICENSE file; refer to the
  kaggle model page if redistribution outside this project is needed.
