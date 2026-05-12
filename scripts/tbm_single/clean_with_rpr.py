#!/usr/bin/env python3
"""Reformat raw/ -> clean/ via rna-tools `--get-rnapuzzle-ready`.

Python equivalent of `clean_with_rpr.sh`. Notebook-friendly improvements:
  - **Both** flat layout (= process `<DIR>/raw/` directly) and target-nested
    layout (= bulk multi-target run over `<DIR>/<target>/raw/`) supported
  - Captures logs while returning ok/fail counts -> easy to aggregate in notebooks
  - Element-column duplication bug post-fix (= equivalent to the old sh awk)
    extracted as the `fix_element_column()` function (more readable logic)

Layout modes:
  - mode="flat":         <input_dir>/raw/ -> <input_dir>/clean/
  - mode="target_nested": <input_dir>/<*>/raw/ -> <input_dir>/<*>/clean/  (= old sh)

CLI:
    # flat layout (= single target, dir contains raw/ directly)
    python clean_with_rpr.py --input_dir /path/to/TBM_single --mode flat

    # target_nested layout (= multi-target, compatible with the old sh)
    python clean_with_rpr.py --input_dir /path/to/out --mode target_nested

    # No args: same default as old sh (= SCRIPT_DIR/out, target_nested)
    python clean_with_rpr.py

API:
    from clean_with_rpr import run_rpr_dir, run_rpr_target_nested

    n_ok, n_fail = run_rpr_dir(raw_dir, clean_dir)
    n_ok, n_fail = run_rpr_target_nested(scan_root)
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys
from typing import Tuple


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
# Absolute path to vendor/rna-tools/ from /04/scripts/tbm_single/clean_with_rpr.py
DEFAULT_RNA_TOOLS = os.path.abspath(
    os.path.join(THIS_DIR, "..", "..", "vendor", "rna-tools")
)
DEFAULT_OUT_DIR = os.path.join(THIS_DIR, "out")
DEFAULT_PATTERN = "model_*.pdb"


def fix_element_column(pdb_path: str) -> None:
    """Post-fix for the element-column duplication bug in rna-tools `--get-rnapuzzle-ready`.

    rna-tools has a bug where ATOM/HETATM rows have col 77,78 (element symbol
    field) written with duplicated characters such as `PP`/`OO`/`CC`/`NN`
    (= for a normal 1-char element, col 77 should be space and col 78 the
    character). Only when col 77 and col 78 are **both alphabetic and identical**,
    col 77 is replaced with space (= leaves valid 1-char/2-char elements alone).

    Equivalent to the awk in the old `clean_with_rpr.sh`.
    """
    with open(pdb_path) as f:
        lines = f.readlines()
    with open(pdb_path, "w") as f:
        for line in lines:
            if line.startswith(("ATOM", "HETATM")) and len(line) >= 78:
                c1, c2 = line[76], line[77]
                if c1.isalpha() and c1 == c2:
                    line = line[:76] + " " + c2 + line[78:]
            f.write(line)


def run_rpr_one(
    raw_pdb: str,
    clean_pdb: str,
    rna_tools: str = DEFAULT_RNA_TOOLS,
) -> bool:
    """Apply rpr + element-column fix to one PDB. Returns True on success.

    Log is written to `<clean_pdb>.rpr.log` (= same path convention as the old sh).
    """
    shutil.copy(raw_pdb, clean_pdb)
    log_path = clean_pdb + ".rpr.log"
    env = {**os.environ, "PYTHONPATH": f"{rna_tools}:{os.environ.get('PYTHONPATH', '')}"}
    cli = os.path.join(rna_tools, "rna_tools", "rna_pdb_tools.py")
    with open(log_path, "w") as logf:
        ret = subprocess.run(
            ["python3", cli, "--get-rnapuzzle-ready", "--inplace", clean_pdb],
            env=env, stdout=logf, stderr=subprocess.STDOUT,
        ).returncode
    if ret != 0:
        return False
    fix_element_column(clean_pdb)
    return True


def run_rpr_dir(
    raw_dir: str,
    clean_dir: str,
    rna_tools: str = DEFAULT_RNA_TOOLS,
    pattern: str = DEFAULT_PATTERN,
    verbose: bool = True,
) -> Tuple[int, int]:
    """flat layout: pass `raw_dir/<pattern>` through rpr into `clean_dir/<same name>`.

    Returns: (n_ok, n_fail)
    """
    if not os.path.isdir(raw_dir):
        raise FileNotFoundError(f"raw_dir not found: {raw_dir}")
    os.makedirs(clean_dir, exist_ok=True)
    n_ok = n_fail = 0
    for raw_pdb in sorted(glob.glob(os.path.join(raw_dir, pattern))):
        fname = os.path.basename(raw_pdb)
        dst = os.path.join(clean_dir, fname)
        ok = run_rpr_one(raw_pdb, dst, rna_tools=rna_tools)
        if ok:
            n_ok += 1
        else:
            n_fail += 1
            if verbose:
                print(f"  FAIL: {fname} (see {dst}.rpr.log)", file=sys.stderr)
    if verbose:
        print(f"[clean_with_rpr] flat: raw={raw_dir} clean={clean_dir}  ok={n_ok} fail={n_fail}")
    return n_ok, n_fail


def run_rpr_target_nested(
    scan_root: str,
    rna_tools: str = DEFAULT_RNA_TOOLS,
    pattern: str = DEFAULT_PATTERN,
    verbose: bool = True,
) -> Tuple[int, int]:
    """target_nested layout (= same as old sh): bulk process `scan_root/<*>/raw/` for all targets.

    For each target, pass `<scan_root>/<target>/raw/` through rpr into
    `<scan_root>/<target>/clean/`. Same glob behavior as `clean_with_rpr.sh`
    (= dirs directly under scan_root that have raw/).

    Returns: (total n_ok, total n_fail)
    """
    if not os.path.isdir(scan_root):
        raise FileNotFoundError(f"scan_root not found: {scan_root}")
    if verbose:
        print(f"[clean_with_rpr] scanning {scan_root} ...")
    total_ok = total_fail = 0
    for entry in sorted(os.listdir(scan_root)):
        tgt_dir = os.path.join(scan_root, entry)
        raw_dir = os.path.join(tgt_dir, "raw")
        if not os.path.isdir(raw_dir):
            continue
        clean_dir = os.path.join(tgt_dir, "clean")
        n_ok, n_fail = run_rpr_dir(
            raw_dir=raw_dir, clean_dir=clean_dir,
            rna_tools=rna_tools, pattern=pattern,
            verbose=False,  # per-dir logs are summarized at the end
        )
        total_ok += n_ok
        total_fail += n_fail
        if verbose:
            print(f"  [{entry}] ok={n_ok} fail={n_fail}")
    if verbose:
        print(f"[clean_with_rpr] done. ok={total_ok} fail={total_fail}")
    return total_ok, total_fail


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--input_dir", type=str, default=None,
                    help="Input dir. With mode=flat process <input_dir>/raw/; "
                         "with mode=target_nested process <input_dir>/<*>/raw/. "
                         "default: same as old sh, <SCRIPT_DIR>/out (= target_nested expected)")
    ap.add_argument("--mode", type=str, default="target_nested",
                    choices=["flat", "target_nested"],
                    help="layout mode (default: target_nested = compatible with old sh)")
    ap.add_argument("--rna_tools", type=str, default=DEFAULT_RNA_TOOLS,
                    help=f"rna-tools repository root (default: {DEFAULT_RNA_TOOLS})")
    ap.add_argument("--pattern", type=str, default=DEFAULT_PATTERN,
                    help=f"glob pattern within raw/ (default: {DEFAULT_PATTERN})")
    args = ap.parse_args()

    input_dir = args.input_dir or DEFAULT_OUT_DIR

    if args.mode == "flat":
        raw_dir = os.path.join(input_dir, "raw")
        clean_dir = os.path.join(input_dir, "clean")
        n_ok, n_fail = run_rpr_dir(
            raw_dir=raw_dir, clean_dir=clean_dir,
            rna_tools=args.rna_tools, pattern=args.pattern,
        )
    else:
        n_ok, n_fail = run_rpr_target_nested(
            scan_root=input_dir,
            rna_tools=args.rna_tools, pattern=args.pattern,
        )

    if n_fail and n_ok == 0:
        # All failed -> exit 1 (explicit signal, unlike the old sh)
        sys.exit(1)


if __name__ == "__main__":
    main()
