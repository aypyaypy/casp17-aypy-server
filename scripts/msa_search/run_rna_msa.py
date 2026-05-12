#!/usr/bin/env python3
"""Thin wrapper that builds an RNA MSA in-house using nhmmer + Rfam14.9 / RNAcentral / NT-RNA.

In normal CASP-server operation the organizers pre-distribute the MSA, so this script is unused
(= ad-hoc / fallback usage). Designed RNA targets often produce depth=1 MSAs (= zero homologues);
we run nhmmer anyway, accepting that limitation.

Implementation:
- Calls /04/vendor/Protenix.1.0.0/runner/rna_msa_search.run_rna_msa_search
- DBs live in /home/a-yoshizawa/search_database/ (= 89GB, untracked, fixed in the user's env)
- conda env `casp-aypy` has nhmmer / hmmalign / hmmbuild

Input formats:
- test_sequences.csv: --target_id required, sequence is fetched via row select
- FASTA (.fasta / .fa): --target_id can be omitted; inferred from the 1st record header

Output formats (= both are always emitted):
- <out>/<tid>/rna_msa.a3m       Protenix native (HHsuite a3m)
- <out>/<tid>.MSA.fasta         For RNAPro / RNAPro_assembly (= a3m -> standard FASTA with lowercase columns dropped)

CLI:
    # csv input (= --target_id required)
    python run_rna_msa.py \\
        --input /rna/casp17/prediction/R2307/input/test_sequences.csv \\
        --target_id R2307

    # FASTA input (= --target_id is inferred from header or supplied explicitly)
    python run_rna_msa.py \\
        --input /rna/casp17/target_data/fasta/R2307.fasta

    # default --out: <REPO_ROOT>/out/<target_id>/MSA/
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))   # /04/

# /04 is self-contained: protenix code is read from /04/vendor/Protenix.1.0.0/
PROTENIX_ROOT = os.path.join(REPO_ROOT, "vendor", "Protenix.1.0.0")
sys.path.insert(0, PROTENIX_ROOT)
from runner.rna_msa_search import run_rna_msa_search  # noqa: E402

# nhmmer DB location (= fixed in the user's env, outside the git package)
DEFAULT_DB_ROOT = os.path.expanduser("~/search_database")
RFAM_DB     = os.path.join(DEFAULT_DB_ROOT, "rfam_14_9_clust_seq_id_90_cov_80_rep_seq.fasta")
RNACENT_DB  = os.path.join(DEFAULT_DB_ROOT, "rnacentral_active_seq_id_90_cov_80_linclust.fasta")
NTRNA_DB    = os.path.join(DEFAULT_DB_ROOT, "nt_rna_2023_02_23_clust_seq_id_90_cov_80_rep_seq.fasta")

# nhmmer / hmmalign / hmmbuild are available in conda env casp-aypy
# (shutil.which fallback exists, but explicit binding is recommended to avoid races on parallel runs)
DEFAULT_HMMER_BIN_DIR = "/home/a-yoshizawa/miniconda3/envs/casp-aypy/bin"


def parse_input(input_path: str, target_id: str | None) -> tuple[str, str]:
    """Get (target_id, sequence) from csv or FASTA.

    csv: --target_id required, sequence column fetched via row select
    FASTA: when --target_id is omitted, inferred from the first token of the 1st record header
           (or basename)
    """
    ext = Path(input_path).suffix.lower()
    if not os.path.isfile(input_path):
        raise SystemExit(f"ERROR: input not found: {input_path}")

    if ext == ".csv":
        if not target_id:
            raise SystemExit(
                "ERROR: --target_id is required when --input is a CSV "
                "(needed for row select inside csv)"
            )
        import pandas as pd
        df = pd.read_csv(input_path, dtype=str)
        if "target_id" not in df.columns or "sequence" not in df.columns:
            raise SystemExit(
                f"ERROR: csv must have 'target_id' and 'sequence' columns: {input_path}"
            )
        rows = df[df["target_id"] == target_id]
        if rows.empty:
            raise SystemExit(
                f"ERROR: target_id {target_id!r} not found in {input_path}"
            )
        seq = str(rows.iloc[0]["sequence"]).strip().replace(" ", "")
        return target_id, seq

    if ext in (".fasta", ".fa", ".fna"):
        header = None
        seq_parts: list[str] = []
        with open(input_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    if header is not None:
                        break  # only the 1st record
                    header = line[1:]
                else:
                    seq_parts.append(line.replace(" ", ""))
        seq = "".join(seq_parts)
        if not seq:
            raise SystemExit(f"ERROR: empty sequence parsed from {input_path}")
        # Infer target_id: first token of header, or fasta basename (without extension)
        inferred_tid = (header.split()[0] if header else Path(input_path).stem)
        return target_id or inferred_tid, seq

    raise SystemExit(f"ERROR: unsupported input extension {ext!r} (expect .csv/.fasta/.fa/.fna)")


def a3m_to_msa_fasta(a3m_path: str, fasta_path: str) -> int:
    """a3m -> standard FASTA (= drop lowercase + dot columns).

    HHsuite a3m: uppercase = match, lowercase = insert (= columns not shared by all sequences),
                 "." = gap in insert column
    Standard FASTA for MSA: drop insert columns to align all sequences to the same length

    Returns: number of output records
    """
    n_seqs = 0
    with open(a3m_path) as f, open(fasta_path, "w") as g:
        for line in f:
            if line.startswith(">"):
                g.write(line)
                n_seqs += 1
            else:
                # drop lowercase + dot, keep uppercase + hyphen
                g.write(re.sub(r"[a-z.]", "", line))
    return n_seqs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--input", required=True,
                    help="input path (test_sequences.csv or FASTA)")
    ap.add_argument("--target_id", default=None,
                    help="required for csv input. For fasta, inferred from header (overridable)")
    ap.add_argument("--out", default=None,
                    help=f"output dir. default: <REPO_ROOT>/out/<target_id>/MSA/ "
                         f"(REPO_ROOT={REPO_ROOT})")
    ap.add_argument("--n_cpu", type=int, default=8,
                    help="nhmmer thread per DB (default: 8; 3 DBs in parallel)")
    ap.add_argument("--db_root", type=str, default=DEFAULT_DB_ROOT,
                    help=f"nhmmer DB root (default: {DEFAULT_DB_ROOT})")
    ap.add_argument("--hmmer_bin_dir", type=str, default=DEFAULT_HMMER_BIN_DIR,
                    help=f"nhmmer/hmmalign/hmmbuild binary dir "
                         f"(default: {DEFAULT_HMMER_BIN_DIR})")
    args = ap.parse_args()

    # 1. Parse input
    tid, seq = parse_input(args.input, args.target_id)

    # 2. Decide output dir
    out_dir = args.out or os.path.join(REPO_ROOT, "out", tid, "MSA")
    os.makedirs(out_dir, exist_ok=True)

    # 3. Resolve binary paths
    nhmmer   = os.path.join(args.hmmer_bin_dir, "nhmmer")
    hmmalign = os.path.join(args.hmmer_bin_dir, "hmmalign")
    hmmbuild = os.path.join(args.hmmer_bin_dir, "hmmbuild")
    for b in (nhmmer, hmmalign, hmmbuild):
        if not os.path.isfile(b):
            raise SystemExit(f"ERROR: binary not found: {b}")

    # 4. Resolve DB paths
    db_paths = {
        "rfam":      os.path.join(args.db_root, "rfam_14_9_clust_seq_id_90_cov_80_rep_seq.fasta"),
        "rnacent":   os.path.join(args.db_root, "rnacentral_active_seq_id_90_cov_80_linclust.fasta"),
        "ntrna":     os.path.join(args.db_root, "nt_rna_2023_02_23_clust_seq_id_90_cov_80_rep_seq.fasta"),
    }
    for name, p in db_paths.items():
        if not os.path.isfile(p):
            raise SystemExit(f"ERROR: DB not found ({name}): {p}")

    print(f"[run_rna_msa] target  = {tid}")
    print(f"             length  = {len(seq)} nt")
    print(f"             out_dir = {out_dir}")
    print(f"             n_cpu   = {args.n_cpu} (per DB; 3 DBs in parallel)")
    print(f"             nhmmer  = {nhmmer}")
    print()

    # 5. Run nhmmer (= via Protenix runner.rna_msa_search.run_rna_msa_search, 3 DBs in parallel)
    t0 = time.time()
    run_rna_msa_search(
        rna_seq_for_msa_search=seq,
        rna_result_path=out_dir,
        rna_seq_id=tid,
        nhmmer_binary_path=nhmmer,
        hmmalign_binary_path=hmmalign,
        hmmbuild_binary_path=hmmbuild,
        ntrna_database_path=db_paths["ntrna"],
        rfam_database_path=db_paths["rfam"],
        rna_central_database_path=db_paths["rnacent"],
        nhmmer_n_cpu=args.n_cpu,
    )
    dt = time.time() - t0

    # 6. Verify a3m output
    a3m_path = os.path.join(out_dir, tid, "rna_msa.a3m")
    if not os.path.isfile(a3m_path):
        raise SystemExit(f"ERROR: expected a3m not found: {a3m_path}")
    n_a3m = sum(1 for line in open(a3m_path) if line.startswith(">"))

    # 7. a3m -> standard FASTA (= for RNAPro / RNAPro_assembly)
    fasta_path = os.path.join(out_dir, f"{tid}.MSA.fasta")
    n_fa = a3m_to_msa_fasta(a3m_path, fasta_path)

    # 8. summary
    print(f"\n[run_rna_msa] DONE in {dt:.0f}s")
    print(f"  a3m   : {a3m_path}  depth={n_a3m}  size={os.path.getsize(a3m_path)/1024:.1f} KB")
    print(f"  fasta : {fasta_path}  depth={n_fa}  size={os.path.getsize(fasta_path)/1024:.1f} KB")
    if n_a3m <= 1:
        print(f"  WARNING: depth={n_a3m} (= zero homologues). Normal for designed RNA; "
              f"inference is expected to run on the sequence-only prior")


if __name__ == "__main__":
    main()
