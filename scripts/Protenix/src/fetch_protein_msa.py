#!/usr/bin/env python
"""Fetch a protein MSA via the Protenix MMseqs2 web service (ByteDance-operated).

Thin CLI wrapper around Protenix.1.0.0 `runner.msa_search.msa_search()` so the
caller (= prepare_input.py) can wrap it with `subprocess.run(timeout=...)` and
fall back to a query-only dummy MSA when the service is slow or unreachable.
The vanilla Protenix MSA pipeline has no timeout and retries forever, which is
fatal for server-style operation.

Both `--mode protenix` and `--mode colabfold` hit the same endpoint
(`protenix-server.com/api/msa`, overridable with the `MMSEQS_SERVICE_HOST_URL`
env var). The `mode` flag only changes the query strategy submitted to the
server. The server is primarily designed for the `protenix` strategy, so that
is the default and is verified to return complete results; `colabfold` often
yields a partial response on the same endpoint.

Exits 0 on success (= pairing.a3m + non_pairing.a3m successfully written).
Exits non-0 on failure; the caller should catch and write a dummy a3m.

Usage:
    python fetch_protein_msa.py \\
        --sequence <PROTEIN_SEQ> \\
        --out_paired   /path/to/pairing.a3m \\
        --out_unpaired /path/to/non_pairing.a3m \\
        [--mode protenix|colabfold]   # default protenix
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile

# Make vendor/Protenix.1.0.0 importable (= same idiom as protenix_plain.py)
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", "..", ".."))
PROTENIX_ROOT = os.path.join(REPO_ROOT, "vendor", "Protenix.1.0.0")
sys.path.insert(0, PROTENIX_ROOT)
os.environ.setdefault("PROTENIX_ROOT_DIR", PROTENIX_ROOT)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Protenix MMseqs2 service MSA fetcher (per protein chain)"
    )
    ap.add_argument("--sequence", required=True, help="Protein amino-acid sequence")
    ap.add_argument("--out_paired", required=True, help="Output path for pairing.a3m")
    ap.add_argument("--out_unpaired", required=True, help="Output path for non_pairing.a3m")
    ap.add_argument("--mode", default="protenix", choices=["protenix", "colabfold"],
                    help="MSA service strategy (default: protenix). Both modes hit the "
                         "same protenix-server.com/api/msa endpoint; 'protenix' is the "
                         "strategy the server is primarily designed for and returns "
                         "complete results, while 'colabfold' may return partial output.")
    args = ap.parse_args()

    from runner.msa_search import msa_search  # noqa: E402

    with tempfile.TemporaryDirectory(prefix="msa_fetch_") as tmpdir:
        print(
            f"[fetch_protein_msa] mode={args.mode} seq_len={len(args.sequence)} "
            f"tmp={tmpdir}",
            file=sys.stderr,
        )
        result_dirs = msa_search([args.sequence], tmpdir, mode=args.mode)
        if not result_dirs:
            print("[fetch_protein_msa] ERROR: msa_search returned empty list", file=sys.stderr)
            sys.exit(2)
        src_dir = result_dirs[0]

        src_paired = os.path.join(src_dir, "pairing.a3m")
        src_unpaired = os.path.join(src_dir, "non_pairing.a3m")
        if not os.path.exists(src_paired):
            print(f"[fetch_protein_msa] ERROR: missing {src_paired}", file=sys.stderr)
            sys.exit(2)
        if not os.path.exists(src_unpaired):
            print(f"[fetch_protein_msa] ERROR: missing {src_unpaired}", file=sys.stderr)
            sys.exit(2)

        os.makedirs(os.path.dirname(os.path.abspath(args.out_paired)), exist_ok=True)
        os.makedirs(os.path.dirname(os.path.abspath(args.out_unpaired)), exist_ok=True)
        shutil.copy(src_paired, args.out_paired)
        shutil.copy(src_unpaired, args.out_unpaired)

        # Report depths for downstream sanity
        def _count_seqs(p: str) -> int:
            with open(p) as f:
                return sum(1 for line in f if line.startswith(">"))

        print(
            f"[fetch_protein_msa] success: "
            f"paired={args.out_paired} ({_count_seqs(args.out_paired)} seqs), "
            f"unpaired={args.out_unpaired} ({_count_seqs(args.out_unpaired)} seqs)",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
