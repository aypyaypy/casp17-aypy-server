#!/usr/bin/env python3
"""Convert RNAPro output .cif to CASP-format PDB (for scoring).

RNAPro takes the `sequence` column of test_sequences.csv (= RNA-only concat
sequence joined according to stoichiometry) as input, and runs inference under
a single chain 'A'. Differences from Protenix:
- Does not include protein / DNA / ligand (RNA-only even for M-targets)
- For R-multimer the output is one concatenated chain, which has to be split

This script reconstructs segment boundaries from stoichiometry + all_sequences,
splits into chains 0, 1, 2, ..., and additionally writes
`<tid>/chain_types.json` to keep compatibility with 038/eval/score_interface.py
(the value is always "rna").

Prediction cif candidates: <rnapro_output>/<tid>/seed_<SEED>/predictions/<tid>_sample_{N}_new.cif
                          (fallback: <tid>_sample_0.cif)
Reference structure uses the same ${KAGGLE_DATA_DIR}/PDB_RNA/<tid_lower>.cif as 038/eval.
"""
from __future__ import annotations
import argparse
import json
import os
import re
from pathlib import Path

import pandas as pd
from Bio.PDB import MMCIFParser, PDBIO, Select


DEFAULT_RNAPRO_OUT = "/rna/exp/037.casp_RNAPro/01.kaggle_alltom/rnapro_output"

# Kaggle dataset root (env-overridable for portability across environments).
KAGGLE_DATA_DIR = os.environ.get("KAGGLE_DATA_DIR", "/kaggle/input/stanford-rna-3d-folding-2")
DEFAULT_TEST_CSV = f"{KAGGLE_DATA_DIR}/test_sequences.csv"
RNA_RESIDUES = {"A", "C", "G", "U"}


def parse_fasta(fasta_content: str) -> dict[str, str]:
    """Parse FASTA into a dict of header token -> sequence.
    Header format: >{pdb}_{entity_id}|Chain(s) A[auth X], ...|desc|
    The key is the entity_id token (e.g. '1' rather than the auth chain id suffix).
    """
    out = {}
    cur_key = None
    seq_parts = []
    for line in str(fasta_content).splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if cur_key is not None:
                out[cur_key] = "".join(seq_parts)
            header = line[1:]
            cur_key = header.split("|")[0].split("_")[-1] if "_" in header.split("|")[0] else header.split("|")[0]
            seq_parts = []
        else:
            seq_parts.append(line.replace(" ", ""))
    if cur_key is not None:
        out[cur_key] = "".join(seq_parts)
    return out


def parse_stoichiometry(stoich: str) -> list[tuple[str, int]]:
    if pd.isna(stoich) or str(stoich).strip() == "":
        return []
    out = []
    for part in str(stoich).split(";"):
        ch, cnt = part.split(":")
        out.append((ch.strip(), int(cnt)))
    return out


def get_chain_segments(row: pd.Series) -> list[tuple[int, int]]:
    """Return chain boundaries within the concat sequence from stoichiometry + all_sequences.
    Returns: list of half-open intervals [(start, end), ...].
    Same logic as `get_chain_segments` in 01_run_tbm.py.
    """
    seq = row["sequence"]
    stoich = row.get("stoichiometry", "")
    all_seq = row.get("all_sequences", "")
    if pd.isna(stoich) or pd.isna(all_seq) or str(stoich).strip() == "" or str(all_seq).strip() == "":
        return [(0, len(seq))]
    try:
        chain_dict = _parse_all_sequences_by_chain(all_seq)
        order = parse_stoichiometry(stoich)
        segs = []
        pos = 0
        for ch, cnt in order:
            base = chain_dict.get(ch)
            if base is None:
                return [(0, len(seq))]
            for _ in range(cnt):
                L = len(base)
                segs.append((pos, pos + L))
                pos += L
        if pos != len(seq):
            return [(0, len(seq))]
        return segs
    except Exception:
        return [(0, len(seq))]


def _parse_all_sequences_by_chain(fasta_content: str) -> dict[str, str]:
    """From the all_sequences format (`>{pdb}_1|Chain A[auth X]|...|`) return
    the dict `X -> sequence` (auth chain id as key).
    The stoichiometry column is keyed by auth chain id.
    """
    out = {}
    cur_auth_ids = []
    seq_parts = []
    for line in str(fasta_content).splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if cur_auth_ids and seq_parts:
                seq = "".join(seq_parts)
                for aid in cur_auth_ids:
                    out[aid] = seq
            parts = line[1:].split("|")
            cur_auth_ids = []
            seq_parts = []
            if len(parts) >= 2:
                chains_part = parts[1]
                chains_part = re.sub(r"^Chains? ", "", chains_part)
                for ch in chains_part.split(","):
                    m = re.search(r"\[auth ([^\]]+)\]", ch)
                    if m:
                        cur_auth_ids.append(m.group(1).strip())
                    else:
                        c = ch.strip()
                        if c:
                            cur_auth_ids.append(c)
        else:
            seq_parts.append(line.replace(" ", ""))
    if cur_auth_ids and seq_parts:
        seq = "".join(seq_parts)
        for aid in cur_auth_ids:
            out[aid] = seq
    return out


class _RNAOnly(Select):
    def __init__(self, allowed_chain_ids: set[str]):
        self.allowed = set(allowed_chain_ids)

    def accept_chain(self, chain):
        return chain.id in self.allowed

    def accept_residue(self, residue):
        if residue.id[0] != " ":
            return False
        return residue.resname.strip() in RNA_RESIDUES


def split_concat_cif(cif_path: str, out_pdb: str,
                      segments: list[tuple[int, int]]) -> dict[str, str]:
    """Split RNAPro's concat chain 'A' by segments and write a PDB with chain ids
    relabeled to 0, 1, 2, ...

    Returns: chain_types dict (always 'rna')
    """
    parser = MMCIFParser(QUIET=True)
    structure = parser.get_structure("x", cif_path)

    # Source CIF: all residues are in chain 'A', resids are 1..N (concat order).
    # Segments are 0-based half-open [start, end). Assign chain ids 0,1,2,... per segment.
    # Within each segment, resid is reset to 1..L.
    model = next(structure.get_models())
    if "A" not in [c.id for c in model]:
        # Fallback: treat the first chain as the concat chain
        concat_chain = next(iter(model))
    else:
        concat_chain = model["A"]

    # Take the existing residues into a list and detach them from the chain
    residues = sorted(
        [r for r in concat_chain if r.id[0] == " "],
        key=lambda r: r.id[1],
    )
    total_res = len(residues)

    # Verify segments matches total_res
    expected = segments[-1][1] if segments else total_res
    if total_res != expected:
        print(f"  [warn] {out_pdb}: concat residues={total_res}, segments end={expected} mismatch")

    # Detach the original chain from the model
    model.detach_child(concat_chain.id)

    # Rebuild one chain per segment
    from Bio.PDB.Chain import Chain
    new_chain_ids = []
    for seg_idx, (start, end) in enumerate(segments):
        new_cid = str(seg_idx)
        new_chain_ids.append(new_cid)
        new_chain = Chain(new_cid)
        for local_idx, src_res in enumerate(residues[start:end]):
            # Copy & renumber
            new_res = src_res.copy()
            new_res.id = (" ", local_idx + 1, " ")
            # Detach parent (Biopython copy may carry over the parent)
            new_res.detach_parent()
            new_chain.add(new_res)
        model.add(new_chain)

    # Drop auto-generated chains (ligands etc. RNAPro normally has none, but just in case)
    for c in list(model):
        if c.id not in new_chain_ids:
            model.detach_child(c.id)

    io = PDBIO()
    io.set_structure(structure)
    io.save(out_pdb, select=_RNAOnly(set(new_chain_ids)))

    return {cid: "rna" for cid in new_chain_ids}


def find_sample_cif(pred_dir: str, tid: str, sample_idx: int) -> str | None:
    """RNAPro emits `<tid>_sample_{N}_new.cif`, but sample_0 also exists without
    `_new` as `<tid>_sample_0.cif`. Prefer _new."""
    for suffix in ("_new.cif", ".cif"):
        p = os.path.join(pred_dir, f"{tid}_sample_{sample_idx}{suffix}")
        if os.path.exists(p):
            return p
    return None


def find_target_seed_dirs(rnapro_out: str, target: str) -> list[str]:
    """multi-seed support: list <rnapro_out>/<target>/seed_*/ in sorted order."""
    tgt_root = os.path.join(rnapro_out, target)
    if not os.path.isdir(tgt_root):
        return []
    out = []
    for entry in sorted(os.listdir(tgt_root)):
        if entry.startswith("seed_") and os.path.isdir(
                os.path.join(tgt_root, entry, "predictions")):
            out.append(os.path.join(tgt_root, entry))
    return out


def list_sample_indices(pred_dir: str, target: str) -> list[int]:
    """List and sort all sample numbers in one pred_dir."""
    if not os.path.isdir(pred_dir):
        return []
    indices: set[int] = set()
    prefix = f"{target}_sample_"
    for fname in os.listdir(pred_dir):
        if not fname.startswith(prefix):
            continue
        rest = fname[len(prefix):]
        for sfx in ("_new.cif", ".cif"):
            if rest.endswith(sfx):
                token = rest[:-len(sfx)]
                if token.isdigit():
                    indices.add(int(token))
                break
    return sorted(indices)


def process_target(target_id: str, row: pd.Series, rnapro_out: str,
                   out_dir: str) -> int:
    """Renumber every multi-seed sample as model_<global_idx>.
    global_idx order: seed asc, sample asc (matches the find|sort order in clean_with_rpr.sh)."""
    seed_dirs = find_target_seed_dirs(rnapro_out, target_id)
    if not seed_dirs:
        print(f"  [skip] {target_id}: predictions dir missing")
        return 0

    segments = get_chain_segments(row)
    tgt_out = os.path.join(out_dir, target_id, "clean")
    os.makedirs(tgt_out, exist_ok=True)

    n_written = 0
    chain_types = None
    global_idx = 1
    for seed_dir in seed_dirs:
        pred_dir = os.path.join(seed_dir, "predictions")
        for k in list_sample_indices(pred_dir, target_id):
            cif = find_sample_cif(pred_dir, target_id, k)
            if cif is None:
                continue
            out_pdb = os.path.join(tgt_out, f"model_{global_idx}.pdb")
            ct = split_concat_cif(cif, out_pdb, segments)
            if chain_types is None:
                chain_types = ct
            n_written += 1
            global_idx += 1

    if chain_types:
        with open(os.path.join(out_dir, target_id, "chain_types.json"), "w") as f:
            json.dump(chain_types, f, indent=2)
    print(f"  [ok]   {target_id}: {n_written} models ({len(seed_dirs)} seed(s)), "
          f"chains={list(chain_types.keys()) if chain_types else []}")
    return n_written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rnapro_out", type=str, default=DEFAULT_RNAPRO_OUT)
    ap.add_argument("--test_csv", type=str, default=DEFAULT_TEST_CSV)
    ap.add_argument("--out_dir", type=str,
                    default="/rna/exp/037.casp_RNAPro/eval/out/pdbs")
    ap.add_argument("--seed", type=int, default=None,
                    help="(deprecated) Ignored in the multi-seed version. All seed_*/ are auto-listed.")
    ap.add_argument("--only", type=str, default=None)
    args = ap.parse_args()

    # dtype={'target_id': str}: prevents '9E74' in a 1-row CSV from being misinferred as float 9e+74
    df = pd.read_csv(args.test_csv, dtype={'target_id': str}).set_index("target_id")

    # Process only targets present under rnapro_out (with seed_*/ subdir)
    existing = [p.name for p in sorted(Path(args.rnapro_out).iterdir())
                if p.is_dir() and p.name not in ("ERR",) and p.name in df.index
                and find_target_seed_dirs(args.rnapro_out, p.name)]
    if args.only:
        existing = [args.only]

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Converting {len(existing)} target(s) -> {args.out_dir}")
    for tid in existing:
        process_target(tid, df.loc[tid], args.rnapro_out, args.out_dir)


if __name__ == "__main__":
    main()
