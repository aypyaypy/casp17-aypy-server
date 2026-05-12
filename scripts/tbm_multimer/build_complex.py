#!/usr/bin/env python3
"""tbm_multimer (case C: complex-template TBM) build script — self-contained.

For each R-multimer query target (multiple RNA chains):
1. Split the concat sequence into per-chain seqs via stoichiometry + all_sequences.
2. Search the template pool for multi-chain templates whose chains best cover
   the query chains via Hungarian assignment on pairwise alignment scores.
3. Load the entire template CIF (all chains) and copy atoms per chain in the
   template's NATIVE frame — preserving inter-chain geometry (the case-C
   strength).
4. Apply per-chain gap fill, recenter on PDB overflow, write multi-chain PDB.

Writes per-model PDBs at `out/<target_id>/raw/model_{1..5}.pdb`.

External data paths (resolved via KAGGLE_DATA_DIR env var, fallback /kaggle/input/stanford-rna-3d-folding-2):
  - ${KAGGLE_DATA_DIR}/PDB_RNA/<pdb_id>.cif
  - ${KAGGLE_DATA_DIR}/{train,validation,test}_{sequences,labels}.csv
  - <01_root>/vendor/rna-tools/rna_tools/data/{A,C,G,U}.pdb
      : ideal base reference PDBs (from rna-tools project, vendored under
        01/vendor/ — see 01/setup.sh for the git-clone instruction)

Dependencies (pip): numpy, pandas, biopython, biotite, scipy
"""

from __future__ import annotations

import argparse
import functools
import gc
import os
import re
import sys
import time
from dataclasses import dataclass, field
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from Bio.Align import PairwiseAligner
from biotite.structure import AtomArray
from biotite.structure.io import pdbx

try:
    from scipy.optimize import linear_sum_assignment
except ImportError:
    linear_sum_assignment = None  # fallback to greedy


# =============================================================================
# Constants
# =============================================================================

THIS_DIR = os.path.dirname(os.path.abspath(__file__))

BACKBONE_12: tuple[str, ...] = (
    "P", "OP1", "OP2",
    "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
    "C2'", "O2'", "C1'",
)

BASE_ATOMS: dict[str, tuple[str, ...]] = {
    "A": ("N9", "C8", "N7", "C5", "C6", "N6", "N1", "C2", "N3", "C4"),
    "G": ("N9", "C8", "N7", "C5", "C6", "O6", "N1", "C2", "N2", "N3", "C4"),
    "C": ("N1", "C2", "O2", "N3", "C4", "N4", "C5", "C6"),
    "U": ("N1", "C2", "O2", "N3", "C4", "O4", "C5", "C6"),
}

ATOM_ORDER: dict[str, tuple[str, ...]] = {
    base: BACKBONE_12 + BASE_ATOMS[base] for base in "ACGU"
}

EXPECTED_ATOM_COUNT = {b: len(ATOM_ORDER[b]) for b in "ACGU"}

# Kaggle dataset root (env-overridable for portability across environments).
KAGGLE_DATA_DIR = os.environ.get("KAGGLE_DATA_DIR", "/kaggle/input/stanford-rna-3d-folding-2")
PDB_RNA_DIR = f"{KAGGLE_DATA_DIR}/PDB_RNA"
REF_PATH = os.path.abspath(os.path.join(
    THIS_DIR, "..", "..", "vendor", "rna-tools", "rna_tools", "data",
))
DEFAULT_TEST_SEQS_CSV = f"{KAGGLE_DATA_DIR}/test_sequences.csv"
DEFAULT_TRAIN_SEQS_CSV = f"{KAGGLE_DATA_DIR}/train_sequences.csv"
DEFAULT_TRAIN_LABELS_CSV = f"{KAGGLE_DATA_DIR}/train_labels.csv"
DEFAULT_VAL_SEQS_CSV = f"{KAGGLE_DATA_DIR}/validation_sequences.csv"
DEFAULT_VAL_LABELS_CSV = f"{KAGGLE_DATA_DIR}/validation_labels.csv"

CANONICAL_RES = {"A", "C", "G", "U"}
NA_CHARS = set("ACGUTNX")  # nucleic acid 1-letter codes (for entity classification)

PDB_COORD_LIMIT = 999.0

# For gap_fill
SUGAR_RING = (
    "P", "OP1", "OP2",
    "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
    "C2'", "O2'", "C1'",
)
RPR_ANCHOR = ("O4'", "C2'", "C1'")
GAP_SPACING = 5.95
DEFAULT_DIR = np.array([GAP_SPACING, 0.0, 0.0])


# =============================================================================
# ResidueBuffer + multi-chain PDB writer (inlined from /039/036/02/common/pdb_io.py)
# =============================================================================

@dataclass
class ResidueBuffer:
    res_id: int
    res_name: str
    atoms: dict[str, np.ndarray] = field(default_factory=dict)


def _element_from_atom_name(name: str) -> str:
    for c in name:
        if c.isalpha():
            return c
    return "X"


def _format_atom_name(name: str) -> str:
    if len(name) >= 4:
        return name[:4]
    if len(name) == 1:
        return f" {name}  "
    if len(name) == 2 and name[0].isalpha() and name[1].isdigit():
        return f" {name} "
    if len(name) == 2 and name.isalpha():
        return f" {name} "
    if len(name) == 3:
        if name[0].isalpha():
            return f" {name}"
    return f"{name:<4s}"


def write_pdb_multichain(
    chains: Iterable[tuple[str, Iterable[ResidueBuffer]]],
    path: str,
    model_num: int | None = None,
    restart_res_id_per_chain: bool = True,
) -> None:
    """Write a multi-chain PDB file.

    Args:
        chains: iterable of (chain_id, residues) pairs. Chain order preserved;
            each chain gets a TER record at its end.
        restart_res_id_per_chain: if True (CASP RNA convention), residue
            numbering restarts at 1 within each chain.
    """
    lines: list[str] = []
    if model_num is not None:
        lines.append(f"MODEL     {model_num:>4d}")

    atom_serial = 1
    last_residue = None
    last_chain_id = None
    for chain_id, residues in chains:
        residues = list(residues)
        for local_idx, r in enumerate(residues, start=1):
            order = ATOM_ORDER.get(r.res_name, ())
            resid_out = local_idx if restart_res_id_per_chain else r.res_id
            for aname in order:
                if aname not in r.atoms:
                    continue
                xyz = r.atoms[aname]
                element = _element_from_atom_name(aname)
                formatted_name = _format_atom_name(aname)
                lines.append(
                    f"ATOM  {atom_serial:>5d} {formatted_name} {r.res_name:>3s} "
                    f"{chain_id:>1s}{resid_out:>4d}    "
                    f"{xyz[0]:>8.3f}{xyz[1]:>8.3f}{xyz[2]:>8.3f}"
                    f"{1.00:>6.2f}{0.00:>6.2f}"
                    f"          "
                    f"{element:>2s}"
                )
                atom_serial += 1
            last_residue = r
            last_chain_id = chain_id
        if last_residue is not None:
            resid_for_ter = (
                len(residues) if restart_res_id_per_chain else last_residue.res_id
            )
            lines.append(
                f"TER   {atom_serial:>5d}      {last_residue.res_name:>3s} "
                f"{last_chain_id:>1s}{resid_for_ter:>4d}"
            )
            atom_serial += 1

    if model_num is not None:
        lines.append("ENDMDL")
    lines.append("END")

    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


# =============================================================================
# Ideal base refs + Kabsch (inlined from /039/035/common/nucleotide_refs.py)
# =============================================================================

def _parse_pdb_atoms(path: str) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}
    with open(path) as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            atom_name = line[12:16].strip()
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue
            result[atom_name] = np.array([x, y, z], dtype=np.float64)
    return result


@functools.cache
def load_ref(base: str) -> dict[str, np.ndarray]:
    if base not in ("A", "C", "G", "U"):
        raise ValueError(f"unknown base: {base}")
    path = os.path.join(REF_PATH, f"{base}.pdb")
    atoms = _parse_pdb_atoms(path)
    for required in ("O4'", "C2'", "C1'"):
        if required not in atoms:
            raise RuntimeError(f"reference {base}.pdb missing anchor {required}")
    return atoms


def kabsch_3point(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    assert src.shape == (3, 3) and dst.shape == (3, 3)
    c_src = src.mean(axis=0)
    c_dst = dst.mean(axis=0)
    S = src - c_src
    D = dst - c_dst
    H = S.T @ D
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    diag = np.diag([1.0, 1.0, d])
    R = Vt.T @ diag @ U.T
    t = c_dst - c_src @ R.T
    return R, t


def place_ideal_base(
    template_backbone: dict[str, np.ndarray],
    query_base: str,
) -> dict[str, np.ndarray]:
    if query_base not in BASE_ATOMS:
        raise ValueError(f"unknown base: {query_base}")
    anchors = ("O4'", "C2'", "C1'")
    for a in anchors:
        if a not in template_backbone:
            raise KeyError(f"template backbone missing anchor atom {a}")
    dst = np.stack([template_backbone[a] for a in anchors], axis=0)
    ref = load_ref(query_base)
    src = np.stack([ref[a] for a in anchors], axis=0)
    R, t = kabsch_3point(src, dst)
    base_atoms = BASE_ATOMS[query_base]
    placed: dict[str, np.ndarray] = {}
    for name in base_atoms:
        if name not in ref:
            continue
        placed[name] = ref[name] @ R.T + t
    return placed


# =============================================================================
# Biopython aligner (inlined from /039/035/common/aligner.py)
# =============================================================================

def make_aligner() -> PairwiseAligner:
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2
    aligner.mismatch_score = -1.5
    aligner.open_gap_score = -8
    aligner.extend_gap_score = -0.4
    aligner.query_left_open_gap_score = -8
    aligner.query_left_extend_gap_score = -0.4
    aligner.query_right_open_gap_score = -8
    aligner.query_right_extend_gap_score = -0.4
    aligner.target_left_open_gap_score = -8
    aligner.target_left_extend_gap_score = -0.4
    aligner.target_right_open_gap_score = -8
    aligner.target_right_extend_gap_score = -0.4
    return aligner


def align_pair(query_seq: str, template_seq: str, aligner: PairwiseAligner | None = None):
    if aligner is None:
        aligner = make_aligner()
    return next(iter(aligner.align(query_seq, template_seq)))


# =============================================================================
# Template mmCIF I/O (inlined + extended from /039/035/common/template_io.py)
# =============================================================================

def load_template_entity(
    pdb_id: str,
    entity_id: str,
    nmr_model: int = 1,
    cif_dir: str = PDB_RNA_DIR,
) -> AtomArray:
    """Load AtomArray for one RNA entity (single-chain). Used by /tbm_single/."""
    path = os.path.join(cif_dir, f"{pdb_id.lower()}.cif")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    cif = pdbx.CIFFile.read(path)
    arr = pdbx.get_structure(
        cif, model=nmr_model,
        extra_fields=["label_asym_id", "auth_asym_id", "label_entity_id", "occupancy"],
    )
    mask = np.array([str(e) == str(entity_id) for e in arr.label_entity_id])
    arr = arr[mask]
    if len(arr) == 0:
        raise ValueError(f"entity_id={entity_id} not found in {pdb_id}")
    first_copy = sorted(set(arr.auth_asym_id))[0]
    arr = arr[arr.auth_asym_id == first_copy]
    if hasattr(arr, "hetero"):
        arr = arr[~arr.hetero]
    canonical_mask = np.array([r in CANONICAL_RES for r in arr.res_name])
    arr = arr[canonical_mask]
    arr = arr[arr.element != "H"]
    return arr


def _load_full_cif(pdb_id: str, nmr_model: int = 1, cif_dir: str = PDB_RNA_DIR):
    """Load the whole CIF (all chains) — for multi-chain template lookup."""
    path = os.path.join(cif_dir, f"{pdb_id.lower()}.cif")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    cif = pdbx.CIFFile.read(path)
    arr = pdbx.get_structure(
        cif, model=nmr_model,
        extra_fields=["label_asym_id", "auth_asym_id", "label_entity_id", "occupancy"],
    )
    return arr


def _filter_chain(arr, auth_asym_id: str):
    """Restrict AtomArray to one auth_asym_id, canonical RNA, no HETATM, no H."""
    sub = arr[arr.auth_asym_id == auth_asym_id]
    if len(sub) == 0:
        return sub
    if hasattr(sub, "hetero"):
        sub = sub[~sub.hetero]
    canonical_mask = np.array(
        [r in CANONICAL_RES for r in sub.res_name], dtype=bool,
    )
    sub = sub[canonical_mask]
    sub = sub[sub.element != "H"]
    return sub


def template_sequence(arr: AtomArray) -> tuple[str, np.ndarray]:
    seen: list[tuple[int, str]] = []
    seen_ids: set[int] = set()
    for rid, rname in zip(arr.res_id, arr.res_name):
        rid_i = int(rid)
        if rid_i in seen_ids:
            continue
        seen_ids.add(rid_i)
        seen.append((rid_i, rname))
    res_ids = np.array([r[0] for r in seen], dtype=np.int64)
    letters = [r[1] for r in seen]
    seq = "".join(letters)
    return seq, res_ids


def residue_atoms(arr: AtomArray, res_id: int) -> AtomArray:
    mask = arr.res_id == res_id
    return arr[mask]


def _chain_residues_by_rid(sub) -> tuple[str, np.ndarray, dict]:
    """Return (seq, res_ids, by_res) for one chain AtomArray."""
    if len(sub) == 0:
        return "", np.array([], dtype=np.int64), {}
    seq, res_ids = template_sequence(sub)
    by_res: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for rid in res_ids:
        ra = residue_atoms(sub, int(rid))
        by_res[int(rid)] = (ra.atom_name, ra.coord)
    return seq, res_ids, by_res


# =============================================================================
# Gap filling (inlined from /039/035/common/gap_fill.py)
# =============================================================================

def _chain_vector(residues: list[ResidueBuffer]) -> np.ndarray:
    c1 = [r.atoms.get("C1'") for r in residues]
    for i in range(len(residues) - 1):
        if c1[i] is not None and c1[i + 1] is not None:
            return c1[i + 1] - c1[i]
    return DEFAULT_DIR


def fill_gaps_with_sugar(residues: list[ResidueBuffer]) -> list[ResidueBuffer]:
    n = len(residues)
    chain_vec = _chain_vector(residues)

    def is_eligible_donor(r: ResidueBuffer) -> bool:
        return all(a in r.atoms for a in RPR_ANCHOR)

    def has_full_bb(r: ResidueBuffer) -> bool:
        return all(a in r.atoms for a in SUGAR_RING)

    for i in range(n):
        target = residues[i]
        missing = [a for a in SUGAR_RING if a not in target.atoms]
        if not missing:
            continue
        donor_idx = -1
        for off in range(1, n):
            left = i - off
            right = i + off
            if left >= 0 and has_full_bb(residues[left]):
                donor_idx = left
                break
            if right < n and has_full_bb(residues[right]):
                donor_idx = right
                break
        if donor_idx < 0:
            for off in range(1, n):
                left = i - off
                right = i + off
                if left >= 0 and is_eligible_donor(residues[left]):
                    donor_idx = left
                    break
                if right < n and is_eligible_donor(residues[right]):
                    donor_idx = right
                    break
        if donor_idx < 0:
            if "C1'" not in target.atoms:
                target.atoms["C1'"] = np.array([i * GAP_SPACING, 0.0, 0.0])
            continue
        shift = (i - donor_idx) * chain_vec
        donor_atoms = residues[donor_idx].atoms
        for name in missing:
            if name in donor_atoms:
                target.atoms[name] = donor_atoms[name] + shift
    return residues


fill_gaps_with_c1 = fill_gaps_with_sugar


# =============================================================================
# Validation data + train index (inlined from build_v1.py)
# =============================================================================

def get_validation_data(
    val_seqs_csv: str = DEFAULT_VAL_SEQS_CSV,
    val_labels_csv: str = DEFAULT_VAL_LABELS_CSV,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (val_seqs, val_labels) with NMR multi-conformation expanded."""
    val_seqs = pd.read_csv(val_seqs_csv)
    val_labels = pd.read_csv(val_labels_csv)
    coord_cols = [f"{s}_{i}" for i in range(1, 21) for s in ["x", "y", "z"]]
    val_labels = val_labels[["ID", "resname", "resid"] + coord_cols]
    val_labels[coord_cols] = val_labels[coord_cols].mask(
        val_labels[coord_cols].abs() >= 1000, np.nan
    )
    val_labels["target_id"] = val_labels["ID"].apply(lambda x: x.split("_")[0])
    seq_stack = []
    labels_stack = []
    assert val_seqs.target_id.nunique() == len(val_seqs)
    for target_id in val_seqs.target_id:
        df_g = val_labels[val_labels.target_id == target_id]
        for n_struc in range(1, 12):
            if df_g[f"x_{n_struc + 1}"].notna().sum() == 0:
                break
        if n_struc == 1:
            labels_stack.append(df_g[["ID", "resname", "resid", "x_1", "y_1", "z_1"]])
            seq_stack.append(val_seqs[val_seqs.target_id == target_id])
            continue
        for struc_id in range(1, n_struc + 1):
            target_id_mod = f"{target_id}.{struc_id}"
            _row = val_seqs[val_seqs.target_id == target_id].copy()
            _row["target_id"] = target_id_mod
            seq_stack.append(_row)
            coords = df_g[[f"x_{struc_id}", f"y_{struc_id}", f"z_{struc_id}"]]
            df_g_mod = df_g[["ID", "resname", "resid", "x_1", "y_1", "z_1"]].copy()
            df_g_mod[["x_1", "y_1", "z_1"]] = coords.values
            df_g_mod["ID"] = [f"{target_id_mod}_{i + 1}" for i in range(len(df_g_mod))]
            labels_stack.append(df_g_mod)
    seq_stack = pd.concat(seq_stack).reset_index(drop=True)
    labels_stack = pd.concat(labels_stack).reset_index(drop=True)
    return seq_stack, labels_stack


def parse_rna_entity_id(all_sequences: str, target_seq: str) -> str | None:
    if not isinstance(all_sequences, str):
        return None
    blocks: list[tuple[str, str, str]] = []
    current_header = None
    current_seq: list[str] = []
    for line in all_sequences.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if current_header is not None:
                blocks.append((*current_header, "".join(current_seq)))
            m = re.match(r">(\w+)_(\d+)\|[^|]*\|([^|]+)\|?", line)
            if m:
                current_header = (m.group(2), m.group(3))
            else:
                current_header = ("?", "")
            current_seq = []
        else:
            current_seq.append(line)
    if current_header is not None:
        blocks.append((*current_header, "".join(current_seq)))
    rna_blocks = [
        (eid, desc, seq) for (eid, desc, seq) in blocks
        if "RNA" in desc.upper() and "DNA" not in desc.upper()
    ]
    if not rna_blocks:
        rna_blocks = [
            (eid, desc, seq) for (eid, desc, seq) in blocks
            if set(seq).issubset(set("ACGU"))
        ]
    if not rna_blocks:
        return None
    for eid, _, seq in rna_blocks:
        if seq == target_seq:
            return eid
    for eid, _, seq in rna_blocks:
        if target_seq.startswith(seq):
            return eid
    for eid, _, seq in rna_blocks:
        if seq in target_seq:
            return eid
    return rna_blocks[0][0]


def _process_labels_c1(labels_df: pd.DataFrame) -> dict[str, np.ndarray]:
    coords_dict: dict[str, np.ndarray] = {}
    prefixes = labels_df["ID"].str.rsplit("_", n=1).str[0]
    for id_prefix, group in labels_df.groupby(prefixes):
        coords_dict[id_prefix] = (
            group.sort_values("resid")[["x_1", "y_1", "z_1"]].values
        )
    return coords_dict


def build_train_index(
    train_seqs_csv: str = DEFAULT_TRAIN_SEQS_CSV,
    train_labels_csv: str = DEFAULT_TRAIN_LABELS_CSV,
    val_seqs_csv: str = DEFAULT_VAL_SEQS_CSV,
    val_labels_csv: str = DEFAULT_VAL_LABELS_CSV,
    include_val: bool = True,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, tuple[str, str]]]:
    train_seqs = pd.read_csv(train_seqs_csv)
    train_labels = pd.read_csv(train_labels_csv)
    if include_val:
        val_seqs, val_labels = get_validation_data(val_seqs_csv, val_labels_csv)
        train_seqs = pd.concat([train_seqs, val_seqs]).reset_index(drop=True)
        val_coords = _process_labels_c1(val_labels)
    else:
        val_coords = {}
    train_coords_dict = _process_labels_c1(train_labels)
    del train_labels
    gc.collect()
    train_coords_dict.update(val_coords)
    del val_coords
    gc.collect()
    train_pdbid_map: dict[str, tuple[str, str]] = {}
    for _, row in train_seqs.iterrows():
        tid = str(row["target_id"])
        pdb_base = tid.split(".", 1)[0]
        eid = parse_rna_entity_id(row.get("all_sequences", ""), row["sequence"])
        if eid is None:
            eid = "1"
        train_pdbid_map[tid] = (pdb_base, eid)
    return train_seqs, train_coords_dict, train_pdbid_map


# =============================================================================
# Stoichiometry parsing (inlined from /039/036/02/common/stoichiometry.py)
# =============================================================================

_STOICH_TOKEN_RE = re.compile(r"^([A-Za-z]+):(\d+)$")


def parse_stoichiometry(stoich_str: str) -> list[tuple[str, int]]:
    """'B:1;A:1' -> [('B', 1), ('A', 1)]"""
    if not isinstance(stoich_str, str) or not stoich_str.strip():
        return []
    out: list[tuple[str, int]] = []
    for tok in stoich_str.split(";"):
        tok = tok.strip()
        m = _STOICH_TOKEN_RE.match(tok)
        if not m:
            continue
        out.append((m.group(1), int(m.group(2))))
    return out


def _parse_fasta_blocks(all_sequences: str) -> list[tuple[str, str, str]]:
    """[(entity_id, description, sequence), ...]"""
    if not isinstance(all_sequences, str):
        return []
    blocks: list[tuple[str, str, str]] = []
    cur_eid: Optional[str] = None
    cur_desc: str = ""
    cur_seq: list[str] = []
    for line in all_sequences.splitlines():
        line = line.rstrip()
        if line.startswith(">"):
            if cur_eid is not None:
                blocks.append((cur_eid, cur_desc, "".join(cur_seq)))
            m = re.match(r">(\w+)_(\d+)\|([^|]*)\|([^|]+)\|?", line)
            if m:
                cur_eid = m.group(2)
                cur_desc = m.group(4)
            else:
                cur_eid = "?"
                cur_desc = ""
            cur_seq = []
        else:
            if cur_eid is not None:
                cur_seq.append(line)
    if cur_eid is not None:
        blocks.append((cur_eid, cur_desc, "".join(cur_seq)))
    return blocks


def _is_rna_block(desc: str, seq: str) -> bool:
    du = desc.upper()
    if "RNA" in du and "DNA" not in du:
        return True
    su = seq.upper()
    if not su:
        return False
    if "T" in su:
        return False
    return all(c in "ACGUN" for c in su[:500])


def parse_stoichiometry_chains(
    stoich_str: str,
    concat_seq: str,
    all_sequences: str,
) -> list[tuple[str, str, int, int]]:
    """Decode concat_seq into per-chain layout.

    Returns [(chain_id_out, entity_label, start, end)] with chain_id_out
    numbered "0","1","2",... in order of occurrence in concat_seq.
    """
    n_total = len(concat_seq)
    tokens = parse_stoichiometry(stoich_str)

    # Homomer fast path
    if len(tokens) == 1:
        label, n = tokens[0]
        if n == 0 or n_total % n != 0:
            raise ValueError(
                f"stoichiometry {stoich_str!r} implies {n} copies but "
                f"concat_seq length {n_total} is not divisible"
            )
        L = n_total // n
        return [(str(i), label, i * L, (i + 1) * L) for i in range(n)]

    # Hetero: greedy match against FASTA RNA entities
    blocks = _parse_fasta_blocks(all_sequences)
    rna_blocks = [
        (eid, desc, seq) for (eid, desc, seq) in blocks
        if _is_rna_block(desc, seq)
    ]
    entity_seq: dict[str, str] = {eid: seq for eid, _, seq in rna_blocks}
    expected_chains: list[str] = []
    for label, n in tokens:
        expected_chains.extend([label] * n)
    if not expected_chains:
        raise ValueError(f"empty stoichiometry: {stoich_str!r}")
    chains_out: list[tuple[str, str, int, int]] = []
    cursor = 0
    chain_idx = 0
    ordered = sorted(entity_seq.items(), key=lambda kv: -len(kv[1]))
    while cursor < n_total and chain_idx < len(expected_chains):
        placed = False
        for eid, seq in ordered:
            if seq and concat_seq.startswith(seq, cursor):
                start = cursor
                end = cursor + len(seq)
                chains_out.append((str(chain_idx), eid, start, end))
                cursor = end
                chain_idx += 1
                placed = True
                break
        if not placed:
            raise ValueError(
                f"cannot match concat_seq[{cursor}:] against any RNA entity "
                f"for stoichiometry {stoich_str!r}"
            )
    if cursor != n_total:
        raise ValueError(
            f"after matching, cursor={cursor} but concat_seq length={n_total}"
        )
    if len(chains_out) != len(expected_chains):
        raise ValueError(
            f"matched {len(chains_out)} chains but stoichiometry expects "
            f"{len(expected_chains)}"
        )
    return chains_out


# =============================================================================
# Complex template search (inlined from /039/036/02/common/complex_search.py)
# =============================================================================

_FASTA_HEADER_RE = re.compile(r">(\w+)_(\d+)\|([^|]*)\|([^|]+)\|?")


def parse_all_sequences_fasta(all_sequences: str) -> list[tuple[str, str, str]]:
    """[(entity_id, chain_field, sequence), ...] from FASTA blob.

    chain_field is the raw 2nd column (e.g. 'Chains A[auth C], C[auth D]').
    """
    if not isinstance(all_sequences, str):
        return []
    blocks: list[tuple[str, str, str]] = []
    cur_eid: Optional[str] = None
    cur_chain: str = ""
    cur_seq: list[str] = []
    for line in all_sequences.splitlines():
        line = line.rstrip()
        if line.startswith(">"):
            if cur_eid is not None:
                blocks.append((cur_eid, cur_chain, "".join(cur_seq)))
            m = _FASTA_HEADER_RE.match(line)
            if m:
                cur_eid = m.group(2)
                cur_chain = m.group(3)
            else:
                cur_eid = "?"
                cur_chain = ""
            cur_seq = []
        else:
            if cur_eid is not None:
                cur_seq.append(line)
    if cur_eid is not None:
        blocks.append((cur_eid, cur_chain, "".join(cur_seq)))
    return blocks


def _is_rna_chain(seq: str) -> bool:
    """Heuristic: protein has E/F/I/L/K/M/P/Q/W/Y; DNA has T but no U."""
    if not seq:
        return False
    su = seq.upper()
    if any(c in set("EFILKMPQWY") for c in su):
        return False
    if "T" in su and "U" not in su:
        return False
    return all(c in set("ACGUN") for c in su[:500])


def _extract_chain_ids(chain_field: str) -> list[str]:
    """'Chains A[auth C], C[auth D]' -> ['C', 'D']"""
    s = re.sub(r"^Chains?\s+", "", chain_field or "")
    parts = [p.strip() for p in s.split(",") if p.strip()]
    ids: list[str] = []
    for p in parts:
        m = re.search(r"\[auth\s+([^\]]+)\]", p)
        if m:
            ids.append(m.group(1).strip())
        else:
            token = p.split()[0]
            ids.append(token)
    seen = set()
    dedup = []
    for i in ids:
        if i not in seen:
            dedup.append(i)
            seen.add(i)
    return dedup


def template_chain_catalog(all_sequences: str) -> list[tuple[str, str, str]]:
    """[(auth_asym_id, entity_id, sequence), ...] for RNA chains only."""
    out: list[tuple[str, str, str]] = []
    for eid, chain_field, seq in parse_all_sequences_fasta(all_sequences):
        if not _is_rna_chain(seq):
            continue
        for auth in _extract_chain_ids(chain_field):
            out.append((auth, eid, seq))
    return out


def _normalized_score(q: str, t: str, aligner) -> float:
    raw = aligner.score(q, t)
    denom = 2 * min(len(q), len(t))
    if denom == 0:
        return 0.0
    return float(raw) / denom


def _greedy_assign(cost_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fallback greedy when scipy is unavailable."""
    nq = cost_matrix.shape[0]
    used_t: set[int] = set()
    row_ind = np.arange(nq)
    col_ind = np.full(nq, -1, dtype=int)
    order = np.argsort(cost_matrix.min(axis=1))
    for qi in order:
        cands = np.argsort(cost_matrix[qi])
        for t in cands:
            if int(t) not in used_t:
                col_ind[qi] = int(t)
                used_t.add(int(t))
                break
    return row_ind, col_ind


def _assign(cost_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if linear_sum_assignment is not None:
        return linear_sum_assignment(cost_matrix)
    return _greedy_assign(cost_matrix)


def find_complex_templates(
    query_chain_seqs: list[str],
    train_seqs_df: pd.DataFrame,
    aligner,
    top_n: int = 5,
    len_tol: float = 0.5,  # old 0.3 rejected all candidates for R2303 etc.; relaxed to 0.5 to match john
    exclude_target_ids: tuple[str, ...] = (),
    exclude_pdb_base: tuple[str, ...] = (),
) -> list[dict]:
    """Hungarian-best query<->template chain matching across template pool."""
    nq = len(query_chain_seqs)
    q_lens = [len(s) for s in query_chain_seqs]
    results: list[dict] = []

    for _, row in train_seqs_df.iterrows():
        tid = str(row["target_id"])
        if tid in exclude_target_ids:
            continue
        base = tid.split(".", 1)[0]
        if base in exclude_pdb_base:
            continue
        all_seqs = row.get("all_sequences", "")
        tpl_chains = template_chain_catalog(all_seqs)
        if len(tpl_chains) < nq:
            continue
        # length pre-filter
        usable = False
        for ql in q_lens:
            for _, _, ts in tpl_chains:
                if abs(len(ts) - ql) / max(len(ts), ql, 1) <= len_tol:
                    usable = True
                    break
            if usable:
                break
        if not usable:
            continue
        nt = len(tpl_chains)
        cost = np.zeros((nq, nt), dtype=np.float64)
        for qi, qseq in enumerate(query_chain_seqs):
            for ti, (_, _, tseq) in enumerate(tpl_chains):
                if abs(len(tseq) - len(qseq)) / max(len(tseq), len(qseq), 1) > len_tol:
                    cost[qi, ti] = 1e6
                else:
                    cost[qi, ti] = -_normalized_score(qseq, tseq, aligner)
        if (cost.min(axis=1) >= 1e5).any():
            continue
        row_idx, col_idx = _assign(cost)
        per_chain = [-cost[r, c] for r, c in zip(row_idx, col_idx)]
        total = float(np.sum(per_chain))
        mn = float(np.min(per_chain))
        results.append({
            "target_id": tid,
            "total_score": total,
            "min_score": mn,
            "assignment": list(zip(map(int, row_idx), map(int, col_idx))),
            "tpl_chains": tpl_chains,
        })

    results.sort(key=lambda x: (x["total_score"], x["min_score"]), reverse=True)
    return results[:top_n]


# =============================================================================
# R-multimer target classification (dynamic detection, no allowlist)
# =============================================================================

def _classify_partner_chain(seq: str) -> str:
    """Decide partner kind from the sequence's character composition."""
    if len(set(seq) - NA_CHARS) > 0:
        return "protein"
    if "U" not in seq:
        return "dna"
    return "rna.partner"


def is_r_multimer(row: pd.Series) -> bool:
    """Whether one row in test_sequences.csv is R-multimer (RNA-only multi-chain).

    Rules:
      - No protein/DNA partner (excludes M-targets)
      - RNA chain count (sum of stoichiometry copies) >= 2
    """
    all_seqs = row.get("all_sequences", "")
    stoich = str(row.get("stoichiometry", ""))
    parsed = _parse_fasta_blocks(all_seqs)
    sto_cnt = {k: v for k, v in parse_stoichiometry(stoich)}
    n_rna_chains = 0
    has_partner = False
    for eid_or_label, _desc_or_chain, seq in parsed:
        # The FASTA cur_eid (= entity_id from regex group) does not directly
        # match the stoichiometry symbol, so partner classification uses the
        # sequence content.
        is_rna = _is_rna_block(_desc_or_chain, seq)
        if not is_rna:
            partner_kind = _classify_partner_chain(seq)
            if partner_kind in ("protein", "dna"):
                has_partner = True
        # rna.partner is also counted as RNA, but if it is not in the
        # stoichiometry it counts as 1 (partner copy)
    if has_partner:
        return False
    # Total RNA chain copies = sum of stoichiometry values (RNA-only target)
    total_rna_chains = sum(sto_cnt.values())
    return total_rna_chains >= 2


# =============================================================================
# Per-chain atom transfer (inlined from /039/036/02/build_complex.py)
# =============================================================================

def build_chain_from_template(
    query_sub_seq: str,
    tpl_chain_arr,
    aligner,
) -> tuple[list[ResidueBuffer], dict]:
    """Per-query-chain alignment + atom copy. Coords stay in template's native frame."""
    stats = {"match": 0, "mismatch": 0, "gap": 0}
    tpl_seq, tpl_res_ids, by_res = _chain_residues_by_rid(tpl_chain_arr)
    residues = [
        ResidueBuffer(res_id=i + 1, res_name=query_sub_seq[i], atoms={})
        for i in range(len(query_sub_seq))
    ]
    if not tpl_seq:
        stats["gap"] = len(query_sub_seq)
        return residues, stats

    alignment = align_pair(query_sub_seq, tpl_seq, aligner=aligner)
    for (q_start, q_end), (t_start, t_end) in zip(*alignment.aligned):
        for q_off in range(q_end - q_start):
            qi, ti = q_start + q_off, t_start + q_off
            aname_arr, coord_arr = by_res[int(tpl_res_ids[ti])]
            atoms = {a: c for a, c in zip(aname_arr, coord_arr)}
            if query_sub_seq[qi] == tpl_seq[ti]:
                required = BASE_ATOMS[query_sub_seq[qi]]
                has_full_base = all(a in atoms for a in required)
                if has_full_base:
                    residues[qi].atoms = atoms
                    stats["match"] += 1
                else:
                    residues[qi].atoms = {
                        a: atoms[a] for a in BACKBONE_12 if a in atoms
                    }
                    stats["mismatch"] += 1
            else:
                residues[qi].atoms = {
                    a: atoms[a] for a in BACKBONE_12 if a in atoms
                }
                stats["mismatch"] += 1
    stats["gap"] = sum(1 for r in residues if not r.atoms)
    return residues, stats


def build_model_complex(
    query_seq: str,
    chains_plan: list[tuple[str, str, int, int]],
    template_record: dict,
    train_pdbid_map: dict[str, tuple[str, str]],
    aligner,
) -> tuple[list[ResidueBuffer], dict]:
    """Build one complex-template model.

    Loads template's full CIF and copies atoms per chain in native frame
    (preserves inter-chain geometry — case C strength).
    """
    tpl_tid = template_record["target_id"]
    pdb_id, _ = train_pdbid_map[tpl_tid]
    full_arr = _load_full_cif(pdb_id)

    assign_map = {
        qi: template_record["tpl_chains"][ti]
        for qi, ti in template_record["assignment"]
    }

    residues: list[ResidueBuffer] = [
        ResidueBuffer(res_id=i + 1, res_name=query_seq[i], atoms={})
        for i in range(len(query_seq))
    ]
    agg_stats = {"match": 0, "mismatch": 0, "gap": 0, "per_chain": []}

    for qi, (chain_id, _, start, end) in enumerate(chains_plan):
        q_sub = query_seq[start:end]
        if qi not in assign_map:
            per_chain_residues = [
                ResidueBuffer(res_id=i + 1, res_name=q_sub[i], atoms={})
                for i in range(len(q_sub))
            ]
            per_stats = {"match": 0, "mismatch": 0, "gap": len(q_sub)}
        else:
            auth, entity_id, _ = assign_map[qi]
            tpl_chain_arr = _filter_chain(full_arr, auth)
            per_chain_residues, per_stats = build_chain_from_template(
                q_sub, tpl_chain_arr, aligner,
            )
            per_stats["tpl_chain"] = f"{auth}(ent{entity_id})"
        for i, r in enumerate(per_chain_residues):
            residues[start + i] = ResidueBuffer(
                res_id=start + i + 1, res_name=r.res_name, atoms=r.atoms,
            )
        agg_stats["match"] += per_stats["match"]
        agg_stats["mismatch"] += per_stats["mismatch"]
        agg_stats["gap"] += per_stats["gap"]
        agg_stats["per_chain"].append({
            "query_chain": chain_id,
            "tpl_chain": per_stats.get("tpl_chain", "NONE"),
            **{k: per_stats[k] for k in ("match", "mismatch", "gap")},
        })

    return residues, agg_stats


# =============================================================================
# Linear fallback + utils
# =============================================================================

def build_linear_fallback_chained(
    query_seq: str,
    chains_plan: list[tuple[str, str, int, int]],
) -> list[ResidueBuffer]:
    """Per-chain grid placement (chains shifted along Y to separate visually)."""
    LOCAL_GAP_SPACING = 6.0
    Y_CHAIN_OFFSET = 100.0
    a_ref = load_ref("A")
    residues: list[ResidueBuffer] = []
    for chain_idx, (chain_id, _, start, end) in enumerate(chains_plan):
        L = end - start
        chain_y_shift = np.array([0.0, chain_idx * Y_CHAIN_OFFSET, 0.0])
        if L <= 300:
            local_pos = np.stack(
                [[i * LOCAL_GAP_SPACING, 0.0, 0.0] for i in range(L)]
            )
        else:
            side = int(np.ceil(L ** (1.0 / 3.0)))
            local_pos = np.empty((L, 3), dtype=np.float64)
            for i in range(L):
                ix = i % side
                iy = (i // side) % side
                iz = i // (side * side)
                local_pos[i] = np.array([ix, iy, iz]) * LOCAL_GAP_SPACING
            local_pos -= local_pos.mean(axis=0)
        for i in range(L):
            b = query_seq[start + i]
            shift = local_pos[i] + chain_y_shift
            backbone = {
                name: a_ref[name] + shift for name in BACKBONE_12 if name in a_ref
            }
            atoms = dict(backbone)
            if b in BASE_ATOMS:
                atoms.update(place_ideal_base(backbone, b))
            residues.append(
                ResidueBuffer(res_id=start + i + 1, res_name=b, atoms=atoms)
            )
    return residues


def apply_gap_fill_per_chain(
    residues: list[ResidueBuffer],
    chains_plan: list[tuple[str, str, int, int]],
) -> list[ResidueBuffer]:
    """Apply fill_gaps_with_sugar independently per chain (prevents cross-chain leakage)."""
    out: list[ResidueBuffer] = [None] * len(residues)  # type: ignore
    for _, _, start, end in chains_plan:
        sub = residues[start:end]
        sub = fill_gaps_with_c1(sub)
        for i, r in zip(range(start, end), sub):
            out[i] = r
    return out


def split_to_chains(
    residues: list[ResidueBuffer],
    chains_plan: list[tuple[str, str, int, int]],
) -> list[tuple[str, list[ResidueBuffer]]]:
    """Split a concatenated residue list per chain and renumber res_id to be chain-local."""
    out: list[tuple[str, list[ResidueBuffer]]] = []
    for chain_id, _, start, end in chains_plan:
        chain_residues = residues[start:end]
        renumbered = [
            ResidueBuffer(res_id=i + 1, res_name=r.res_name, atoms=r.atoms)
            for i, r in enumerate(chain_residues)
        ]
        out.append((chain_id, renumbered))
    return out


def recenter_if_overflow(residues: list[ResidueBuffer]) -> tuple[bool, bool]:
    """Shift to bbox center when coords exceed the PDB range +/-999 A.
    Returns (shifted, still_overflow)."""
    all_coords = np.stack([c for r in residues for c in r.atoms.values()]) \
        if any(r.atoms for r in residues) else np.empty((0, 3))
    if len(all_coords) == 0:
        return False, False
    shifted = False
    if float(np.abs(all_coords).max()) >= PDB_COORD_LIMIT:
        bbox_center = (all_coords.min(axis=0) + all_coords.max(axis=0)) / 2
        for r in residues:
            for name, xyz in r.atoms.items():
                r.atoms[name] = xyz - bbox_center
        all_coords = all_coords - bbox_center
        shifted = True
    still_overflow = float(np.abs(all_coords).max()) >= PDB_COORD_LIMIT
    return shifted, still_overflow


# =============================================================================
# Per-target processing
# =============================================================================

def process_target_multimer(
    target_id: str,
    query_seq: str,
    query_stoich: str,
    query_all_seqs: str,
    train_seqs_df: pd.DataFrame,
    train_pdbid_map: dict[str, tuple[str, str]],
    aligner,
    out_dir: str,
    n_models: int = 5,
    exclude_self: bool = True,
) -> dict:
    chains_plan = parse_stoichiometry_chains(
        query_stoich, query_seq, query_all_seqs
    )
    q_chain_seqs = [query_seq[s:e] for _, _, s, e in chains_plan]

    base_pdb = target_id.split(".", 1)[0]
    if exclude_self:
        excl_target_ids = (target_id,)
        excl_pdb_base = (base_pdb,)
    else:
        excl_target_ids = ()
        excl_pdb_base = ()
    tops = find_complex_templates(
        q_chain_seqs, train_seqs_df, aligner,
        top_n=n_models,
        exclude_target_ids=excl_target_ids,
        exclude_pdb_base=excl_pdb_base,
    )

    raw_dir = os.path.join(out_dir, target_id, "raw")
    os.makedirs(raw_dir, exist_ok=True)

    per_model_stats = []
    for model_idx in range(n_models):
        pdb_path = os.path.join(raw_dir, f"model_{model_idx + 1}.pdb")
        residues: list[ResidueBuffer] = []
        mstats: dict = {}
        tpl_tid = None
        if model_idx < len(tops):
            rec = tops[model_idx]
            tpl_tid = rec["target_id"]
            try:
                residues, agg = build_model_complex(
                    query_seq, chains_plan, rec, train_pdbid_map, aligner,
                )
                mstats = {
                    "template": tpl_tid,
                    "total_score": rec["total_score"],
                    "min_score": rec["min_score"],
                    "match": agg["match"],
                    "mismatch": agg["mismatch"],
                    "gap": agg["gap"],
                    "per_chain": agg["per_chain"],
                }
            except Exception as e:
                print(f"  [{target_id} m{model_idx + 1}] FAILED tpl {tpl_tid}: {e}")
                residues = build_linear_fallback_chained(query_seq, chains_plan)
                mstats = {
                    "template": f"FALLBACK_EXCEPT_{tpl_tid}",
                    "match": 0, "mismatch": 0, "gap": len(query_seq),
                }
        else:
            residues = build_linear_fallback_chained(query_seq, chains_plan)
            mstats = {
                "template": "FALLBACK_NO_TEMPLATE",
                "match": 0, "mismatch": 0, "gap": len(query_seq),
            }

        residues = apply_gap_fill_per_chain(residues, chains_plan)
        # Anchor check: every residue needs O4'/C2'/C1' (required by post-rpr)
        if any(
            not all(a in r.atoms for a in ("O4'", "C2'", "C1'"))
            for r in residues
        ):
            print(f"  [{target_id} m{model_idx + 1}] INSUFFICIENT_ANCHORS -- "
                  f"switching to linear fallback (tpl={tpl_tid})")
            residues = build_linear_fallback_chained(query_seq, chains_plan)
            residues = apply_gap_fill_per_chain(residues, chains_plan)
            mstats["template"] = f"FALLBACK_ANCHORS_{tpl_tid}"
            mstats["match"] = 0
            mstats["mismatch"] = 0
            mstats["gap"] = len(query_seq)

        shifted, still_overflow = recenter_if_overflow(residues)
        if shifted:
            mstats["recentered"] = True
        if still_overflow:
            print(f"  [{target_id} m{model_idx + 1}] OVERFLOW after shift -- "
                  f"switching to linear fallback (tpl={tpl_tid})")
            residues = build_linear_fallback_chained(query_seq, chains_plan)
            residues = apply_gap_fill_per_chain(residues, chains_plan)
            mstats["template"] = f"FALLBACK_OVERFLOW_{tpl_tid}"
            mstats["match"] = 0
            mstats["mismatch"] = 0
            mstats["gap"] = len(query_seq)

        chain_groups = split_to_chains(residues, chains_plan)
        write_pdb_multichain(chain_groups, pdb_path, restart_res_id_per_chain=True)
        mstats["n_chains"] = len(chain_groups)
        per_model_stats.append(mstats)

    return {
        "target_id": target_id,
        "models": per_model_stats,
        "n_residues": len(query_seq),
        "n_chains": len(chains_plan),
    }


# =============================================================================
# Entrypoint
# =============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default=None,
                    help="restrict to one target_id")
    ap.add_argument("--out_dir", type=str,
                    default=os.path.join(THIS_DIR, "out"))
    ap.add_argument("--test_seqs_csv", type=str, default=DEFAULT_TEST_SEQS_CSV)
    ap.add_argument("--train_seqs_csv", type=str, default=DEFAULT_TRAIN_SEQS_CSV)
    ap.add_argument("--train_labels_csv", type=str, default=DEFAULT_TRAIN_LABELS_CSV)
    ap.add_argument("--val_seqs_csv", type=str, default=DEFAULT_VAL_SEQS_CSV)
    ap.add_argument("--val_labels_csv", type=str, default=DEFAULT_VAL_LABELS_CSV)
    ap.add_argument("--exclude_self", "-es", type=eval, default=True,
                    help="Set to False to disable self-exclude and allow templates from the same PDB (debug only)"
                    )
    args = ap.parse_args()

    t0 = time.time()
    print("Loading test (query) + template pool (train + val augmentation)...")
    test_seqs = pd.read_csv(args.test_seqs_csv)

    # Filter to R-multimer (dynamic detection, no allowlist)
    multimer_mask = test_seqs.apply(is_r_multimer, axis=1)
    test_seqs_multimer = test_seqs[multimer_mask].reset_index(drop=True)

    if args.only:
        test_seqs_multimer = test_seqs_multimer[
            test_seqs_multimer.target_id == args.only
        ]
        if test_seqs_multimer.empty:
            raise SystemExit(
                f"target_id {args.only} not found in test_sequences.csv "
                f"(or not classified as R-multimer)"
            )

    train_seqs, _, train_pdbid_map = build_train_index(
        train_seqs_csv=args.train_seqs_csv,
        train_labels_csv=args.train_labels_csv,
        val_seqs_csv=args.val_seqs_csv,
        val_labels_csv=args.val_labels_csv,
        include_val=True,
    )
    aligner = make_aligner()

    print(f"  R-multimer targets to process: {len(test_seqs_multimer)}")
    print(f"  template pool: {len(train_seqs)}")
    print(f"  Hungarian backend: "
          f"{'scipy.linear_sum_assignment' if linear_sum_assignment else 'greedy'}")

    os.makedirs(args.out_dir, exist_ok=True)

    all_stats = []
    for idx, row in test_seqs_multimer.iterrows():
        tid = row["target_id"]
        t1 = time.time()
        try:
            stats = process_target_multimer(
                tid, row["sequence"], str(row["stoichiometry"]),
                row.get("all_sequences", ""),
                train_seqs, train_pdbid_map, aligner, args.out_dir,
                exclude_self=args.exclude_self,
            )
        except Exception as e:
            print(f"  [{idx:3d}] {tid:12s} CRASHED: {e}")
            continue
        dt = time.time() - t1
        templates = [m.get("template", "?") for m in stats["models"]]
        scores = [
            f"{m.get('total_score', 0):.2f}" if "total_score" in m else "NA"
            for m in stats["models"]
        ]
        print(f"  [{idx:3d}] {tid:12s} n_res={stats['n_residues']:4d} "
              f"n_chains={stats['n_chains']} dt={dt:5.1f}s  "
              f"templates={templates}  scores={scores}")
        all_stats.append(stats)

    # build_stats.csv
    rows = []
    for s in all_stats:
        n_chains = s["n_chains"]
        for i, m in enumerate(s["models"]):
            per_chain_json = str(m.get("per_chain", []))
            total = m.get("total_score")
            similarity = (
                float(total) / float(n_chains) if total is not None and n_chains > 0
                else 0.0
            )
            rows.append({
                "target_id": s["target_id"],
                "n_residues": s["n_residues"],
                "n_chains": n_chains,
                "model": i + 1,
                "template": m.get("template"),
                "similarity": similarity,
                "total_score": total,
                "min_score": m.get("min_score"),
                "match": m.get("match"),
                "mismatch": m.get("mismatch"),
                "gap": m.get("gap"),
                "recentered": m.get("recentered", False),
                "per_chain": per_chain_json,
            })
    df = pd.DataFrame(rows)
    csv_path = os.path.join(args.out_dir, "build_stats.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nWrote {csv_path}  ({len(df)} rows)")
    print(f"Total: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
