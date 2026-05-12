#!/usr/bin/env python3
"""Variant 1 — minimal full-atom TBM (self-contained, no common/ imports).

For each query val target, find top-5 similar templates in the training pool,
then for each template copy atoms residue-by-residue:
  - matched residue (same base): copy ALL atoms from template
  - mismatched residue (A<->G or U<->C etc.): copy BACKBONE 12 atoms only
  - gap/insertion: leave empty (downstream `--rpr` will fill with ideal geometry)

Writes per-model PDBs at `out/<target_id>/raw/model_{1..5}.pdb`.

External data paths (hard-coded absolute, intentionally):
  - /kaggle/input/stanford-rna-3d-folding-2/PDB_RNA/<pdb_id>.cif       : template mmCIFs
  - /kaggle/input/stanford-rna-3d-folding-2/train_sequences.csv         : template pool sequences
  - /kaggle/input/stanford-rna-3d-folding-2/train_labels.csv            : template pool C1' coords
  - /kaggle/input/stanford-rna-3d-folding-2/validation_sequences.csv    : query targets (default)
  - /kaggle/input/stanford-rna-3d-folding-2/validation_labels.csv       : query ground-truth (for NMR split)
  - <01_root>/vendor/rna-tools/rna_tools/data/{A,C,G,U}.pdb
      : ideal base reference PDBs (from rna-tools project, vendored under
        01/vendor/ — see 01/setup.sh for the git-clone instruction)

Dependencies (pip): numpy, pandas, biopython, biotite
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
from typing import Iterable, Iterator, Optional

import numpy as np
import pandas as pd
from Bio.Align import PairwiseAligner
from biotite.structure import AtomArray
from biotite.structure.io import pdbx


# =============================================================================
# Constants
# =============================================================================

THIS_DIR = os.path.dirname(os.path.abspath(__file__))

# Standard RNA atom inventory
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
# A: 22, G: 23, C: 20, U: 20

# External data paths
PDB_RNA_DIR = "/kaggle/input/stanford-rna-3d-folding-2/PDB_RNA"
REF_PATH = os.path.abspath(os.path.join(
    THIS_DIR, "..", "..", "vendor", "rna-tools", "rna_tools", "data",
))
# Query source (predict target): test_sequences.csv, NO labels, NO NMR expansion.
DEFAULT_TEST_SEQS_CSV = "/kaggle/input/stanford-rna-3d-folding-2/test_sequences.csv"
# Template pool: train + (val augmentation). Both have labels (coords).
DEFAULT_TRAIN_SEQS_CSV = "/kaggle/input/stanford-rna-3d-folding-2/train_sequences.csv"
DEFAULT_TRAIN_LABELS_CSV = "/kaggle/input/stanford-rna-3d-folding-2/train_labels.csv"
DEFAULT_VAL_SEQS_CSV = "/kaggle/input/stanford-rna-3d-folding-2/validation_sequences.csv"
DEFAULT_VAL_LABELS_CSV = "/kaggle/input/stanford-rna-3d-folding-2/validation_labels.csv"

CANONICAL_RES = {"A", "C", "G", "U"}

PDB_COORD_LIMIT = 999.0  # PDB 8-char column fits up to -999.999
MIN_USABLE_TEMPLATE_SIM = 0.02

# For gap_fill
SUGAR_RING = (
    "P", "OP1", "OP2",
    "O5'", "C5'", "C4'", "O4'", "C3'", "O3'",
    "C2'", "O2'", "C1'",
)
RPR_ANCHOR = ("O4'", "C2'", "C1'")
GAP_SPACING = 5.95  # typical C1'-C1' distance in Å
DEFAULT_DIR = np.array([GAP_SPACING, 0.0, 0.0])


# =============================================================================
# Residue buffer + PDB writer (inlined from common/pdb_io.py)
# =============================================================================

@dataclass
class ResidueBuffer:
    """Per-residue atom container used during template-based model build."""
    res_id: int
    res_name: str
    atoms: dict[str, np.ndarray] = field(default_factory=dict)


def _element_from_atom_name(name: str) -> str:
    """Heuristic: the first alphabetic character is the element for RNA atoms."""
    for c in name:
        if c.isalpha():
            return c
    return "X"


def _format_atom_name(name: str) -> str:
    """PDB 4-char atom name field."""
    if len(name) >= 4:
        return name[:4]
    if len(name) == 1:
        return f" {name}  "
    if len(name) == 2 and name[0].isalpha() and name[1].isdigit():
        return f" {name} "
    if len(name) == 2 and name.isalpha():
        return f" {name} "
    if len(name) == 3:
        if name[0].isalpha() and len(name) == 3:
            return f" {name}"
    return f"{name:<4s}"


def write_pdb(
    residues: Iterable[ResidueBuffer],
    path: str,
    chain_id: str = "A",
    model_num: int | None = None,
) -> None:
    """Write residues to a PDB file in canonical atom order.

    Produces ATOM records with occupancy=1.00 and b-factor=0.00. A trailing
    TER record is emitted at the end of the chain, followed by END.
    """
    lines: list[str] = []
    if model_num is not None:
        lines.append(f"MODEL     {model_num:>4d}")

    atom_serial = 1
    last_residue = None
    for r in residues:
        order = ATOM_ORDER.get(r.res_name, ())
        for aname in order:
            if aname not in r.atoms:
                continue
            xyz = r.atoms[aname]
            element = _element_from_atom_name(aname)
            formatted_name = _format_atom_name(aname)
            lines.append(
                f"ATOM  {atom_serial:>5d} {formatted_name} {r.res_name:>3s} "
                f"{chain_id:>1s}{r.res_id:>4d}    "
                f"{xyz[0]:>8.3f}{xyz[1]:>8.3f}{xyz[2]:>8.3f}"
                f"{1.00:>6.2f}{0.00:>6.2f}"
                f"          "
                f"{element:>2s}"
            )
            atom_serial += 1
        last_residue = r

    if last_residue is not None:
        lines.append(
            f"TER   {atom_serial:>5d}      {last_residue.res_name:>3s} "
            f"{chain_id:>1s}{last_residue.res_id:>4d}"
        )

    if model_num is not None:
        lines.append("ENDMDL")
    lines.append("END")

    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


# =============================================================================
# Ideal base refs + Kabsch (inlined from common/nucleotide_refs.py)
# =============================================================================

def _parse_pdb_atoms(path: str) -> dict[str, np.ndarray]:
    """Minimal PDB ATOM parser: return {atom_name -> (3,) coord}."""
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
    """Load the ideal reference atoms for A/C/G/U."""
    if base not in ("A", "C", "G", "U"):
        raise ValueError(f"unknown base: {base}")
    path = os.path.join(REF_PATH, f"{base}.pdb")
    atoms = _parse_pdb_atoms(path)
    for required in ("O4'", "C2'", "C1'"):
        if required not in atoms:
            raise RuntimeError(
                f"reference {base}.pdb missing anchor atom {required}"
            )
    return atoms


def kabsch_3point(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Kabsch SVD superposition on 3 anchor points.

    Finds (R, t) such that `dst ~= src @ R.T + t`.
    """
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
    """Superpose the ideal base for `query_base` onto the template's sugar ring.

    Anchors: O4', C2', C1'.
    """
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
# Biopython aligner (inlined from common/aligner.py)
# =============================================================================

ALIGN_CONFIG_CHOICES = ("kamran", "john")


def make_aligner(config: str = "kamran") -> PairwiseAligner:
    """Global aligner factory. Switches the BioPython PairwiseAligner score config.

    config:
      - "kamran": from Kamran Ahmed 0.368 notebook (= old default)
          match=+2, mismatch=-1.5, open=-8, extend=-0.4
          terminal gap also -8/-0.4 (prevents end-gap semi-global behavior)
          **Characteristic**: mid mismatch penalty; favors the strategy of
          short alignment + long end-gap (= densely matching cluster rather
          than scattered homologs).

      - "john": from john_0.354 notebook (kaggle public TBM)
          match=+2.1, mismatch=-1.0, open=-10, extend=-0.5
          terminal gap inherits internal score (BioPython default behavior)
          **Characteristic**: lenient mismatch (= tolerates scatter inside
          alignment), strict gap-open (= penalizes short alignment + long
          end-gap); as a result templates with high match coverage tend to
          rank near the top.
    """
    if config not in ALIGN_CONFIG_CHOICES:
        raise ValueError(
            f"unknown align_config={config!r}; choices={ALIGN_CONFIG_CHOICES}"
        )
    aligner = PairwiseAligner()
    aligner.mode = "global"

    if config == "kamran":
        aligner.match_score = 2
        aligner.mismatch_score = -1.5
        aligner.open_gap_score = -8
        aligner.extend_gap_score = -0.4

        # Penalize terminal gaps symmetrically (prevents end-gap semi-global behavior)
        aligner.query_left_open_gap_score = -8
        aligner.query_left_extend_gap_score = -0.4
        aligner.query_right_open_gap_score = -8
        aligner.query_right_extend_gap_score = -0.4
        aligner.target_left_open_gap_score = -8
        aligner.target_left_extend_gap_score = -0.4
        aligner.target_right_open_gap_score = -8
        aligner.target_right_extend_gap_score = -0.4

    elif config == "john":
        aligner.match_score = 2.1
        aligner.mismatch_score = -1.0
        aligner.open_gap_score = -10
        aligner.extend_gap_score = -0.5
        # terminal gap inherits default (john notebook does not set it explicitly)

    return aligner


def find_similar_sequences(
    query_seq: str,
    train_seqs_df: pd.DataFrame,
    train_coords_dict: dict[str, np.ndarray],
    top_n: int = 5,
    aligner: PairwiseAligner | None = None,
) -> list[tuple[str, str, float, float, np.ndarray]]:
    """Top-N similar sequences from the training pool.

    Returns a list of (target_id, template_seq, normalized_score, raw_score, c1_coords).
    raw_score: raw value from BioPython aligner.score() (absolute score per alignment placement)
    normalized_score: raw_score / (2 * min(qlen, tlen)) (= same as the old "similarity" column)
    """
    if aligner is None:
        aligner = make_aligner()

    similar_seqs: list[tuple[str, str, float, float, np.ndarray]] = []

    for _, row in train_seqs_df.iterrows():
        target_id, train_seq = row["target_id"], row["sequence"]
        if target_id not in train_coords_dict:
            continue

        if abs(len(train_seq) - len(query_seq)) / max(len(train_seq), len(query_seq)) > 0.5:
            continue

        raw_score = aligner.score(query_seq, train_seq)
        normalized_score = raw_score / (2 * min(len(query_seq), len(train_seq)))
        similar_seqs.append(
            (target_id, train_seq, normalized_score, raw_score, train_coords_dict[target_id])
        )

    similar_seqs.sort(key=lambda x: x[2], reverse=True)
    return similar_seqs[:top_n]


def align_pair(query_seq: str, template_seq: str, aligner: PairwiseAligner | None = None):
    """Return the first optimal alignment between query and template."""
    if aligner is None:
        aligner = make_aligner()
    return next(iter(aligner.align(query_seq, template_seq)))


# =============================================================================
# Template mmCIF loading (inlined from common/template_io.py)
# =============================================================================

def load_template_entity(
    pdb_id: str,
    entity_id: str,
    nmr_model: int = 1,
    cif_dir: str = PDB_RNA_DIR,
) -> AtomArray:
    """Load the AtomArray for one RNA entity of one PDB.

    Steps:
        1. Parse the mmCIF via Biotite.
        2. Pick the requested `model` (1 by default).
        3. Filter to `label_entity_id == entity_id`.
        4. If multiple copies exist (homomer), keep only the first `auth_asym_id`.
        5. Drop hetero atoms. Keep only canonical A/C/G/U residues.
        6. Strip hydrogens (CASP17 requires no H).
    """
    path = os.path.join(cif_dir, f"{pdb_id.lower()}.cif")
    if not os.path.exists(path):
        raise FileNotFoundError(path)

    cif = pdbx.CIFFile.read(path)
    arr = pdbx.get_structure(
        cif,
        model=nmr_model,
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


def template_sequence(arr: AtomArray) -> tuple[str, np.ndarray]:
    """Derive (sequence_str, res_id_array) in residue-order from an AtomArray."""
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
    """Slice the AtomArray to one residue (by res_id)."""
    mask = arr.res_id == res_id
    return arr[mask]


# =============================================================================
# Gap filling (inlined from common/gap_fill.py)
# =============================================================================

def _chain_vector(residues: list[ResidueBuffer]) -> np.ndarray:
    """Estimate a per-residue translation vector along the chain direction
    from any two neighbouring C1's we can find."""
    c1 = [r.atoms.get("C1'") for r in residues]
    for i in range(len(residues) - 1):
        if c1[i] is not None and c1[i + 1] is not None:
            return c1[i + 1] - c1[i]
    return DEFAULT_DIR


def fill_gaps_with_sugar(residues: list[ResidueBuffer]) -> list[ResidueBuffer]:
    """Ensure every residue has the full 12-atom backbone by filling in any
    missing backbone atoms from the nearest neighbour donor.

    Fills partial residues too: if a residue has P/OP1/OP2 but no sugar ring,
    sugar ring atoms are added from the nearest donor. Existing atoms preserved.
    """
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
            continue  # backbone complete -> leave to --rpr

        # Two-pass donor search: prefer full SUGAR_RING, fallback to RPR_ANCHOR.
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


# Backwards-compat alias (matches the name used by the original build_v1).
fill_gaps_with_c1 = fill_gaps_with_sugar


# =============================================================================
# Validation data loading (inlined from common/val_data.py)
# =============================================================================

def get_validation_data(
    val_seqs_csv: str = DEFAULT_VAL_SEQS_CSV,
    val_labels_csv: str = DEFAULT_VAL_LABELS_CSV,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (val_seqs, val_labels) with multi-model structures expanded.

    Targets with multiple conformations (e.g. NMR) become synthetic target_ids:
    '8ZNQ' -> '8ZNQ.1', '8ZNQ.2', ...
    """
    val_seqs = pd.read_csv(val_seqs_csv)
    val_labels = pd.read_csv(val_labels_csv)

    coord_cols = [f"{s}_{i}" for i in range(1, 21) for s in ["x", "y", "z"]]
    val_labels = val_labels[["ID", "resname", "resid"] + coord_cols]

    # |coord| >= 1000 is the placeholder for missing values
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
            labels_stack.append(
                df_g[["ID", "resname", "resid", "x_1", "y_1", "z_1"]]
            )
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


# =============================================================================
# Training pool indexing (inlined from common/train_index.py)
# =============================================================================

def parse_rna_entity_id(all_sequences: str, target_seq: str) -> str | None:
    """Parse the `all_sequences` FASTA string to find the entity_id matching
    the RNA sequence.
    """
    if not isinstance(all_sequences, str):
        return None

    # Parse FASTA blocks
    blocks: list[tuple[str, str, str]] = []  # (entity_id, description, sequence)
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

    # Filter to RNA entities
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
    """Extract C1' (x_1, y_1, z_1) coords per target_id."""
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
    """Build the template pool index.

    Returns:
        train_seqs: DataFrame with `target_id` and `sequence` columns (+ metadata).
        train_coords_dict: {target_id -> (N_res, 3) C1' coord array}.
        train_pdbid_map: {target_id -> (pdb_id, entity_id)}.
    """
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

    # Build the pdb_id / entity_id map.
    # target_id in train_sequences.csv is just the PDB ID (e.g. '6ASX'); the
    # RNA entity_id is embedded in the `all_sequences` FASTA headers.
    train_pdbid_map: dict[str, tuple[str, str]] = {}
    for _, row in train_seqs.iterrows():
        tid = str(row["target_id"])
        pdb_base = tid.split(".", 1)[0]  # strip NMR suffix if present
        eid = parse_rna_entity_id(row.get("all_sequences", ""), row["sequence"])
        if eid is None:
            eid = "1"  # fallback (best guess)
        train_pdbid_map[tid] = (pdb_base, eid)

    return train_seqs, train_coords_dict, train_pdbid_map


# =============================================================================
# Overflow handling + linear fallback (original build_v1 local logic)
# =============================================================================

def recenter_if_overflow(residues: list[ResidueBuffer]) -> tuple[bool, bool]:
    """Translate all atom coordinates so they fit the PDB ±999.999 limit.

    Returns (shifted, still_overflow).
    """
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


def build_linear_fallback(query_seq: str) -> list[ResidueBuffer]:
    """Degenerate all-atom model when no usable template is available.

    Short chains (<=300 nt): straight line along x (6 Å spacing).
    Long chains (>300 nt): cubic grid placement to fit within PDB ±999 Å limit.

    Each residue gets:
      - Full 12-atom backbone from `A.pdb` (only reference with full inventory).
      - Ideal base atoms via Kabsch 3-point (O4', C2', C1').
    """
    GAP_SPACING = 6.0  # local override (not the chain_vec GAP_SPACING)
    n = len(query_seq)
    if n <= 300:
        positions = np.stack([[i * GAP_SPACING, 0.0, 0.0] for i in range(n)])
    else:
        side = int(np.ceil(n ** (1.0 / 3.0)))
        positions = np.empty((n, 3), dtype=np.float64)
        for i in range(n):
            ix = i % side
            iy = (i // side) % side
            iz = i // (side * side)
            positions[i] = np.array([ix, iy, iz]) * GAP_SPACING
        positions -= positions.mean(axis=0)

    a_ref = load_ref("A")
    residues: list[ResidueBuffer] = []
    for i, b in enumerate(query_seq):
        shift = positions[i]
        backbone = {
            name: a_ref[name] + shift for name in BACKBONE_12 if name in a_ref
        }
        atoms = dict(backbone)
        if b in BASE_ATOMS:
            base_atoms = place_ideal_base(backbone, b)
            atoms.update(base_atoms)
        residues.append(ResidueBuffer(res_id=i + 1, res_name=b, atoms=atoms))
    return residues


# =============================================================================
# Per-model / per-target build (original build_v1 core)
# =============================================================================

def build_model_v1(
    query_seq: str,
    template_pdb_id: str,
    template_entity_id: str,
    aligner,
) -> tuple[list[ResidueBuffer], dict]:
    """Build one V1 model. Returns (residues, stats)."""
    stats = {"match": 0, "mismatch": 0, "gap": 0}
    tpl_arr = load_template_entity(template_pdb_id, template_entity_id)
    tpl_seq, tpl_res_ids = template_sequence(tpl_arr)

    # Pre-group template atoms by res_id for fast lookup
    by_res: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for rid in tpl_res_ids:
        ra = residue_atoms(tpl_arr, int(rid))
        by_res[int(rid)] = (ra.atom_name, ra.coord)

    alignment = align_pair(query_seq, tpl_seq, aligner=aligner)

    residues = [
        ResidueBuffer(res_id=i + 1, res_name=query_seq[i], atoms={})
        for i in range(len(query_seq))
    ]

    for (q_start, q_end), (t_start, t_end) in zip(*alignment.aligned):
        for q_off in range(q_end - q_start):
            qi, ti = q_start + q_off, t_start + q_off
            aname_arr, coord_arr = by_res[int(tpl_res_ids[ti])]
            atoms = {a: c for a, c in zip(aname_arr, coord_arr)}
            if query_seq[qi] == tpl_seq[ti]:
                # Templates with partial-base disorder: downgrade to backbone-only
                # so `--rpr --fix-missing-atoms` rebuilds the base.
                required_base = BASE_ATOMS[query_seq[qi]]
                has_full_base = all(a in atoms for a in required_base)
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


def process_target(
    target_id: str,
    query_seq: str,
    train_seqs_df: pd.DataFrame,
    train_coords_dict: dict[str, np.ndarray],
    train_pdbid_map: dict[str, tuple[str, str]],
    aligner,
    out_dir: str,
    n_models: int = 5,
    exclude_self: bool = True,
    match_coverage_th: float = 0.0,
    MIN_USABLE_TEMPLATE_SIM: float = 0.02,
) -> dict:
    """Build up to n_models PDBs for one target. Returns per-target summary stats.

    2-phase design:
      Phase 1: Build all n_models candidates (keep residues + mstats in memory,
               do NOT write PDB), compute match_coverage and decide pdb_written
               (= True if match_coverage >= match_coverage_th).
      Phase 2: Place pdb_written=True candidates first (in original similarity
               order), then pdb_written=False (= skipped) candidates at the
               tail (also in original similarity order); only write the written
               candidates via write_pdb with sequential naming
               (model_1.pdb, model_2.pdb, ...).

    Consequences:
      - The 5-model guarantee can break under match_coverage_th (= written < n_models)
      - PDB filenames always start at 1 and increment for available structures
      - build_stats.csv keeps all candidates (= rejected rows have skip_reason set)
    """
    n_query = len(query_seq)

    # Exclude self
    if exclude_self:
        train_filt = train_seqs_df[train_seqs_df.target_id != target_id]
    else:
        train_filt = train_seqs_df
    top = find_similar_sequences(
        query_seq, train_filt, train_coords_dict, top_n=n_models, aligner=aligner
    )

    raw_dir = os.path.join(out_dir, target_id, "raw")
    os.makedirs(raw_dir, exist_ok=True)

    # ===== Phase 1: build all candidates (do NOT call write_pdb) =====
    # candidates: list of (residues_or_None, mstats_dict), in original similarity order
    candidates: list[tuple[list[ResidueBuffer] | None, dict]] = []

    for model_idx in range(n_models):
        tpl_tid = None
        if model_idx < len(top):
            tpl_tid, tpl_seq, sim_score, raw_score, _ = top[model_idx]
            # Low-similarity templates produce gap_fill extrapolations that overflow PDB.
            if sim_score < MIN_USABLE_TEMPLATE_SIM:
                residues = build_linear_fallback(query_seq)
                mstats = {
                    "match": 0, "mismatch": 0, "gap": n_query,
                    "template": f"FALLBACK_LOWSIM_{tpl_tid}",
                    "similarity": float(sim_score),
                    "normalized_score": float(sim_score),
                    "raw_score": float(raw_score),
                }
            else:
                pdb_id, entity_id = train_pdbid_map[tpl_tid]
                try:
                    residues, mstats = build_model_v1(
                        query_seq, pdb_id, entity_id, aligner
                    )
                    mstats["template"] = tpl_tid
                    mstats["similarity"] = float(sim_score)
                    mstats["normalized_score"] = float(sim_score)
                    mstats["raw_score"] = float(raw_score)
                except Exception as e:
                    print(f"  [{target_id} m{model_idx + 1}] FAILED template {tpl_tid}: {e}")
                    residues = build_linear_fallback(query_seq)
                    mstats = {"match": 0, "mismatch": 0, "gap": n_query,
                              "template": f"FALLBACK_{tpl_tid}",
                              "similarity": float(sim_score),
                              "normalized_score": float(sim_score),
                              "raw_score": float(raw_score)}
        else:
            residues = build_linear_fallback(query_seq)
            mstats = {"match": 0, "mismatch": 0, "gap": n_query, "template": "FALLBACK"}

        residues = fill_gaps_with_c1(residues)
        shifted, still_overflow = recenter_if_overflow(residues)
        if shifted:
            mstats["recentered"] = True
        if still_overflow:
            print(f"  [{target_id} m{model_idx + 1}] OVERFLOW after shift -- "
                  f"switching to linear fallback (tpl={tpl_tid})")
            residues = build_linear_fallback(query_seq)
            residues = fill_gaps_with_c1(residues)
            mstats["template"] = f"FALLBACK_OVERFLOW_{tpl_tid}"
            mstats["match"] = 0
            mstats["mismatch"] = 0
            mstats["gap"] = n_query

        # Compute match_coverage + decide pdb_written
        match_count = int(mstats.get("match", 0))
        match_coverage = match_count / n_query if n_query > 0 else 0.0
        mstats["model"] = model_idx + 1                 # original similarity rank
        mstats["match_coverage"] = match_coverage
        if match_coverage < match_coverage_th:
            mstats["pdb_written"] = False
            mstats["skip_reason"] = (
                f"match_coverage {match_coverage:.3f} < th {match_coverage_th}"
            )
            mstats["pdb_filename"] = ""
            candidates.append((None, mstats))
        else:
            mstats["pdb_written"] = True
            mstats["skip_reason"] = ""
            # pdb_filename is assigned sequentially in Phase 2
            candidates.append((residues, mstats))

    # ===== Phase 2: reorder + write_pdb with sequential naming =====
    written = [(r, m) for (r, m) in candidates if m["pdb_written"]]
    skipped = [(r, m) for (r, m) in candidates if not m["pdb_written"]]

    for new_idx, (residues, m) in enumerate(written, start=1):
        pdb_filename = f"model_{new_idx}.pdb"
        pdb_path = os.path.join(raw_dir, pdb_filename)
        write_pdb(residues, pdb_path, chain_id="A", model_num=None)
        m["pdb_filename"] = pdb_filename

    # Order: written first (original similarity order) -> skipped at the tail (original similarity order)
    per_model_stats = [m for (_, m) in written] + [m for (_, m) in skipped]
    return {"target_id": target_id, "models": per_model_stats, "n_residues": n_query}


# =============================================================================
# Entrypoint
# =============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default=None, help="restrict to one target_id")
    ap.add_argument("--out_dir", type=str, default=os.path.join(THIS_DIR, "out"))
    # Query source: test_sequences.csv (prediction target, no labels)
    ap.add_argument("--test_seqs_csv", type=str, default=DEFAULT_TEST_SEQS_CSV)
    # Template pool: train + val augmentation (both have labels=coords)
    ap.add_argument("--train_seqs_csv",   type=str, default=DEFAULT_TRAIN_SEQS_CSV)
    ap.add_argument("--train_labels_csv", type=str, default=DEFAULT_TRAIN_LABELS_CSV)
    ap.add_argument("--val_seqs_csv",     type=str, default=DEFAULT_VAL_SEQS_CSV)
    ap.add_argument("--val_labels_csv",   type=str, default=DEFAULT_VAL_LABELS_CSV)
    ap.add_argument("--exclude_self", "-es", type=eval, default=True)
    ap.add_argument("--align_config", type=str, default="kamran",
                    choices=list(ALIGN_CONFIG_CHOICES),
                    help="BioPython aligner score config set (kamran=old default; "
                         "john=match-coverage focused, tends to rank long hetero "
                         "templates such as 1U9S near the top)")
    ap.add_argument("--match_coverage_th", type=float, default=0.5,
                    help="Templates with match/n_residues below this value skip PDB "
                         "output (default 0.5). The 5-structure guarantee can break; "
                         "build_stats.csv keeps all candidates with skip reason. "
                         "PDBs are sequentially named from model_1.pdb for available "
                         "structures only.")
    ap.add_argument("--MIN_USABLE_TEMPLATE_SIM", "--min_sim", type=float, default=0.02)
    args = ap.parse_args()

    t0 = time.time()
    print("Loading query (test) + template pool (train + val augmentation)...")
    # Query source: read test_sequences.csv as-is (no labels, no NMR expansion)
    test_seqs = pd.read_csv(args.test_seqs_csv)
    # Template pool: train + val (val is concatenated internally as augmentation)
    train_seqs, train_coords_dict, train_pdbid_map = build_train_index(
        train_seqs_csv=args.train_seqs_csv,
        train_labels_csv=args.train_labels_csv,
        val_seqs_csv=args.val_seqs_csv,
        val_labels_csv=args.val_labels_csv,
        include_val=True,
    )
    aligner = make_aligner(config=args.align_config)
    print(f"  aligner config: {args.align_config}")

    if args.only:
        test_seqs = test_seqs[test_seqs.target_id == args.only]
        if test_seqs.empty:
            raise SystemExit(f"target_id {args.only} not found in test_sequences.csv")

    print(f"  targets to process: {len(test_seqs)}")
    print(f"  template pool: {len(train_seqs)}")

    os.makedirs(args.out_dir, exist_ok=True)

    all_stats = []
    for idx, row in test_seqs.iterrows():
        tid, seq = row["target_id"], row["sequence"]
        t1 = time.time()
        stats = process_target(
            tid, seq, train_seqs, train_coords_dict, train_pdbid_map,
            aligner, args.out_dir,
            exclude_self=args.exclude_self,
            match_coverage_th=args.match_coverage_th,
            MIN_USABLE_TEMPLATE_SIM=args.MIN_USABLE_TEMPLATE_SIM,
        )
        dt = time.time() - t1
        templates = [m.get("template", "?") for m in stats["models"]]
        sims = [f"{m.get('similarity', 0):.2f}" for m in stats["models"]]
        print(f"  [{idx:3d}] {tid:12s} len={stats['n_residues']:4d}  dt={dt:5.1f}s  "
              f"templates={templates}  sims={sims}")
        all_stats.append(stats)

    # Save stats
    # process_target already returns per_model_stats sorted (= written first,
    # skipped tail), so we just attach target_id + n_residues and concatenate.
    # mstats["model"] = original similarity rank; mstats["match_coverage"] /
    # "pdb_written" / "skip_reason" / "pdb_filename" are set by process_target.
    stats_rows = []
    for s in all_stats:
        n_res = s["n_residues"]
        for m in s["models"]:
            stats_rows.append({
                "target_id": s["target_id"],
                "n_residues": n_res,
                **m,
            })
    stats_df = pd.DataFrame(stats_rows)
    stats_path = os.path.join(args.out_dir, "build_stats.csv")
    stats_df.to_csv(stats_path, index=False)
    print(f"\nWrote {stats_path}")
    print(f"Total: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
