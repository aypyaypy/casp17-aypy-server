"""Generate the CASP17 TS-format header and prepend it to a PDB.

Output layout: 5 separate files (no MODEL/ENDMDL separators; model_1.pdb through model_5.pdb
are emitted as separate files).

Per-PDB structure:
  PFRMAT TS
  TARGET <target_id>
  AUTHOR <server_name>
  METHOD <ensemble configuration description> (multiple lines allowed)
  MODEL  <k>
  PARENT <N/A or template PDB_ID>
  ATOM  ...  (body)
  ...
  TER
  END

See rules_format.md L140-255.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Optional


DEFAULT_AUTHOR = "KAGGLE2_AYPY_HHMI"

# PDB ATOM/HETATM/TER chain ID column (0-based, 1-char wide)
PDB_CHAIN_COL = 21


def build_header(
    target_id: str,
    model_index: int,
    source_pipeline: str,
    category: str,
    author: str = DEFAULT_AUTHOR,
    parent: str = "N/A",
    method_lines: Optional[list[str]] = None,
) -> str:
    """Return the CASP TS header as a string (newlines included)."""
    if method_lines is None:
        method_lines = [
            f"Ensemble pipeline (category={category})",
            f"This model slot = {source_pipeline}",
        ]

    lines = [
        "PFRMAT TS",
        f"TARGET {target_id}",
        f"AUTHOR {author}",
    ]
    for ml in method_lines:
        lines.append(f"METHOD {ml}")
    lines.append(f"MODEL  {model_index}")
    lines.append(f"PARENT {parent}")
    return "\n".join(lines) + "\n"


def _read_body_atoms(
    src_pdb_path: str | Path,
    chain_remap: Optional[Callable[[str], str]] = None,
) -> list[str]:
    """Extract only ATOM/HETATM/TER lines from src PDB (skip header, MODEL, END, etc).

    Args:
        chain_remap: callable that rewrites the chain ID column (col 22, 0-based 21).
            E.g. ``lambda c: "0"`` (all chains -> "0"),
            ``lambda c: {"A":"0", "B":"1"}.get(c, c)`` (mapping).
            Pass None to keep the original chain IDs.
    """
    body: list[str] = []
    with open(src_pdb_path) as f:
        for line in f:
            rec = line[:6].rstrip()
            if rec not in ("ATOM", "HETATM", "TER"):
                continue
            stripped = line.rstrip("\n").rstrip("\r")
            if len(stripped) < 80:
                stripped = stripped.ljust(80)
            if chain_remap is not None and len(stripped) > PDB_CHAIN_COL:
                orig = stripped[PDB_CHAIN_COL]
                new = chain_remap(orig)
                if len(new) != 1:
                    raise ValueError(
                        f"chain_remap('{orig}')='{new}' must return exactly 1 char"
                    )
                stripped = stripped[:PDB_CHAIN_COL] + new + stripped[PDB_CHAIN_COL + 1:]
            body.append(stripped + "\n")
    return body


def write_casp_model(
    src_pdb_path: str | Path,
    out_pdb_path: str | Path,
    target_id: str,
    model_index: int,
    source_pipeline: str,
    category: str,
    parent: str = "N/A",
    method_lines: Optional[list[str]] = None,
    author: str = DEFAULT_AUTHOR,
    chain_remap: Optional[Callable[[str], str]] = None,
) -> None:
    """Prepend the CASP TS header to src PDB and write it out as out PDB.

    The chain_remap argument is a callable that rewrites the chain ID column (col 22)
    of ATOM/HETATM/TER lines. Use it to rename RNA chains to numeric IDs as required
    by the CASP rule.
    """
    header = build_header(
        target_id=target_id,
        model_index=model_index,
        source_pipeline=source_pipeline,
        category=category,
        author=author,
        parent=parent,
        method_lines=method_lines,
    )
    body = _read_body_atoms(src_pdb_path, chain_remap=chain_remap)
    if body and not body[-1].startswith("TER"):
        body.append("TER".ljust(80) + "\n")

    os.makedirs(os.path.dirname(str(out_pdb_path)), exist_ok=True)

    with open(out_pdb_path, "w") as fo:
        fo.write(header)
        for line in body:
            fo.write(line)
        fo.write("END".ljust(80) + "\n")
