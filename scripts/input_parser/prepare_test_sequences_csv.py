#!/usr/bin/env python3
"""Preprocess pipeline that auto-generates test_sequences.csv from CASP-official fasta + Template.pdb.

The organizer-provided test_sequences.csv does not always carry the full chain layout (= homodimers
may appear as "A:1", `[auth` may be absent from all_sequences, etc.), so this pipeline builds the
csv directly from the official CASP primary sources (= /rna/casp17/target_data/).

Dependencies:
- input_parser/template_pdb_parser.py (Template.pdb -> entities / stoichiometry / FASTA / category)
- (with --with_msa) msa_search/run_rna_msa.py (run nhmmer + Rfam/RNAcentral/NT-RNA to build MSA in-house)

Inputs (auto-resolved with default paths):
- {fasta_dir}/<tid>.fasta                  CASP-official FASTA distribution
- {pdb_format_dir}/Template.<tid>.pdb      CASP-official PDB for format check

Outputs:
- <out_root>/<tid>/input/test_sequences.csv             organizer-compatible + chain layout restored
- <out_root>/<tid>/input/MSA/<tid>.MSA.fasta            (with --with_msa, standard FASTA for RNAPro/RNAPro_assembly)
- <out_root>/<tid>/input/MSA/<tid>/rna_msa.a3m          (with --with_msa, HHsuite a3m for Protenix)

Usage:
    # Basic: 1 target, csv only
    python prepare_test_sequences_csv.py --target_ids R2307

    # Multiple targets at once (= --target_ids comma-separated)
    python prepare_test_sequences_csv.py --target_ids R2307,R2308

    # Generate MSA simultaneously (= 10-30 min per target)
    python prepare_test_sequences_csv.py --target_ids R2309 --with_msa

    # Override description (= {tid} placeholder is expanded)
    python prepare_test_sequences_csv.py --target_ids R2310 \\
        --description "CASP17 R-monomer riboswitch ({tid})"
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS_DIR)
from template_pdb_parser import (  # noqa: E402
    resolve_entities_from_template,
    classify_target,
    to_stoichiometry,
    to_all_sequences_fasta,
)

REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))

DEFAULT_FASTA_DIR = "/rna/casp17/target_data/fasta"
DEFAULT_PDB_FORMAT_DIR = "/rna/casp17/target_data/template_pdb"
DEFAULT_OUT_ROOT = "/rna/casp17/prediction"
DEFAULT_TEMPORAL_CUTOFF = "2025-06-04"
DEFAULT_DESCRIPTION = "CASP17 target {tid}"

RUN_RNA_MSA_PY = os.path.join(REPO_ROOT, "scripts", "msa_search", "run_rna_msa.py")

CSV_COLUMNS = [
    "target_id", "sequence", "temporal_cutoff", "description",
    "stoichiometry", "all_sequences",
    "ligand_ids", "ligand_SMILES",
    "protein_sequences", "dna_sequences",
    "rna_sequences", "rna_auth_chain_ids",
]


def parse_ligand_information_file(path: str) -> tuple[str, str]:
    """Read a ligand information TSV (= 4 columns ID/Name/SMILES/Task, one ligand per row)
    and convert to the train_sequences.csv ligand_ids / ligand_SMILES column format
    (= ';'-joined).

    Example file (= the <tid>.SMILES file distributed by CASP):
        ID	Name	SMILES	Task
        0	TRP	c1ccc2c(c1)c(c[nH]2)C[C@@H](C(=O)O)N	P

    Returns:
        ligand_ids:    ';'.join(Name list) (e.g. "TRP" or "MG;PB;SPM")
        ligand_smiles: ';'.join(SMILES list) (e.g. "c1ccc..." or "[Mg+2];[Pb+2];C(...)")
    """
    if not os.path.isfile(path):
        raise SystemExit(f"ERROR: ligand_information_file not found: {path}")
    with open(path) as f:
        lines = [l.rstrip("\n") for l in f if l.strip()]
    if len(lines) < 2:
        raise SystemExit(f"ERROR: ligand_information_file has no data rows: {path}")
    header = [h.strip().lower() for h in lines[0].split("\t")]
    try:
        name_idx = header.index("name")
        smiles_idx = header.index("smiles")
    except ValueError:
        raise SystemExit(
            f"ERROR: ligand_information_file header must contain 'Name' and 'SMILES' "
            f"columns (got: {lines[0]!r})"
        )
    names: list[str] = []
    smiles_list: list[str] = []
    for line in lines[1:]:
        cols = line.split("\t")
        if len(cols) <= max(name_idx, smiles_idx):
            continue
        name = cols[name_idx].strip()
        smi = cols[smiles_idx].strip()
        if name and smi:
            names.append(name)
            smiles_list.append(smi)
    if not names:
        raise SystemExit(f"ERROR: no valid ligand entries parsed from {path}")
    return ";".join(names), ";".join(smiles_list)


def parse_fasta_seq(path: str) -> str:
    """Get only the sequence of the FASTA's first record (concatenate multi-line, strip spaces)."""
    parts: list[str] = []
    in_seq = False
    with open(path) as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if in_seq:
                    break  # Reached 2nd record -> only the 1st
                in_seq = True
                continue
            if in_seq:
                parts.append(line.replace(" ", ""))
    return "".join(parts)


def build_row(
    tid: str,
    fasta_path: str,
    pdb_format_path: str,
    temporal_cutoff: str,
    description_template: str,
    ligand_ids: str = "",
    ligand_smiles: str = "",
) -> dict:
    """Build a single test_sequences.csv row dict from Template.pdb + fasta.

    ligand_ids / ligand_smiles are optional. When given, supply ';'-joined strings
    (= same format as train_sequences.csv ligand columns). Default is empty (= no ligand).
    """
    if not os.path.isfile(fasta_path):
        raise SystemExit(f"ERROR: fasta not found: {fasta_path}")
    if not os.path.isfile(pdb_format_path):
        raise SystemExit(f"ERROR: pdb_format not found: {pdb_format_path}")

    fasta_seq = parse_fasta_seq(fasta_path)
    if not fasta_seq:
        raise SystemExit(f"ERROR: empty sequence in fasta: {fasta_path}")

    entities = resolve_entities_from_template(pdb_format_path)
    if not entities:
        raise SystemExit(f"ERROR: no entities resolved from {pdb_format_path}")

    rna_entities = [e for e in entities if e["entity"] == "rna"]
    if not rna_entities:
        raise SystemExit(
            f"ERROR: no RNA entity in {pdb_format_path} "
            f"(M-target with no RNA?  category={classify_target(entities)})"
        )

    cat = classify_target(entities)
    sto = to_stoichiometry(entities)
    all_seq_fasta = to_all_sequences_fasta(tid, entities)

    # Full concatenated sequence (= each RNA entity * count joined sequentially)
    concat = "".join(e["seq"] * e["count"] for e in rna_entities)

    # Sanity check: CASP-official fasta only ships unique 1 chain even for homomers
    # -> fasta length should match the unique length of the 1st RNA entity in Template
    expected_unique_len = len(rna_entities[0]["seq"])
    if len(fasta_seq) != expected_unique_len:
        print(
            f"  WARNING [{tid}] fasta length {len(fasta_seq)} != "
            f"Template entity[0] unique length {expected_unique_len} "
            f"(category={cat}) -- possibly a heteromer / M-target where fasta contains multiple entities",
            file=sys.stderr,
        )

    rna_seqs = ";".join(e["seq"] for e in rna_entities)
    rna_chain_ids = ";".join(lbl for e in rna_entities for lbl in e["chain_labels"])

    # M-target support: extract protein/dna entities if present
    protein_entities = [e for e in entities if e["entity"] == "protein"]
    dna_entities = [e for e in entities if e["entity"] == "dna"]
    protein_seqs = ";".join(e["seq"] for e in protein_entities)
    dna_seqs = ";".join(e["seq"] for e in dna_entities)

    description = description_template.replace("{tid}", tid)

    return {
        "target_id": tid,
        "sequence": concat,
        "temporal_cutoff": temporal_cutoff,
        "description": description,
        "stoichiometry": sto,
        "all_sequences": all_seq_fasta.rstrip("\n") + "\n",
        "ligand_ids": ligand_ids,
        "ligand_SMILES": ligand_smiles,
        "protein_sequences": protein_seqs,
        "dna_sequences": dna_seqs,
        "rna_sequences": rna_seqs,
        "rna_auth_chain_ids": rna_chain_ids,
    }


def write_csv(out_path: str, row: dict) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS, quoting=csv.QUOTE_MINIMAL)
        w.writeheader()
        w.writerow(row)


def run_msa(tid: str, fasta_path: str, msa_out_dir: str, n_cpu: int) -> None:
    """Invoke run_rna_msa.py in subprocess to generate <msa_out_dir>/<tid>.MSA.fasta + a3m.

    Skip when MSA files already exist (= idempotent).
    """
    if not os.path.isfile(RUN_RNA_MSA_PY):
        raise SystemExit(f"ERROR: run_rna_msa.py not found: {RUN_RNA_MSA_PY}")

    fa_path = os.path.join(msa_out_dir, f"{tid}.MSA.fasta")
    a3m_path = os.path.join(msa_out_dir, tid, "rna_msa.a3m")
    if os.path.isfile(fa_path) and os.path.isfile(a3m_path):
        print(f"  [run_msa] {tid}: SKIP (existing fa={fa_path}, a3m={a3m_path})")
        return

    print(f"  [run_msa] {tid}: nhmmer (= 10-30 min/target)...")
    os.makedirs(msa_out_dir, exist_ok=True)
    cmd = [
        sys.executable, RUN_RNA_MSA_PY,
        "--input", fasta_path,
        "--target_id", tid,
        "--out", msa_out_dir,
        "--n_cpu", str(n_cpu),
    ]
    print(f"    $ {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--target_ids", "-ti", required=True,
                    help="comma-separated target IDs (e.g., 'R2307,R2308')")
    ap.add_argument("--fasta_dir", default=DEFAULT_FASTA_DIR,
                    help=f"CASP-official fasta dir (default: {DEFAULT_FASTA_DIR})")
    ap.add_argument("--pdb_format_dir", "-pdb", default=DEFAULT_PDB_FORMAT_DIR,
                    help=f"CASP-official Template.<tid>.pdb dir "
                         f"(= named 'pdb_format' to avoid the terminology clash with TBM `template`, "
                         f"default: {DEFAULT_PDB_FORMAT_DIR})")
    ap.add_argument("--out_root", default=DEFAULT_OUT_ROOT,
                    help=f"parent of per-target input/ dirs (default: {DEFAULT_OUT_ROOT}). "
                         f"Output path: <out_root>/<tid>/input/test_sequences.csv")
    ap.add_argument("--temporal_cutoff", default=DEFAULT_TEMPORAL_CUTOFF,
                    help=f"CASP17 cutoff date (default: {DEFAULT_TEMPORAL_CUTOFF})")
    ap.add_argument("--description", default=DEFAULT_DESCRIPTION,
                    help=f"description column text ({{tid}} expands to target_id, "
                         f"default: '{DEFAULT_DESCRIPTION}')")
    ap.add_argument("--ligand_information_file", "-lig", type=str, default=None,
                    help="ligand information TSV (= 4 columns ID/Name/SMILES/Task, "
                         "one ligand per row). When given, injects into the output csv's "
                         "ligand_ids / ligand_SMILES columns. Single-target only "
                         "(= asserts --target_ids has exactly 1 entry); avoids accidental "
                         "multi-target reuse. When omitted, ligand columns are empty.")
    ap.add_argument("--with_msa", action="store_true",
                    help="invoke run_rna_msa.py internally to generate "
                         "<out>/MSA/<tid>.MSA.fasta + a3m (= adds ~10-30 min per target). "
                         "Skipped when MSA file already exists. "
                         "If you already have MSA for R2307/R2308 etc., do NOT pass this flag and "
                         "manually copy the MSA file into <out>/MSA/")
    ap.add_argument("--n_cpu", type=int, default=8,
                    help="nhmmer thread per DB (default: 8); only effective with --with_msa")
    args = ap.parse_args()

    target_ids = [t.strip() for t in args.target_ids.split(",") if t.strip()]
    if not target_ids:
        sys.exit("ERROR: --target_ids is empty")

    # When --ligand_information_file is given, restrict to single target (= assert against
    # accidental reuse of the same ligand across multiple targets)
    ligand_ids = ""
    ligand_smiles = ""
    if args.ligand_information_file:
        if len(target_ids) != 1:
            sys.exit(
                f"ERROR: --ligand_information_file requires single target "
                f"(got {len(target_ids)} via --target_ids: {target_ids}). "
                f"For multi-target, invoke once per target separately."
            )
        ligand_ids, ligand_smiles = parse_ligand_information_file(args.ligand_information_file)

    print("=" * 60)
    print("prepare_test_sequences_csv")
    print(f"  target_ids     = {target_ids}")
    print(f"  fasta_dir      = {args.fasta_dir}")
    print(f"  pdb_format_dir = {args.pdb_format_dir}")
    print(f"  out_root       = {args.out_root}")
    print(f"  temporal_cutoff = {args.temporal_cutoff}")
    print(f"  description    = {args.description}")
    print(f"  with_msa       = {args.with_msa}")
    if args.ligand_information_file:
        print(f"  ligand_information_file = {args.ligand_information_file}")
        print(f"    ligand_ids    = {ligand_ids}")
        smi_disp = ligand_smiles if len(ligand_smiles) <= 80 else ligand_smiles[:77] + "..."
        print(f"    ligand_SMILES = {smi_disp}")
    print("=" * 60)

    n_ok = n_fail = 0
    failed: list[tuple[str, str]] = []
    for tid in target_ids:
        print(f"\n=== {tid} ===")
        fasta_path = os.path.join(args.fasta_dir, f"{tid}.fasta")
        pdb_format_path = os.path.join(args.pdb_format_dir, f"Template.{tid}.pdb")
        out_dir = os.path.join(args.out_root, tid, "input")

        try:
            row = build_row(
                tid=tid,
                fasta_path=fasta_path,
                pdb_format_path=pdb_format_path,
                temporal_cutoff=args.temporal_cutoff,
                description_template=args.description,
                ligand_ids=ligand_ids,
                ligand_smiles=ligand_smiles,
            )
        except SystemExit as e:
            print(f"  FAIL: {e}", file=sys.stderr)
            failed.append((tid, str(e)))
            n_fail += 1
            continue

        csv_path = os.path.join(out_dir, "test_sequences.csv")
        write_csv(csv_path, row)
        print(f"  csv: {csv_path}")
        print(f"    target_id          = {row['target_id']}")
        print(f"    sequence (len)     = {len(row['sequence'])} nt")
        print(f"    stoichiometry      = {row['stoichiometry']}")
        print(f"    rna_sequences      = {len(row['rna_sequences'])} chars (= {';'.join(str(len(s)) for s in row['rna_sequences'].split(';'))} nt entities)")
        print(f"    rna_auth_chain_ids = {row['rna_auth_chain_ids']}")
        if row["protein_sequences"]:
            print(f"    protein_sequences  = {len(row['protein_sequences'])} chars (M-target?)")
        if row["dna_sequences"]:
            print(f"    dna_sequences      = {len(row['dna_sequences'])} chars (M-target?)")
        if row["ligand_ids"]:
            smi_disp = row["ligand_SMILES"]
            smi_disp = smi_disp if len(smi_disp) <= 80 else smi_disp[:77] + "..."
            print(f"    ligand_ids         = {row['ligand_ids']}")
            print(f"    ligand_SMILES      = {smi_disp}")

        if args.with_msa:
            msa_out_dir = os.path.join(out_dir, "MSA")
            try:
                run_msa(tid, fasta_path, msa_out_dir, args.n_cpu)
                print(f"  msa: {msa_out_dir}/{tid}.MSA.fasta")
            except subprocess.CalledProcessError as e:
                print(f"  WARN: run_msa failed for {tid}: {e}", file=sys.stderr)

        n_ok += 1

    print()
    print("=" * 60)
    print(f"summary: ok={n_ok}, fail={n_fail}")
    if failed:
        for tid, reason in failed:
            print(f"  {tid}: {reason}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
