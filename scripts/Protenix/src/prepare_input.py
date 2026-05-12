#!/usr/bin/env python
"""test_sequences.csv -> Protenix JSON inputs + MSA split + GPU partition.

Restructured for /040/ from /039/038.casp_protenix/01/prepare_inputs.py:
- resolve_entities / _parse_fasta_official / _parse_stoichiometry are imported
  from format_utils.entity_utils (de-duplicated)
- Input default switched to ${KAGGLE_DATA_DIR}/ (KAGGLE_DATA_DIR env var, fallback /kaggle/input/stanford-rna-3d-folding-2)
- Cleaned up DEBUG flag and stale comments

Output (PROTENIX_WORK_DIR=protenix_work by default):
- inputs/{tid}.json       per-target Protenix infer JSON (sequences[] + name)
- msa_split/{tid}*.a3m    MSA split into a3m on a per-chain basis
- entities/{tid}.json     entity list after resolve_entities + crop
- entities.raw/{tid}.json entity list right after resolve_entities (pre-crop)
- protenix2auth_mapping/{tid}.json  Protenix chain symbol -> auth chain symbol mapping
- gpu{N}_targets.txt      target list assigned to N GPUs by LPT
- cropped_info.json       {full_length, crop_start, crop_end} for cropped targets
- bpp_missing_targets.txt (when bpp_dir is given) list of targets missing a BPP .pt
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import re
import shutil
import subprocess
import sys
from typing import Dict, List

import numpy as np
import pandas as pd

# Add format_utils to import path (scripts/format_utils/)
# THIS_DIR = scripts/Protenix/src/, SCRIPTS_DIR = scripts/
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPTS_DIR = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
sys.path.insert(0, SCRIPTS_DIR)
from format_utils.entity_utils import (  # noqa: E402
    _parse_fasta_official,
    _parse_stoichiometry,
    resolve_entities,
)

# Kaggle dataset root (env-overridable for portability across environments).
KAGGLE_DATA_DIR = os.environ.get("KAGGLE_DATA_DIR", "/kaggle/input/stanford-rna-3d-folding-2")
DEFAULT_TEST_CSV = f"{KAGGLE_DATA_DIR}/test_sequences.csv"
DEFAULT_MSA_DIR = f"{KAGGLE_DATA_DIR}/MSA"

# Known ion CCD codes (treated as ions, not ligands)
KNOWN_IONS = {
    "MG", "MN", "K", "NA", "ZN", "CA", "FE", "CO", "NI", "CU",
    "CD", "CL", "BR", "F", "IOD", "LI", "RB", "CS", "BA", "SR",
}

# Ligands that must be specified by CCD code rather than SMILES
# (e.g. metal complexes where RDKit fails to generate a conformer)
CCD_PREFERRED = {
    "IRI",  # iridium hexammine - RDKit cannot handle Ir atoms
}


def parse_ligand_info(ligand_ids_str, ligand_smiles_str):
    """Parse ligand/ion info -> list of Protenix `sequences` elements."""
    ligand_ids_str = ligand_ids_str if str(ligand_ids_str) != "nan" else ""
    ligand_smiles_str = ligand_smiles_str if str(ligand_smiles_str) != "nan" else ""

    if not ligand_ids_str or ligand_ids_str.strip() == "":
        return []

    ids = [x.strip() for x in ligand_ids_str.split(";")]
    smiles_list = [x.strip() for x in ligand_smiles_str.split(";")] if ligand_smiles_str else []

    entries = []
    for idx, lig_id in enumerate(ids):
        smiles = smiles_list[idx] if idx < len(smiles_list) else ""
        lig_id_upper = lig_id.upper()

        if lig_id_upper in KNOWN_IONS:
            # plain Protenix v1.0.0 (upstream) rejects "ion" entity type via assert
            # (the BPP-Protenix fork accepts it). To run on both, emit ions also as
            # "ligand" + CCD_ form (parser path equivalent: a single ion ends up as
            # ccd_code = [ION_CODE]).
            entries.append({"ligand": {"ligand": f"CCD_{lig_id_upper}", "count": 1}})
        elif lig_id_upper in CCD_PREFERRED:
            entries.append({"ligand": {"ligand": f"CCD_{lig_id_upper}", "count": 1}})
        else:
            if smiles:
                entries.append({"ligand": {"ligand": smiles, "count": 1}})
            else:
                entries.append({"ligand": {"ligand": f"CCD_{lig_id_upper}", "count": 1}})
    return entries


def read_msa_fasta(target_id, msa_dir):
    """Load an MSA FASTA file (returns None if missing)."""
    pdb_id = target_id.split("_")[0].upper()
    msa_path = os.path.join(msa_dir, f"{pdb_id}.MSA.fasta")
    if not os.path.exists(msa_path):
        print(f"  WARNING: MSA file not found: {msa_path}")
        return None
    with open(msa_path) as f:
        return f.read()


def crop_msa_columns(fasta_content, start, end):
    """Slice each MSA sequence over the given column range [start:end]."""
    lines = fasta_content.strip().split("\n")
    result = []
    i = 0
    while i < len(lines):
        if lines[i].startswith(">"):
            header = lines[i]
            seq_parts = []
            i += 1
            while i < len(lines) and not lines[i].startswith(">"):
                seq_parts.append(lines[i].strip())
                i += 1
            full_seq = "".join(seq_parts)
            cropped = full_seq[start:end]
            if cropped.replace("-", "").replace(".", ""):
                result.append(header)
                result.append(cropped)
        else:
            i += 1
    return "\n".join(result) + "\n"


def split_msa_by_columns(fasta_content, ranges):
    """Split MSA by column ranges (for heteromers)."""
    lines = fasta_content.strip().split("\n")
    entries = []
    i = 0
    while i < len(lines):
        if lines[i].startswith(">"):
            header = lines[i]
            seq_parts = []
            i += 1
            while i < len(lines) and not lines[i].startswith(">"):
                seq_parts.append(lines[i].strip())
                i += 1
            full_seq = "".join(seq_parts)
            entries.append((header, full_seq))
        else:
            i += 1

    results = []
    for start, end in ranges:
        parts = []
        for header, seq in entries:
            sub_seq = seq[start:end]
            if sub_seq.replace("-", "").replace(".", ""):
                parts.append(header)
                parts.append(sub_seq)
        results.append("\n".join(parts) + "\n")
    return results


def prepare_protenix_chain_mapping(entities):
    """entity list -> mapping between Protenix chain symbols (A,B,...) and auth chains."""
    now_protenix_chain_ord = 65  # A
    res = []
    for entity in entities:
        seq = entity["seq"]
        chain_symbol_auth = entity["chain_symbol_auth"]
        entity_type = entity["entity"]
        count = entity["count"]
        for _ in range(count):
            chain_symbol_protenix = chr(now_protenix_chain_ord)
            now_protenix_chain_ord += 1
            mapping = {chain_symbol_protenix: chain_symbol_auth}
            res.append({
                "protenix2auth_symbol": mapping,
                "entity": entity_type,
                "seq": seq,
                "n_residues": len(seq),
            })
    return res


def crop(sequence, maxlen, crop_mode="top"):
    assert crop_mode in ["random", "top"]
    if crop_mode == "random":
        start_lim = len(sequence) - maxlen
        start = np.random.randint(0, start_lim + 1)
        end = start + maxlen
    else:  # top
        start = 0
        end = maxlen
    return start, end, sequence[start:end]


def get_ranges(sto_dict, parsed):
    """Return (start, end) of each entity within a heteromer's concat sequence."""
    ranges = []
    start = 0
    for k, n in sto_dict.items():
        seq = parsed[k][0]
        for i in range(n):
            end = start + len(seq)
            if i == 0:
                ranges.append((start, end))
            start = end
    return ranges


def _prepare_seq2symbol(entities):
    return {ent["seq"]: ent["chain_symbol_auth"] for ent in entities}


def prepare_rna_msa(target_id, sequence, entities, allseq, stoichiometry,
                    FLAG_cropped_rna_monomer=False,
                    crop_start=None, crop_end=None,
                    MSA_SRC_DIR=None, MSA_DIST_DIR=None):
    msa_content = read_msa_fasta(target_id, MSA_SRC_DIR)
    if msa_content is None:
        msa_content = "\n".join([">query", sequence]) + "\n"

    if FLAG_cropped_rna_monomer:
        msa_content = crop_msa_columns(msa_content, crop_start, crop_end)
        msa_dist_path = f"{MSA_DIST_DIR}/{target_id}.a3m"
        with open(msa_dist_path, "w") as f:
            f.write(msa_content)
        return {"A": msa_dist_path}

    sto_dict = _parse_stoichiometry(stoichiometry)
    parsed = _parse_fasta_official(allseq)

    if len(sto_dict) == 1 and next(iter(sto_dict.values())) == 1:
        # single RNA chain w/o copies -> copy MSA verbatim
        msa_dist_path = f"{MSA_DIST_DIR}/{target_id}.a3m"
        src = f"{MSA_SRC_DIR}/{target_id.split('_')[0].upper()}.MSA.fasta"
        if os.path.exists(src):
            shutil.copyfile(src, msa_dist_path)
        else:
            with open(msa_dist_path, "w") as f:
                f.write(msa_content)
        symbol = next(iter(sto_dict.keys()))
        return {symbol: msa_dist_path}

    ranges = get_ranges(sto_dict, parsed)
    splited_msas = split_msa_by_columns(msa_content, ranges)

    if len(splited_msas) == 1:
        msa_content = splited_msas[0]
        msa_dist_path = f"{MSA_DIST_DIR}/{target_id}.a3m"
        with open(msa_dist_path, "w") as f:
            f.write(msa_content)
        symbol = next(iter(sto_dict.keys()))
        return {symbol: msa_dist_path}

    seq2symbol = _prepare_seq2symbol(entities)
    msa_path_dict = {}
    for chain_symbol, msa_content in zip(sto_dict.keys(), splited_msas):
        msa_dist_path = f"{MSA_DIST_DIR}/{target_id}_{chain_symbol}.a3m"
        with open(msa_dist_path, "w") as f:
            f.write(msa_content)
        msa_path_dict[chain_symbol] = msa_dist_path
    return msa_path_dict


def _write_dummy_a3m(seq: str, path: str) -> None:
    """Write a query-only a3m (= depth 1) for protein MSA fallback."""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(f">query\n{seq}\n")


def _fetch_protein_msa_or_dummy(seq: str, paired_path: str, nonpaired_path: str,
                                 mode: str, timeout: int) -> str:
    """Fetch protein MSA via the Protenix MMseqs2 service; fall back to dummy on failure.

    Both 'protenix' and 'colabfold' modes call the same endpoint
    (protenix-server.com/api/msa, overridable via MMSEQS_SERVICE_HOST_URL).
    Returns "real" if the fetched a3m files were written; "dummy" if a
    query-only fallback was written (= timeout, network error, or
    mode == "dummy").
    """
    if mode == "dummy":
        print(
            f"[prepare_input] protein_msa_mode=dummy "
            f"-> writing query-only a3m for {os.path.basename(paired_path)}"
        )
        _write_dummy_a3m(seq, paired_path)
        _write_dummy_a3m(seq, nonpaired_path)
        return "dummy"

    fetch_script = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "fetch_protein_msa.py")
    print(
        f"[prepare_input] fetching protein MSA via {mode} "
        f"(timeout={timeout}s, seq_len={len(seq)})..."
    )
    try:
        subprocess.run(
            [sys.executable, fetch_script,
             "--sequence", seq,
             "--out_paired", paired_path,
             "--out_unpaired", nonpaired_path,
             "--mode", mode],
            check=True,
            timeout=timeout,
        )
        return "real"
    except subprocess.TimeoutExpired:
        print(
            f"[prepare_input] WARN: protein MSA fetch timed out after {timeout}s "
            f"-> falling back to dummy query-only a3m",
            file=sys.stderr,
        )
    except subprocess.CalledProcessError as e:
        print(
            f"[prepare_input] WARN: protein MSA fetch failed "
            f"(exit={e.returncode}) -> falling back to dummy query-only a3m",
            file=sys.stderr,
        )
    except Exception as e:  # noqa: BLE001
        print(
            f"[prepare_input] WARN: protein MSA fetch raised {type(e).__name__}: {e} "
            f"-> falling back to dummy query-only a3m",
            file=sys.stderr,
        )
    _write_dummy_a3m(seq, paired_path)
    _write_dummy_a3m(seq, nonpaired_path)
    return "dummy"


def prepare_input_json(target_id, sequence, entities, allseq, stoichiometry,
                      use_ligand, ligand_ids_str, ligand_smiles_str,
                      FLAG_cropped_rna_monomer=False,
                      crop_start=None, crop_end=None,
                      PROTENIX_INPUT_DIR=None,
                      MSA_DIST_DIR=None,
                      MSA_SRC_DIR=None,
                      protein_msa_mode="protenix",
                      protein_msa_timeout=3600):
    msa_path_dict = prepare_rna_msa(
        target_id, sequence, entities, allseq, stoichiometry,
        FLAG_cropped_rna_monomer=FLAG_cropped_rna_monomer,
        crop_start=crop_start, crop_end=crop_end,
        MSA_SRC_DIR=MSA_SRC_DIR, MSA_DIST_DIR=MSA_DIST_DIR,
    )

    ligand_entry = parse_ligand_info(ligand_ids_str, ligand_smiles_str) if use_ligand else []

    if FLAG_cropped_rna_monomer:
        msa_path = next(iter(msa_path_dict.values()))
        _content = [{
            "sequences": [{
                "rnaSequence": {
                    "sequence": sequence[crop_start:crop_end],
                    "count": 1,
                    "unpairedMsaPath": msa_path,
                }
            }],
            "name": target_id,
        }]
        _content[0]["sequences"].extend(ligand_entry)
        with open(f"{PROTENIX_INPUT_DIR}/{target_id}.json", "w") as f:
            json.dump(_content, f, indent=4, ensure_ascii=False)
        return

    sequences = []
    for ent in entities:
        seq = ent["seq"]
        chain_symbol_auth = ent["chain_symbol_auth"]
        entity = ent["entity"]
        count = ent["count"]

        if entity == "rna":
            if chain_symbol_auth in msa_path_dict:
                msa_path = msa_path_dict[chain_symbol_auth]
            else:
                # fallback: query-only dummy MSA
                msa_path = f"{MSA_DIST_DIR}/{target_id}_rna_{chain_symbol_auth}.a3m"
                with open(msa_path, "w") as f:
                    f.write(f">query\n{seq}\n")
            _chain_content = {"rnaSequence": {
                "sequence": seq, "count": count, "unpairedMsaPath": msa_path,
            }}

        elif entity == "rna.partner":
            msa_path = f"{MSA_DIST_DIR}/{target_id}_rna_partner_{chain_symbol_auth}.a3m"
            with open(msa_path, "w") as f:
                f.write(f">query\n{seq}\n")
            _chain_content = {"rnaSequence": {
                "sequence": seq, "count": count, "unpairedMsaPath": msa_path,
            }}

        elif entity == "protein":
            msa_path_paired = f"{MSA_DIST_DIR}/{target_id}_protein_{chain_symbol_auth}_pairing.a3m"
            msa_path_nonpaired = f"{MSA_DIST_DIR}/{target_id}_protein_{chain_symbol_auth}_non_pairing.a3m"
            _fetch_protein_msa_or_dummy(
                seq=seq,
                paired_path=msa_path_paired,
                nonpaired_path=msa_path_nonpaired,
                mode=protein_msa_mode,
                timeout=protein_msa_timeout,
            )
            _chain_content = {"proteinChain": {
                "sequence": seq, "count": count,
                "pairedMsaPath": msa_path_paired,
                "unpairedMsaPath": msa_path_nonpaired,
            }}

        elif entity == "dna":
            _chain_content = {"dnaSequence": {"sequence": seq, "count": count}}

        else:
            raise ValueError(f"Unknown entity type: {entity}")

        sequences.append(_chain_content)

    json_content = [{"sequences": sequences, "name": target_id}]
    json_content[0]["sequences"].extend(ligand_entry)
    with open(f"{PROTENIX_INPUT_DIR}/{target_id}.json", "w") as f:
        json.dump(json_content, f, indent=4, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_csv", type=str,
                        default=DEFAULT_TEST_CSV)
    parser.add_argument("--msa_dir", type=str, default=DEFAULT_MSA_DIR)
    parser.add_argument("--protenix_work_dir", type=str, default="./protenix_work")
    parser.add_argument("--rna_max_len", "-rml", type=int, default=1100)
    parser.add_argument("--multimer_max_len", "-mml", type=int, default=1100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_gpu", type=int, default=1)
    parser.add_argument("--sequential_json", "-sj", action="store_true", default=False)
    parser.add_argument("--crop_mode", "-cm", type=str, default="top",
                        choices=["random", "top"])
    parser.add_argument("--no_ligand", "-nl", action="store_true", default=False)
    parser.add_argument("--bpp_dir", type=str, default="protenix_work/bpp_pt",
                        help="BPP .pt directory; existence check only at this stage")
    parser.add_argument("--target_ids", type=str, default=None,
                        help="comma-separated subset of target_ids (for smoke tests)")
    parser.add_argument("--protein_msa_mode", type=str, default="protenix",
                        choices=["protenix", "colabfold", "dummy"],
                        help="Protein MSA acquisition mode for M-targets. "
                             "'protenix' (default) and 'colabfold' fetch from the "
                             "Protenix MMseqs2 service (protenix-server.com/api/msa); "
                             "'protenix' is the strategy the upstream server is "
                             "primarily designed for and is verified to return full "
                             "results, while 'colabfold' often returns partial output "
                             "on the same endpoint. 'dummy' writes a query-only a3m "
                             "(= depth 1, matches the legacy kaggle-era offline behaviour).")
    parser.add_argument("--protein_msa_timeout", type=int, default=3600,
                        help="Per-chain timeout in seconds for protein MSA fetch (default: 3600). "
                             "On timeout, falls back to a dummy query-only a3m. "
                             "Total wall time scales linearly with the number of protein chains.")
    args = parser.parse_args()
    args.use_ligand = not args.no_ligand

    PROTENIX_WORK_DIR = args.protenix_work_dir
    os.makedirs(PROTENIX_WORK_DIR, exist_ok=True)
    with open(f"{PROTENIX_WORK_DIR}/prepare_inputs_config_log.json", "w") as f:
        json.dump(vars(args), f, indent=4, ensure_ascii=False)

    PROTENIX_INPUT_DIR = os.path.join(PROTENIX_WORK_DIR, "inputs")
    MSA_DIST_DIR = os.path.join(PROTENIX_WORK_DIR, "msa_split")
    MSA_SRC_DIR = args.msa_dir

    os.makedirs(PROTENIX_INPUT_DIR, exist_ok=True)
    os.makedirs(MSA_DIST_DIR, exist_ok=True)
    os.makedirs(f"{PROTENIX_WORK_DIR}/entities", exist_ok=True)
    os.makedirs(f"{PROTENIX_WORK_DIR}/entities.raw", exist_ok=True)
    os.makedirs(f"{PROTENIX_WORK_DIR}/protenix2auth_mapping", exist_ok=True)

    rna_max_len = args.rna_max_len
    multimer_max_len = args.multimer_max_len
    np.random.seed(args.seed)

    # dtype={'target_id': str} prevents auto-parsing of scientific notation
    test = pd.read_csv(args.test_csv, dtype={"target_id": str})

    if args.target_ids:
        keep = [t.strip() for t in args.target_ids.split(",") if t.strip()]
        test = test[test["target_id"].isin(keep)].reset_index(drop=True)
        print(f"[prepare_input] subset: {len(test)} target(s) = {keep}")

    cropped_info = {}
    for _, r in test.iterrows():
        FLAG_cropped_rna_monomer = False
        target_id = r["target_id"]
        sequence = r["sequence"]
        allseq = r["all_sequences"]
        stoichiometry = r["stoichiometry"]
        ligand_ids = r["ligand_ids"]
        ligand_smiles = r["ligand_SMILES"]

        print(f"[prepare_input] {target_id}")

        entities_raw = resolve_entities(allseq, stoichiometry)
        with open(f"{PROTENIX_WORK_DIR}/entities.raw/{target_id}.json", "w") as f:
            json.dump(entities_raw, f, indent=4, ensure_ascii=False)

        entities = copy.deepcopy(entities_raw)
        multimer_seq_len_sum = sum(len(ent["seq"]) * ent["count"] for ent in entities)

        if multimer_seq_len_sum > multimer_max_len:
            # Drop protein/DNA/partner entities to fall back to an RNA-only multimer
            entities = [ent for ent in entities if ent["entity"] == "rna"]

        rna_seq_len_sum = sum(
            len(ent["seq"]) * ent["count"] for ent in entities if ent["entity"] == "rna"
        )

        if rna_seq_len_sum > rna_max_len:
            # cropped RNA monomer (also crop the MSA accordingly)
            FLAG_cropped_rna_monomer = True
            crop_start, crop_end, seq = crop(sequence, rna_max_len, crop_mode=args.crop_mode)
            entities = [{
                "seq": seq, "chain_symbol_auth": None, "entity": "rna",
                "count": 1, "crop_position": [crop_start, crop_end],
            }]
            prot2auth_mapping: List[dict] = []
            cropped_info[target_id] = {
                "full_length": len(sequence),
                "crop_start": crop_start, "crop_end": crop_end,
            }
        else:
            crop_start, crop_end = None, None
            prot2auth_mapping = prepare_protenix_chain_mapping(entities)

        with open(f"{PROTENIX_WORK_DIR}/entities/{target_id}.json", "w") as f:
            json.dump(entities, f, indent=4, ensure_ascii=False)

        with open(f"{PROTENIX_WORK_DIR}/protenix2auth_mapping/{target_id}.json", "w") as f:
            json.dump(prot2auth_mapping, f, indent=4, ensure_ascii=False)

        prepare_input_json(
            target_id, sequence, entities, allseq, stoichiometry,
            use_ligand=args.use_ligand,
            ligand_ids_str=ligand_ids, ligand_smiles_str=ligand_smiles,
            FLAG_cropped_rna_monomer=FLAG_cropped_rna_monomer,
            crop_start=crop_start, crop_end=crop_end,
            PROTENIX_INPUT_DIR=PROTENIX_INPUT_DIR,
            MSA_DIST_DIR=MSA_DIST_DIR,
            MSA_SRC_DIR=MSA_SRC_DIR,
            protein_msa_mode=args.protein_msa_mode,
            protein_msa_timeout=args.protein_msa_timeout,
        )

    with open(f"{PROTENIX_WORK_DIR}/cropped_info.json", "w") as f:
        json.dump(cropped_info, f, indent=4, ensure_ascii=False)

    # ----- BPP .pt existence check (when bpp_dir is given) -----
    if args.bpp_dir:
        print(f"\n{'=' * 60}")
        print(f"BPP file check: {args.bpp_dir}")
        bpp_found, bpp_missing = [], []
        for _, r in test.iterrows():
            tid = r["target_id"]
            allseq = r["all_sequences"]
            pdb_id = tid.split("_")[0] if "_" in tid else tid
            m = re.search(rf">{re.escape(pdb_id)}_(\d+)\|", str(allseq))
            entity_id = m.group(1) if m else "1"
            bpp_filename = f"{pdb_id.upper()}_{entity_id}.pt"
            bpp_path = os.path.join(args.bpp_dir, bpp_filename)
            if os.path.exists(bpp_path):
                bpp_found.append(tid)
            else:
                bpp_missing.append({"target_id": tid, "expected_file": bpp_filename})
        print(f"  Found: {len(bpp_found)} / {len(test)} targets")
        if bpp_missing:
            print(f"  Missing: {len(bpp_missing)} targets:")
            for item in bpp_missing:
                print(f"    {item['target_id']}  (expected: {item['expected_file']})")
        out_p = os.path.join(PROTENIX_WORK_DIR, "bpp_missing_targets.txt")
        with open(out_p, "w") as f:
            f.write(f"bpp_dir: {args.bpp_dir}\n")
            f.write(f"found: {len(bpp_found)} / {len(test)}\n")
            f.write(f"missing: {len(bpp_missing)}\n")
            f.write("---\n")
            for item in bpp_missing:
                f.write(f"{item['target_id']}\t{item['expected_file']}\n")
        print(f"  Saved: {out_p}")
        print(f"{'=' * 60}")

    # ----- GPU LPT partition (target_tokens^2 cost) -----
    if not args.sequential_json:
        print(f"\n{'=' * 60}")
        print(f"Assigning {len(test)} targets to {args.n_gpu} GPUs (LPT)")

        all_target_data = []
        for p in glob.glob(f"{PROTENIX_INPUT_DIR}/*.json"):
            all_target_data.append(json.load(open(p))[0])

        target_tokens = []
        for td in all_target_data:
            tokens = 0
            for seq_entry in td.get("sequences", []):
                for key in ("rnaSequence", "proteinChain", "dnaSequence"):
                    if key in seq_entry:
                        seq_len = len(seq_entry[key].get("sequence", ""))
                        cnt = seq_entry[key].get("count", 1)
                        tokens += seq_len * cnt
                        break
            target_tokens.append((td, tokens))

        target_tokens.sort(key=lambda x: x[1], reverse=True)
        gpu_costs = [0.0] * args.n_gpu
        gpu_assignments = [[] for _ in range(args.n_gpu)]
        for td, tokens in target_tokens:
            cost = tokens * tokens
            min_gpu = min(range(args.n_gpu), key=lambda g: gpu_costs[g])
            gpu_costs[min_gpu] += cost
            gpu_assignments[min_gpu].append((td, tokens))

        for gpu_id in range(args.n_gpu):
            gpu_assignments[gpu_id].reverse()  # Schedule lighter targets first
            target_list_path = os.path.join(PROTENIX_INPUT_DIR, f"gpu{gpu_id}_targets.txt")
            with open(target_list_path, "w") as f:
                for td, _ in gpu_assignments[gpu_id]:
                    f.write(td["name"] + "\n")
            total_cost = gpu_costs[gpu_id]
            print(f"\nGPU {gpu_id}: {len(gpu_assignments[gpu_id])} targets (cost={total_cost:.0f})")
            print(f"  File: {target_list_path}")
            for td, tokens in gpu_assignments[gpu_id]:
                print(f"    {td['name']}: {tokens} tokens (cost={tokens * tokens})")
        print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
