"""High-level wrapper: classify the target and dispatch to R_monomer.py / R_multimer.py.

Args:
    --target_id          : target_id to process
    --test_csv           : test_sequences.csv in the organizer-provided format
    --msa_path           : corresponding MSA fasta file
    --num_seeds          : number of Protenix seeds (default 20)
    [--vram_gb]          : GPU VRAM [GB] (= used to auto-determine chunk args, default 24)

Logic:
    1. classify_target() determines the category (= R-monomer / R-multimer-* / M-target)
       -> selects R_monomer.py or R_multimer.py
       (= per-entity classification via entity_utils.resolve_entities,
          aligned with the category-determination logic in run_add_casp_header.sh)
    2. build_chunk_args() decides the protenix chunk override CLI from
       n_token + n_chain + vram_gb
    3. should_skip_rnapro() decides whether to skip RNAPro based on
       partner / ligand / VRAM envelope -> determines whether to forward --skip_rnapro
    4. Launch the selected pipeline via subprocess
    5. After completion, aggregate the 5 submission slots into out/<tid>/casp_submit/
       and emit a mapping JSON

NOTE:
    Helper functions are defined inline in this file (= only entity_utils is reused
    from existing modules; classify / chunk_args / slot aggregation are dispatch-only
    logic not called from elsewhere, so they are not split into separate files).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

# === path setup ===
THIS_DIR = Path(__file__).resolve().parent
REPO_DIR = THIS_DIR.parent
FORMAT_UTILS = REPO_DIR / "scripts" / "format_utils"
sys.path.insert(0, str(FORMAT_UTILS))

from entity_utils import resolve_entities  # noqa: E402


# === inline helper 1: determine target category + dispatch destination pipeline ===
def classify_target(test_csv: str, target_id: str) -> dict:
    """1 csv row -> determine category + select dispatch pipeline.

    Category logic is aligned with the inline python in scripts/Protenix/run_add_casp_header.sh:
        - has_partner (= contains protein/dna/rna.partner) -> M-target
        - n_rna_entity == 1 and n_rna_total == 1           -> R-monomer
        - n_rna_entity == 1 and n_rna_total >= 2           -> R-multimer-homo
        - else                                             -> R-multimer-hetero

    Notebook dispatch:
        R-monomer       -> R_monomer.py
        the other 3     -> R_multimer.py
    """
    df = pd.read_csv(test_csv)
    rows = df[df["target_id"] == target_id]
    if len(rows) == 0:
        raise ValueError(f"target {target_id!r} not found in {test_csv}")
    row = rows.iloc[0]

    entities = resolve_entities(str(row["all_sequences"]), str(row["stoichiometry"]))

    n_rna_entity = sum(1 for e in entities if e["entity"] == "rna")
    n_rna_total = sum(e["count"] for e in entities if e["entity"] == "rna")
    has_partner = any(
        e["entity"] in ("protein", "dna", "rna.partner") for e in entities
    )
    # Determine whether the target contains a ligand (= True if csv ligand_SMILES column is non-empty).
    # RNAPro / RNAPro_assembly are designed for RNA-only inference and cannot handle ligand atoms,
    # so for ligand-containing targets we fill all 5 slots with Protenix only (= skip decision in dispatcher).
    ligand_smiles = str(row.get("ligand_SMILES", "") or "")
    has_ligand = bool(
        ligand_smiles
        and ligand_smiles.lower() != "nan"
        and ligand_smiles.strip() != ""
    )
    # Total token count over all entities (= RNA + protein + DNA + rna.partner) matches Protenix's N_token.
    # The old implementation `len(row["sequence"])` only concatenates RNA chains and diverges for M-targets
    # (= the csv `sequence` column contains only the RNA part; protein/DNA are not included).
    n_token_total = sum(len(e["seq"]) * e["count"] for e in entities)

    if has_partner:
        category = "M-target"
    elif n_rna_entity == 1 and n_rna_total == 1:
        category = "R-monomer"
    elif n_rna_entity == 1 and n_rna_total >= 2:
        category = "R-multimer-homo"
    else:
        category = "R-multimer-hetero"

    pipeline = "R_monomer" if category == "R-monomer" else "R_multimer"

    return {
        "category": category,
        "pipeline": pipeline,
        "n_rna_entity": n_rna_entity,
        "n_rna_total": n_rna_total,
        "has_partner": has_partner,
        "has_ligand": has_ligand,
        "n_token_total": n_token_total,
        "stoichiometry": str(row["stoichiometry"]),
    }


# === inline helper 3: determine whether to skip RNAPro / RNAPro_assembly ===
def should_skip_rnapro(n_token: int, vram_gb: int, rnapro_token_limit: int,
                       has_partner: bool = False, has_ligand: bool = False) -> tuple[bool, str]:
    """Decide whether to skip RNAPro / RNAPro_assembly (= multi-criterion OR; skip if any is true).

    Reasons (= priority order):
      1. has_partner (= M-target containing protein/DNA)
         -> RNAPro is designed for RNA-only inference; protein chains risk internal crashes
         -> Strategy: fill all 5 slots with Protenix only (= confirmed with user)
      2. has_ligand (= ligand_SMILES column is non-empty)
         -> Ligand atoms are not passed to the RNAPro architecture; binding-pocket prediction is inaccurate
         -> Protenix BPP / plain can run inference with ligands; fill slots from there
      3. n_token > rnapro_token_limit (= exceeds VRAM envelope)
         -> RibonanzaNet2 stack VRAM estimate (= /04 R2320s0 OOM trace);
            on a 24GB GPU, anything over ~550 tokens risks OOM

    On 80GB+ GPUs only (3) (= VRAM limit) is disabled; (1)+(2) (= partner/ligand) are
    architecture constraints independent of GPU capacity and are always active.

    Returns:
        (skip: bool, reason: str)
            reason = "partner" | "ligand" | "vram_envelope" | "" (= when not skipping)
    """
    if has_partner:
        return True, "partner"
    if has_ligand:
        return True, "ligand"
    if vram_gb >= 80:
        return False, ""
    if n_token > rnapro_token_limit:
        return True, "vram_envelope"
    return False, ""


# === inline helper 2: determine protenix chunk override args ===
def build_chunk_args(n_token: int, n_chain: int, vram_gb: int = 24) -> str:
    """Return the protenix chunk override CLI string from n_token + n_chain + GPU VRAM.

    Strategy differs between R-monomer (= n_chain=1) and R-multimer / M-target (= n_chain>=2):
      - R-monomer: triangle ops dominate; chunk_size adjustment is effective
      - R-multimer: MSA + ConfidenceHead + atom-level diffusion etc. dominate;
                   peak barely moves with chunk_size (= measured on R2325 at 998 tokens),
                   so only sample_diffusion_chunk_size is applied (= +60s latency only)

    Threshold rationale:
      - 850 token: 16GB VRAM envelope (= kaggle T4 limit)
      - 1500 token: 24GB envelope w/ chunk=128 (= prior-turn estimate)
      - 700 token: R-multimer vanilla envelope ~= 16GB (= measured on R2325)

    NOTE: Pass nothing if vanilla values are within practical range
    (= preserves backward compatibility + avoids latency penalty).
    """
    if vram_gb >= 80:
        return ""

    if n_chain == 1:  # R-monomer
        if n_token <= 850:
            return ""
        if n_token <= 1500:
            return ("--chunk_size 128 "
                    "--dynamic_chunk_size False "
                    "--sample_diffusion_chunk_size 1")
        return ("--chunk_size 64 "
                "--dynamic_chunk_size False "
                "--sample_diffusion_chunk_size 1")

    # R-multimer / M-target
    if n_token <= 700:
        return ""
    return "--sample_diffusion_chunk_size 1"


# === inline helper 4: aggregate 5 submission slots ===
def _pick_protenix_submission_dir(out_dir: Path, target_id: str) -> Path | None:
    """From Protenix casp_submission.{bpp,plain}/<tid>/, return whichever exists.

    Priority: bpp > plain
      (= for R-monomer with BPP eligibility, prefer the higher-confidence BPP output;
         when BPP is unavailable due to ligand or forced plain for R-multimer, only plain exists)

    Returns: dir containing model_*.pdb, or None if neither exists.
    """
    for branch in ("bpp", "plain"):
        d = out_dir / "Protenix" / f"casp_submission.{branch}" / target_id
        if d.is_dir() and any(d.glob("model_*.pdb")):
            return d
    return None


def _rewrite_model_header(src_pdb: Path, dst_pdb: Path, new_model_idx: int) -> None:
    """Rewrite the MODEL line in src with new_model_idx and write to dst.

    PDB MODEL line format (= rules_format.md):
        MODEL     1
        ^ "MODEL" + spaces + int 1-5 (= appears once per file)
    """
    import re
    text = src_pdb.read_text()
    new_text = re.sub(
        r"^MODEL\s+\d+\s*$",
        f"MODEL     {new_model_idx}",
        text, count=1, flags=re.MULTILINE,
    )
    dst_pdb.write_text(new_text)


def collect_5_slots(out_dir: Path, target_id: str, info: dict) -> tuple[list, list]:
    """Aggregate 5 submission slots and emit a mapping JSON.

    Slot allocation:
      - slots 1-3: Protenix top 3
      - slots 4-5: RNAPro / RNAPro_assembly top 2
      - Shortfall (= rnapro skipped / failed) is filled from Protenix (= protenix top 4-5)
      - TBM is not used (= avoids the visual impact of linear padding artifacts)
      - If 5 slots cannot be filled, finish with whatever is available (= warning only)

    Returns:
        (slots, warnings)
            slots: list of dict [{"new_idx", "src_pdb", "source"}]
            warnings: list of str
    """
    import json

    submit_dir = out_dir / "casp_submit"
    submit_dir.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []

    # === Source 1: Protenix (= prefer bpp, fallback to plain) ===
    protenix_dir = _pick_protenix_submission_dir(out_dir, target_id)
    if protenix_dir is None:
        protenix_pdbs: list[Path] = []
        warnings.append(
            f"Protenix submission dir missing: {out_dir}/Protenix/casp_submission.{{bpp,plain}}/{target_id}"
        )
        protenix_branch = None
    else:
        protenix_pdbs = sorted(
            protenix_dir.glob("model_*.pdb"),
            key=lambda p: int(p.stem.replace("model_", "")),
        )
        protenix_branch = protenix_dir.parent.name.replace("casp_submission.", "")  # = "bpp" or "plain"

    # === Source 2: RNAPro / RNAPro_assembly ===
    rnapro_subdir = "RNAPro" if info["category"] == "R-monomer" else "RNAPro_assembly"
    rnapro_dir = out_dir / rnapro_subdir / "casp_submission" / target_id
    if rnapro_dir.is_dir():
        rnapro_pdbs = sorted(
            rnapro_dir.glob("model_*.pdb"),
            key=lambda p: int(p.stem.replace("model_", "")),
        )
    else:
        rnapro_pdbs = []
        warnings.append(f"{rnapro_subdir} submission dir missing: {rnapro_dir}")

    # === Slot allocation ===
    slots: list[dict] = []
    n_protenix_basic = min(3, len(protenix_pdbs))  # base 3 slots (= protenix top 3)
    n_rnapro_basic = min(2, len(rnapro_pdbs))      # base 2 slots (= rnapro top 2)

    # slot 1..n_protenix_basic: protenix top
    for i in range(n_protenix_basic):
        slots.append({
            "new_idx": len(slots) + 1,
            "src_pdb": protenix_pdbs[i],
            "source": f"protenix_{protenix_branch}",
        })

    # slot 4..5 (= continuation): RNAPro top
    for i in range(n_rnapro_basic):
        slots.append({
            "new_idx": len(slots) + 1,
            "src_pdb": rnapro_pdbs[i],
            "source": rnapro_subdir,
        })

    # Fill the remaining slots from Protenix (= top 4 onwards)
    while len(slots) < 5:
        protenix_fallback_idx = (len(slots) - n_rnapro_basic)  # past those already taken in n_protenix_basic
        if protenix_fallback_idx >= len(protenix_pdbs):
            break
        slots.append({
            "new_idx": len(slots) + 1,
            "src_pdb": protenix_pdbs[protenix_fallback_idx],
            "source": f"protenix_{protenix_branch}_fallback",
        })

    if len(slots) < 5:
        warnings.append(
            f"only {len(slots)}/5 slots filled "
            f"(protenix={len(protenix_pdbs)}, rnapro={len(rnapro_pdbs)}); "
            f"check on the CASP submission page and fill manually if needed"
        )

    # === Copy PDBs + rewrite MODEL line + build mapping ===
    mapping: dict = {}
    for slot in slots:
        dst = submit_dir / f"model_{slot['new_idx']}.pdb"
        _rewrite_model_header(slot["src_pdb"], dst, slot["new_idx"])
        original_model_idx = int(slot["src_pdb"].stem.replace("model_", ""))
        mapping[f"model_{slot['new_idx']}.pdb"] = {
            "src_pdb": str(slot["src_pdb"]),
            "source": slot["source"],
            "original_model_idx": original_model_idx,
        }

    # === Write mapping JSON ===
    with open(submit_dir / "slot_mapping.json", "w") as f:
        json.dump({
            "target_id": target_id,
            "category": info["category"],
            "n_slots_emitted": len(slots),
            "protenix_branch": protenix_branch,
            "rnapro_subdir": rnapro_subdir,
            "n_protenix_available": len(protenix_pdbs),
            "n_rnapro_available": len(rnapro_pdbs),
            "slots": mapping,
            "warnings": warnings,
        }, f, indent=2)

    return slots, warnings


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--target_id", "-ti", required=True, type=str)
    ap.add_argument("--test_csv", "-tsc", required=True, type=str)
    ap.add_argument("--msa_path", "-mp", required=True, type=str,
                    help="corresponding MSA fasta file")
    ap.add_argument("--num_seeds", "-ns", type=int, default=20,
                    help="number of Protenix seeds (default 20)")
    ap.add_argument("--vram_gb", type=int, default=24,
                    help="GPU VRAM [GB] (= used to auto-determine chunk args, default 24)")
    ap.add_argument("--rnapro_token_limit", "-rtl", type=int, default=550,)
    args = ap.parse_args()

    info = classify_target(args.test_csv, args.target_id)
    chunk_args = build_chunk_args(
        n_token=info["n_token_total"],
        n_chain=info["n_rna_total"] + (1 if info["has_partner"] else 0),
        vram_gb=args.vram_gb,
    )
    skip_rnapro, skip_reason = should_skip_rnapro(
        n_token=info["n_token_total"],
        vram_gb=args.vram_gb,
        rnapro_token_limit=args.rnapro_token_limit,
        has_partner=info["has_partner"],
        has_ligand=info["has_ligand"],
    )
    skip_rnapro_flag = "--skip_rnapro" if skip_rnapro else ""
    # TBM is only used as a RNAPro prior, so when RNAPro is skipped there is no
    # consumer for it. M-target additionally requires this (= build_complex.py
    # excludes RNA + partner targets and would otherwise leave the pipeline in a
    # half-initialized state).
    skip_tbm = skip_rnapro
    skip_tbm_flag = "--skip_tbm" if skip_tbm else ""

    print("=" * 60)
    print("run_inference.py: dispatch wrapper")
    print(f"  target_id          = {args.target_id}")
    print(f"  category           = {info['category']}")
    print(f"  pipeline           = {info['pipeline']}.py")
    print(f"  stoichiometry      = {info['stoichiometry']}")
    print(f"  n_token_total      = {info['n_token_total']}")
    print(f"  n_rna_entity       = {info['n_rna_entity']}")
    print(f"  n_rna_total        = {info['n_rna_total']}")
    print(f"  has_partner        = {info['has_partner']}")
    print(f"  has_ligand         = {info['has_ligand']}")
    print(f"  vram_gb            = {args.vram_gb}")
    print(f"  chunk_args         = {chunk_args!r}")
    print(f"  rnapro_token_limit = {args.rnapro_token_limit}")
    print(f"  skip_rnapro        = {skip_rnapro}"
          + (f"  (reason: {skip_reason})" if skip_reason else ""))
    print(f"  skip_tbm           = {skip_tbm}"
          + (f"  (reason: {skip_reason})" if skip_reason else ""))
    print("=" * 60)

    pipeline_py = REPO_DIR / "pipeline" / f"{info['pipeline']}.py"
    cmd = (
        f"python {pipeline_py} "
        f"--target_id {args.target_id} "
        f"--TEST_SEQS_CSV {args.test_csv} "
        f"--MSA_path {args.msa_path} "
        f"--NUM_SEEDS {args.num_seeds} "
        f"{chunk_args} "
        f"{skip_rnapro_flag} "
        f"{skip_tbm_flag}"
    ).strip()
    print(f"\n$ {cmd}\n")
    rc = subprocess.run(cmd, shell=True).returncode

    # === Step 5: Aggregate 5 slots for submission (run regardless of rc, attempt as much as possible even if partially successful) ===
    out_dir = REPO_DIR / "out" / args.target_id
    print("\n" + "=" * 60)
    print("collect_5_slots: Aggregating 5 structures for submission")
    print("=" * 60)
    slots, warnings = collect_5_slots(out_dir, args.target_id, info)
    submit_dir = out_dir / "casp_submit"
    print(f"\n=== Submission slots ({len(slots)}/5) ===")
    for slot in slots:
        print(f"  model_{slot['new_idx']}.pdb  <-  [{slot['source']}]  {slot['src_pdb'].name}")
    for w in warnings:
        print(f"  WARN: {w}")
    print(f"\n  output dir   : {submit_dir}")
    print(f"  mapping JSON : {submit_dir}/slot_mapping.json")

    sys.exit(rc)


if __name__ == "__main__":
    main()
