"""Resolve entities (RNA / protein / DNA) from all_sequences + stoichiometry.

Main API: resolve_entities(all_seq, stoichiometry) -> list[dict]
  Each entity: {seq, chain_symbol_auth, entity: "rna"|"rna.partner"|"protein"|"dna", count}

Addresses the "stoichiometry pitfall": the stoichiometry column only reports
RNA chains, so protein/DNA partners must be classified from the sequence content of
all_sequences (handled here in _classify_partner_chain).

Inlined port of resolve_entities + helpers from /039/scripts/lib/bpp_filter.py
(only the entity-resolution part is extracted; BPP filter logic is omitted).
Behaves identically to 038/prepare_inputs.py:_parse_fasta_official / resolve_entities.
"""
from __future__ import annotations

import re
from typing import Dict, List, Tuple

# Set of single-char codes allowed for nucleic acids (RNA/DNA)
NA_CHARS = set("ACGUTNX")


def _parse_fasta_official(fasta_content: str) -> Dict[str, Tuple[str, List[str]]]:
    """Parse the FASTA string from the all_sequences column.

    Returns: {auth_chain_id: (sequence, [list_of_auth_chain_ids])}
    """
    result: Dict[str, Tuple[str, List[str]]] = {}
    lines = fasta_content.strip().split("\n")

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith(">"):
            parts = line.split("|")
            if len(parts) < 2:
                auth_chain_ids: List[str] = []
                chains_part = ""
            else:
                chains_part = parts[1].strip()
                auth_chain_ids = []
                replaced = re.sub(r"^Chains? ", "", chains_part)
                chains = replaced.split(",")
                for chain in chains:
                    m = re.search(r"\[auth ([^\]]+)\]", chain)
                    if m:
                        auth_chain_ids.append(m.group(1).strip())
                    else:
                        c = chain.strip()
                        if c:
                            auth_chain_ids.append(c)

            primary = auth_chain_ids[0] if auth_chain_ids else None
            sequence = ""
            while (i + 1) < len(lines) and not lines[i + 1].startswith(">"):
                sequence += lines[i + 1].strip()
                i += 1
            if primary is not None:
                result[primary] = (sequence, auth_chain_ids)
        i += 1

    return result


def _parse_stoichiometry(stoichiometry: str) -> Dict[str, int]:
    """'A:1;B:2' -> {'A': 1, 'B': 2}"""
    result: Dict[str, int] = {}
    for part in stoichiometry.split(";"):
        symbol, count = part.split(":")
        result[symbol] = int(count)
    return result


def _classify_partner_chain(seq: str) -> str:
    """Classify the entity type of a partner chain (identical to 038/prepare_inputs.py:147-152).

    - protein: anything beyond NA (contains amino-acid-only chars such as E/F/I/L/K/M/P/Q/W/Y)
    - dna:     NA-only and no U
    - rna.partner: NA-only and contains U (= RNA not in stoichiometry, treated as a partner)
    """
    if len(set(seq) - NA_CHARS) > 0:
        return "protein"
    if "U" not in seq:
        return "dna"
    return "rna.partner"


def resolve_entities(all_seq: str, stoichiometry: str) -> List[dict]:
    """all_sequences + stoichiometry -> entity list.

    Each entity: {seq, chain_symbol_auth, entity, count}
        entity in {"rna", "rna.partner", "protein", "dna"}

    Auth chains listed in stoichiometry are reflected as "rna" + count.
    Chains not listed are classified as partners from sequence content + count=1.
    """
    parsed = _parse_fasta_official(all_seq)
    sto_cnt = _parse_stoichiometry(stoichiometry)
    entities: List[dict] = []
    for symbol, (seq, _) in parsed.items():
        if symbol in sto_cnt:
            entity = "rna"
            n = sto_cnt[symbol]
        else:
            entity = _classify_partner_chain(seq)
            n = 1
        entities.append({
            "seq": seq,
            "chain_symbol_auth": symbol,
            "entity": entity,
            "count": n,
        })
    return entities
