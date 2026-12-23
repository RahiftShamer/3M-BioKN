"""Perturbation results tool (P layer) for 3M-BioKN.

Covers both genetic CRISPR Perturb-seq screens (with ``|log2FC| >= 8`` artifact
masking and Eq. (3) five-state measured-null vs. outside-domain vs. unmeasured
distinction) and LINCS L1000 978-landmark compound transcriptional signatures.
"""

from __future__ import annotations

import re
from typing import Any

from biokn.backends.base import BioKNBackend

from .serialize import format_compound_perturbation, format_genetic_perturbation


def _parse_gene_list(genes: str | None) -> list[str]:
    if not genes:
        return []
    return [g.strip().upper() for g in re.split(r"[,;\s]+", str(genes)) if g.strip()]


def query_perturbation(
    backend: BioKNBackend,
    perturbation: str,
    cell_line: str = "",
    dose_um: float = 0.0,
    time_h: float = 0.0,
    genes: str = "",
    reference: bool = False,
    include_failed_qc: bool = False,
    limit: int = 20,
) -> dict[str, Any]:
    """Return structured genetic and/or compound perturbation results."""
    q = (perturbation or "").strip()
    if not q:
        return {
            "available": True,
            "error": (
                "Give a perturbation: a gene symbol (genetic perturbation) or a compound "
                "(name, InChIKey, or node id)."
            ),
        }
    lim = max(1, min(int(limit or 20), 100))
    gl = _parse_gene_list(genes)

    genetic = backend.query_genetic_perturbation(
        q, cell_line=cell_line, genes=gl, limit=lim
    )
    if not genetic.get("available", True):
        return genetic

    compound = backend.query_compound_perturbation(
        q,
        cell_line=cell_line,
        dose_um=float(dose_um or 0.0),
        time_h=float(time_h or 0.0),
        genes=gl,
        reference=bool(reference),
        include_failed_qc=bool(include_failed_qc),
        limit=lim,
    )
    return {"available": True, "query": q, "genetic": genetic, "compound": compound}


def perturbation_results(
    backend: BioKNBackend,
    perturbation: str,
    cell_line: str = "",
    dose_um: float = 0.0,
    time_h: float = 0.0,
    genes: str = "",
    reference: bool = False,
    include_failed_qc: bool = False,
    limit: int = 20,
) -> str:
    """Format measured genetic and/or compound perturbation -> expression results."""
    res = query_perturbation(
        backend,
        perturbation=perturbation,
        cell_line=cell_line,
        dose_um=dose_um,
        time_h=time_h,
        genes=genes,
        reference=reference,
        include_failed_qc=include_failed_qc,
        limit=limit,
    )
    if not res.get("available", True):
        return str(res.get("reason", "This knowledge network has no perturbation -> expression results."))
    if res.get("error"):
        return str(res["error"])

    parts: list[str] = []
    gen = res.get("genetic") or {}
    if gen.get("found") or gen.get("cell_filter_miss"):
        txt = format_genetic_perturbation(gen)
        if txt:
            parts.append(txt)

    cmp_ = res.get("compound") or {}
    if cmp_.get("found"):
        txt = format_compound_perturbation(cmp_)
        if txt:
            parts.append(txt)

    if not parts:
        return (
            f"No perturbation results for {res['query']!r} in this knowledge network "
            "(not a perturbed gene in any Perturb-seq screen here, and no matching compound "
            "with LINCS signatures). For a compound, try its InChIKey or a node id from find_entity."
        )
    return "\n\n".join(parts)
