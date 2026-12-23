"""Transcript and exon structure tool (S layer) for 3M-BioKN."""

from __future__ import annotations

from typing import Any, Sequence

from biokn.backends.base import BioKNBackend

from .exons import exons as format_exons_tool
from .exons import query_exons
from .serialize import format_transcripts


def query_transcripts(
    backend: BioKNBackend,
    query: str,
    compare_with: str = "",
    exons: str | Sequence[str] | None = None,
    *,
    max_transcripts: int = 40,
    include_exons: bool | None = None,
    include_low_psi: bool = False,
) -> dict[str, Any]:
    """Return structured transcript structure, exon comparison, or exon PSI lookup."""
    if exons:
        return query_exons(backend, query, exons, include_low_psi=include_low_psi)
    return backend.query_transcripts(
        query,
        compare_with=compare_with or "",
        max_transcripts=max_transcripts,
        include_exons=include_exons,
    )


def transcripts(
    backend: BioKNBackend,
    query: str,
    compare_with: str = "",
    exons: str | Sequence[str] | None = None,
    *,
    max_transcripts: int = 40,
    include_exons: bool | None = None,
    include_low_psi: bool = False,
) -> str:
    """Format Ensembl 116 transcript structure, exon diff, or exon usage + PSI."""
    if exons:
        return format_exons_tool(backend, query, exons, include_low_psi=include_low_psi)
    res = backend.query_transcripts(
        query,
        compare_with=compare_with or "",
        max_transcripts=max_transcripts,
        include_exons=include_exons,
    )
    return format_transcripts(res)
