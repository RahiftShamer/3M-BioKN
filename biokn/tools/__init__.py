"""Unified 7-tool interface and serialization layer for 3M-BioKN."""

from __future__ import annotations

from typing import Sequence

from biokn.backends.base import BioKNBackend

from .exons import exons, query_exons
from .general import edges_between, find_entity, get_entity, neighbors
from .perturbation import perturbation_results, query_perturbation
from .residues import query_residues, residues
from .serialize import DEFAULT_MAX_CHARS, truncate_text
from .transcripts import query_transcripts, transcripts

ALL_TOOL_NAMES: tuple[str, ...] = (
    "find_entity",
    "get_entity",
    "neighbors",
    "edges_between",
    "perturbation_results",
    "residues",
    "transcripts",
)


class ToolSuite:
    """Convenience wrapper binding all 7 tools to a single :class:`BioKNBackend`."""

    def __init__(self, backend: BioKNBackend) -> None:
        self.backend = backend

    def find_entity(self, query: str, limit: int = 10) -> str:
        return find_entity(self.backend, query, limit=limit)

    def get_entity(self, id: str) -> str:
        return get_entity(self.backend, id)

    def neighbors(
        self, id: str, relation: str = "", limit: int = 25, offset: int = 0
    ) -> str:
        return neighbors(self.backend, id, relation=relation, limit=limit, offset=offset)

    def edges_between(self, id_a: str, id_b: str) -> str:
        return edges_between(self.backend, id_a, id_b)

    def perturbation_results(
        self,
        perturbation: str,
        cell_line: str = "",
        dose_um: float = 0.0,
        time_h: float = 0.0,
        genes: str = "",
        reference: bool = False,
        include_failed_qc: bool = False,
        limit: int = 20,
    ) -> str:
        return perturbation_results(
            self.backend,
            perturbation=perturbation,
            cell_line=cell_line,
            dose_um=dose_um,
            time_h=time_h,
            genes=genes,
            reference=reference,
            include_failed_qc=include_failed_qc,
            limit=limit,
        )

    def residues(
        self,
        protein: str,
        positions: int | str | Sequence[int | str] | None = None,
    ) -> str:
        return residues(self.backend, protein, positions=positions)

    def transcripts(
        self,
        query: str,
        compare_with: str = "",
        exons: str | Sequence[str] | None = None,
        *,
        include_low_psi: bool = False,
    ) -> str:
        return transcripts(
            self.backend,
            query,
            compare_with=compare_with,
            exons=exons,
            include_low_psi=include_low_psi,
        )


__all__ = [
    "ALL_TOOL_NAMES",
    "DEFAULT_MAX_CHARS",
    "ToolSuite",
    "edges_between",
    "exons",
    "find_entity",
    "get_entity",
    "neighbors",
    "perturbation_results",
    "query_exons",
    "query_perturbation",
    "query_residues",
    "query_transcripts",
    "residues",
    "transcripts",
    "truncate_text",
]
