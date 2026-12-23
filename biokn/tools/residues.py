"""Per-residue protein modality tool (M layer) for 3M-BioKN."""

from __future__ import annotations

from typing import Any, Sequence

from biokn.backends.base import BioKNBackend, DEFAULT_SITE_WINDOW

from .serialize import format_residues


def query_residues(
    backend: BioKNBackend,
    protein: str,
    positions: int | str | Sequence[int | str] | None = None,
    *,
    detail: bool | None = None,
    site_window: int = DEFAULT_SITE_WINDOW,
    region_types: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Return structured per-residue annotations, PDB, AlphaFold v6, and homolog data."""
    return backend.query_residues(
        protein,
        positions,
        detail=detail,
        site_window=site_window,
        region_types=region_types,
    )


def residues(
    backend: BioKNBackend,
    protein: str,
    positions: int | str | Sequence[int | str] | None = None,
    *,
    detail: bool | None = None,
    site_window: int = DEFAULT_SITE_WINDOW,
    region_types: Sequence[str] | None = None,
) -> str:
    """Format per-residue protein annotations, structure, and homolog conservation."""
    res = query_residues(
        backend,
        protein,
        positions,
        detail=detail,
        site_window=site_window,
        region_types=region_types,
    )
    return format_residues(res)
