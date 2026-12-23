"""Exon structural usage and ENCODE PSI sub-mode (S layer) for 3M-BioKN."""

from __future__ import annotations

import re
from typing import Any, Sequence

from biokn.backends.base import BioKNBackend

from .serialize import format_exons


def _normalize_specs(specs: str | Sequence[str]) -> list[str]:
    if isinstance(specs, str):
        return [
            x.strip()
            for x in re.split(r"[;\n]|,\s+(?=chr|ENSE)", specs)
            if x.strip()
        ]
    return [str(x).strip() for x in specs if str(x).strip()]


def query_exons(
    backend: BioKNBackend,
    gene: str,
    exons: str | Sequence[str],
    *,
    include_low_psi: bool = False,
) -> dict[str, Any]:
    """Return structured Ensembl 116 exon annotations and unblocked ENCODE PSI."""
    return backend.query_exons(
        gene,
        _normalize_specs(exons),
        include_low_psi=include_low_psi,
    )


def exons(
    backend: BioKNBackend,
    gene: str,
    exons: str | Sequence[str],
    *,
    include_low_psi: bool = False,
) -> str:
    """Format Ensembl 116 exon structural usage and ENCODE baseline PSI."""
    res = query_exons(backend, gene, exons, include_low_psi=include_low_psi)
    return format_exons(res)
