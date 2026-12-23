"""Dual-backend storage layer (DuckDB Parquet + PostgreSQL 16) for 3M-BioKN."""

from __future__ import annotations

import os
from typing import Any

from .ablations import (
    CANONICAL_ABLATIONS,
    DEFAULT_RAND_F_PPM,
    DEFAULT_SEED,
    AblationProfile,
    blake2b_u64,
    compute_swap_mapping,
    md5_hex_threshold,
    pcg64_rng,
    rand_edge_deleted,
    rand_pick_indices,
    rand_record_mask,
    rand_sig_kept,
    rand_uniform,
    residue_rotation,
    resolve_ablation,
    splitmix64,
)
from .base import (
    BioKNBackend,
    EdgeRow,
    EntityHit,
    EntityRecord,
    NeighborCountRow,
    PRED_SOURCES,
    RelationalBioKNBackend,
    ResolveResult,
    SYMMETRIC_RELATIONS,
)
from .duckdb_backend import DuckDBBackend
from .masks import (
    BenchmarkMask,
    KNOWN_BENCHMARKS,
    P_TYPES,
    SQLClause,
    load_masks_json,
    normalize_benchmark_name,
)
from .postgres_backend import PostgresBackend


def create_backend(
    backend: str | None = None,
    *,
    data_dir: str | None = None,
    pg_dsn: str | None = None,
    **kwargs: Any,
) -> BioKNBackend:
    """Instantiate either :class:`DuckDBBackend` or :class:`PostgresBackend`.

    When ``backend`` is omitted, reads ``BIOKN_BACKEND`` (default ``"duckdb"``).
    """
    chosen = (backend or os.environ.get("BIOKN_BACKEND", "duckdb")).strip().lower()
    if chosen == "duckdb":
        return DuckDBBackend(data_dir=data_dir, **kwargs)
    if chosen in ("postgres", "postgresql", "pg"):
        return PostgresBackend(dsn=pg_dsn, **kwargs)
    raise ValueError(f"Unknown backend {backend!r}; expected 'duckdb' or 'postgres'.")


__all__ = [
    "AblationProfile",
    "BenchmarkMask",
    "BioKNBackend",
    "CANONICAL_ABLATIONS",
    "DEFAULT_RAND_F_PPM",
    "DEFAULT_SEED",
    "DuckDBBackend",
    "EdgeRow",
    "EntityHit",
    "EntityRecord",
    "KNOWN_BENCHMARKS",
    "NeighborCountRow",
    "P_TYPES",
    "PRED_SOURCES",
    "PostgresBackend",
    "RelationalBioKNBackend",
    "ResolveResult",
    "SQLClause",
    "SYMMETRIC_RELATIONS",
    "blake2b_u64",
    "compute_swap_mapping",
    "create_backend",
    "load_masks_json",
    "md5_hex_threshold",
    "normalize_benchmark_name",
    "pcg64_rng",
    "rand_edge_deleted",
    "rand_pick_indices",
    "rand_record_mask",
    "rand_sig_kept",
    "rand_uniform",
    "residue_rotation",
    "resolve_ablation",
    "splitmix64",
]
