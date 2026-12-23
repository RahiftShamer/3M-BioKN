"""DuckDB Parquet backend for 3M-BioKN.

Reads the canonical 3M-BioKN Parquet export directory (``BIOKN_DATA_DIR``) or an
existing DuckDB file without requiring a running PostgreSQL server, executing the
exact same logical queries as :class:`PostgresBackend`.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import duckdb

from .base import RelationalBioKNBackend

# Logical table name -> candidate relative paths / globs within data_dir.
PARQUET_TABLE_SPECS: dict[str, tuple[tuple[str, bool], ...]] = {
    "nodes": (
        ("nodes/*.parquet", True),
        ("nodes.parquet", False),
    ),
    "edges": (
        ("edges/*.parquet", True),
        ("edges.parquet", False),
    ),
    "node_aliases": (
        ("node_aliases.parquet", False),
        ("node_aliases/*.parquet", True),
    ),
    "molecular_views": (
        ("molecular_views.parquet", False),
        ("molecular_views/*.parquet", True),
    ),
    "protein_features": (
        ("protein_features.parquet", False),
        ("protein_features/*.parquet", True),
    ),
    "transcripts": (
        ("transcripts.parquet", False),
        ("transcripts/*.parquet", True),
    ),
    "exons": (
        ("exons.parquet", False),
        ("exons/*.parquet", True),
    ),
    "transcript_parts": (
        ("transcript_parts.parquet", False),
        ("transcript_parts/*.parquet", True),
    ),
    "exon_psi": (
        ("exon_psi.parquet", False),
        ("exon_psi/*.parquet", True),
    ),
    "perturbation_axis": (
        ("perturbation_axis.parquet", False),
        ("perturbation/axis.parquet", False),
    ),
    "perturbation_screens": (
        ("perturbation_screens.parquet", False),
        ("perturbation/screens.parquet", False),
    ),
    "perturbation_profiles": (
        ("perturbation_profiles.parquet", False),
        ("perturbation/profiles.parquet", False),
    ),
    "perturbation_observations": (
        ("perturbation_observations.parquet", False),
        ("perturbation_observations/*.parquet", True),
        ("perturbation/observations.parquet", False),
        ("perturbation/observations/*.parquet", True),
    ),
    "perturbation_bench_dense": (
        ("perturbation_bench_dense.parquet", False),
        ("perturbation_bench_dense/*.parquet", True),
        ("perturbation/bench_dense.parquet", False),
        ("perturbation/bench_dense/*.parquet", True),
    ),
    "lincs_compounds": (
        ("lincs_compounds.parquet", False),
        ("lincs/compounds.parquet", False),
    ),
    "lincs_signatures": (
        ("lincs_signatures.parquet", False),
        ("lincs_signatures/*.parquet", True),
        ("lincs/signatures.parquet", False),
        ("lincs/signatures/*.parquet", True),
    ),
    "lincs_lm_genes": (
        ("lincs_lm_genes.parquet", False),
        ("lincs/lm_genes.parquet", False),
    ),
}


def _resolve_default_data_dir() -> str | None:
    try:
        from biokn.config import get_config

        cfg = get_config()
        if cfg.data_dir:
            return str(cfg.data_dir)
    except Exception:
        pass
    env_val = os.environ.get("BIOKN_DATA_DIR", "").strip()
    return env_val or None


def _sql_quote(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


class DuckDBBackend(RelationalBioKNBackend):
    """Parquet/DuckDB backend implementing all 7 3M-BioKN tools."""

    dialect = "duckdb"

    def __init__(
        self,
        data_dir: str | Path | None = None,
        *,
        db_path: str | Path | None = None,
        connection: duckdb.DuckDBPyConnection | None = None,
        threads: int = 2,
        memory_limit: str = "2GB",
        temp_directory: str | None = None,
        benchmark: str = "",
        arm: str = "full",
        cell_line: str | None = None,
        masks_path: str | None = None,
        masks_data: Mapping[str, Any] | None = None,
        qi: int | None = None,
        swap_candidates: Sequence[str] | None = None,
        swap_symbols: Sequence[str] | None = None,
        swap_mapping: Mapping[str, Any] | None = None,
        seed: int = 20261126,
        f_ppm: int | None = None,
    ) -> None:
        super().__init__(
            benchmark=benchmark,
            arm=arm,
            cell_line=cell_line,
            masks_path=masks_path,
            masks_data=masks_data,
            qi=qi,
            swap_candidates=swap_candidates,
            swap_symbols=swap_symbols,
            swap_mapping=swap_mapping,
            seed=seed,
            f_ppm=f_ppm,
        )
        self._owns_connection = connection is None
        self.data_dir = Path(data_dir) if data_dir is not None else (
            Path(d) if (d := _resolve_default_data_dir()) else None
        )

        if connection is not None:
            self._con = connection
        else:
            target = str(db_path) if db_path is not None else ":memory:"
            cfg = {"threads": int(threads), "memory_limit": str(memory_limit)}
            read_only = db_path is not None and target != ":memory:"
            self._con = duckdb.connect(target, read_only=read_only, config=cfg)
            tdir = temp_directory or os.path.join(
                tempfile.gettempdir(), f"biokn_duckdb_{os.getpid()}"
            )
            os.makedirs(tdir, exist_ok=True)
            self._con.execute(f"SET temp_directory = {_sql_quote(tdir)}")

        self._tables: set[str] = set()
        self._columns: dict[str, frozenset[str]] = {}
        self._register_parquet_views()
        self._refresh_catalog()

    def _register_parquet_views(self) -> None:
        if self.data_dir is None or not self.data_dir.is_dir():
            return
        for table_name, specs in PARQUET_TABLE_SPECS.items():
            for rel_pattern, is_glob in specs:
                if is_glob:
                    matches = sorted(self.data_dir.glob(rel_pattern))
                    if matches:
                        file_list = ", ".join(_sql_quote(str(p)) for p in matches)
                        self._con.execute(
                            f"CREATE OR REPLACE VIEW {table_name} AS "
                            f"SELECT * FROM read_parquet([{file_list}], union_by_name=true)"
                        )
                        break
                else:
                    path = self.data_dir / rel_pattern
                    if path.is_file():
                        self._con.execute(
                            f"CREATE OR REPLACE VIEW {table_name} AS "
                            f"SELECT * FROM read_parquet({_sql_quote(str(path))})"
                        )
                        break

    def _refresh_catalog(self) -> None:
        self._tables.clear()
        self._columns.clear()
        rows = self._con.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = current_schema()"
        ).fetchall()
        for (tname,) in rows:
            low = str(tname).lower()
            self._tables.add(low)
            desc = self._con.execute(f"DESCRIBE {tname}").fetchall()
            self._columns[low] = frozenset(str(r[0]).lower() for r in desc)

    def _has_table(self, name: str) -> bool:
        return name.lower() in self._tables

    def _table_columns(self, name: str) -> frozenset[str]:
        return self._columns.get(name.lower(), frozenset())

    def _fetchall(
        self, sql: str, params: Sequence[Any] = ()
    ) -> list[dict[str, Any]]:
        cur = self._con.execute(sql, list(params))
        cols = [d[0] for d in (cur.description or ())]
        return [dict(zip(cols, row)) for row in cur.fetchall()]

    def close(self) -> None:
        if self._owns_connection and self._con is not None:
            self._con.close()
            self._con = None  # type: ignore[assignment]
