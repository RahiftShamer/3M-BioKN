"""PostgreSQL 16 backend for 3M-BioKN.

Connects to a PostgreSQL 16 instance loaded with the canonical 3M-BioKN schema
(``BIOKN_PG_DSN``) via ``psycopg`` (v3) or ``psycopg2`` (v2), executing the exact
same logical queries, masks, and ablations as :class:`DuckDBBackend`.
"""

from __future__ import annotations

import os
import re
from typing import Any, Mapping, Sequence

from .base import RelationalBioKNBackend

_SAFE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _resolve_default_pg_config() -> tuple[str | None, str]:
    try:
        from biokn.config import get_config

        cfg = get_config()
        return (cfg.pg_dsn or None), (cfg.pg_schema or "biokn")
    except Exception:
        pass
    dsn = os.environ.get("BIOKN_PG_DSN", "").strip() or None
    schema = os.environ.get("BIOKN_PG_SCHEMA", "biokn").strip() or "biokn"
    return dsn, schema


def _open_pg_connection(dsn: str) -> Any:
    try:
        import psycopg  # type: ignore[import-not-found]

        return psycopg.connect(dsn)
    except ImportError:
        pass
    try:
        import psycopg2  # type: ignore[import-not-found]

        return psycopg2.connect(dsn)
    except ImportError as exc:
        raise ImportError(
            "PostgreSQL backend requires 'psycopg' (v3) or 'psycopg2' to be installed."
        ) from exc


class PostgresBackend(RelationalBioKNBackend):
    """PostgreSQL 16 relational backend implementing all 7 3M-BioKN tools."""

    dialect = "postgres"

    def __init__(
        self,
        dsn: str | None = None,
        *,
        connection: Any | None = None,
        schema: str | None = None,
        statement_timeout_ms: int = 30000,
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
        default_dsn, default_schema = _resolve_default_pg_config()
        self._owns_connection = connection is None
        self.schema = schema or default_schema
        if not _SAFE_IDENT_RE.fullmatch(self.schema):
            raise ValueError(f"Invalid PostgreSQL schema identifier: {self.schema!r}")
        if connection is not None:
            self._con = connection
        else:
            resolved_dsn = dsn or default_dsn
            if not resolved_dsn:
                raise ValueError(
                    "PostgreSQL backend requires a DSN passed via dsn=... or BIOKN_PG_DSN."
                )
            self._con = _open_pg_connection(resolved_dsn)
            self._configure_session(statement_timeout_ms)

        self._tables: set[str] = set()
        self._columns: dict[str, frozenset[str]] = {}
        self._refresh_catalog()

    def _configure_session(self, statement_timeout_ms: int) -> None:
        if statement_timeout_ms and statement_timeout_ms > 0:
            try:
                with self._con.cursor() as cur:
                    cur.execute(
                        "SELECT set_config('statement_timeout', %s, false)",
                        (str(int(statement_timeout_ms)),),
                    )
                self._con.commit()
            except Exception:
                try:
                    self._con.rollback()
                except Exception:
                    pass
        if self.schema and self.schema != "public":
            try:
                with self._con.cursor() as cur:
                    cur.execute(f'SET search_path TO "{self.schema}", public')
                self._con.commit()
            except Exception:
                try:
                    self._con.rollback()
                except Exception:
                    pass
                raise

    def _refresh_catalog(self) -> None:
        self._tables.clear()
        self._columns.clear()
        schemas = tuple(dict.fromkeys([self.schema, "public"]))
        ph = ", ".join("%s" for _ in schemas)
        rows = self._fetchall(
            f"SELECT table_name, column_name "
            f"FROM information_schema.columns "
            f"WHERE table_schema IN ({ph})",
            schemas,
        )
        col_map: dict[str, set[str]] = {}
        for r in rows:
            tname = str(r["table_name"]).lower()
            cname = str(r["column_name"]).lower()
            self._tables.add(tname)
            col_map.setdefault(tname, set()).add(cname)
        self._columns = {k: frozenset(v) for k, v in col_map.items()}

    def _has_table(self, name: str) -> bool:
        return name.lower() in self._tables

    def _table_columns(self, name: str) -> frozenset[str]:
        return self._columns.get(name.lower(), frozenset())

    def _fetchall(
        self, sql: str, params: Sequence[Any] = ()
    ) -> list[dict[str, Any]]:
        try:
            with self._con.cursor() as cur:
                cur.execute(sql, tuple(params))
                if cur.description is None:
                    return []
                cols = [d[0] for d in cur.description]
                return [dict(zip(cols, row)) for row in cur.fetchall()]
        except Exception:
            try:
                self._con.rollback()
            except Exception:
                pass
            raise

    def close(self) -> None:
        if self._owns_connection and self._con is not None:
            self._con.close()
            self._con = None
