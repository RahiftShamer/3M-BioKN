"""Abstract ``BioKNBackend`` interface and shared relational query logic.

Both ``DuckDBBackend`` and ``PostgresBackend`` inherit from
:class:`RelationalBioKNBackend` so that all 7 tool queries, ablation profiles,
transparent benchmark leakage masks, and deterministic orderings execute
identically over the canonical 3M-BioKN relational schema.
"""

from __future__ import annotations

import json
import math
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from biokn.config import PRED_SOURCE_TOKENS

from .ablations import (
    AblationProfile,
    rand_pick_indices,
    rand_record_mask,
    rand_sig_kept,
    residue_rotation,
    resolve_ablation,
)
from .masks import BenchmarkMask

# Single source of truth imported from biokn.config.PRED_SOURCE_TOKENS
# (ComplexPortal predictions with knowledge_level='prediction' are handled
# conditionally in is_edge_predicted()).
PRED_SOURCES: tuple[str, ...] = PRED_SOURCE_TOKENS

SYMMETRIC_RELATIONS: frozenset[str] = frozenset(
    {
        "PHYSICALLY_INTERACTS_WITH",
        "GENETICALLY_INTERACTS_WITH",
        "COESSENTIAL_WITH",
        "PARALOGOUS_TO",
        "ORTHOLOGOUS_TO",
        "GENECOVARIESWITHGENE",
        "OVERLAPS",
        "CORRELATED_WITH",
        "POSITIVELY_CORRELATED_WITH",
        "NEGATIVELY_CORRELATED_WITH",
        "COEXISTS_WITH",
        "CHEMICALLY_SIMILAR_TO",
        "FUNCTIONALLY_ASSOCIATES_WITH",
        "GENEINTERACTSWITHGENE",
        "INTERACTS_WITH",
        "IN_COMPLEX_WITH",
        "CLOSE_MATCH",
        "SAME_AS",
        "GENETIC_NEIGHBORHOOD_OF",
        "COLOCALIZES_WITH",
    }
)

IK_RE = re.compile(r"\b([A-Z]{14}-[A-Z]{10}-[A-Z])\b")
MAX_RESIDUE_POSITIONS = 60
MAX_HOMOLOG_MEMBERS = 12
DEFAULT_SITE_WINDOW = 3
HOMOLOG_WIN = 7
HOMOLOG_MIN_COLS = 8
HOMOLOG_MIN_ID = 0.30
GAP_BYTE = ord("-")
MAX_EXON_SPECS = 20
ARTIFACT_LFC_THRESHOLD = 8.0

AA_NAMES: dict[str, str] = {
    "A": "alanine",
    "R": "arginine",
    "N": "asparagine",
    "D": "aspartate",
    "C": "cysteine",
    "Q": "glutamine",
    "E": "glutamate",
    "G": "glycine",
    "H": "histidine",
    "I": "isoleucine",
    "L": "leucine",
    "K": "lysine",
    "M": "methionine",
    "F": "phenylalanine",
    "P": "proline",
    "S": "serine",
    "T": "threonine",
    "W": "tryptophan",
    "Y": "tyrosine",
    "V": "valine",
}
AA_3TO1: dict[str, str] = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}
DSSP_NAMES: dict[str, str] = {
    "H": "alpha helix",
    "G": "3-10 helix",
    "I": "pi helix",
    "P": "polyproline helix",
    "E": "beta strand",
    "B": "beta bridge",
    "T": "turn",
    "S": "bend",
    "-": "coil",
    " ": "coil",
}

EXON_CLASS_DESC: dict[str, str] = {
    "constitutive": "constitutive (in every transcript of the gene)",
    "alternative_internal": "alternative internal exon (skipped or alternatively spliced)",
    "alternative_terminal": "alternative first or last exon",
    "single_transcript_gene": "the gene has a single annotated transcript",
    "unresolved": "not classified",
}
SUPPA_EVENT_DESC: dict[str, str] = {
    "SE": "skipped exon",
    "A5": "alternative 5' splice site",
    "A3": "alternative 3' splice site",
    "MX": "mutually exclusive exons",
    "RI": "retained intron",
    "AF": "alternative first exon",
    "AL": "alternative last exon",
}


def norm_alnum(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def band_plddt(val: float) -> str:
    if val >= 90.0:
        return "very high"
    if val >= 70.0:
        return "confident"
    if val >= 50.0:
        return "low, often flexible"
    return "very low, likely disordered"


def band_rsa(val: float) -> str:
    if val < 0.2:
        return "buried"
    if val < 0.5:
        return "partly exposed"
    return "exposed"


def parse_json_field(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        value = bytes(value).decode("utf-8")
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            return None
    return None


def canonical_json_str(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        parsed = parse_json_field(value)
        if parsed is None:
            return value
        return json.dumps(parsed, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


def is_edge_predicted(
    primary_source: str | None,
    provided_by: str | None,
    knowledge_level: str | None,
    explicit_flag: Any = None,
) -> bool:
    if explicit_flag is True:
        return True
    src = (primary_source or provided_by or "").lower()
    if any(tok in src for tok in PRED_SOURCES):
        return True
    if (primary_source or "").lower() == "infores:complexportal" and (
        knowledge_level or ""
    ).lower() == "prediction":
        return True
    return False


def parse_residue_positions(
    positions: int | str | Sequence[int | str] | None,
) -> tuple[list[int] | None, dict[int, set[str]]]:
    if positions is None:
        return None, {}
    items = [positions] if isinstance(positions, (int, np.integer, str)) else list(positions)
    out: list[int] = []
    muts: dict[int, set[str]] = {}
    for x in items:
        if isinstance(x, (int, np.integer)) and not isinstance(x, bool):
            out.append(int(x))
            continue
        s = str(x).strip()
        m = re.match(r"^(?:p\.)?([A-Za-z]{1,3})?(\d+)([A-Za-z]{1,3})?$", s)
        if not m:
            raise ValueError(
                f"Cannot parse position {x!r}; give residue numbers such as 19 "
                "or substitutions such as L7P."
            )
        p = int(m.group(2))
        out.append(p)
        mt = m.group(3)
        if mt:
            mt_u = mt.upper()
            if len(mt_u) == 3:
                mt_u = AA_3TO1.get(mt_u, mt_u)
            muts.setdefault(p, set()).add(mt_u)
    return sorted(set(out)), muts


def parse_exon_spec(spec: str) -> dict[str, Any]:
    t = str(spec).strip()
    m = re.match(r"^(?:ENSEMBL:)?(ENSE\d{5,})(?:\.\d+)?$", t, re.IGNORECASE)
    if m:
        return {"kind": "id", "ense": m.group(1).upper()}
    m = re.match(
        r"^(?:chr)?([0-9]{1,2}|X|Y|MT|M)\s*:\s*([\d,]+)\s*(?:-|\.\.|_)\s*([\d,]+)"
        r"\s*(?:[:(\s]\s*([+-]))?",
        t,
        re.IGNORECASE,
    )
    if m:
        a = int(m.group(2).replace(",", ""))
        b = int(m.group(3).replace(",", ""))
        ch = m.group(1).upper()
        return {
            "kind": "interval",
            "chr": "MT" if ch == "M" else ch,
            "start": min(a, b),
            "end": max(a, b),
            "strand": m.group(4),
        }
    return {"kind": "bad", "text": t}


def format_exon_usage(usage: Mapping[str, Any] | None) -> str:
    if not usage:
        return "no Ensembl 116 structural annotation recorded"
    parts = [
        f"in {usage.get('n_tx_with_exon')} of {usage.get('n_tx_gene')} annotated transcripts "
        f"of the gene ({usage.get('n_pc_tx_with_exon')} of {usage.get('n_pc_tx_gene')} "
        f"protein-coding; {usage.get('n_basic_tx_with_exon')} of "
        f"{usage.get('n_basic_tx_gene')} GENCODE basic)",
        f"MANE Select transcript: {'yes' if usage.get('in_mane') else 'no'}",
        f"Ensembl canonical transcript: {'yes' if usage.get('in_canonical') else 'no'}",
        f"exon class: {EXON_CLASS_DESC.get(str(usage.get('exon_class')), usage.get('exon_class'))}",
    ]
    ev = usage.get("suppa_events") or []
    if ev:
        parts.append(
            "variable exon in splicing events: "
            + ", ".join(f"{e} ({SUPPA_EVENT_DESC.get(e, e)})" for e in ev)
        )
    fl = usage.get("suppa_flank_events") or []
    if fl:
        parts.append("constant flanking exon in events: " + ", ".join(str(x) for x in fl))
    return "; ".join(parts)


# ----------------------------------------------------------------------
# Structured result records
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class EntityHit:
    id: str
    type: str
    name: str
    rank: int = 0


@dataclass(frozen=True)
class ResolveResult:
    node_id: str | None
    note: str = ""
    candidates: tuple[EntityHit, ...] = ()
    error: str = ""


@dataclass(frozen=True)
class EntityRecord:
    id: str
    type: str
    name: str
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class NeighborCountRow:
    relation: str
    direction: str
    neighbor_type: str
    evidence: str
    count: int


@dataclass(frozen=True)
class EdgeRow:
    src: str
    rel: str
    tgt: str
    source: str
    evidence: str
    undirected: bool
    is_predicted: bool
    props: dict[str, Any] | None = None
    props_str: str = ""
    direction: str = ""
    neighbor_id: str = ""
    neighbor_type: str = ""
    neighbor_name: str = ""


# ----------------------------------------------------------------------
# Abstract BioKNBackend interface
# ----------------------------------------------------------------------
class BioKNBackend(ABC):
    """Abstract interface implemented by both DuckDB and PostgreSQL backends."""

    def __init__(
        self,
        *,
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
        self.mask: BenchmarkMask = BenchmarkMask.for_benchmark(
            benchmark,
            cell_line=cell_line,
            masks_path=masks_path,
            masks_data=masks_data,
        )
        self.ablation: AblationProfile = resolve_ablation(
            arm,
            benchmark=self.mask.benchmark,
            qi=qi,
            swap_candidates=swap_candidates,
            swap_symbols=swap_symbols,
            swap_mapping=swap_mapping,
            seed=seed,
            f_ppm=f_ppm,
        )

    def __enter__(self) -> "BioKNBackend":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @abstractmethod
    def close(self) -> None:
        """Close underlying database connections and release resources."""

    # ---- General 4 tools ----
    @abstractmethod
    def find_entity(self, query: str, limit: int = 10) -> list[EntityHit]:
        """3-stage entity search: exact alias -> exact ID -> prefix alias."""

    @abstractmethod
    def resolve_entity(self, identifier: str) -> ResolveResult:
        """Resolve an ID or alias to a single in-scope node ID without guessing."""

    @abstractmethod
    def get_entity(self, identifier: str) -> tuple[EntityRecord | None, ResolveResult]:
        """Fetch an entity and its cleaned attributes (internal/ablation keys stripped)."""

    @abstractmethod
    def neighbors_summary(self, node_id: str) -> list[NeighborCountRow]:
        """Return edge counts grouped by relation, direction, neighbor type, and evidence."""

    @abstractmethod
    def neighbors_edges(
        self, node_id: str, relation: str, limit: int = 25, offset: int = 0
    ) -> tuple[int, list[EdgeRow]]:
        """Return paginated edges for ``(node_id, relation)`` with measured before predicted."""

    @abstractmethod
    def edges_between(self, node_a: str, node_b: str) -> list[EdgeRow]:
        """Return all edges between two nodes in either direction, measured before predicted."""

    # ---- Perturbation tool (P) ----
    @abstractmethod
    def query_genetic_perturbation(
        self,
        gene_query: str,
        *,
        cell_line: str = "",
        genes: Sequence[str] = (),
        limit: int = 20,
    ) -> dict[str, Any]:
        """Query genetic Perturb-seq profiles with 5-state and artifact semantics."""

    @abstractmethod
    def query_compound_perturbation(
        self,
        compound_query: str,
        *,
        cell_line: str = "",
        dose_um: float = 0.0,
        time_h: float = 0.0,
        genes: Sequence[str] = (),
        reference: bool = False,
        include_failed_qc: bool = False,
        limit: int = 20,
    ) -> dict[str, Any]:
        """Query LINCS L1000 978-landmark compound signatures."""

    # ---- Residues tool (M) ----
    @abstractmethod
    def query_residues(
        self,
        protein: str,
        positions: int | str | Sequence[int | str] | None = None,
        *,
        detail: bool | None = None,
        site_window: int = DEFAULT_SITE_WINDOW,
        region_types: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Query per-residue annotations, PDB, AlphaFold v6, and homolog conservation."""

    # ---- Transcripts & Exons tool (S) ----
    @abstractmethod
    def query_transcripts(
        self,
        query: str,
        compare_with: str = "",
        *,
        max_transcripts: int = 40,
        include_exons: bool | None = None,
    ) -> dict[str, Any]:
        """Query gene transcripts, single-transcript exon list, or exon comparison."""

    @abstractmethod
    def query_exons(
        self,
        gene: str,
        specs: Sequence[str],
        *,
        include_low_psi: bool = False,
    ) -> dict[str, Any]:
        """Query Ensembl 116 exon structural usage and ENCODE baseline PSI."""


# ----------------------------------------------------------------------
# Shared relational implementation mixin for DuckDB & PostgreSQL
# ----------------------------------------------------------------------
class RelationalBioKNBackend(BioKNBackend):
    """Implements all 7 tool algorithms over low-level SQL primitives.

    Subclasses only need to provide:
    - ``dialect`` (``"duckdb"`` or ``"postgres"``)
    - ``_has_table(name) -> bool``
    - ``_table_columns(name) -> frozenset[str]``
    - ``_fetchall(sql, params) -> list[dict[str, Any]]``
    - ``_fetchone(sql, params) -> dict[str, Any] | None``
    """

    dialect: str = "duckdb"

    @abstractmethod
    def _has_table(self, name: str) -> bool:
        """Return ``True`` if logical table ``name`` is registered/available."""

    @abstractmethod
    def _table_columns(self, name: str) -> frozenset[str]:
        """Return lowercase column names available on logical table ``name``."""

    @abstractmethod
    def _fetchall(
        self, sql: str, params: Sequence[Any] = ()
    ) -> list[dict[str, Any]]:
        """Execute a parameterized query and return rows as dictionaries."""

    def _fetchone(
        self, sql: str, params: Sequence[Any] = ()
    ) -> dict[str, Any] | None:
        rows = self._fetchall(sql, params)
        return rows[0] if rows else None

    def _ph(self) -> str:
        return "%s" if self.dialect == "postgres" else "?"

    def _col(self, table: str, *candidates: str, default: str | None = None) -> str | None:
        cols = self._table_columns(table)
        for c in candidates:
            if c.lower() in cols:
                return c
        return default

    # ---- Active node / edge predicate builders ----
    def _node_filter_sql(self, alias: str = "n") -> tuple[str, list[Any]]:
        cat_col = self._col("nodes", "category", "type", default="category") or "category"
        c1 = self.ablation.node_where_clause(
            self.dialect, alias=alias, category_col=cat_col, id_col="id"
        )
        c2 = self.mask.node_where_not(self.dialect, alias=alias, id_col="id")
        parts: list[str] = []
        params: list[Any] = []
        if not c1.is_noop:
            parts.append(f"({c1.sql})")
            params.extend(c1.params)
        if not c2.is_noop:
            parts.append(f"({c2.sql})")
            params.extend(c2.params)
        return (" AND ".join(parts) if parts else "TRUE"), params

    def _edge_filter_sql(self, alias: str = "e") -> tuple[str, list[Any]]:
        src_col = self._col("edges", "source_id", "src", default="source_id") or "source_id"
        tgt_col = self._col("edges", "target_id", "tgt", default="target_id") or "target_id"
        type_col = self._col("edges", "type", "rel", default="type") or "type"
        prov_col = self._col("edges", "provided_by", "primary_knowledge_source", default="provided_by") or "provided_by"
        props_col = self._col("edges", "props", default="props") or "props"

        c1 = self.ablation.edge_where_clause(
            self.dialect,
            alias=alias,
            src_col=src_col,
            tgt_col=tgt_col,
            type_col=type_col,
            provided_by_col=prov_col,
            props_col=props_col,
        )
        c2 = self.mask.edge_where_not(
            self.dialect,
            alias=alias,
            src_col=src_col,
            type_col=type_col,
            provided_by_col=prov_col,
            props_col=props_col,
        )
        parts: list[str] = []
        params: list[Any] = []
        if not c1.is_noop:
            parts.append(f"({c1.sql})")
            params.extend(c1.params)
        if not c2.is_noop:
            parts.append(f"({c2.sql})")
            params.extend(c2.params)
        return (" AND ".join(parts) if parts else "TRUE"), params

    def _node_select_cols(self, alias: str = "n") -> dict[str, str]:
        pfx = f"{alias}." if alias else ""
        cat_col = self._col("nodes", "category", "type", default="category") or "category"
        sym_col = self._col("nodes", "symbol_v")
        name_col = self._col("nodes", "name")
        if sym_col and name_col:
            disp = f"COALESCE({pfx}{sym_col}, {pfx}{name_col}, {pfx}id)"
        elif name_col:
            disp = f"COALESCE({pfx}{name_col}, {pfx}id)"
        else:
            disp = f"{pfx}id"
        return {"id": f"{pfx}id", "type": f"{pfx}{cat_col}", "name": disp}

    # ------------------------------------------------------------------
    # General 4 tools
    # ------------------------------------------------------------------
    def _in_scope(self, node_id: str) -> bool:
        if not self._has_table("nodes"):
            return False
        n_where, n_params = self._node_filter_sql("n")
        ph = self._ph()
        row = self._fetchone(
            f"SELECT 1 AS ok FROM nodes n WHERE n.id = {ph} AND ({n_where}) LIMIT 1",
            [node_id, *n_params],
        )
        return row is not None

    def find_entity(self, query: str, limit: int = 10) -> list[EntityHit]:
        if not self._has_table("nodes"):
            return []
        raw = (query or "").strip()
        if not raw:
            return []
        q_low = raw.lower()
        lim = max(1, min(int(limit or 10), 50))
        ph = self._ph()
        n_where, n_params = self._node_filter_sql("n")
        nc = self._node_select_cols("n")
        has_aliases = self._has_table("node_aliases")
        al_id_col = self._col("node_aliases", "node_id", "id", default="node_id") if has_aliases else None
        al_rank_col = self._col("node_aliases", "rank") if has_aliases else None
        rank_expr = f"MIN(a.{al_rank_col})" if al_rank_col else "0"

        # Stage 1: Exact lowercase alias match
        if has_aliases and al_id_col:
            rows = self._fetchall(
                f"SELECT {nc['id']} AS id, {nc['type']} AS type, {nc['name']} AS name, {rank_expr} AS r "
                f"FROM node_aliases a JOIN nodes n ON n.id = a.{al_id_col} "
                f"WHERE LOWER(a.alias) = {ph} AND ({n_where}) "
                f"GROUP BY {nc['id']}, {nc['type']}, {nc['name']} "
                f"ORDER BY r ASC, {nc['id']} ASC LIMIT {ph}",
                [q_low, *n_params, lim],
            )
            if rows:
                return [
                    EntityHit(id=str(r["id"]), type=str(r["type"]), name=str(r["name"]), rank=int(r["r"]))
                    for r in rows
                ]

        # Stage 2: Exact ID match
        rows = self._fetchall(
            f"SELECT {nc['id']} AS id, {nc['type']} AS type, {nc['name']} AS name "
            f"FROM nodes n WHERE n.id = {ph} AND ({n_where}) LIMIT 1",
            [raw, *n_params],
        )
        if rows:
            return [
                EntityHit(id=str(r["id"]), type=str(r["type"]), name=str(r["name"]), rank=0)
                for r in rows
            ]

        # Stage 3: Prefix alias match
        if has_aliases and al_id_col:
            rows = self._fetchall(
                f"SELECT {nc['id']} AS id, {nc['type']} AS type, {nc['name']} AS name, {rank_expr} AS r "
                f"FROM node_aliases a JOIN nodes n ON n.id = a.{al_id_col} "
                f"WHERE LOWER(a.alias) LIKE {ph} AND ({n_where}) "
                f"GROUP BY {nc['id']}, {nc['type']}, {nc['name']} "
                f"ORDER BY r ASC, {nc['id']} ASC LIMIT {ph}",
                [q_low + "%", *n_params, lim],
            )
            if rows:
                return [
                    EntityHit(id=str(r["id"]), type=str(r["type"]), name=str(r["name"]), rank=int(r["r"]))
                    for r in rows
                ]

        # Fallback: direct name prefix when node_aliases is absent
        rows = self._fetchall(
            f"SELECT {nc['id']} AS id, {nc['type']} AS type, {nc['name']} AS name "
            f"FROM nodes n WHERE LOWER({nc['name']}) LIKE {ph} AND ({n_where}) "
            f"ORDER BY {nc['id']} ASC LIMIT {ph}",
            [q_low + "%", *n_params, lim],
        )
        return [
            EntityHit(id=str(r["id"]), type=str(r["type"]), name=str(r["name"]), rank=0)
            for r in rows
        ]

    def resolve_entity(self, identifier: str) -> ResolveResult:
        raw = (identifier or "").strip()
        if not raw:
            return ResolveResult(node_id=None, error="Empty node identifier.")
        if self._in_scope(raw):
            return ResolveResult(node_id=raw, note="")

        if self._has_table("node_aliases"):
            al_id_col = self._col("node_aliases", "node_id", "id", default="node_id") or "node_id"
            al_rank_col = self._col("node_aliases", "rank")
            rank_expr = f"MIN(a.{al_rank_col})" if al_rank_col else "0"
            n_where, n_params = self._node_filter_sql("n")
            nc = self._node_select_cols("n")
            ph = self._ph()
            rows = self._fetchall(
                f"SELECT {nc['id']} AS id, {nc['type']} AS type, {nc['name']} AS name, {rank_expr} AS r "
                f"FROM node_aliases a JOIN nodes n ON n.id = a.{al_id_col} "
                f"WHERE LOWER(a.alias) = {ph} AND ({n_where}) "
                f"GROUP BY {nc['id']}, {nc['type']}, {nc['name']} "
                f"ORDER BY r ASC, {nc['id']} ASC LIMIT 11",
                [raw.lower(), *n_params],
            )
            if rows:
                min_rank = int(rows[0]["r"])
                best = [
                    EntityHit(
                        id=str(r["id"]),
                        type=str(r["type"]),
                        name=str(r["name"]),
                        rank=int(r["r"]),
                    )
                    for r in rows
                    if int(r["r"]) == min_rank
                ]
                if len(best) == 1:
                    return ResolveResult(node_id=best[0].id, note=f"[{raw} -> {best[0].id}]\n")
                return ResolveResult(
                    node_id=None,
                    candidates=tuple(best[:10]),
                    error=(
                        f"{raw!r} matches several nodes; call again with one of these ids:"
                    ),
                )

        return ResolveResult(
            node_id=None,
            error=(
                f"No node {raw!r} (not a node id or a known gene symbol; try find_entity)."
            ),
        )

    def get_entity(self, identifier: str) -> tuple[EntityRecord | None, ResolveResult]:
        res = self.resolve_entity(identifier)
        if res.node_id is None:
            return None, res

        cols = self._table_columns("nodes")
        nc = self._node_select_cols("n")
        extra_cols = [c for c in ("props", "xref", "biotype_v", "in_taxon_v", "umls", "provided_by", "source_license") if c in cols]
        sel_extra = (", " + ", ".join(f"n.{c}" for c in extra_cols)) if extra_cols else ""
        n_where, n_params = self._node_filter_sql("n")
        ph = self._ph()
        row = self._fetchone(
            f"SELECT {nc['id']} AS id, {nc['type']} AS type, {nc['name']} AS name{sel_extra} "
            f"FROM nodes n WHERE n.id = {ph} AND ({n_where}) LIMIT 1",
            [res.node_id, *n_params],
        )
        if not row:
            return None, ResolveResult(node_id=None, error=f"No node {res.node_id!r}.")

        raw_props = parse_json_field(row.get("props")) or {}
        if not isinstance(raw_props, dict):
            raw_props = {"value": raw_props}
        cleaned = self.ablation.filter_node_props(
            raw_props, extra_strip_keys=self.mask.strip_node_keys
        )
        for src_k, dst_k in (
            ("xref", "xref"),
            ("biotype_v", "biotype"),
            ("in_taxon_v", "taxon"),
            ("umls", "umls"),
        ):
            if src_k in row and row[src_k] is not None and dst_k not in cleaned:
                val = row[src_k]
                if isinstance(val, (list, tuple)) and not val:
                    continue
                cleaned[dst_k] = list(val) if isinstance(val, tuple) else val

        rec = EntityRecord(
            id=str(row["id"]),
            type=str(row["type"]),
            name=str(row["name"]),
            attributes=cleaned,
        )
        return rec, res

    def _fetch_incident_edges(
        self,
        node_id: str,
        relation: str | None = None,
    ) -> list[EdgeRow]:
        if not self._has_table("edges") or not self._has_table("nodes"):
            return []
        ecols = self._table_columns("edges")
        src_col = self._col("edges", "source_id", "src", default="source_id") or "source_id"
        tgt_col = self._col("edges", "target_id", "tgt", default="target_id") or "target_id"
        type_col = self._col("edges", "type", "rel", default="type") or "type"
        pks_col = self._col("edges", "primary_knowledge_source", "source")
        prov_col = self._col("edges", "provided_by")
        kl_col = self._col("edges", "knowledge_level")
        pred_col = self._col("edges", "is_predicted")
        props_col = self._col("edges", "props")

        src_cl = self.ablation.edge_src_expr(
            self.dialect,
            alias="e",
            src_col=src_col,
            type_col=type_col,
            provided_by_col=prov_col or src_col,
        )
        e_where, e_params = self._edge_filter_sql("e")
        n_where, n_params = self._node_filter_sql("n")
        nc = self._node_select_cols("n")
        ph = self._ph()

        pks_expr = f"e.{pks_col}" if pks_col else "NULL"
        prov_expr = f"e.{prov_col}" if prov_col else "NULL"
        kl_expr = f"e.{kl_col}" if kl_col else "NULL"
        pred_expr = f"e.{pred_col}" if pred_col else "NULL"
        props_expr = f"e.{props_col}" if props_col else "NULL"

        rel_cond = f" AND e.{type_col} = {ph}" if relation else ""
        rel_param = [relation] if relation else []

        # Outgoing (effective src == node_id)
        out_sql = (
            f"SELECT {src_cl.sql} AS eff_src, e.{tgt_col} AS eff_tgt, e.{type_col} AS rel, "
            f"{pks_expr} AS pks, {prov_expr} AS prov, {kl_expr} AS kl, "
            f"{pred_expr} AS is_pred, {props_expr} AS props, "
            f"{nc['id']} AS nid, {nc['type']} AS ntype, {nc['name']} AS nname, 'out' AS raw_dir "
            f"FROM edges e JOIN nodes n ON n.id = e.{tgt_col} "
            f"WHERE ({src_cl.sql}) = {ph}{rel_cond} AND ({e_where}) AND ({n_where})"
        )
        out_params = [*src_cl.params, *src_cl.params, node_id, *rel_param, *e_params, *n_params]

        # Incoming (tgt == node_id)
        in_sql = (
            f"SELECT {src_cl.sql} AS eff_src, e.{tgt_col} AS eff_tgt, e.{type_col} AS rel, "
            f"{pks_expr} AS pks, {prov_expr} AS prov, {kl_expr} AS kl, "
            f"{pred_expr} AS is_pred, {props_expr} AS props, "
            f"{nc['id']} AS nid, {nc['type']} AS ntype, {nc['name']} AS nname, 'in' AS raw_dir "
            f"FROM edges e JOIN nodes n ON n.id = ({src_cl.sql}) "
            f"WHERE e.{tgt_col} = {ph}{rel_cond} AND ({e_where}) AND ({n_where})"
        )
        in_params = [*src_cl.params, *src_cl.params, node_id, *rel_param, *e_params, *n_params]

        raw_rows = self._fetchall(out_sql, out_params) + self._fetchall(in_sql, in_params)
        return [self._materialize_edge_row(r) for r in raw_rows]

    def _materialize_edge_row(self, r: Mapping[str, Any]) -> EdgeRow:
        rel = str(r["rel"])
        pks = r.get("pks")
        prov = r.get("prov")
        kl = r.get("kl")
        source = str(pks or prov or "")
        predicted = is_edge_predicted(pks, prov, kl, r.get("is_pred"))
        evidence = "predicted" if predicted else ""
        undirected = rel.upper() in SYMMETRIC_RELATIONS
        raw_dir = str(r.get("raw_dir") or "")
        direction = "undirected" if (undirected and raw_dir) else raw_dir
        raw_props = parse_json_field(r.get("props"))
        if isinstance(raw_props, dict):
            cleaned_props = self.ablation.filter_edge_props(rel, prov, raw_props)
            props_str = canonical_json_str(cleaned_props) or ""
        else:
            cleaned_props = None
            props_str = ""
        return EdgeRow(
            src=str(r["eff_src"]),
            rel=rel,
            tgt=str(r["eff_tgt"]),
            source=source,
            evidence=evidence,
            undirected=undirected,
            is_predicted=predicted,
            props=cleaned_props,
            props_str=props_str,
            direction=direction,
            neighbor_id=str(r.get("nid") or ""),
            neighbor_type=str(r.get("ntype") or ""),
            neighbor_name=str(r.get("nname") or ""),
        )

    def neighbors_summary(self, node_id: str) -> list[NeighborCountRow]:
        rows = self._fetch_incident_edges(node_id, relation=None)
        counts: dict[tuple[str, str, str, str], int] = {}
        for e in rows:
            key = (e.rel, e.direction, e.neighbor_type, e.evidence)
            counts[key] = counts.get(key, 0) + 1
        items = [
            NeighborCountRow(
                relation=rel,
                direction=direction,
                neighbor_type=ntype,
                evidence=ev,
                count=cnt,
            )
            for (rel, direction, ntype, ev), cnt in counts.items()
        ]
        items.sort(
            key=lambda x: (-x.count, x.relation, x.direction, x.neighbor_type, x.evidence)
        )
        return items

    def neighbors_edges(
        self, node_id: str, relation: str, limit: int = 25, offset: int = 0
    ) -> tuple[int, list[EdgeRow]]:
        lim = max(1, min(int(limit or 25), 100))
        off = max(0, int(offset or 0))
        rows = self._fetch_incident_edges(node_id, relation=relation)
        # Measured-before-predicted deterministic ordering:
        # (is_predicted ASC, nid ASC, source ASC, props ASC, dir ASC)
        rows.sort(
            key=lambda e: (
                1 if e.is_predicted else 0,
                e.neighbor_id,
                e.source,
                e.props_str,
                e.direction,
            )
        )
        total = len(rows)
        return total, rows[off : off + lim]

    def edges_between(self, node_a: str, node_b: str) -> list[EdgeRow]:
        if not self._has_table("edges") or not self._has_table("nodes"):
            return []
        src_col = self._col("edges", "source_id", "src", default="source_id") or "source_id"
        tgt_col = self._col("edges", "target_id", "tgt", default="target_id") or "target_id"
        type_col = self._col("edges", "type", "rel", default="type") or "type"
        pks_col = self._col("edges", "primary_knowledge_source", "source")
        prov_col = self._col("edges", "provided_by")
        kl_col = self._col("edges", "knowledge_level")
        pred_col = self._col("edges", "is_predicted")
        props_col = self._col("edges", "props")

        src_cl = self.ablation.edge_src_expr(
            self.dialect,
            alias="e",
            src_col=src_col,
            type_col=type_col,
            provided_by_col=prov_col or src_col,
        )
        e_where, e_params = self._edge_filter_sql("e")
        ph = self._ph()

        pks_expr = f"e.{pks_col}" if pks_col else "NULL"
        prov_expr = f"e.{prov_col}" if prov_col else "NULL"
        kl_expr = f"e.{kl_col}" if kl_col else "NULL"
        pred_expr = f"e.{pred_col}" if pred_col else "NULL"
        props_expr = f"e.{props_col}" if props_col else "NULL"

        sql = (
            f"SELECT {src_cl.sql} AS eff_src, e.{tgt_col} AS eff_tgt, e.{type_col} AS rel, "
            f"{pks_expr} AS pks, {prov_expr} AS prov, {kl_expr} AS kl, "
            f"{pred_expr} AS is_pred, {props_expr} AS props "
            f"FROM edges e "
            f"WHERE ((({src_cl.sql}) = {ph} AND e.{tgt_col} = {ph}) "
            f"OR (({src_cl.sql}) = {ph} AND e.{tgt_col} = {ph})) "
            f"AND ({e_where})"
        )
        params = [
            *src_cl.params,
            *src_cl.params,
            node_a,
            node_b,
            *src_cl.params,
            node_b,
            node_a,
            *e_params,
        ]
        rows = [self._materialize_edge_row(r) for r in self._fetchall(sql, params)]
        # Measured-before-predicted deterministic ordering:
        # (is_predicted ASC, rel ASC, src ASC, source ASC, props ASC)
        rows.sort(
            key=lambda e: (
                1 if e.is_predicted else 0,
                e.rel,
                e.src,
                e.source,
                e.props_str,
            )
        )
        return rows

    # ------------------------------------------------------------------
    # Perturbation tool (P) — Genetic Perturb-seq & LINCS L1000
    # ------------------------------------------------------------------
    def _load_perturb_axis(self) -> tuple[dict[str, int], dict[int, str], int]:
        if not self._has_table("perturbation_axis"):
            return {}, {}, 0
        rows = self._fetchall(
            "SELECT gene_idx, symbol FROM perturbation_axis ORDER BY gene_idx ASC"
        )
        sym2idx: dict[str, int] = {}
        idx2sym: dict[int, str] = {}
        max_idx = -1
        for r in rows:
            j = int(r["gene_idx"])
            s = r.get("symbol")
            if j > max_idx:
                max_idx = j
            if s:
                idx2sym[j] = str(s)
                sym2idx.setdefault(str(s).upper(), j)
        return sym2idx, idx2sym, max_idx + 1

    def _fetch_perturbation_obs_for_profiles(
        self,
        profile_ids: Sequence[int],
        target_indices: Sequence[int] | None = None,
    ) -> dict[int, dict[int, dict[str, Any]]]:
        """Fetch observations from ``perturbation_observations`` (+ optional bench_dense)."""
        if not profile_ids:
            return {}
        ph = self._ph()
        tables = [t for t in ("perturbation_observations", "perturbation_bench_dense") if self._has_table(t)]
        if not tables:
            return {}

        p_in = ", ".join(ph for _ in profile_ids)
        out: dict[int, dict[int, dict[str, Any]]] = {int(pid): {} for pid in profile_ids}

        for tbl in tables:
            cols = self._table_columns(tbl)
            art_expr = "is_artifact" if "is_artifact" in cols else "FALSE AS is_artifact"
            pval_expr = "pval" if "pval" in cols else "NULL AS pval"
            se_expr = "se_est" if "se_est" in cols else "NULL AS se_est"
            if target_indices is not None and len(target_indices) > 0:
                t_in = ", ".join(ph for _ in target_indices)
                sql = (
                    f"SELECT profile_id, target_idx, log2fc, padj, {pval_expr}, {se_expr}, {art_expr} "
                    f"FROM {tbl} WHERE profile_id IN ({p_in}) AND target_idx IN ({t_in})"
                )
                params = [*profile_ids, *target_indices]
            else:
                sql = (
                    f"SELECT profile_id, target_idx, log2fc, padj, {pval_expr}, {se_expr}, {art_expr} "
                    f"FROM {tbl} WHERE profile_id IN ({p_in})"
                )
                params = list(profile_ids)
            for r in self._fetchall(sql, params):
                pid = int(r["profile_id"])
                tidx = int(r["target_idx"])
                if tidx not in out[pid]:
                    out[pid][tidx] = dict(r)
        return out

    def query_genetic_perturbation(
        self,
        gene_query: str,
        *,
        cell_line: str = "",
        genes: Sequence[str] = (),
        limit: int = 20,
    ) -> dict[str, Any]:
        if not self.ablation.perturb_available:
            return {
                "available": False,
                "reason": "Ablation: the perturbation layer is removed in this variant.",
            }
        if not self._has_table("perturbation_profiles") or not self._has_table("perturbation_screens"):
            return {"available": True, "found": False, "profiles": []}

        q_raw = (gene_query or "").strip()
        if not q_raw:
            return {"available": True, "found": False, "profiles": []}
        q_up = q_raw.upper()

        # Resolve candidate gene IDs / symbols (accounting for counterfactual swap!)
        pcols = self._table_columns("perturbation_profiles")
        scols = self._table_columns("perturbation_screens")
        gene_col = "perturbed_gene_id" if "perturbed_gene_id" in pcols else "gene_id"
        ncp_col = "n_cells_pert" if "n_cells_pert" in pcols else ("n_cells_perturbed" if "n_cells_perturbed" in pcols else None)
        ncc_col = "n_cells_ctrl" if "n_cells_ctrl" in pcols else ("n_cells_control" if "n_cells_control" in pcols else None)
        ds_name_col = "dataset_name" if "dataset_name" in scols else None
        reg_col = "regime_kind" if "regime_kind" in scols else ("perturbation_type" if "perturbation_type" in scols else None)
        meas_col = "measured_genes" if "measured_genes" in scols else None
        test_col = "tested_genes_5cpm" if "tested_genes_5cpm" in scols else None

        # Determine physical gene ID/symbol to fetch when swap is active
        fetch_gene_ids: set[str] = set()
        fetch_syms: set[str] = set()
        display_override: tuple[str, str] | None = None

        sw = self.ablation.swap_mapping
        if sw and sw.get("recv_from"):
            cands = list(sw.get("cands", ()))
            cand_syms = list(sw.get("cand_sym", ()))
            id_to_sym = sw.get("id_to_sym") or dict(zip(cands, cand_syms))
            sym_to_id = {s.upper(): gid for gid, s in id_to_sym.items()}
            matched_cand: str | None = None
            if q_raw in sw["recv_from"]:
                matched_cand = q_raw
            elif q_up in sym_to_id:
                matched_cand = sym_to_id[q_up]
            else:
                for gid in sw["recv_from"]:
                    if gid.upper() == q_up:
                        matched_cand = gid
                        break
            if matched_cand is not None:
                donor_id = sw["recv_from"][matched_cand]
                fetch_gene_ids.add(donor_id)
                display_override = (id_to_sym.get(matched_cand, matched_cand), matched_cand)

        if not fetch_gene_ids:
            fetch_gene_ids.add(q_raw)
            fetch_syms.add(q_up)
            # Also resolve symbol -> HGNC via node_aliases if present
            if self._has_table("nodes"):
                res = self.resolve_entity(q_raw)
                if res.node_id:
                    fetch_gene_ids.add(res.node_id)

        ph = self._ph()
        p_where_cl = self.mask.perturb_where_not(
            self.dialect,
            screen_alias="s",
            profile_alias="p",
            dataset_col="dataset_id",
            cell_col="cell_line_id",
            gene_col=gene_col,
        )

        # Build query predicate for gene_id / symbol
        match_parts: list[str] = []
        match_params: list[Any] = []
        if fetch_gene_ids:
            in_g = ", ".join(ph for _ in fetch_gene_ids)
            match_parts.append(f"UPPER(p.{gene_col}) IN ({in_g})")
            match_params.extend(g.upper() for g in sorted(fetch_gene_ids))
        if fetch_syms:
            in_s = ", ".join(ph for _ in fetch_syms)
            match_parts.append(f"UPPER(p.symbol) IN ({in_s})")
            match_params.extend(sorted(fetch_syms))

        sel_fields = [
            "p.profile_id",
            "p.screen_id",
            f"p.{gene_col} AS gene_id",
            "p.symbol",
            f"p.{ncp_col} AS n_cells_pert" if ncp_col else "NULL AS n_cells_pert",
            f"p.{ncc_col} AS n_cells_ctrl" if ncc_col else "NULL AS n_cells_ctrl",
            "p.kd_depth" if "kd_depth" in pcols else "NULL AS kd_depth",
            "p.n_sig" if "n_sig" in pcols else "NULL AS n_sig",
            "s.dataset_id",
            f"s.{ds_name_col} AS dataset_name" if ds_name_col else "NULL AS dataset_name",
            "s.cell_line_id",
            f"s.{reg_col} AS regime_kind" if reg_col else "'CRISPRi' AS regime_kind",
            f"s.{meas_col} AS measured_genes" if meas_col else "NULL AS measured_genes",
            f"s.{test_col} AS tested_genes_5cpm" if test_col else "NULL AS tested_genes_5cpm",
        ]
        sql = (
            f"SELECT {', '.join(sel_fields)} "
            f"FROM perturbation_profiles p "
            f"JOIN perturbation_screens s ON s.screen_id = p.screen_id "
            f"WHERE ({' OR '.join(match_parts)}) AND ({p_where_cl.sql}) "
            f"ORDER BY s.dataset_id ASC, p.profile_id ASC"
        )
        rows = self._fetchall(sql, [*match_params, *p_where_cl.params])
        if not rows:
            return {"available": True, "found": False, "profiles": []}

        # Apply singleK562 ablation filter
        if self.ablation.single_k562_only:
            rows = [
                r
                for r in rows
                if str(r.get("cell_line_id") or "").replace("CellLine:", "").upper() == "K562"
            ]
            if not rows:
                return {
                    "available": True,
                    "found": False,
                    "single_k562_only": True,
                    "profiles": [],
                }

        # Apply user cell_line filter (ignored in noCell / triple / tripleR)
        mode = self.ablation.perturb_mode
        cell_ignored = False
        if cell_line:
            if mode in ("noCell", "triple", "tripleR"):
                cell_ignored = True
            else:
                c_norm = norm_alnum(cell_line)
                filtered = [
                    r
                    for r in rows
                    if c_norm in norm_alnum(str(r.get("cell_line_id") or "").replace("CellLine:", ""))
                    or c_norm in norm_alnum(str(r.get("dataset_id") or ""))
                ]
                if not filtered:
                    return {
                        "available": True,
                        "found": True,
                        "cell_filter_miss": cell_line,
                        "single_k562_only": self.ablation.single_k562_only,
                        "profiles": [],
                    }
                rows = filtered

        sym2idx, idx2sym, axis_len = self._load_perturb_axis()
        gl = [g.strip().upper() for g in genes if g and g.strip()]
        target_indices = [sym2idx[g] for g in gl if g in sym2idx] if gl else None

        pids = [int(r["profile_id"]) for r in rows]
        obs_by_pid = self._fetch_perturbation_obs_for_profiles(pids, target_indices=target_indices)

        disp_symbol = display_override[0] if display_override else str(rows[0]["symbol"])
        disp_gene_id = display_override[1] if display_override else str(rows[0]["gene_id"])

        # Precompute randDel masks per (dataset_id, gene_id) if active
        rand_masks: dict[tuple[str, str], np.ndarray] = {}
        if self.ablation.rand_del and axis_len > 0:
            for r in rows:
                key = (str(r["dataset_id"]), str(r["gene_id"]))
                if key not in rand_masks:
                    rand_masks[key] = rand_record_mask(
                        axis_len,
                        key[0],
                        key[1],
                        f_ppm=self.ablation.rand_f_ppm,
                        seed=self.ablation.seed,
                    )

        # Evaluate each profile into canonical observations + 5-state gene queries
        processed_profiles: list[dict[str, Any]] = []
        for r in rows:
            pid = int(r["profile_id"])
            ds_id = str(r["dataset_id"])
            cell_short = str(r.get("cell_line_id") or "").replace("CellLine:", "")
            rmask = rand_masks.get((ds_id, str(r["gene_id"])))
            obs_map = obs_by_pid.get(pid, {})

            meas_raw = r.get("measured_genes")
            test_raw = r.get("tested_genes_5cpm")
            meas_set = set(int(x) for x in meas_raw) if meas_raw is not None else None
            test_set = set(int(x) for x in test_raw) if test_raw is not None else None

            # Clean observations (masking |log2fc| >= 8 artifacts and randDel deletions)
            sig_up: list[tuple[int, str, float, float]] = []
            sig_dn: list[tuple[int, str, float, float]] = []
            clean_obs: dict[int, dict[str, Any]] = {}
            for tidx, o in obs_map.items():
                if rmask is not None and tidx < len(rmask) and bool(rmask[tidx]):
                    continue
                lf = o.get("log2fc")
                pa = o.get("padj")
                is_art = bool(o.get("is_artifact")) or (
                    lf is not None and not math.isnan(float(lf)) and abs(float(lf)) >= ARTIFACT_LFC_THRESHOLD
                )
                if is_art:
                    clean_obs[tidx] = {"state": "artifact", "log2fc": None, "padj": None}
                    continue
                if lf is None or (isinstance(lf, float) and math.isnan(lf)):
                    continue
                lf_f = float(lf)
                pa_f = 1.0 if (pa is None or (isinstance(pa, float) and math.isnan(pa))) else float(pa)
                is_sig = pa_f < 0.05
                clean_obs[tidx] = {
                    "state": "significant" if is_sig else "measured_null",
                    "log2fc": lf_f,
                    "padj": pa_f,
                }
                if is_sig and tidx in idx2sym:
                    if lf_f > 0:
                        sig_up.append((tidx, idx2sym[tidx], lf_f, pa_f))
                    elif lf_f < 0:
                        sig_dn.append((tidx, idx2sym[tidx], lf_f, pa_f))

            # Build per-gene query records with full Eq. (3) 5-state distinction
            gene_entries: list[dict[str, Any]] = []
            if gl:
                for g in gl:
                    j = sym2idx.get(g)
                    if j is None:
                        gene_entries.append({"gene": g, "state": "not_measured"})
                        continue
                    if rmask is not None and j < len(rmask) and bool(rmask[j]):
                        gene_entries.append({"gene": g, "state": "not_measured"})
                        continue
                    rec = clean_obs.get(j)
                    if rec is not None:
                        gene_entries.append({"gene": g, **rec})
                    else:
                        # Not materialized in sparse observations -> inspect screen masks!
                        in_tested = (test_set is not None and j in test_set)
                        in_measured = (meas_set is not None and j in meas_set)
                        if in_tested or (in_measured and test_set is None):
                            gene_entries.append(
                                {
                                    "gene": g,
                                    "state": "measured_null_sparse",
                                    "log2fc": None,
                                    "padj": None,
                                }
                            )
                        elif in_measured and test_set is not None:
                            gene_entries.append({"gene": g, "state": "outside_domain"})
                        else:
                            gene_entries.append({"gene": g, "state": "not_measured"})

            # Select up/down lists according to ablation mode
            if mode in ("noEffR", "fullR"):
                up_idxs = rand_pick_indices(
                    [t[0] for t in sig_up],
                    limit,
                    (ds_id, pid, "up"),
                    seed=self.ablation.seed,
                )
                dn_idxs = rand_pick_indices(
                    [t[0] for t in sig_dn],
                    limit,
                    (ds_id, pid, "down"),
                    seed=self.ablation.seed,
                )
                up_map = {t[0]: (t[1], t[2], t[3]) for t in sig_up}
                dn_map = {t[0]: (t[1], t[2], t[3]) for t in sig_dn}
                top_up = sorted(
                    [{"symbol": up_map[j][0], "log2fc": up_map[j][1], "padj": up_map[j][2]} for j in up_idxs],
                    key=lambda x: x["symbol"],
                )
                top_dn = sorted(
                    [{"symbol": dn_map[j][0], "log2fc": dn_map[j][1], "padj": dn_map[j][2]} for j in dn_idxs],
                    key=lambda x: x["symbol"],
                )
            else:
                sig_up.sort(key=lambda t: (-t[2], t[1]))
                sig_dn.sort(key=lambda t: (t[2], t[1]))
                top_up = [
                    {"symbol": s, "log2fc": lf, "padj": pa}
                    for _, s, lf, pa in sig_up[:limit]
                ]
                top_dn = [
                    {"symbol": s, "log2fc": lf, "padj": pa}
                    for _, s, lf, pa in sig_dn[:limit]
                ]
                if mode == "noEff":
                    top_up.sort(key=lambda x: x["symbol"])
                    top_dn.sort(key=lambda x: x["symbol"])

            processed_profiles.append(
                {
                    "profile_id": pid,
                    "dataset_id": ds_id,
                    "dataset_name": r.get("dataset_name"),
                    "cell": cell_short,
                    "regime_kind": r.get("regime_kind") or "CRISPRi",
                    "n_cells_pert": r.get("n_cells_pert"),
                    "n_cells_ctrl": r.get("n_cells_ctrl"),
                    "kd_depth": r.get("kd_depth"),
                    "n_sig": r.get("n_sig"),
                    "n_sig_up_total": len(sig_up),
                    "n_sig_dn_total": len(sig_dn),
                    "top_up": top_up,
                    "top_down": top_dn,
                    "gene_entries": gene_entries,
                    "_clean_obs": clean_obs,
                    "_meas_set": meas_set,
                    "_test_set": test_set,
                }
            )

        # Pooled modes (noCell / triple / tripleR)
        if mode in ("noCell", "triple", "tripleR"):
            pooled = self._pool_genetic_profiles(
                processed_profiles,
                disp_gene_id=disp_gene_id,
                sym2idx=sym2idx,
                idx2sym=idx2sym,
                gl=gl,
                limit=limit,
                mode=mode,
            )
            return {
                "available": True,
                "found": True,
                "mode": mode,
                "symbol": disp_symbol,
                "gene_id": disp_gene_id,
                "cell_filter_ignored": cell_ignored,
                "pooled": pooled,
                "profiles": [],
            }

        # Strip private scratch fields before returning
        for pr in processed_profiles:
            pr.pop("_clean_obs", None)
            pr.pop("_meas_set", None)
            pr.pop("_test_set", None)

        return {
            "available": True,
            "found": True,
            "mode": mode,
            "single_k562_only": self.ablation.single_k562_only,
            "symbol": disp_symbol,
            "gene_id": disp_gene_id,
            "profiles": processed_profiles,
        }

    def _pool_genetic_profiles(
        self,
        profiles: Sequence[Mapping[str, Any]],
        *,
        disp_gene_id: str,
        sym2idx: Mapping[str, int],
        idx2sym: Mapping[int, str],
        gl: Sequence[str],
        limit: int,
        mode: str,
    ) -> dict[str, Any]:
        best_obs: dict[int, dict[str, Any]] = {}
        any_artifact: set[int] = set()
        any_measured: set[int] = set()
        any_tested: set[int] = set()

        for pr in profiles:
            clean_obs: Mapping[int, Mapping[str, Any]] = pr["_clean_obs"]
            if pr["_meas_set"]:
                any_measured.update(pr["_meas_set"])
            if pr["_test_set"]:
                any_tested.update(pr["_test_set"])
            for tidx, rec in clean_obs.items():
                if rec["state"] == "artifact":
                    any_artifact.add(tidx)
                    continue
                cur = best_obs.get(tidx)
                if cur is None:
                    best_obs[tidx] = dict(rec)
                else:
                    pa_new, lf_new = float(rec["padj"]), float(rec["log2fc"])
                    pa_old, lf_old = float(cur["padj"]), float(cur["log2fc"])
                    if pa_new < pa_old or (pa_new == pa_old and abs(lf_new) > abs(lf_old)):
                        best_obs[tidx] = dict(rec)

        sig_up = [
            (j, idx2sym[j], float(r["log2fc"]), float(r["padj"]))
            for j, r in best_obs.items()
            if r["state"] == "significant" and float(r["log2fc"]) > 0 and j in idx2sym
        ]
        sig_dn = [
            (j, idx2sym[j], float(r["log2fc"]), float(r["padj"]))
            for j, r in best_obs.items()
            if r["state"] == "significant" and float(r["log2fc"]) < 0 and j in idx2sym
        ]
        n_sig = len(sig_up) + len(sig_dn)

        gene_entries: list[dict[str, Any]] = []
        if gl:
            for g in gl:
                j = sym2idx.get(g)
                if j is None:
                    gene_entries.append({"gene": g, "state": "not_measured"})
                elif j in best_obs:
                    gene_entries.append({"gene": g, **best_obs[j]})
                elif j in any_artifact:
                    gene_entries.append({"gene": g, "state": "artifact"})
                elif j in any_tested:
                    gene_entries.append({"gene": g, "state": "measured_null_sparse"})
                elif j in any_measured:
                    gene_entries.append({"gene": g, "state": "outside_domain"})
                else:
                    gene_entries.append({"gene": g, "state": "not_measured"})

        if mode == "tripleR":
            up_idxs = rand_pick_indices(
                [t[0] for t in sig_up], limit, (disp_gene_id, "pooled", "up"), seed=self.ablation.seed
            )
            dn_idxs = rand_pick_indices(
                [t[0] for t in sig_dn], limit, (disp_gene_id, "pooled", "down"), seed=self.ablation.seed
            )
            up_map = {t[0]: t for t in sig_up}
            dn_map = {t[0]: t for t in sig_dn}
            top_up = sorted(
                [{"symbol": up_map[j][1], "log2fc": up_map[j][2], "padj": up_map[j][3]} for j in up_idxs],
                key=lambda x: x["symbol"],
            )
            top_dn = sorted(
                [{"symbol": dn_map[j][1], "log2fc": dn_map[j][2], "padj": dn_map[j][3]} for j in dn_idxs],
                key=lambda x: x["symbol"],
            )
        else:
            sig_up.sort(key=lambda t: (-t[2], t[1]))
            sig_dn.sort(key=lambda t: (t[2], t[1]))
            top_up = [{"symbol": s, "log2fc": lf, "padj": pa} for _, s, lf, pa in sig_up[:limit]]
            top_dn = [{"symbol": s, "log2fc": lf, "padj": pa} for _, s, lf, pa in sig_dn[:limit]]
            if mode == "triple":
                top_up.sort(key=lambda x: x["symbol"])
                top_dn.sort(key=lambda x: x["symbol"])

        return {
            "n_sig": n_sig,
            "n_sig_up_total": len(sig_up),
            "n_sig_dn_total": len(sig_dn),
            "top_up": top_up,
            "top_down": top_dn,
            "gene_entries": gene_entries,
        }

    # ---- LINCS L1000 compound queries ----
    def _resolve_lincs_compound(
        self, query: str
    ) -> tuple[list[str], str, str]:
        """Resolve compound query -> (pert_ids, matched_how, cmap_name)."""
        if not self._has_table("lincs_compounds"):
            return [], "", ""
        q0 = query.strip()
        ccols = self._table_columns("lincs_compounds")
        alias_col = "aliases" if "aliases" in ccols else ("compound_aliases" if "compound_aliases" in ccols else None)
        pnode_col = "primary_node" if "primary_node" in ccols else None
        ph = self._ph()

        # 1. Full 27-char InChIKey -> fallback to 14-char connectivity block
        m = IK_RE.search(q0.upper())
        if m:
            ik = m.group(1)
            rows = self._fetchall(
                f"SELECT pert_id, cmap_name FROM lincs_compounds WHERE UPPER(inchi_key) = {ph} ORDER BY pert_id ASC",
                [ik],
            )
            if rows:
                return [str(r["pert_id"]) for r in rows], f"InChIKey {ik}", str(rows[0].get("cmap_name") or rows[0]["pert_id"])
            rows = self._fetchall(
                f"SELECT pert_id, cmap_name FROM lincs_compounds WHERE UPPER(ik14) = {ph} ORDER BY pert_id ASC",
                [ik[:14]],
            )
            if rows:
                return (
                    [str(r["pert_id"]) for r in rows],
                    f"first 14 characters of InChIKey {ik} (same skeleton; may be a different stereoisomer or salt form)",
                    str(rows[0].get("cmap_name") or rows[0]["pert_id"]),
                )
            return [], f"InChIKey {ik}", ""

        # 2. BRD pert_id
        if q0.upper().startswith("BRD-"):
            rows = self._fetchall(
                f"SELECT pert_id, cmap_name FROM lincs_compounds WHERE UPPER(pert_id) = {ph} ORDER BY pert_id ASC",
                [q0.upper()],
            )
            if rows:
                return [str(r["pert_id"]) for r in rows], "LINCS id", str(rows[0].get("cmap_name") or rows[0]["pert_id"])

        # 3. Direct primary_node mapping if column exists
        if pnode_col:
            rows = self._fetchall(
                f"SELECT pert_id, cmap_name FROM lincs_compounds WHERE {pnode_col} = {ph} ORDER BY pert_id ASC",
                [q0],
            )
            if rows:
                return [str(r["pert_id"]) for r in rows], f"node {q0}", str(rows[0].get("cmap_name") or rows[0]["pert_id"])

        # 4. Name or alias match
        target_norm = norm_alnum(q0)
        if target_norm:
            sel = f"pert_id, cmap_name{', ' + alias_col + ' AS aliases' if alias_col else ''}"
            rows = self._fetchall(f"SELECT {sel} FROM lincs_compounds")
            hits: list[tuple[str, str]] = []
            for r in rows:
                names = [str(r.get("cmap_name") or "")]
                raw_al = r.get("aliases")
                if isinstance(raw_al, (list, tuple)):
                    names.extend(str(x) for x in raw_al if x)
                elif raw_al:
                    names.extend(str(raw_al).split("|"))
                if any(nm and nm != "nan" and norm_alnum(nm) == target_norm for nm in names):
                    hits.append((str(r["pert_id"]), str(r.get("cmap_name") or r["pert_id"])))
            if hits:
                hits.sort(key=lambda x: x[0])
                return [h[0] for h in hits], "name", hits[0][1]

        # 5. Graph node lookup (extract InChIKey or name from node attributes)
        if ":" in q0 and self._has_table("nodes"):
            rec, _ = self.get_entity(q0)
            if rec is not None:
                attrs_text = json.dumps(rec.attributes, ensure_ascii=True)
                m2 = IK_RE.search(attrs_text.upper())
                if m2:
                    pids, how, cname = self._resolve_lincs_compound(m2.group(1))
                    if pids:
                        return pids, f"node {q0} -> {how}", cname
                if rec.name and rec.name != q0:
                    pids, _, cname = self._resolve_lincs_compound(rec.name)
                    if pids:
                        return pids, f"node {q0} -> name {rec.name}", cname

        return [], "", ""

    def _sig_passes_filter(
        self,
        sig: Mapping[str, Any],
        dose_um: float,
        time_h: float,
        include_failed_qc: bool,
    ) -> bool:
        if dose_um:
            unit = str(sig.get("dose_unit") or "").strip().lower()
            dose = sig.get("dose_um")
            if unit not in ("um", "µm") or dose is None:
                return False
            d = float(dose)
            if not (0.9 * dose_um <= d <= 1.2 * dose_um):
                return False
        if time_h:
            th = sig.get("time_h")
            if th is None or abs(float(th) - float(time_h)) > 1e-6:
                return False
        if not include_failed_qc:
            qc = sig.get("qc_pass")
            if qc not in (True, 1, "1", "true", "True"):
                return False
        return True

    def query_compound_perturbation(
        self,
        compound_query: str,
        *,
        cell_line: str = "",
        dose_um: float = 0.0,
        time_h: float = 0.0,
        genes: Sequence[str] = (),
        reference: bool = False,
        include_failed_qc: bool = False,
        limit: int = 20,
    ) -> dict[str, Any]:
        if not self.ablation.perturb_available:
            return {
                "available": False,
                "reason": "Ablation: the perturbation layer is removed in this variant.",
            }
        if not self._has_table("lincs_compounds") or not self._has_table("lincs_signatures"):
            return {"available": True, "found": False}

        pids, how, cmap_name = self._resolve_lincs_compound(compound_query)
        if not pids:
            return {"available": True, "found": False}

        scols = self._table_columns("lincs_signatures")
        dose_col = "dose_um" if "dose_um" in scols else "pert_dose"
        dunit_col = "dose_unit" if "dose_unit" in scols else "pert_dose_unit"
        time_col = "time_h" if "time_h" in scols else "pert_time"
        itime_col = "pert_itime" if "pert_itime" in scols else None
        z_col = "lm_z_i16" if "lm_z_i16" in scols else ("lm_z" if "lm_z" in scols else None)

        ph = self._ph()
        p_in = ", ".join(ph for _ in pids)
        sel = [
            "sig_id",
            "pert_id",
            "cell_iname",
            f"{dose_col} AS dose_um",
            f"{dunit_col} AS dose_unit",
            f"{time_col} AS time_h",
            f"{itime_col} AS itime" if itime_col else "NULL AS itime",
            "qc_pass",
            "tas",
            "n_lm_z2",
        ]
        if genes and z_col:
            sel.append(f"{z_col} AS lm_z_raw")

        rows = self._fetchall(
            f"SELECT {', '.join(sel)} FROM lincs_signatures WHERE pert_id IN ({p_in}) ORDER BY sig_id ASC",
            pids,
        )
        if self.ablation.rand_del:
            rows = [
                r
                for r in rows
                if rand_sig_kept(
                    str(r["sig_id"]),
                    f_ppm=self.ablation.rand_f_ppm,
                    seed=self.ablation.seed,
                )
            ]

        filter_desc_parts: list[str] = []
        if dose_um:
            filter_desc_parts.append(f"dose {0.9 * dose_um:g}-{1.2 * dose_um:g} uM")
        if time_h:
            filter_desc_parts.append(f"{time_h:g} hours")
        if not include_failed_qc:
            filter_desc_parts.append("passed LINCS QC")
        filter_desc = ", ".join(filter_desc_parts) or "none"

        passed = [
            r for r in rows if self._sig_passes_filter(r, dose_um, time_h, include_failed_qc)
        ]

        # Build condition table over all signatures of this compound
        cond_counts: dict[tuple[str, float | None, str, str], list[int]] = {}
        for r in rows:
            it_label = str(r.get("itime") or (f"{float(r['time_h']):g} h" if r.get("time_h") is not None else "NA"))
            ckey = (
                str(r.get("cell_iname") or ""),
                None if r.get("dose_um") is None else float(r["dose_um"]),
                str(r.get("dose_unit") or ""),
                it_label,
            )
            rec = cond_counts.setdefault(ckey, [0, 0])
            rec[0] += 1
            if r.get("qc_pass") in (True, 1, "1", "true", "True"):
                rec[1] += 1
        conditions = [
            {
                "cell_iname": ck[0],
                "dose_um": ck[1],
                "dose_unit": ck[2],
                "itime": ck[3],
                "n": cnt[0],
                "n_qc": cnt[1],
            }
            for ck, cnt in sorted(
                cond_counts.items(),
                key=lambda kv: (kv[0][0], -1.0 if kv[0][1] is None else kv[0][1], kv[0][3]),
            )
        ]

        ref_stats: dict[str, Any] | None = None
        if reference and cell_line:
            ref_rows = self._fetchall(
                f"SELECT sig_id, pert_id, cell_iname, {dose_col} AS dose_um, {dunit_col} AS dose_unit, "
                f"{time_col} AS time_h, qc_pass, tas, n_lm_z2 "
                f"FROM lincs_signatures "
                f"WHERE LOWER(REPLACE(REPLACE(cell_iname, '-', ''), ' ', '')) = {ph}",
                [norm_alnum(cell_line)],
            )
            if self.ablation.rand_del:
                ref_rows = [
                    r
                    for r in ref_rows
                    if rand_sig_kept(
                        str(r["sig_id"]),
                        f_ppm=self.ablation.rand_f_ppm,
                        seed=self.ablation.seed,
                    )
                ]
            ref_pass = [
                r
                for r in ref_rows
                if self._sig_passes_filter(r, dose_um, time_h, include_failed_qc)
            ]
            if ref_pass:
                ref_stats = {
                    "cell_iname": str(ref_pass[0]["cell_iname"]),
                    "n_signatures": len(ref_pass),
                    "n_compounds": len({str(r["pert_id"]) for r in ref_pass}),
                    "tas": [float(r["tas"]) for r in ref_pass if r.get("tas") is not None],
                    "n_lm_z2": [float(r["n_lm_z2"]) for r in ref_pass if r.get("n_lm_z2") is not None],
                }
            else:
                ref_stats = {"cell_iname": cell_line, "n_signatures": 0}

        # Landmark z-scores per signature if genes requested
        lm_scores: list[dict[str, Any]] = []
        if genes and passed and self._has_table("lincs_lm_genes"):
            lm_cols = self._table_columns("lincs_lm_genes")
            order_c = (
                "lm_idx"
                if "lm_idx" in lm_cols
                else (
                    "idx"
                    if "idx" in lm_cols
                    else ("gene_idx" if "gene_idx" in lm_cols else None)
                )
            )
            lm_rows = self._fetchall(
                f"SELECT symbol{', ' + order_c + ' AS idx' if order_c else ''} FROM lincs_lm_genes"
                + (f" ORDER BY {order_c} ASC" if order_c else "")
            )
            lm_sym = {
                str(r["symbol"]).upper(): (int(r["idx"]) if order_c else i)
                for i, r in enumerate(lm_rows)
                if r.get("symbol")
            }
            gl = [g.strip().upper() for g in genes if g and g.strip()]
            sel_sigs = list(passed)
            if cell_line:
                cn = norm_alnum(cell_line)
                sel_sigs.sort(key=lambda r: (0 if norm_alnum(r.get("cell_iname") or "") == cn else 1, str(r["sig_id"])))
            else:
                sel_sigs.sort(key=lambda r: str(r["sig_id"]))
            sel_sigs = sel_sigs[: max(1, min(int(limit or 20), 50))]
            is_i16 = (z_col == "lm_z_i16")
            for r in sel_sigs:
                z_arr = r.get("lm_z_raw")
                gvals: list[dict[str, Any]] = []
                for g in gl:
                    idx = lm_sym.get(g)
                    if idx is None or z_arr is None or idx >= len(z_arr):
                        gvals.append({"gene": g, "measured": False, "z": None})
                    else:
                        raw_v = float(z_arr[idx])
                        z_val = (raw_v / 1000.0) if is_i16 else raw_v
                        gvals.append({"gene": g, "measured": True, "z": z_val})
                it_label = str(r.get("itime") or (f"{float(r['time_h']):g} h" if r.get("time_h") is not None else "NA"))
                lm_scores.append(
                    {
                        "sig_id": str(r["sig_id"]),
                        "cell_iname": str(r.get("cell_iname") or ""),
                        "dose_um": r.get("dose_um"),
                        "dose_unit": str(r.get("dose_unit") or ""),
                        "itime": it_label,
                        "tas": r.get("tas"),
                        "values": gvals,
                    }
                )

        return {
            "available": True,
            "found": True,
            "label": compound_query,
            "matched_by": how,
            "cmap_name": cmap_name,
            "n_pert_ids": len(pids),
            "filter_desc": filter_desc,
            "cell_line": cell_line,
            "dose_um": dose_um,
            "time_h": time_h,
            "n_total_signatures": len(rows),
            "conditions": conditions,
            "passed_signatures": [
                {
                    "sig_id": str(r["sig_id"]),
                    "pert_id": str(r["pert_id"]),
                    "cell_iname": str(r.get("cell_iname") or ""),
                    "tas": None if r.get("tas") is None else float(r["tas"]),
                    "n_lm_z2": None if r.get("n_lm_z2") is None else float(r["n_lm_z2"]),
                }
                for r in passed
            ],
            "reference": ref_stats,
            "landmark_scores": lm_scores,
        }

    # ------------------------------------------------------------------
    # Residues tool (M) — Curated features, PDB, AlphaFold v6, Homologs
    # ------------------------------------------------------------------
    def _resolve_protein_accession(self, protein: str) -> tuple[str | None, dict[str, Any]]:
        raw = str(protein or "").strip()
        if not raw:
            return None, {"reason": "empty protein"}
        up = raw.upper()
        isoform_note: str | None = None
        candidates_to_try: list[tuple[str, str]] = [(up, "exact")]

        m_sp = re.match(r"^(?:SP|TR)\|([A-Z0-9]+)\|", up)
        if m_sp:
            candidates_to_try.append((m_sp.group(1), "exact"))

        m_iso = re.match(r"^(?:UNIPROTKB?:)?([A-Z0-9]{6,10})-\d+$", up)
        if m_iso:
            candidates_to_try.append((m_iso.group(1), "isoform_suffix_removed"))
            isoform_note = up

        m_pfx = re.match(r"^UNIPROTKB?:([A-Z0-9]{6,10})$", up)
        if m_pfx:
            candidates_to_try.append((m_pfx.group(1), "accession"))

        ph = self._ph()
        # 1. Direct lookup in molecular_views by owner_id
        if self._has_table("molecular_views"):
            for key, how in candidates_to_try:
                acc_clean = key.split(":", 1)[-1] if ":" in key else key
                rows = self._fetchall(
                    f"SELECT DISTINCT owner_id FROM molecular_views "
                    f"WHERE UPPER(owner_id) IN ({ph}, {ph}) LIMIT 5",
                    [acc_clean, f"UNIPROTKB:{acc_clean}"],
                )
                if rows:
                    owner = str(rows[0]["owner_id"])
                    acc = owner.split(":", 1)[-1] if ":" in owner else owner
                    meta = self._protein_meta(acc)
                    info = {
                        "accession": acc,
                        "owner_id": owner,
                        "how": "accession" if how == "exact" else how,
                        "matched": raw,
                        **meta,
                    }
                    if isoform_note:
                        info["note"] = (
                            f"isoform {isoform_note} requested; positions refer to the canonical "
                            f"UniProt sequence {acc}"
                        )
                    return acc, info

        # 1b. Direct lookup in protein_features or nodes by accession
        for key, how in candidates_to_try:
            acc_clean = key.split(":", 1)[-1] if ":" in key else key
            if self._has_table("protein_features"):
                rows = self._fetchall(
                    f"SELECT DISTINCT acc FROM protein_features WHERE UPPER(acc) IN ({ph}, {ph}) LIMIT 1",
                    [acc_clean, f"UNIPROTKB:{acc_clean}"],
                )
                if rows:
                    acc = str(rows[0]["acc"]).split(":", 1)[-1]
                    meta = self._protein_meta(acc)
                    info = {
                        "accession": acc,
                        "owner_id": f"UniProtKB:{acc}",
                        "how": "accession" if how == "exact" else how,
                        "matched": raw,
                        **meta,
                    }
                    if isoform_note:
                        info["note"] = (
                            f"isoform {isoform_note} requested; positions refer to the canonical "
                            f"UniProt sequence {acc}"
                        )
                    return acc, info
            if self._has_table("nodes"):
                cat_col = self._col("nodes", "category", "type", default="category") or "category"
                row = self._fetchone(
                    f"SELECT id FROM nodes WHERE UPPER(id) IN ({ph}, {ph}) AND {cat_col} = 'Protein' LIMIT 1",
                    [acc_clean, f"UNIPROTKB:{acc_clean}"],
                )
                if row:
                    owner = str(row["id"])
                    acc = owner.split(":", 1)[-1] if ":" in owner else owner
                    meta = self._protein_meta(acc)
                    return acc, {
                        "accession": acc,
                        "owner_id": owner,
                        "how": "accession" if how == "exact" else how,
                        "matched": raw,
                        **meta,
                    }

        # 2. Lookup via node_aliases -> Protein nodes (or Gene -> Protein via ENCODES)
        if self._has_table("nodes") and self._has_table("node_aliases"):
            al_id_col = self._col("node_aliases", "node_id", "id", default="node_id") or "node_id"
            al_rank_col = self._col("node_aliases", "rank")
            rank_expr = f"MIN(a.{al_rank_col})" if al_rank_col else "0"
            cat_col = self._col("nodes", "category", "type", default="category") or "category"
            tax_col = self._col("nodes", "in_taxon_v")
            tax_expr = f"n.{tax_col}" if tax_col else "NULL"
            rows = self._fetchall(
                f"SELECT n.id, n.{cat_col} AS cat, n.name, {tax_expr} AS taxon, {rank_expr} AS r "
                f"FROM node_aliases a JOIN nodes n ON n.id = a.{al_id_col} "
                f"WHERE LOWER(a.alias) = {ph} AND n.{cat_col} IN ('Protein', 'Gene') "
                f"GROUP BY n.id, n.{cat_col}, n.name, {tax_expr} "
                f"ORDER BY r ASC, n.id ASC",
                [raw.lower()],
            )
            prot_rows = [r for r in rows if str(r["cat"]) == "Protein"]
            if not prot_rows and rows and self._has_table("edges"):
                # Follow Gene -> Protein edges (e.g., ENCODES / TRANSLATES_TO)
                gene_ids = [str(r["id"]) for r in rows if str(r["cat"]) == "Gene"][:5]
                if gene_ids:
                    g_in = ", ".join(ph for _ in gene_ids)
                    src_col = self._col("edges", "source_id", "src", default="source_id") or "source_id"
                    tgt_col = self._col("edges", "target_id", "tgt", default="target_id") or "target_id"
                    prot_rows = self._fetchall(
                        f"SELECT DISTINCT n.id, n.{cat_col} AS cat, n.name, {tax_expr} AS taxon, 0 AS r "
                        f"FROM edges e JOIN nodes n ON n.id = e.{tgt_col} "
                        f"WHERE e.{src_col} IN ({g_in}) AND n.{cat_col} = 'Protein' ORDER BY n.id ASC",
                        gene_ids,
                    )

            if prot_rows:
                # Prefer human proteins
                human = [r for r in prot_rows if "9606" in str(r.get("taxon") or "")]
                pool = human or prot_rows
                min_r = min(int(r["r"]) for r in pool)
                best = [r for r in pool if int(r["r"]) == min_r]
                accs = sorted({str(r["id"]).split(":", 1)[-1] for r in best})
                if len(accs) > 1:
                    return None, {
                        "reason": f"{raw!r} matches several proteins; give the UniProt accession",
                        "candidates": [
                            {
                                "accession": str(r["id"]).split(":", 1)[-1],
                                "gene_symbol": r.get("name"),
                                "entry_name": r.get("name"),
                            }
                            for r in best[:8]
                        ],
                    }
                acc = accs[0]
                meta = self._protein_meta(acc)
                return acc, {
                    "accession": acc,
                    "owner_id": str(best[0]["id"]),
                    "how": "alias",
                    "matched": raw,
                    **meta,
                }

        return None, {"reason": f"no protein matches {raw!r}"}

    def _protein_meta(self, acc: str) -> dict[str, Any]:
        meta: dict[str, Any] = {"gene_symbol": None, "entry_name": acc, "reviewed": True}
        if not self._has_table("nodes"):
            return meta
        ph = self._ph()
        cols = self._table_columns("nodes")
        sym_expr = "symbol_v" if "symbol_v" in cols else "NULL AS symbol_v"
        props_expr = "props" if "props" in cols else "NULL AS props"
        row = self._fetchone(
            f"SELECT id, name, {sym_expr}, {props_expr} FROM nodes WHERE id IN ({ph}, {ph}) LIMIT 1",
            [f"UniProtKB:{acc}", acc],
        )
        if row:
            props = parse_json_field(row.get("props")) or {}
            if not isinstance(props, dict):
                props = {}
            meta["entry_name"] = str(props.get("entry_name") or row.get("name") or acc)
            meta["gene_symbol"] = row.get("symbol_v") or props.get("gene_symbol") or row.get("name")
            if "reviewed" in props:
                meta["reviewed"] = bool(props["reviewed"])
            if isinstance(props.get("ptm_features"), list):
                meta["_node_ptm"] = list(props["ptm_features"])
        return meta

    def _load_protein_views(self, acc: str) -> dict[str, Any]:
        views: dict[str, Any] = {
            "seq": None,
            "af": None,
            "hom": None,
            "pdb": [],
            "ptm": [],
        }
        if not self._has_table("molecular_views"):
            return views
        ph = self._ph()
        vcols = self._table_columns("molecular_views")
        vt_col = "view_type_id" if "view_type_id" in vcols else "view_type"
        rows = self._fetchall(
            f"SELECT * FROM molecular_views WHERE owner_id IN ({ph}, {ph})",
            [f"UniProtKB:{acc}", acc],
        )
        for r in rows:
            vt = str(r.get(vt_col) or "").lower()
            seq_txt = r.get("seq_text")
            if seq_txt and (views["seq"] is None or "seq" in vt):
                views["seq"] = str(seq_txt)

            plddt = r.get("plddt_arr")
            rsa = r.get("rsa_arr")
            ss_txt = r.get("ss_text")
            if plddt is not None and len(plddt) > 0:
                pl_arr = np.asarray(plddt, dtype=np.float64)
                if float(np.nanmax(pl_arr)) > 100.5:
                    pl_arr = pl_arr / 100.0
                rsa_arr = np.asarray(rsa, dtype=np.float64) if rsa is not None else np.zeros_like(pl_arr)
                if len(rsa_arr) and float(np.nanmax(rsa_arr)) > 1.5:
                    rsa_arr = rsa_arr / 1000.0
                payload = parse_json_field(r.get("payload_json")) or {}
                af_entry = payload.get("af_entry") or f"AF-{acc}-F1"
                af_ver = r.get("version") or payload.get("af_version") or "v6"
                views["af"] = {
                    "plddt": pl_arr,
                    "rsa": rsa_arr,
                    "ss": str(ss_txt or ("-" * len(pl_arr))),
                    "model": f"{af_entry} ({af_ver})",
                }

            hom_raw = r.get("hom_matrix")
            if hom_raw is not None:
                hom_bytes = bytes(hom_raw) if not isinstance(hom_raw, bytes) else hom_raw
                hmeta = parse_json_field(r.get("hom_meta")) or {}
                if not hmeta:
                    hmeta = parse_json_field(r.get("payload_json")) or {}
                views["hom"] = {"bytes": hom_bytes, "meta": hmeta}

            payload = parse_json_field(r.get("payload_json"))
            if "pdb" in vt and payload:
                if isinstance(payload, list):
                    views["pdb"].extend(payload)
                elif isinstance(payload, dict) and isinstance(payload.get("segments"), list):
                    views["pdb"].extend(payload["segments"])
            if isinstance(payload, dict) and isinstance(payload.get("pdb_segments"), list):
                views["pdb"].extend(payload["pdb_segments"])
            if isinstance(payload, dict) and isinstance(payload.get("ptm_features"), list):
                views["ptm"].extend(payload["ptm_features"])

        return views

    def _load_protein_features(self, acc: str) -> list[dict[str, Any]]:
        if not self._has_table("protein_features"):
            return []
        ph = self._ph()
        return self._fetchall(
            f"SELECT * FROM protein_features WHERE acc IN ({ph}, {ph})",
            [acc, f"UniProtKB:{acc}"],
        )

    @staticmethod
    def _merge_pdb_at_pos(segs: Sequence[Mapping[str, Any]], pos: int) -> list[dict[str, Any]]:
        merged: dict[tuple[str, int, int], set[str]] = {}
        for seg in segs:
            s = seg.get("start")
            e = seg.get("end")
            if s is not None and e is not None and int(s) <= pos <= int(e):
                key = (str(seg.get("type") or "").lower(), int(s), int(e))
                pdbs = seg.get("pdb") or []
                merged.setdefault(key, set()).update(str(p).split(":")[-1] for p in pdbs)
        return [
            {
                "type": t,
                "start": a,
                "end": b,
                "pdb": sorted(ids)[:5],
                "n_pdb": len(ids),
            }
            for (t, a, b), ids in sorted(merged.items(), key=lambda kv: kv[0][1:])
        ]

    @staticmethod
    def _eval_homologs(
        hom: Mapping[str, Any] | None,
        pos: int,
        detail: bool,
        mutants: set[str] | None,
        rot: int,
    ) -> dict[str, Any]:
        if not hom or not hom.get("bytes"):
            return {"available": False, "reason": "no homolog alignment recorded for this protein"}
        meta = hom["meta"] or {}
        L = int(meta.get("length") or meta.get("hom_L") or 0)
        no = int(meta.get("n_orth") or meta.get("hom_n_orth") or 0)
        np_ = int(meta.get("n_para") or meta.get("hom_n_para") or 0)
        H = no + np_
        if L <= 0 or H <= 0:
            return {"available": False, "reason": "no homolog alignment recorded for this protein"}
        buf = np.frombuffer(hom["bytes"], dtype=np.uint8)
        if buf.size < (1 + H) * L:
            return {"available": False, "reason": "no homolog alignment recorded for this protein"}
        M = buf[: (1 + H) * L].reshape(1 + H, L)
        qpos = ((pos - 1 + rot) % L) + 1 if rot else pos
        if qpos < 1 or qpos > L:
            return {"available": False, "reason": "position outside homolog alignment"}

        wt = M[0]
        col = M[1:, qpos - 1]
        wt_here = int(wt[qpos - 1])
        lo, hi = max(1, qpos - HOMOLOG_WIN), min(L, qpos + HOMOLOG_WIN)
        win = M[1:, lo - 1 : hi]
        aligned_w = (win != GAP_BYTE) & (win != 0)
        ncols = aligned_w.sum(axis=1)
        same_w = ((win == wt[lo - 1 : hi][None, :]) & aligned_w).sum(axis=1)
        reliable = (ncols >= HOMOLOG_MIN_COLS) & (same_w >= HOMOLOG_MIN_ID * np.maximum(ncols, 1))
        here = (col != GAP_BYTE) & (col != 0)

        orth_ids = list(meta.get("orth_ids") or [])
        para_ids = list(meta.get("para_ids") or [])
        if isinstance(meta.get("orth_ids"), str):
            orth_ids = [x for x in meta["orth_ids"].split(";") if x]
        if isinstance(meta.get("para_ids"), str):
            para_ids = [x for x in meta["para_ids"].split(";") if x]
        ids = orth_ids + para_ids
        names_map: Mapping[str, str] = meta.get("homolog_names") or {}

        out: dict[str, Any] = {}
        for rel_name, a, b in (("orthologs", 0, no), ("paralogs", no, H)):
            c = col[a:b]
            al = here[a:b]
            rr = reliable[a:b] & al
            cnt: dict[str, int] = {}
            for v in c[al]:
                ch = chr(int(v))
                cnt[ch] = cnt.get(ch, 0) + 1
            rcnt: dict[str, int] = {}
            for v in c[rr]:
                ch = chr(int(v))
                rcnt[ch] = rcnt.get(ch, 0) + 1
            d: dict[str, Any] = {
                "listed": int(b - a),
                "aligned": int(al.sum()),
                "identical_to_human": int((c == wt_here).sum()),
                "residues": dict(sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))),
                "reliably_aligned": {
                    "n": int(rr.sum()),
                    "identical_to_human": int((c[rr] == wt_here).sum()),
                    "residues": dict(sorted(rcnt.items(), key=lambda kv: (-kv[1], kv[0]))),
                },
            }
            if detail or mutants:
                idx = np.where(rr)[0]
                mem: list[tuple[str, str]] = []
                for i in idx:
                    gid = ids[a + int(i)] if (a + int(i)) < len(ids) else f"hom_{a + int(i)}"
                    mem.append((str(names_map.get(gid, gid)), chr(int(c[int(i)]))))
                if detail and len(mem) <= MAX_HOMOLOG_MEMBERS:
                    d["reliably_aligned"]["members"] = [
                        {"homolog": n, "residue": r} for n, r in sorted(mem)
                    ]
                if mutants:
                    d["reliably_aligned"]["with_mutant_residue"] = {
                        m_aa: {
                            "n": sum(1 for _, r in mem if r == m_aa),
                            "homologs": sorted(n for n, r in mem if r == m_aa)[:MAX_HOMOLOG_MEMBERS],
                        }
                        for m_aa in sorted(mutants)
                    }
            out[rel_name] = d

        out["note"] = (
            "computed from the network's orthologous_to/paralogous_to edges plus a sequence alignment; "
            f"'reliably_aligned' keeps homologs that align at least {HOMOLOG_MIN_COLS} columns in "
            f"positions {HOMOLOG_WIN} either side with at least {int(HOMOLOG_MIN_ID * 100)}% identity to human"
        )
        out["evidence"] = "computed"
        return out

    def query_residues(
        self,
        protein: str,
        positions: int | str | Sequence[int | str] | None = None,
        *,
        detail: bool | None = None,
        site_window: int = DEFAULT_SITE_WINDOW,
        region_types: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        if not self.ablation.residues_available:
            return {
                "available": False,
                "reason": (
                    "Ablation: the multi-modal layer (per-residue structure, homolog alignment, "
                    "sequence-level features) is removed in this variant."
                ),
            }
        try:
            pos_list, muts = parse_residue_positions(positions)
        except ValueError as exc:
            return {"available": True, "found": False, "reason": str(exc)}

        acc, info = self._resolve_protein_accession(protein)
        if acc is None:
            return {"available": True, "found": False, **info}

        note: str | None = None
        if pos_list is not None and len(pos_list) > MAX_RESIDUE_POSITIONS:
            pos_list = pos_list[:MAX_RESIDUE_POSITIONS]
            note = f"only the first {MAX_RESIDUE_POSITIONS} positions are returned per call"

        views = self._load_protein_views(acc)
        feats = self._load_protein_features(acc)
        seq = views["seq"] or ""
        af = views["af"]
        hom = views["hom"]
        pdb = views["pdb"]
        L = len(seq) or (len(af["plddt"]) if af else 0) or int((hom["meta"].get("length") if hom else 0) or 0)
        info = dict(info)
        info["length"] = L

        # Collect MOD_RES positions from both protein_features and ptm_features
        ptm_positions: set[int] = set()
        for f in feats:
            if str(f.get("ft") or "").upper() == "MOD_RES" and f.get("position") is not None:
                ptm_positions.add(int(f["position"]))
        for item in list(views["ptm"]) + list(info.pop("_node_ptm", [])):
            m = re.match(r"MOD_RES\s+(\d+)", str(item))
            if m:
                ptm_positions.add(int(m.group(1)))
        ptm_sorted = sorted(ptm_positions)

        rot = (
            residue_rotation(acc, L, seed=self.ablation.seed)
            if (self.ablation.residue_shuffle and L > 1)
            else 0
        )

        res: dict[str, Any] = {
            "available": True,
            "found": True,
            "resolved": info,
            "evidence_tags": (
                "alphafold and homologs are predicted/computed values; "
                "regions, sites and PDB segments are curated annotations"
            ),
        }

        if pos_list is None:
            res["summary"] = self._build_residue_summary(L, af, hom, pdb, feats, ptm_sorted, rot)
        else:
            det = (len(pos_list) <= 6) if detail is None else bool(detail)
            res["positions"] = [
                self._build_residue_position(
                    q, L, seq, af, hom, pdb, feats, ptm_sorted, det, site_window, muts.get(q), region_types, rot
                )
                for q in pos_list
            ]

        self._apply_residue_ablations(res)
        if note:
            res["note"] = note
        return res

    def _build_residue_position(
        self,
        pos: int,
        L: int,
        seq: str,
        af: Mapping[str, Any] | None,
        hom: Mapping[str, Any] | None,
        pdb: Sequence[Mapping[str, Any]],
        feats: Sequence[Mapping[str, Any]],
        ptm_sorted: Sequence[int],
        detail: bool,
        window: int,
        mutants: set[str] | None,
        region_types: Sequence[str] | None,
        rot: int,
    ) -> dict[str, Any]:
        if L > 0 and (pos < 1 or pos > L):
            return {"position": pos, "error": f"position out of range (protein has {L} residues)"}
        aa = seq[pos - 1] if (seq and 1 <= pos <= len(seq)) else None
        out: dict[str, Any] = {"position": pos}
        if aa:
            out["residue"] = aa
            out["residue_name"] = AA_NAMES.get(aa, aa)

        # 1. Curated regions (excluding CHAIN, deduplicated)
        seen_r: set[tuple[Any, ...]] = set()
        regs: list[dict[str, Any]] = []
        reg_candidates = [
            f
            for f in feats
            if f.get("kind") == "region"
            and f.get("ft") != "CHAIN"
            and f.get("start_pos") is not None
            and f.get("end_pos") is not None
            and int(f["start_pos"]) <= pos <= int(f["end_pos"])
            and (region_types is None or f.get("ft") in region_types)
        ]
        reg_candidates.sort(
            key=lambda f: (str(f["ft"]), int(f["start_pos"]), int(f["end_pos"]), str(f.get("note") or ""))
        )
        for f in reg_candidates:
            k = (f["ft"], f.get("note"), int(f["start_pos"]), int(f["end_pos"]))
            if k not in seen_r:
                seen_r.add(k)
                regs.append(
                    {
                        "type": f["ft"],
                        "note": f.get("note"),
                        "start": int(f["start_pos"]),
                        "end": int(f["end_pos"]),
                        "source": f.get("source") or "UniProt",
                    }
                )
        out["regions"] = regs

        # 2. Curated sites within +-window (filtered by benchmark mask)
        sites: list[dict[str, Any]] = []
        intervals: list[dict[str, Any]] = []
        for f in feats:
            if f.get("kind") != "site":
                continue
            if self.mask.is_site_blocked(f.get("source"), f.get("ft")):
                continue
            if f.get("position") is not None:
                fpos = int(f["position"])
                if abs(fpos - pos) <= window:
                    sites.append(
                        {
                            "type": f["ft"],
                            "position": fpos,
                            "offset": fpos - pos,
                            "note": f.get("note"),
                            "ligand": f.get("ligand"),
                            "source": f.get("source") or "UniProt",
                        }
                    )
            elif (
                f.get("start_pos") is not None
                and f.get("end_pos") is not None
                and int(f["start_pos"]) - window <= pos <= int(f["end_pos"]) + window
            ):
                intervals.append(
                    {
                        "type": f["ft"],
                        "start": int(f["start_pos"]),
                        "end": int(f["end_pos"]),
                        "note": f.get("note"),
                        "ligand": f.get("ligand"),
                        "source": f.get("source") or "UniProt",
                    }
                )
        sites.sort(key=lambda d: (abs(int(d["offset"])), str(d["type"]), str(d.get("note") or "")))
        out["sites"] = sites
        if intervals:
            out["site_intervals"] = intervals

        # 3. Nearest MOD_RES
        if ptm_sorted:
            dist, q = min((abs(pos - q), q) for q in ptm_sorted)
            out["nearest_mod_res"] = {"position": q, "distance": dist}
        else:
            out["nearest_mod_res"] = None

        # 4. Experimental PDB secondary-structure segments
        out["pdb"] = self._merge_pdb_at_pos(pdb, pos)

        # 5. AlphaFold v6 (predicted)
        if af is None or pos > len(af["plddt"]):
            out["alphafold"] = {
                "available": False,
                "reason": "no AlphaFold model recorded for this protein/position",
            }
        else:
            n_af = len(af["plddt"])
            idx = (pos - 1 + rot) % n_af
            pl = float(af["plddt"][idx])
            rsa = float(af["rsa"][idx])
            ss = af["ss"][idx] if idx < len(af["ss"]) else "-"
            out["alphafold"] = {
                "evidence": "predicted",
                "model": af["model"],
                "plddt": round(pl, 2),
                "plddt_band": band_plddt(pl),
                "dssp": ss,
                "secondary_structure": DSSP_NAMES.get(ss, ss),
                "rsa": round(rsa, 3),
                "rsa_band": band_rsa(rsa),
                "rsa_note": "relative solvent accessibility in the single-chain model",
            }

        # 6. Cross-species homolog alignment (computed)
        out["homologs"] = self._eval_homologs(hom, pos, detail, mutants, rot)
        return out

    def _build_residue_summary(
        self,
        L: int,
        af: Mapping[str, Any] | None,
        hom: Mapping[str, Any] | None,
        pdb: Sequence[Mapping[str, Any]],
        feats: Sequence[Mapping[str, Any]],
        ptm_sorted: Sequence[int],
        rot: int,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {"length": L}
        if af is not None and len(af["plddt"]) > 0:
            pl = np.asarray(af["plddt"], dtype=np.float64)
            rsa = np.asarray(af["rsa"], dtype=np.float64)
            ss_arr = np.frombuffer(str(af["ss"]).encode("ascii", "replace"), dtype=np.uint8)
            if rot:
                pl = np.roll(pl, -rot)
                rsa = np.roll(rsa, -rot)
                if len(ss_arr) == len(pl):
                    ss_arr = np.roll(ss_arr, -rot)
            low = pl < 50.0
            runs: list[dict[str, Any]] = []
            i = 0
            while i < len(low):
                if low[i]:
                    j = i
                    while j < len(low) and low[j]:
                        j += 1
                    if j - i >= 10:
                        runs.append(
                            {"start": i + 1, "end": j, "mean_plddt": round(float(pl[i:j].mean()), 1)}
                        )
                    i = j
                else:
                    i += 1
            helix = float(np.isin(ss_arr, [ord("H"), ord("G"), ord("I")]).mean()) if len(ss_arr) else 0.0
            strand = float(np.isin(ss_arr, [ord("E"), ord("B")]).mean()) if len(ss_arr) else 0.0
            out["alphafold"] = {
                "evidence": "predicted",
                "model": af["model"],
                "mean_plddt": round(float(pl.mean()), 1),
                "fraction_plddt_below_50": round(float(low.mean()), 3),
                "fraction_plddt_90_or_more": round(float((pl >= 90.0).mean()), 3),
                "fraction_buried_rsa_below_0.2": round(float((rsa < 0.2).mean()), 3),
                "secondary_structure_fractions": {
                    "helix": round(helix, 3),
                    "strand": round(strand, 3),
                    "other": round(max(0.0, 1.0 - helix - strand), 3),
                },
                "low_confidence_segments_ge10_residues": runs[:12],
                "n_low_confidence_segments": len(runs),
            }
        else:
            out["alphafold"] = {
                "available": False,
                "reason": "no AlphaFold model recorded for this protein",
            }

        regs = [
            f
            for f in feats
            if f.get("kind") == "region" and f.get("ft") != "CHAIN" and f.get("start_pos") is not None
        ]
        bytype: dict[str, int] = {}
        for f in regs:
            ft = str(f["ft"])
            bytype[ft] = bytype.get(ft, 0) + 1
        notable = sorted(
            (
                f
                for f in regs
                if f.get("ft") in ("DOMAIN", "ZN_FING", "REPEAT", "TRANSMEM", "MOTIF", "DNA_BIND", "REGION")
            ),
            key=lambda f: (int(f["start_pos"]), int(f["end_pos"] or f["start_pos"])),
        )
        out["regions"] = {
            "counts_by_type": bytype,
            "listed": [
                {
                    "type": f["ft"],
                    "note": f.get("note"),
                    "start": int(f["start_pos"]),
                    "end": int(f["end_pos"] or f["start_pos"]),
                }
                for f in notable[:40]
            ],
            "n_not_listed": max(0, len(notable) - 40),
        }

        sites = [
            f
            for f in feats
            if f.get("kind") == "site" and not self.mask.is_site_blocked(f.get("source"), f.get("ft"))
        ]
        sc: dict[str, int] = {}
        for f in sites:
            ft = str(f["ft"])
            sc[ft] = sc.get(ft, 0) + 1
        key_sites = sorted(
            (
                f
                for f in sites
                if f.get("ft")
                in ("ACT_SITE", "BINDING", "DISULFID", "CROSSLNK", "LIPID", "CATALYTIC_RESIDUE", "SITE")
            ),
            key=lambda f: int(f.get("position") or f.get("start_pos") or 0),
        )
        out["sites"] = {
            "counts_by_type": sc,
            "listed": [
                {
                    "type": f["ft"],
                    "position": (
                        int(f["position"])
                        if f.get("position") is not None
                        else f"{f.get('start_pos')}-{f.get('end_pos')}"
                    ),
                    "note": f.get("note"),
                    "ligand": f.get("ligand"),
                }
                for f in key_sites[:40]
            ],
            "n_not_listed": max(0, len(key_sites) - 40),
        }
        out["mod_res_positions"] = {"n": len(ptm_sorted), "listed": list(ptm_sorted[:60])}
        out["pdb"] = {
            "n_segments": len(pdb),
            "residues_covered": (
                sum(
                    1
                    for q in range(1, L + 1)
                    if any(
                        seg.get("start") is not None
                        and seg.get("end") is not None
                        and int(seg["start"]) <= q <= int(seg["end"])
                        for seg in pdb
                    )
                )
                if pdb and 0 < L <= 5000
                else None
            ),
        }
        if hom and hom.get("meta"):
            meta = hom["meta"]
            out["homologs"] = {
                "orthologs": int(meta.get("n_orth") or meta.get("hom_n_orth") or 0),
                "paralogs": int(meta.get("n_para") or meta.get("hom_n_para") or 0),
                "evidence": "computed",
            }
        else:
            out["homologs"] = {
                "available": False,
                "reason": "no homolog alignment recorded for this protein",
            }
        return out

    def _apply_residue_ablations(self, res: dict[str, Any]) -> None:
        if self.ablation.residue_strip_anno:
            res["evidence_tags"] = (
                "alphafold and homologs are predicted/computed values; "
                "PDB segments are curated annotations"
            )
            for x in res.get("positions", []):
                for k in ("regions", "sites", "site_intervals", "nearest_mod_res"):
                    x.pop(k, None)
            if "summary" in res:
                for k in ("regions", "sites", "mod_res_positions"):
                    res["summary"].pop(k, None)

        if self.ablation.residue_strip_struct:
            res["evidence_tags"] = (
                "homologs are computed values; regions and sites are curated annotations"
            )
            if self.ablation.residue_explicit_none:
                for x in res.get("positions", []):
                    if "error" not in x:
                        x["alphafold"] = {"available": False, "reason": "none recorded"}
                        x["pdb"] = []
                        x["pdb_removed"] = True
                if "summary" in res:
                    res["summary"]["alphafold"] = {"available": False, "reason": "none recorded"}
                    res["summary"]["pdb"] = {"available": False, "reason": "none recorded"}
            else:
                for x in res.get("positions", []):
                    x.pop("alphafold", None)
                    x.pop("pdb", None)
                if "summary" in res:
                    res["summary"].pop("alphafold", None)
                    res["summary"].pop("pdb", None)

        if self.ablation.residue_strip_hom:
            res["evidence_tags"] = (
                "alphafold values are predicted; regions, sites and PDB segments are curated annotations"
            )
            if self.ablation.residue_explicit_none:
                for x in res.get("positions", []):
                    if "error" not in x:
                        x["homologs"] = {"available": False, "reason": "none recorded"}
                if "summary" in res:
                    res["summary"]["homologs"] = {"available": False, "reason": "none recorded"}
            else:
                for x in res.get("positions", []):
                    x.pop("homologs", None)
                if "summary" in res:
                    res["summary"].pop("homologs", None)

    # ------------------------------------------------------------------
    # Transcripts & Exons tool (S)
    # ------------------------------------------------------------------
    @staticmethod
    def _norm_tid(query: str) -> str | None:
        m = re.match(r"^(?:ENSEMBL:)?(ENST\d+)(?:\.\d+)?$", str(query or "").strip().upper())
        return m.group(1) if m else None

    def _resolve_gene_to_ensg(self, query: str) -> tuple[list[str] | None, dict[str, Any]]:
        raw = str(query or "").strip()
        if not raw:
            return None, {"reason": "empty query"}
        up = re.sub(r"^ENSEMBL:", "", raw.upper())
        up = re.sub(r"^(ENSG\d+)\.\d+$", r"\1", up)
        ph = self._ph()

        # 1. Direct ENSG lookup in transcripts or exons
        if up.startswith("ENSG"):
            for tbl in ("transcripts", "exons"):
                if self._has_table(tbl):
                    rows = self._fetchall(
                        f"SELECT DISTINCT ensg FROM {tbl} WHERE UPPER(ensg) IN ({ph}, {ph})",
                        [up, f"ENSEMBL:{up}"],
                    )
                    if rows:
                        ensgs = sorted({str(r["ensg"]).replace("ENSEMBL:", "") for r in rows})
                        return ensgs, {"kind": "gene", "how": "ensg", "matched": raw, "ensg": ensgs}

        # 2. Resolve via node_aliases -> Gene node -> extract ENSG from id/xref/props
        if self._has_table("nodes"):
            res = self.resolve_entity(raw)
            if res.node_id is not None:
                ensgs = self._extract_ensg_from_node(res.node_id)
                if ensgs:
                    return ensgs, {"kind": "gene", "how": "alias", "matched": raw, "ensg": ensgs}
            elif res.candidates:
                return None, {
                    "reason": f"{raw!r} matches several genes; give the Ensembl gene id or HGNC id",
                    "candidates": [
                        {"ensg": c.id, "symbol": c.name, "hgnc": c.id} for c in res.candidates[:8]
                    ],
                }

        # 3. Direct symbol match if transcripts table has a symbol column
        if self._has_table("transcripts") and "symbol" in self._table_columns("transcripts"):
            rows = self._fetchall(
                f"SELECT DISTINCT ensg FROM transcripts WHERE UPPER(symbol) = {ph}",
                [up],
            )
            if rows:
                ensgs = sorted({str(r["ensg"]).replace("ENSEMBL:", "") for r in rows})
                return ensgs, {"kind": "gene", "how": "symbol", "matched": raw, "ensg": ensgs}

        return None, {"reason": f"no gene matches {raw!r}"}

    def _extract_ensg_from_node(self, node_id: str) -> list[str]:
        ph = self._ph()
        cols = self._table_columns("nodes")
        sel = ["id"]
        if "xref" in cols:
            sel.append("xref")
        if "props" in cols:
            sel.append("props")
        row = self._fetchone(f"SELECT {', '.join(sel)} FROM nodes WHERE id = {ph} LIMIT 1", [node_id])
        if not row:
            return []
        found: set[str] = set()
        for m in re.findall(r"ENSG\d+", str(row["id"])):
            found.add(m)
        if row.get("xref"):
            for x in row["xref"]:
                for m in re.findall(r"ENSG\d+", str(x)):
                    found.add(m)
        if row.get("props"):
            for m in re.findall(r"ENSG\d+", str(row["props"])):
                found.add(m)
        return sorted(found)

    def _gene_meta_for_ensgs(self, ensgs: Sequence[str]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for ensg in ensgs:
            symbol = None
            hgnc = None
            name = None
            if self._has_table("nodes") and self._has_table("node_aliases"):
                al_id_col = self._col("node_aliases", "node_id", "id", default="node_id") or "node_id"
                ph = self._ph()
                row = self._fetchone(
                    f"SELECT n.id, n.name FROM node_aliases a JOIN nodes n ON n.id = a.{al_id_col} "
                    f"WHERE LOWER(a.alias) IN ({ph}, {ph}) LIMIT 1",
                    [ensg.lower(), f"ensembl:{ensg.lower()}"],
                )
                if row:
                    hgnc = str(row["id"])
                    symbol = str(row["name"])
                    name = str(row["name"])
            out.append({"ensg": ensg, "symbol": symbol or ensg, "hgnc": hgnc, "name": name})
        return out

    def _transcript_exons(self, tid: str) -> list[str]:
        if not self._has_table("transcript_parts"):
            return []
        ph = self._ph()
        clean_tid = tid.replace("ENSEMBL:", "")
        rows = self._fetchall(
            f"SELECT part_id FROM transcript_parts "
            f"WHERE tid IN ({ph}, {ph}) AND LOWER(part_kind) = 'exon' "
            f"ORDER BY rank ASC, start_pos ASC, part_id ASC",
            [clean_tid, f"ENSEMBL:{clean_tid}"],
        )
        out: list[str] = []
        for r in rows:
            pid = str(r["part_id"]).replace("ENSEMBL:", "")
            out.append(pid if pid.startswith("ENSE") else f"ENSE{pid}")
        return out

    def _format_tx_dict(self, r: Mapping[str, Any], with_exons: bool) -> dict[str, Any]:
        raw_tid = str(r["tid"])
        tid_full = raw_tid if raw_tid.startswith("ENSEMBL:") else f"ENSEMBL:{raw_tid}"
        cds = int(r.get("cds_len") or 0)
        d: dict[str, Any] = {
            "id": tid_full,
            "name": r.get("name") or raw_tid.replace("ENSEMBL:", ""),
            "biotype": r.get("biotype"),
            "ensembl_canonical": (
                bool(r["is_canonical"]) if r.get("is_canonical") is not None else None
            ),
            "tsl": r.get("tsl"),
            "exon_count": r.get("exon_count"),
            "mature_length": r.get("mature_len"),
            "utr5_length": r.get("utr5_len") or 0,
            "cds_length": cds,
            "cds_aa": cds // 3 if cds else 0,
            "utr3_length": r.get("utr3_len") or 0,
        }
        if r.get("chr"):
            raw_strand = r.get("strand")
            strand_str = "+" if raw_strand in (1, "1", "+") else ("-" if raw_strand in (-1, "-1", "-") else str(raw_strand or ""))
            d["genomic_location"] = f"chr{r['chr']}:{r.get('start_pos')}-{r.get('end_pos')}:{strand_str}"
        if with_exons:
            d["exon_ids"] = self._transcript_exons(raw_tid)
        return d

    def query_transcripts(
        self,
        query: str,
        compare_with: str = "",
        *,
        max_transcripts: int = 40,
        include_exons: bool | None = None,
    ) -> dict[str, Any]:
        if not self.ablation.transcripts_available:
            return {
                "available": False,
                "reason": (
                    "Ablation: the multi-scale layer (transcript, exon, intron, UTR and "
                    "coding-sequence structure) is removed in this variant."
                ),
            }
        if not self._has_table("transcripts"):
            return {"available": True, "found": False, "reason": "no transcript table loaded"}

        q = str(query or "").strip()
        if not q:
            return {"available": True, "found": False, "reason": "empty query"}
        ph = self._ph()
        tid = self._norm_tid(q)

        if tid:
            rows = self._fetchall(
                f"SELECT * FROM transcripts WHERE tid IN ({ph}, {ph}) LIMIT 1",
                [tid, f"ENSEMBL:{tid}"],
            )
            if not rows:
                return {
                    "available": True,
                    "found": False,
                    "reason": f"{q!r} is not an Ensembl 116 human transcript in this network",
                }
            r = rows[0]
            ensg = str(r["ensg"]).replace("ENSEMBL:", "")
            allt = self._fetchall(
                f"SELECT tid, is_canonical, biotype FROM transcripts WHERE ensg IN ({ph}, {ph})",
                [ensg, f"ENSEMBL:{ensg}"],
            )
            canon = [
                (x["tid"] if str(x["tid"]).startswith("ENSEMBL:") else f"ENSEMBL:{x['tid']}")
                for x in allt
                if x.get("is_canonical")
            ]
            tx_dict = self._format_tx_dict(r, include_exons is not False)
            out: dict[str, Any] = {
                "available": True,
                "found": True,
                "resolved": {"kind": "transcript", "matched": q, "transcript": tx_dict["id"], "ensg": ensg},
                "gene": {
                    **self._gene_meta_for_ensgs([ensg])[0],
                    "n_transcripts": len(allt),
                    "canonical_transcript": canon[0] if canon else None,
                },
                "transcript": tx_dict,
            }
            if compare_with:
                t2 = self._norm_tid(compare_with)
                r2_list = (
                    self._fetchall(
                        f"SELECT * FROM transcripts WHERE tid IN ({ph}, {ph}) LIMIT 1",
                        [t2, f"ENSEMBL:{t2}"],
                    )
                    if t2
                    else []
                )
                if not r2_list:
                    out["comparison"] = {
                        "found": False,
                        "reason": f"{compare_with!r} is not an Ensembl 116 human transcript in this network",
                    }
                else:
                    r2 = r2_list[0]
                    ex_a = self._transcript_exons(str(r["tid"]))
                    ex_b = self._transcript_exons(str(r2["tid"]))
                    sa, sb = set(ex_a), set(ex_b)
                    shared = [x for x in ex_b if x in sa]
                    tx2 = self._format_tx_dict(r2, False)
                    out["comparison"] = {
                        "found": True,
                        "first": tx_dict["id"],
                        "second": tx2["id"],
                        "same_gene": ensg == str(r2["ensg"]).replace("ENSEMBL:", ""),
                        "n_exons_first": len(ex_a),
                        "n_exons_second": len(ex_b),
                        "n_shared": len(shared),
                        "shared_exon_ids": shared,
                        "only_in_first": [x for x in ex_a if x not in sb],
                        "only_in_second": [x for x in ex_b if x not in sa],
                        "summary": (
                            f"{len(shared)} of the {len(ex_b)} exons of {tx2['id']} are the same "
                            f"exon record as exons of {tx_dict['id']} ({len(ex_a)} exons)"
                        ),
                        "second_transcript": tx2,
                    }
            return out

        ensgs, info = self._resolve_gene_to_ensg(q)
        if not ensgs:
            return {"available": True, "found": False, **info}

        expanded: list[str] = []
        for e in ensgs:
            expanded.extend([e, f"ENSEMBL:{e}"])
        in_e = ", ".join(ph for _ in expanded)
        rows = self._fetchall(f"SELECT * FROM transcripts WHERE ensg IN ({in_e})", expanded)
        rows.sort(
            key=lambda r: (
                -(1 if r.get("is_canonical") else 0),
                0 if r.get("biotype") == "protein_coding" else 1,
                -(int(r.get("cds_len") or 0)),
                -(int(r.get("mature_len") or 0)),
                str(r["tid"]),
            )
        )
        n = len(rows)
        shown = rows[:max_transcripts]
        with_ex = (n <= 6) if include_exons is None else bool(include_exons)
        canon = [
            (r["tid"] if str(r["tid"]).startswith("ENSEMBL:") else f"ENSEMBL:{r['tid']}")
            for r in rows
            if r.get("is_canonical")
        ]
        out = {
            "available": True,
            "found": True,
            "resolved": info,
            "genes": self._gene_meta_for_ensgs(ensgs),
            "n_transcripts": n,
            "n_protein_coding": sum(1 for r in rows if r.get("biotype") == "protein_coding"),
            "canonical_transcript": canon[0] if len(canon) == 1 else canon,
            "transcripts": [self._format_tx_dict(r, with_ex) for r in shown],
        }
        notes: list[str] = []
        if n > len(shown):
            notes.append(
                f"{n - len(shown)} more transcripts not listed (canonical and protein-coding first); "
                "query a transcript id for details"
            )
        if not with_ex:
            notes.append(
                "exon ids are omitted for long lists; query a transcript id (optionally with compare_with) to get them"
            )
        if compare_with:
            notes.append("compare_with needs a transcript id as the query")
        if notes:
            out["note"] = "; ".join(notes)
        return out

    def query_exons(
        self,
        gene: str,
        specs: Sequence[str],
        *,
        include_low_psi: bool = False,
    ) -> dict[str, Any]:
        if not self.ablation.exons_available:
            return {
                "available": False,
                "reason": (
                    "Ablation: the multi-scale layer (transcript, exon, intron, UTR and "
                    "coding-sequence structure, and exon inclusion measurements) is removed in this variant."
                ),
            }
        if not self._has_table("exons"):
            return {"available": True, "found": False, "reason": "no exon table loaded", "exons": []}

        spec_list = list(specs)
        note: str | None = None
        if len(spec_list) > MAX_EXON_SPECS:
            note = f"only the first {MAX_EXON_SPECS} of {len(spec_list)} exons were looked up"
            spec_list = spec_list[:MAX_EXON_SPECS]

        ensgs: list[str] | None = None
        ginfo: dict[str, Any] | None = None
        if gene and str(gene).strip():
            ensgs, ginfo = self._resolve_gene_to_ensg(str(gene))
        gnote: str | None = None
        if gene and not ensgs:
            gnote = (
                f"gene {gene!r} not resolved ({(ginfo or {}).get('reason', '')}); "
                "exons looked up by coordinates in any gene"
            )
        ensg_set = {e.replace("ENSEMBL:", "") for e in (ensgs or ())}

        # Discover unblocked ENCODE PSI cell lines
        psi_cell_col = (
            self._col("exon_psi", "cell_line_id", "cell_line", "target_id", "cell", default="cell_line_id")
            if self._has_table("exon_psi")
            else None
        )
        psi_exon_col = (
            self._col("exon_psi", "exon_id", "ense", default="exon_id")
            if self._has_table("exon_psi")
            else None
        )
        cells: list[str] = []
        if not self.ablation.psi_removed and self._has_table("exon_psi") and psi_cell_col:
            psi_where = self.mask.psi_where_not(self.dialect, alias="ep", cell_col=psi_cell_col)
            crows = self._fetchall(
                f"SELECT DISTINCT ep.{psi_cell_col} AS cell FROM exon_psi ep "
                f"WHERE {psi_where.sql} ORDER BY cell ASC",
                psi_where.params,
            )
            seen_c: set[str] = set()
            for r in crows:
                raw_c = str(r["cell"])
                if self.mask.is_cell_blocked_for_psi(raw_c):
                    continue
                short_c = raw_c.split(":", 1)[1] if ":" in raw_c else raw_c
                if short_c not in seen_c:
                    seen_c.add(short_c)
                    cells.append(short_c)
            cells.sort()

        ph = self._ph()
        out_items: list[dict[str, Any]] = []
        for s in spec_list:
            parsed = parse_exon_spec(s)
            item: dict[str, Any] = {"query": str(s)}
            if parsed["kind"] == "bad":
                item["found"] = False
                item["reason"] = "not a genomic interval (chrN:start-end) or an exon id (ENSE...)"
            elif parsed["kind"] == "id":
                r = self._fetchall(
                    f"SELECT * FROM exons WHERE ense IN ({ph}, {ph})",
                    [parsed["ense"], f"ENSEMBL:{parsed['ense']}"],
                )
                if not r:
                    item["found"] = False
                    item["reason"] = f"{parsed['ense']} is not an Ensembl 116 human exon in this network"
                else:
                    row0 = r[0]
                    grp_rows = self._fetch_exons_at_coords(
                        str(row0["chr"]), int(row0["start_pos"]), int(row0["end_pos"])
                    )
                    g0 = str(row0["ensg"]).replace("ENSEMBL:", "")
                    same_g = [x for x in grp_rows if str(x["ensg"]).replace("ENSEMBL:", "") == g0]
                    item.update(
                        found=True,
                        match="exon id",
                        **self._build_exon_record(same_g or r, psi_exon_col, psi_cell_col, include_low_psi),
                    )
            else:
                ch, start, end = parsed["chr"], parsed["start"], parsed["end"]
                grp_rows = self._fetch_exons_at_coords(ch, start, end)
                if ensg_set:
                    in_gene = [x for x in grp_rows if str(x["ensg"]).replace("ENSEMBL:", "") in ensg_set]
                    other_gene = [x for x in grp_rows if str(x["ensg"]).replace("ENSEMBL:", "") not in ensg_set]
                else:
                    in_gene, other_gene = grp_rows, []
                if in_gene:
                    item.update(
                        found=True,
                        match="identical coordinates",
                        **self._build_exon_record(in_gene, psi_exon_col, psi_cell_col, include_low_psi),
                    )
                else:
                    ov = self._fetchall(
                        f"SELECT * FROM exons WHERE UPPER(REPLACE(chr, 'chr', '')) = {ph} "
                        f"AND start_pos <= {ph} AND end_pos >= {ph}",
                        [ch.upper(), end, start],
                    )
                    if ensg_set:
                        ov = [x for x in ov if str(x["ensg"]).replace("ENSEMBL:", "") in ensg_set]
                    grouped: dict[tuple[int, int], list[dict[str, Any]]] = {}
                    for x in ov:
                        grouped.setdefault((int(x["start_pos"]), int(x["end_pos"])), []).append(x)
                    keys = sorted(
                        grouped,
                        key=lambda k: -(min(k[1], end) - max(k[0], start) + 1),
                    )[:5]
                    item.update(
                        found=False,
                        reason="no exon record with exactly these coordinates"
                        + (" in this gene" if ensg_set else ""),
                        overlapping=[
                            {
                                "location": f"chr{ch}:{a}-{b}",
                                "overlap_nt": min(b, end) - max(a, start) + 1,
                                **{
                                    k: v
                                    for k, v in self._build_exon_record(
                                        grouped[(a, b)], psi_exon_col, psi_cell_col, include_low_psi
                                    ).items()
                                    if k != "location"
                                },
                            }
                            for a, b in keys
                        ],
                    )
                    if other_gene:
                        item["same_coordinates_in_other_genes"] = sorted(
                            {str(x["ensg"]).replace("ENSEMBL:", "") for x in other_gene}
                        )
            out_items.append(item)

        return {
            "available": True,
            "psi_removed": self.ablation.psi_removed,
            "include_low_psi": include_low_psi,
            "gene": gene,
            "resolved_gene": sorted(ensg_set),
            "note": "; ".join(x for x in (note, gnote) if x) or None,
            "psi_dataset": {
                "source": "ENCODE baseline RNA-seq, percent spliced in (PSI) per exon and cell line",
                "cell_lines": cells,
                "rule": (
                    "PSI is reported at >= 0.1 with adequate read coverage; "
                    "a listed cell line absent from PSI >= 0.1 had lower inclusion or no reliable measurement"
                ),
            },
            "exons": out_items,
        }

    def _fetch_exons_at_coords(
        self, chrom: str, start: int, end: int
    ) -> list[dict[str, Any]]:
        ph = self._ph()
        return self._fetchall(
            f"SELECT * FROM exons WHERE UPPER(REPLACE(chr, 'chr', '')) = {ph} "
            f"AND start_pos = {ph} AND end_pos = {ph}",
            [chrom.upper(), start, end],
        )

    def _build_exon_record(
        self,
        rows: Sequence[Mapping[str, Any]],
        psi_exon_col: str | None,
        psi_cell_col: str | None,
        include_low_psi: bool,
    ) -> dict[str, Any]:
        ids = sorted({str(r["ense"]).replace("ENSEMBL:", "") for r in rows})
        usage = parse_json_field(rows[0].get("exon_usage"))
        ph = self._ph()

        # Transcripts containing these exons
        tx_list: list[dict[str, Any]] = []
        if self._has_table("transcript_parts"):
            expanded_ids = ids + [f"ENSEMBL:{i}" for i in ids]
            in_p = ", ".join(ph for _ in expanded_ids)
            trows = self._fetchall(
                f"SELECT DISTINCT tid FROM transcript_parts "
                f"WHERE part_id IN ({in_p}) AND LOWER(part_kind) = 'exon'",
                expanded_ids,
            )
            tids = sorted({str(r["tid"]).replace("ENSEMBL:", "") for r in trows})
            if tids and self._has_table("transcripts"):
                exp_t = tids + [f"ENSEMBL:{t}" for t in tids]
                in_t = ", ".join(ph for _ in exp_t)
                tdetails = self._fetchall(
                    f"SELECT tid, biotype, is_canonical FROM transcripts WHERE tid IN ({in_t})",
                    exp_t,
                )
                sortable = [
                    (
                        -(1 if r.get("is_canonical") else 0),
                        0 if r.get("biotype") == "protein_coding" else 1,
                        str(r["tid"]).replace("ENSEMBL:", ""),
                        bool(r.get("is_canonical")),
                    )
                    for r in tdetails
                ]
                sortable.sort()
                tx_list = [
                    {"id": tid, "name": tid, "canonical": canon}
                    for _, _, tid, canon in sortable
                ]
            else:
                tx_list = [{"id": t, "name": t, "canonical": False} for t in tids]

        # ENCODE PSI (explicitly separating PSI >= 0.1 vs measured low PSI < 0.1)
        psi_high: list[dict[str, Any]] = []
        psi_low: list[dict[str, Any]] = []
        if not self.ablation.psi_removed and self._has_table("exon_psi") and psi_exon_col and psi_cell_col:
            expanded_ids = ids + [f"ENSEMBL:{i}" for i in ids]
            in_p = ", ".join(ph for _ in expanded_ids)
            psi_where = self.mask.psi_where_not(self.dialect, alias="ep", cell_col=psi_cell_col)
            obs_cond = (
                " AND COALESCE(ep.is_observed, TRUE)"
                if "is_observed" in self._table_columns("exon_psi")
                else ""
            )
            prows = self._fetchall(
                f"SELECT ep.{psi_cell_col} AS cell, AVG(ep.psi) AS psi "
                f"FROM exon_psi ep WHERE ep.{psi_exon_col} IN ({in_p}) AND ({psi_where.sql}){obs_cond} "
                f"GROUP BY ep.{psi_cell_col} ORDER BY cell ASC",
                [*expanded_ids, *psi_where.params],
            )
            by_short: dict[str, list[float]] = {}
            for r in prows:
                raw_c = str(r["cell"])
                if self.mask.is_cell_blocked_for_psi(raw_c) or r.get("psi") is None:
                    continue
                short_c = raw_c.split(":", 1)[1] if ":" in raw_c else raw_c
                by_short.setdefault(short_c, []).append(float(r["psi"]))
            for short_c in sorted(by_short):
                val = float(np.mean(by_short[short_c]))
                if val >= 0.1:
                    psi_high.append({"cell_line": short_c, "psi": round(val, 2)})
                else:
                    psi_low.append({"cell_line": short_c, "psi": round(val, 3)})

        row0 = rows[0]
        chrom = str(row0["chr"]).replace("chr", "")
        rec = {
            "exon_ids": ids,
            "gene": str(row0["ensg"]).replace("ENSEMBL:", ""),
            "location": f"chr{chrom}:{int(row0['start_pos'])}-{int(row0['end_pos'])}",
            "length": int(row0["end_pos"]) - int(row0["start_pos"]) + 1,
            "annotation": format_exon_usage(usage),
            "transcripts_including": tx_list,
            "psi": psi_high,
        }
        if include_low_psi or psi_low:
            rec["psi_measured_low"] = psi_low
        return rec
