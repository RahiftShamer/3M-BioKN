"""Transparent benchmark leakage masks loaded from ``benchmarks/benchmark_masks.json``.

Generates parameterized SQL ``WHERE NOT (...)`` clauses (for both DuckDB and
PostgreSQL dialects) for every benchmark in the 3M-BioKN evaluation suite:
``P1``, ``P2``, ``P3``, ``M1``, ``M2``, ``M3H``, ``S1``, ``S2``, ``S3``, and
``3M-Chain`` (parameterized by target ``cell_line``), plus the optional ``M3``
cysteine preset.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

P_TYPES: tuple[str, ...] = (
    "PERTURBATION_AFFECTS_EXPRESSION",
    "REGULATES",
    "PERTURB_UPREGULATES",
    "PERTURB_DOWNREGULATES",
    "CHEMICALINCREASESEXPRESSION",
    "CHEMICALDECREASESEXPRESSION",
)

P1_DEFAULT_PROVIDERS: tuple[str, ...] = (
    "Replogle2022_K562_GWPS",
    "Replogle2022_K562_Essential",
    "Perturb-seq",
)

P3_DEFAULT_BLOCK_DATASETS: tuple[str, ...] = (
    "v13_McFaline2024__A172",
    "v13_McFaline2024__T98G",
    "v13_McFaline2024__U87MG",
)

CHAIN_DEFAULT_BLOCK_DS: dict[str, tuple[str, ...]] = {
    "A549": (
        "GSE345058_A549KO",
        "v13_Jiang2025__A549_IFNB",
        "v13_Jiang2025__A549_IFNG",
        "v13_Jiang2025__A549_INS",
        "v13_Jiang2025__A549_TGFB1",
        "v13_Jiang2025__A549_TNFA",
        "v13_GSE337804__A549",
    ),
    "H1": (
        "GSE295214_H1",
        "v13_VCC2025__H1",
    ),
    "HCT116": ("Orion2025_HCT116",),
    "HepG2": ("Nadig2025_HepG2",),
    "Jurkat": ("Nadig2025_Jurkat",),
    "K562": (
        "Replogle2022_K562_Essential",
        "Replogle2022_K562_GWPS",
        "VIPerturb2026_K562",
        "v13_Jiang2025__K562_IFNG",
        "v13_Jiang2025__K562_TGFB1",
        "v13_Jiang2025__K562_TNFA",
        "v13_Jiang2025__K562_IFNB",
        "v13_Jiang2025__K562_INS",
    ),
}

M3_DEFAULT_RESIDUE_BLOCK: dict[str, tuple[str, ...]] = {
    "site_sources": ("BioLiP2", "MEROPS"),
    "site_types": ("LIGAND_BINDING", "CLEAVAGE_SITE"),
    "node_id_prefixes": ("KGProt:LIGAND_BINDING_", "KGProt:CLEAVAGE_SITE_"),
    "strip_keys": ("biolip_evidence", "merops_evidence"),
}

BENCHMARK_ALIASES: dict[str, str] = {
    "": "",
    "NONE": "",
    "UNMASKED": "",
    "P1": "P1",
    "PERTURBQA": "P1",
    "P2": "P2",
    "P3": "P3",
    "M1": "M1",
    "PROTEINGYM": "M1",
    "M2": "M2",
    "M3": "M3",
    "M3H": "M3H",
    "S1": "S1",
    "TRIPSEQ": "S1",
    "S2": "S2",
    "TFISO1": "S2",
    "S3": "S3",
    "3M-CHAIN": "3M-Chain",
    "3M_CHAIN": "3M-Chain",
    "3MCHAIN": "3M-Chain",
    "CH3": "3M-Chain",
    "CHAIN": "3M-Chain",
}

KNOWN_BENCHMARKS: tuple[str, ...] = (
    "P1",
    "P2",
    "P3",
    "M1",
    "M2",
    "M3",
    "M3H",
    "S1",
    "S2",
    "S3",
    "3M-Chain",
)


@dataclass(frozen=True)
class SQLClause:
    """A parameterized SQL predicate and its positional parameters."""

    sql: str
    params: tuple[Any, ...] = ()

    @property
    def is_noop(self) -> bool:
        return self.sql.strip().upper() == "TRUE" and not self.params


def _placeholder(dialect: str) -> str:
    if dialect == "postgres":
        return "%s"
    if dialect == "duckdb":
        return "?"
    raise ValueError(f"Unsupported SQL dialect: {dialect!r}")


def _in_clause(col: str, values: Sequence[str], dialect: str) -> SQLClause:
    ph = _placeholder(dialect)
    placeholders = ", ".join(ph for _ in values)
    return SQLClause(f"{col} IN ({placeholders})", tuple(values))


def _text_cast(expr: str, dialect: str) -> str:
    if dialect == "postgres":
        return f"COALESCE(CAST({expr} AS TEXT), '')"
    return f"COALESCE(CAST({expr} AS VARCHAR), '')"


def _regex_match_sql(text_expr: str, pattern: str, dialect: str) -> SQLClause:
    ph = _placeholder(dialect)
    if dialect == "postgres":
        return SQLClause(f"{text_expr} ~* {ph}", (pattern,))
    return SQLClause(f"regexp_matches({text_expr}, {ph})", (f"(?i){pattern}",))


def _word_boundary_pattern(token: str) -> str:
    escaped = re.escape(token)
    return rf"(^|[^A-Za-z0-9]){escaped}($|[^A-Za-z0-9])"


def normalize_benchmark_name(benchmark: str | None) -> str:
    raw = (benchmark or "").strip()
    if not raw:
        return ""
    key = raw.upper()
    if key in BENCHMARK_ALIASES:
        return BENCHMARK_ALIASES[key]
    raise ValueError(
        f"Unknown benchmark {benchmark!r}. Expected one of: {', '.join(KNOWN_BENCHMARKS)}."
    )


def _canonical_cell_short(cell: str) -> str:
    s = str(cell).strip()
    if ":" in s:
        s = s.split(":", 1)[1]
    return s


def _canonical_cell_id(cell: str) -> str:
    short = _canonical_cell_short(cell)
    return f"CellLine:{short}" if short else ""


def _default_mask_paths() -> list[Path]:
    paths: list[Path] = []
    env_path = os.environ.get("BIOKN_MASKS_PATH", "").strip()
    if env_path:
        paths.append(Path(env_path))
    repo_root = Path(__file__).resolve().parents[2]
    paths.append(repo_root / "benchmarks" / "benchmark_masks.json")
    data_dir = os.environ.get("BIOKN_DATA_DIR", "").strip()
    if data_dir:
        paths.append(Path(data_dir) / "benchmark_masks.json")
    return paths


def load_masks_json(masks_path: str | Path | None = None) -> dict[str, Any]:
    """Load ``benchmarks/benchmark_masks.json`` if available, else return ``{}``."""
    candidates: list[Path] = []
    if masks_path is not None:
        p = Path(masks_path)
        if not p.exists():
            raise FileNotFoundError(f"Benchmark masks file not found: {p}")
        candidates.append(p)
    else:
        candidates.extend(_default_mask_paths())

    for path in candidates:
        if path.is_file():
            with path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, Mapping):
                return dict(data)
    return {}


def _extract_benchmark_entry(
    masks_data: Mapping[str, Any], benchmark: str
) -> Mapping[str, Any]:
    """Retrieve the entry for ``benchmark`` under flexible JSON layouts."""
    containers: list[Mapping[str, Any]] = [masks_data]
    for sub_key in ("benchmarks", "masks", "exams"):
        sub = masks_data.get(sub_key)
        if isinstance(sub, Mapping):
            containers.append(sub)
    for container in containers:
        if benchmark in container and isinstance(container[benchmark], Mapping):
            return container[benchmark]
        for k, v in container.items():
            if isinstance(v, Mapping) and k.upper() == benchmark.upper():
                return v
    return {}


def _extract_str_list(entry: Mapping[str, Any], *keys: str) -> list[str]:
    for key in keys:
        val = entry.get(key)
        if isinstance(val, (list, tuple)):
            return [str(x) for x in val if x is not None]
    return []


@dataclass(frozen=True)
class BenchmarkMask:
    """Transparent leakage mask specification for a single benchmark evaluation."""

    benchmark: str = ""
    cell_line: str = ""
    blocked_edge_sources: tuple[str, ...] = ()
    blocked_edge_providers: tuple[str, ...] = ()
    blocked_edge_props_substrings: tuple[str, ...] = ()
    blocked_edge_props_regex_tokens: tuple[str, ...] = ()
    edge_block_scoped_to_sources: bool = False
    blocked_node_id_prefixes: tuple[str, ...] = ()
    strip_node_keys: tuple[str, ...] = ()
    blocked_perturb_datasets: tuple[str, ...] = ()
    blocked_perturb_cell_genes: dict[str, frozenset[str]] = field(default_factory=dict)
    blocked_psi_cells: tuple[str, ...] = ()
    residue_site_sources: tuple[str, ...] = ()
    residue_site_types: tuple[str, ...] = ()
    p_types: tuple[str, ...] = P_TYPES

    @classmethod
    def none(cls) -> "BenchmarkMask":
        return cls()

    @classmethod
    def for_benchmark(
        cls,
        benchmark: str | None,
        *,
        cell_line: str | None = None,
        masks_path: str | Path | None = None,
        masks_data: Mapping[str, Any] | None = None,
    ) -> "BenchmarkMask":
        """Build a ``BenchmarkMask`` from ``benchmark_masks.json`` + canonical specs."""
        bench = normalize_benchmark_name(benchmark)
        if not bench:
            return cls.none()

        raw_data = dict(masks_data) if masks_data is not None else load_masks_json(masks_path)
        entry = _extract_benchmark_entry(raw_data, bench)
        lm = (
            entry.get("leakage_mask")
            if isinstance(entry.get("leakage_mask"), Mapping)
            else entry
        )

        if bench == "P1":
            edges_cfg = lm.get("edges", {}) if isinstance(lm.get("edges"), Mapping) else {}
            pert_cfg = (
                lm.get("perturbation_profiles_exclude")
                or lm.get("perturb_profiles")
                or {}
            )
            if not isinstance(pert_cfg, Mapping):
                pert_cfg = {}
            test_genes = (
                _extract_str_list(
                    lm,
                    "blocked_hgnc_ids",
                    "blocked_source_ids",
                    "test_genes",
                    "test_hgnc_ids",
                    "src",
                )
                or _extract_str_list(edges_cfg, "source_ids", "src", "test_genes")
                or _extract_str_list(pert_cfg, "perturbed_gene_ids", "gene_ids", "test_genes")
            )
            providers = (
                _extract_str_list(
                    lm,
                    "blocked_edge_provided_by_for_test_hgnc",
                    "blocked_providers",
                    "provided_by",
                )
                or _extract_str_list(edges_cfg, "provided_by", "providers")
                or list(P1_DEFAULT_PROVIDERS)
            )
            cell = str(
                lm.get("cell_line")
                or edges_cfg.get("cell_line")
                or pert_cfg.get("cell_line")
                or "K562"
            )
            cell_short = _canonical_cell_short(cell)
            cell_genes = (
                {cell_short.upper(): frozenset(test_genes)} if test_genes else {}
            )
            return cls(
                benchmark="P1",
                cell_line=cell_short,
                blocked_edge_sources=tuple(test_genes),
                blocked_edge_providers=tuple(providers),
                blocked_edge_props_substrings=(cell_short,),
                edge_block_scoped_to_sources=True,
                blocked_perturb_datasets=tuple(
                    _extract_str_list(lm, "blocked_perturb_datasets", "perturb_block")
                    or _extract_str_list(pert_cfg, "dataset_ids", "datasets")
                ),
                blocked_perturb_cell_genes=cell_genes,
            )

        if bench == "P2":
            edges_cfg = lm.get("edges", {}) if isinstance(lm.get("edges"), Mapping) else {}
            pert_cfg = (
                lm.get("perturbation_profiles_exclude")
                or lm.get("perturb_profiles")
                or {}
            )
            if not isinstance(pert_cfg, Mapping):
                pert_cfg = {}
            datasets = (
                _extract_str_list(lm, "blocked_perturb_datasets", "perturb_block", "datasets")
                or _extract_str_list(pert_cfg, "dataset_ids", "datasets")
                or ["Orion2025_HCT116"]
            )
            providers = (
                _extract_str_list(lm, "blocked_providers", "provided_by")
                or _extract_str_list(edges_cfg, "provided_by", "providers")
                or list(datasets)
            )
            substrings = (
                _extract_str_list(lm, "props_substrings", "cell_substrings")
                or _extract_str_list(edges_cfg, "props_substrings", "cell_substrings")
                or ["HCT116"]
            )
            return cls(
                benchmark="P2",
                cell_line="HCT116",
                blocked_edge_providers=tuple(providers),
                blocked_edge_props_substrings=tuple(substrings),
                edge_block_scoped_to_sources=False,
                blocked_perturb_datasets=tuple(datasets),
            )

        if bench == "P3":
            edges_cfg = lm.get("edges", {}) if isinstance(lm.get("edges"), Mapping) else {}
            pert_cfg = (
                lm.get("perturbation_profiles_exclude")
                or lm.get("perturb_profiles")
                or {}
            )
            if not isinstance(pert_cfg, Mapping):
                pert_cfg = {}
            datasets = (
                _extract_str_list(lm, "blocked_perturb_datasets", "perturb_block", "datasets")
                or _extract_str_list(pert_cfg, "dataset_ids", "datasets")
                or list(P3_DEFAULT_BLOCK_DATASETS)
            )
            providers = (
                _extract_str_list(lm, "blocked_providers", "provided_by")
                or _extract_str_list(edges_cfg, "provided_by", "providers")
                or list(datasets)
            )
            substrings = (
                _extract_str_list(
                    lm,
                    "blocked_edge_props_substrings",
                    "props_substrings",
                    "cell_substrings",
                )
                or _extract_str_list(edges_cfg, "props_substrings", "cell_substrings")
                or ["v13_McFaline2024__"]
            )
            return cls(
                benchmark="P3",
                blocked_edge_providers=tuple(providers),
                blocked_edge_props_substrings=tuple(substrings),
                edge_block_scoped_to_sources=False,
                blocked_perturb_datasets=tuple(datasets),
            )

        if bench in ("M1", "M2", "M3H", "S1", "S2"):
            return cls(benchmark=bench)

        if bench == "M3":
            res_cfg = lm.get("residues", {}) if isinstance(lm.get("residues"), Mapping) else {}
            return cls(
                benchmark="M3",
                blocked_node_id_prefixes=tuple(
                    _extract_str_list(lm, "blocked_node_id_prefixes", "node_block")
                    or list(M3_DEFAULT_RESIDUE_BLOCK["node_id_prefixes"])
                ),
                strip_node_keys=tuple(
                    _extract_str_list(lm, "strip_node_keys")
                    or list(M3_DEFAULT_RESIDUE_BLOCK["strip_keys"])
                ),
                residue_site_sources=tuple(
                    _extract_str_list(res_cfg, "site_sources")
                    or list(M3_DEFAULT_RESIDUE_BLOCK["site_sources"])
                ),
                residue_site_types=tuple(
                    _extract_str_list(res_cfg, "site_types")
                    or list(M3_DEFAULT_RESIDUE_BLOCK["site_types"])
                ),
            )

        if bench == "S3":
            psi_cfg = (
                lm.get("exon_psi_exclude")
                or lm.get("exon_psi")
                or {}
            )
            if not isinstance(psi_cfg, Mapping):
                psi_cfg = {}
            cells = (
                _extract_str_list(lm, "blocked_psi_cells", "psi_block", "blocked_cells")
                or _extract_str_list(psi_cfg, "target_ids", "blocked_cells", "cell_lines")
                or ["CellLine:Jurkat"]
            )
            return cls(
                benchmark="S3",
                cell_line="Jurkat",
                blocked_psi_cells=tuple(_canonical_cell_id(c) for c in cells),
            )

        if bench == "3M-Chain":
            if not cell_line or not str(cell_line).strip():
                raise ValueError("Benchmark '3M-Chain' requires a target cell_line.")
            cell_short = _canonical_cell_short(cell_line)
            block_map: dict[str, tuple[str, ...]] = dict(CHAIN_DEFAULT_BLOCK_DS)
            for map_key in (
                "block_ds_by_cell",
                "block_ds",
                "by_cell_line",
                "cell_datasets",
                "datasets_by_cell",
            ):
                sub = lm.get(map_key)
                if isinstance(sub, Mapping):
                    for ck, cv in sub.items():
                        if isinstance(cv, (list, tuple)):
                            block_map[_canonical_cell_short(ck)] = tuple(str(x) for x in cv)
                        elif isinstance(cv, Mapping):
                            ds_list = _extract_str_list(
                                cv, "datasets", "dataset_ids", "perturb_datasets", "block_ds"
                            )
                            if ds_list:
                                block_map[_canonical_cell_short(ck)] = tuple(ds_list)

            matched_cell = next(
                (k for k in block_map if k.upper() == cell_short.upper()),
                cell_short,
            )
            datasets = list(block_map.get(matched_cell, ()))
            providers = list(datasets)
            extra_k562 = _extract_str_list(lm, "k562_extra_edge_provided_by") or ["Perturb-seq"]
            if matched_cell.upper() == "K562":
                for ep in extra_k562:
                    if ep not in providers:
                        providers.append(ep)

            regex_tokens = [matched_cell] + [d for d in datasets if d != matched_cell]
            return cls(
                benchmark="3M-Chain",
                cell_line=matched_cell,
                blocked_edge_providers=tuple(providers),
                blocked_edge_props_regex_tokens=tuple(regex_tokens),
                edge_block_scoped_to_sources=False,
                blocked_perturb_datasets=tuple(datasets),
                blocked_psi_cells=(_canonical_cell_id(matched_cell),),
            )

        raise ValueError(f"Unsupported benchmark: {bench!r}")

    # ------------------------------------------------------------------
    # Parameterized SQL ``WHERE NOT (...)`` generators
    # ------------------------------------------------------------------
    def edge_exclusion_clause(
        self,
        dialect: str = "duckdb",
        *,
        alias: str = "e",
        src_col: str = "source_id",
        type_col: str = "type",
        provided_by_col: str = "provided_by",
        props_col: str = "props",
    ) -> SQLClause | None:
        """Return parameterized condition ``C`` identifying leaked edges.

        Callers filter leaked edges via ``WHERE NOT (C)`` (or use
        :meth:`edge_where_not`). Returns ``None`` when this benchmark has no
        edge leakage mask.
        """
        pfx = f"{alias}." if alias else ""
        src_ref = f"{pfx}{src_col}"
        type_ref = f"{pfx}{type_col}"
        prov_ref = f"COALESCE({pfx}{provided_by_col}, '')"
        props_text = _text_cast(f"{pfx}{props_col}", dialect)
        ph = _placeholder(dialect)

        if self.edge_block_scoped_to_sources:
            if not self.blocked_edge_sources:
                return None
            src_in = _in_clause(src_ref, self.blocked_edge_sources, dialect)
            inner_parts: list[str] = []
            inner_params: list[Any] = []
            if self.blocked_edge_providers:
                prov_in = _in_clause(prov_ref, self.blocked_edge_providers, dialect)
                inner_parts.append(prov_in.sql)
                inner_params.extend(prov_in.params)
            if self.blocked_edge_props_substrings:
                pt_in = _in_clause(type_ref, self.p_types, dialect)
                like_parts = [
                    f"UPPER({props_text}) LIKE {ph}"
                    for _ in self.blocked_edge_props_substrings
                ]
                inner_parts.append(f"({pt_in.sql} AND ({' OR '.join(like_parts)}))")
                inner_params.extend(pt_in.params)
                inner_params.extend(f"%{s.upper()}%" for s in self.blocked_edge_props_substrings)
            if not inner_parts:
                return src_in
            sql = f"({src_in.sql} AND ({' OR '.join(inner_parts)}))"
            return SQLClause(sql, src_in.params + tuple(inner_params))

        or_parts: list[str] = []
        params: list[Any] = []

        if self.blocked_edge_providers:
            prov_in = _in_clause(prov_ref, self.blocked_edge_providers, dialect)
            or_parts.append(prov_in.sql)
            params.extend(prov_in.params)

        if self.blocked_edge_props_substrings:
            pt_in = _in_clause(type_ref, self.p_types, dialect)
            like_parts = [
                f"UPPER({props_text}) LIKE {ph}"
                for _ in self.blocked_edge_props_substrings
            ]
            or_parts.append(f"({pt_in.sql} AND ({' OR '.join(like_parts)}))")
            params.extend(pt_in.params)
            params.extend(f"%{s.upper()}%" for s in self.blocked_edge_props_substrings)

        if self.blocked_edge_props_regex_tokens:
            pt_in = _in_clause(type_ref, self.p_types, dialect)
            rx_parts: list[str] = []
            rx_params: list[Any] = []
            for tok in self.blocked_edge_props_regex_tokens:
                cl = _regex_match_sql(props_text, _word_boundary_pattern(tok), dialect)
                rx_parts.append(cl.sql)
                rx_params.extend(cl.params)
            or_parts.append(f"({pt_in.sql} AND ({' OR '.join(rx_parts)}))")
            params.extend(pt_in.params)
            params.extend(rx_params)

        if not or_parts:
            return None
        return SQLClause(f"({' OR '.join(or_parts)})", tuple(params))

    def edge_where_not(
        self,
        dialect: str = "duckdb",
        *,
        alias: str = "e",
        src_col: str = "source_id",
        type_col: str = "type",
        provided_by_col: str = "provided_by",
        props_col: str = "props",
    ) -> SQLClause:
        """Return ``NOT (<exclusion>)`` clause ready to splice into ``WHERE``."""
        excl = self.edge_exclusion_clause(
            dialect,
            alias=alias,
            src_col=src_col,
            type_col=type_col,
            provided_by_col=provided_by_col,
            props_col=props_col,
        )
        if excl is None:
            return SQLClause("TRUE", ())
        return SQLClause(f"NOT ({excl.sql})", excl.params)

    def node_where_not(
        self,
        dialect: str = "duckdb",
        *,
        alias: str = "n",
        id_col: str = "id",
    ) -> SQLClause:
        """Return parameterized ``NOT (...)`` predicate for masked nodes."""
        if not self.blocked_node_id_prefixes:
            return SQLClause("TRUE", ())
        pfx = f"{alias}." if alias else ""
        ph = _placeholder(dialect)
        parts = [f"{pfx}{id_col} LIKE {ph}" for _ in self.blocked_node_id_prefixes]
        params = tuple(f"{p}%" for p in self.blocked_node_id_prefixes)
        return SQLClause(f"NOT ({' OR '.join(parts)})", params)

    def perturb_where_not(
        self,
        dialect: str = "duckdb",
        *,
        screen_alias: str = "s",
        profile_alias: str = "p",
        dataset_col: str = "dataset_id",
        cell_col: str = "cell_line_id",
        gene_col: str = "perturbed_gene_id",
    ) -> SQLClause:
        """Return parameterized ``NOT (...)`` predicate for perturbation screens/profiles."""
        spfx = f"{screen_alias}." if screen_alias else ""
        ppfx = f"{profile_alias}." if profile_alias else ""
        ph = _placeholder(dialect)

        or_parts: list[str] = []
        params: list[Any] = []

        if self.blocked_perturb_datasets:
            ds_in = _in_clause(f"{spfx}{dataset_col}", self.blocked_perturb_datasets, dialect)
            or_parts.append(ds_in.sql)
            params.extend(ds_in.params)

        for cell_upper, gene_ids in sorted(self.blocked_perturb_cell_genes.items()):
            if not gene_ids:
                continue
            gene_in = _in_clause(f"{ppfx}{gene_col}", sorted(gene_ids), dialect)
            cell_cond = (
                f"(UPPER(REPLACE(COALESCE({spfx}{cell_col}, ''), 'CellLine:', '')) = {ph} "
                f"OR UPPER(COALESCE({spfx}{dataset_col}, '')) LIKE {ph})"
            )
            or_parts.append(f"({cell_cond} AND {gene_in.sql})")
            params.append(cell_upper)
            params.append(f"%{cell_upper}%")
            params.extend(gene_in.params)

        if not or_parts:
            return SQLClause("TRUE", ())
        return SQLClause(f"NOT ({' OR '.join(or_parts)})", tuple(params))

    def psi_where_not(
        self,
        dialect: str = "duckdb",
        *,
        alias: str = "ep",
        cell_col: str = "cell_line",
    ) -> SQLClause:
        """Return parameterized ``NOT (...)`` predicate for masked ENCODE PSI cell lines."""
        if not self.blocked_psi_cells:
            return SQLClause("TRUE", ())
        pfx = f"{alias}." if alias else ""
        expanded: list[str] = []
        for c in self.blocked_psi_cells:
            short = _canonical_cell_short(c)
            for form in (short.upper(), f"CELLLINE:{short.upper()}"):
                if form not in expanded:
                    expanded.append(form)
        in_cl = _in_clause(f"UPPER(COALESCE({pfx}{cell_col}, ''))", expanded, dialect)
        return SQLClause(f"NOT ({in_cl.sql})", in_cl.params)

    def is_cell_blocked_for_psi(self, cell: str) -> bool:
        if not self.blocked_psi_cells:
            return False
        short = _canonical_cell_short(cell).upper()
        return any(_canonical_cell_short(c).upper() == short for c in self.blocked_psi_cells)

    def is_site_blocked(self, source: str | None, feature_type: str | None) -> bool:
        if source and source in self.residue_site_sources:
            return True
        if feature_type and feature_type in self.residue_site_types:
            return True
        return False

    def is_perturb_profile_blocked(
        self, dataset_id: str, cell_line: str, perturbed_gene_id: str
    ) -> bool:
        if dataset_id in self.blocked_perturb_datasets:
            return True
        cell_u = _canonical_cell_short(cell_line).upper()
        ds_u = dataset_id.upper()
        for blk_cell, genes in self.blocked_perturb_cell_genes.items():
            if (cell_u == blk_cell or blk_cell in ds_u) and perturbed_gene_id in genes:
                return True
        return False
