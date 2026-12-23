"""Deterministic ablation and counterfactual switches for 3M-BioKN.

Implements all canonical ablation and counterfactual profiles evaluated in the
3M-BioKN study:
- ``full``
- 3M dimension ablations: ``noP``, ``noM_M1``, ``noM_M23``, ``noS``
- Component ablations: ``noStruct``, ``noHom``, ``noAnno``, ``noPSI``, ``singleK562``
- Perturbation-representation ladder: ``noEff``, ``noEffR``, ``noNull``, ``noCell``,
  ``triple``, ``tripleR``, ``fullR``
- Counterfactual / size controls: ``randDel`` (and ``randP``/``randS``), ``swap``,
  ``shuffle``

All stochastic transforms use deterministic ``hashlib.blake2b`` (64-bit) key
derivation paired with ``numpy.random.PCG64`` (or ``splitmix64`` for cyclic
shifts) so results are 100% reproducible across runs and platforms.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from .masks import P_TYPES, SQLClause

DEFAULT_SEED: int = 20261126
DEFAULT_RAND_F_PPM: int = 12650  # 1.2650% (P2 matched random edge deletion fraction)
RANDP_F_PPM: int = 23571  # 2.3571%
RANDS_F_PPM: int = 455965  # 45.5965%

P_DIRECT_TYPES: tuple[str, ...] = (
    "PERTURBATION_AFFECTS_EXPRESSION",
    "PERTURB_UPREGULATES",
    "PERTURB_DOWNREGULATES",
    "CHEMICALINCREASESEXPRESSION",
    "CHEMICALDECREASESEXPRESSION",
)
P_REGULATES_PROVIDERS: tuple[str, ...] = ("vcceff1", "Perturb-seq", "Hetionet")

S_LAYERS: tuple[str, ...] = (
    "Exon",
    "Intron",
    "CodingSequence",
    "FivePrimeUTR",
    "ThreePrimeUTR",
    "UORF",
    "IRES",
    "StartCodon",
    "StopCodon",
    "SpliceSite",
    "BranchSite",
    "PolyASiteCluster",
    "biolink:TranscriptionStartSite",
    "biolink:TranscriptionTerminationSite",
    "biolink:RegulatoryRegion",
    "biolink:TranscriptionFactorBindingSite",
    "RegulatoryRegion",
    "TranscriptionStartSite",
    "TranscriptionTerminationSite",
    "TranscriptionFactorBindingSite",
    "RnaEditingSite",
    "RnaModificationSite",
    "ProteinSite",
    "ProteinRegion",
    "ProteinFeature",
    "PosttranslationalModification",
)
S_TRANSCRIPT_LAYERS: tuple[str, ...] = ("Transcript",)

NOM_LAYERS: tuple[str, ...] = (
    "GeneFamily",
    "ProteinFamily",
    "MacromolecularStructure",
)
NOM_EDGES: tuple[str, ...] = (
    "ORTHOLOGOUS_TO",
    "PARALOGOUS_TO",
    "HOMOLOGOUS_TO",
)
NOM_KEYS: tuple[str, ...] = (
    "full_name",
    "protein_families",
    "secondary_structure",
    "alphafold_id",
    "structure_file",
    "sequence",
    "sequence_file",
    "sequence_md5",
    "sequence_sha256",
    "sequence_length",
    "description",
    "gene_family",
    "alias_name",
    "prev_name",
)

M23_LAYERS: tuple[str, ...] = ("ProteinRegion", "ProteinSite")
M23_KEYS: tuple[str, ...] = ("ptm_features", "ptm_feature_count", "by_source")

STRUCT_LAYERS: tuple[str, ...] = ("MacromolecularStructure",)
STRUCT_KEYS: tuple[str, ...] = ("secondary_structure", "alphafold_id", "structure_file")

HOM_LAYERS: tuple[str, ...] = ("GeneFamily", "ProteinFamily")
HOM_EDGES: tuple[str, ...] = NOM_EDGES

ANNO_LAYERS: tuple[str, ...] = (
    "ProteinRegion",
    "ProteinSite",
    "ProteinFeature",
    "PosttranslationalModification",
)
ANNO_KEYS: tuple[str, ...] = ("ptm_features", "ptm_feature_count", "by_source")

EFF_PROP_KEYS: frozenset[str] = frozenset(
    {
        "log2fc",
        "log2_fc",
        "lfc",
        "log2_fold_change",
        "padj",
        "p_adj",
        "adj_p",
        "pval",
        "p_value",
        "pvalue",
        "effect_size",
        "z_score",
        "z",
        "se",
        "se_est",
        "tas",
        "n_sig",
        "kd_depth",
    }
)
CELL_PROP_KEYS: frozenset[str] = frozenset(
    {
        "cell_line",
        "cell_line_id",
        "cell",
        "cell_iname",
        "dataset",
        "dataset_id",
        "screen_id",
        "context",
        "context_id",
        "n_cells_pert",
        "n_cells_ctrl",
        "n_cells_perturbed",
        "n_cells_control",
    }
)

K562_ALLOWED_PROVIDERS: tuple[str, ...] = (
    "Replogle2022_K562_GWPS",
    "Replogle2022_K562_Essential",
    "VIPerturb2026_K562",
)

CANONICAL_ABLATIONS: tuple[str, ...] = (
    "full",
    "noP",
    "noM_M1",
    "noM_M23",
    "noS",
    "noStruct",
    "noHom",
    "noAnno",
    "noPSI",
    "singleK562",
    "noEff",
    "noEffR",
    "noNull",
    "noCell",
    "triple",
    "tripleR",
    "fullR",
    "randDel",
    "swap",
    "shuffle",
)


# ----------------------------------------------------------------------
# Deterministic blake2b + PCG64 + splitmix64 primitives
# ----------------------------------------------------------------------
def blake2b_u64(*parts: Any) -> int:
    """Derive a deterministic unsigned 64-bit integer from ``parts`` via BLAKE2b."""
    payload = "|".join(str(x) for x in parts).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")


def splitmix64(x: int) -> int:
    """Single SplitMix64 mixing step on an unsigned 64-bit integer."""
    x = (int(x) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return z ^ (z >> 31)


def pcg64_rng(*parts: Any) -> np.random.Generator:
    """Construct a deterministic NumPy ``PCG64`` generator seeded from BLAKE2b."""
    return np.random.Generator(np.random.PCG64(blake2b_u64(*parts)))


def rand_uniform(n: int, *parts: Any) -> np.ndarray:
    """Draw ``n`` uniform ``[0, 1)`` floats deterministically using ``blake2b + PCG64``."""
    return pcg64_rng(*parts).random(n)


def rand_record_mask(
    axis_len: int,
    dataset_id: str,
    gene_id: str,
    *,
    f_ppm: int = DEFAULT_RAND_F_PPM,
    seed: int = DEFAULT_SEED,
) -> np.ndarray:
    """Return a boolean deletion mask of length ``axis_len`` for a perturbation profile."""
    f = float(f_ppm) / 1_000_000.0
    return rand_uniform(int(axis_len), seed, "randrec", str(dataset_id), str(gene_id)) < f


def rand_sig_kept(
    sig_id: str,
    *,
    f_ppm: int = DEFAULT_RAND_F_PPM,
    seed: int = DEFAULT_SEED,
) -> bool:
    """Return ``True`` if a LINCS compound signature survives random deletion."""
    f = float(f_ppm) / 1_000_000.0
    return bool(rand_uniform(1, seed, "randsig", str(sig_id))[0] >= f)


def rand_pick_indices(
    indices: Sequence[int],
    k: int,
    key_parts: Sequence[Any],
    *,
    seed: int = DEFAULT_SEED,
) -> list[int]:
    """Deterministically sample up to ``k`` sorted indices using ``blake2b + PCG64``."""
    arr = np.sort(np.asarray(list(indices), dtype=np.int64))
    if len(arr) <= k:
        return [int(j) for j in arr]
    rng = pcg64_rng(seed, "topR", *key_parts)
    chosen = rng.choice(arr, size=k, replace=False)
    return [int(j) for j in chosen]


def md5_hex_threshold(f_ppm: int) -> str:
    """32-hex-char MD5 threshold corresponding to deletion fraction ``f_ppm / 1e6``."""
    clamped = max(0, min(int(f_ppm), 1_000_000))
    if clamped >= 1_000_000:
        return "g"  # lexicographically greater than any valid lowercase hex string
    cutoff = (clamped * (1 << 128)) // 1_000_000
    return f"{cutoff:032x}"


def rand_edge_deleted(
    source_id: str,
    target_id: str,
    rel_type: str,
    provided_by: str | None,
    *,
    f_ppm: int = DEFAULT_RAND_F_PPM,
    seed: int = DEFAULT_SEED,
) -> bool:
    """Python-equivalent check matching the SQL ``md5(...) < threshold`` edge rule."""
    salt = f"rand_{seed}"
    payload = "|".join([salt, source_id, target_id, rel_type, provided_by or ""]).encode("utf-8")
    digest = hashlib.md5(payload).hexdigest()
    return digest < md5_hex_threshold(f_ppm)


def compute_swap_mapping(
    candidates: Sequence[str],
    symbols: Sequence[str] | None = None,
    *,
    qi: int = 0,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compute a deterministic non-zero cyclic swap over candidate perturbations.

    Querying candidate ``c_i`` returns evidence originally belonging to
    ``c_{(i + shift) % n}`` under the header of ``c_i``.
    """
    ids = [str(c) for c in candidates]
    n = len(ids)
    if n < 2:
        raise ValueError("swap counterfactual requires at least 2 candidates.")
    syms = [str(s) for s in symbols] if symbols is not None else list(ids)
    if len(syms) != n:
        raise ValueError("candidates and symbols must have equal length.")
    shift = 1 + splitmix64(blake2b_u64(seed, "p2swap", int(qi))) % (n - 1)
    recv_from = {ids[i]: ids[(i + shift) % n] for i in range(n)}
    relabel_id = {ids[(i + shift) % n]: ids[i] for i in range(n)}
    relabel_sym = {syms[(i + shift) % n]: syms[i] for i in range(n)}
    id_to_sym = dict(zip(ids, syms))
    return {
        "qi": int(qi),
        "shift": int(shift),
        "cands": ids,
        "cand_sym": syms,
        "recv_from": recv_from,
        "relabel_id": relabel_id,
        "relabel_sym": relabel_sym,
        "id_to_sym": id_to_sym,
    }


def residue_rotation(
    accession: str,
    length: int,
    *,
    seed: int = DEFAULT_SEED,
) -> int:
    """Deterministic cyclic residue rotation ``k in [1, length - 1]`` for ``shuffle``."""
    n = int(length)
    if n <= 1:
        return 0
    return int(1 + splitmix64(blake2b_u64(seed, "resshuffle", str(accession))) % (n - 1))


# ----------------------------------------------------------------------
# SQL helper builders shared across DuckDB and PostgreSQL
# ----------------------------------------------------------------------
def _placeholder(dialect: str) -> str:
    if dialect == "postgres":
        return "%s"
    if dialect == "duckdb":
        return "?"
    raise ValueError(f"Unsupported SQL dialect: {dialect!r}")


def _in_clause(col: str, values: Sequence[str], dialect: str) -> SQLClause:
    ph = _placeholder(dialect)
    return SQLClause(f"{col} IN ({', '.join(ph for _ in values)})", tuple(values))


def _p_edge_predicate(
    dialect: str,
    *,
    alias: str = "e",
    type_col: str = "type",
    provided_by_col: str = "provided_by",
) -> SQLClause:
    pfx = f"{alias}." if alias else ""
    t_ref = f"UPPER({pfx}{type_col})"
    p_ref = f"COALESCE({pfx}{provided_by_col}, '')"
    direct = _in_clause(t_ref, P_DIRECT_TYPES, dialect)
    provs = _in_clause(p_ref, P_REGULATES_PROVIDERS, dialect)
    ph = _placeholder(dialect)
    sql = f"({direct.sql} OR ({t_ref} = {ph} AND {provs.sql}))"
    return SQLClause(sql, direct.params + ("REGULATES",) + provs.params)


def is_perturbation_edge(rel_type: str, provided_by: str | None) -> bool:
    rt = (rel_type or "").upper()
    if rt in P_DIRECT_TYPES:
        return True
    return rt == "REGULATES" and (provided_by or "") in P_REGULATES_PROVIDERS


# ----------------------------------------------------------------------
# AblationProfile
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class AblationProfile:
    """Declarative specification of an ablation or counterfactual arm."""

    name: str = "full"
    hide_node_layers: tuple[str, ...] = ()
    hide_enst_rna: bool = False
    drop_edge_types: tuple[str, ...] = ()
    drop_p_edges: bool = False
    single_k562_only: bool = False
    drop_pdb_edges: bool = False
    drop_hom_id_edges: bool = False
    strip_node_keys: tuple[str, ...] = ()
    strip_p_edge_keys: frozenset[str] = frozenset()

    perturb_available: bool = True
    perturb_mode: str = "full"  # full | fullR | singleK562 | noEff | noEffR | noNull | noCell | triple | tripleR

    residues_available: bool = True
    residue_strip_struct: bool = False
    residue_strip_hom: bool = False
    residue_strip_anno: bool = False
    residue_explicit_none: bool = False
    residue_shuffle: bool = False

    transcripts_available: bool = True
    exons_available: bool = True
    psi_removed: bool = False

    rand_del: bool = False
    rand_f_ppm: int = DEFAULT_RAND_F_PPM
    seed: int = DEFAULT_SEED

    swap_mapping: dict[str, Any] | None = field(default=None)

    def node_where_clause(
        self,
        dialect: str = "duckdb",
        *,
        alias: str = "n",
        category_col: str = "category",
        id_col: str = "id",
    ) -> SQLClause:
        pfx = f"{alias}." if alias else ""
        parts: list[str] = []
        params: list[Any] = []
        if self.hide_node_layers:
            in_cl = _in_clause(f"{pfx}{category_col}", self.hide_node_layers, dialect)
            parts.append(f"NOT ({in_cl.sql})")
            params.extend(in_cl.params)
        if self.hide_enst_rna:
            ph = _placeholder(dialect)
            parts.append(f"NOT ({pfx}{category_col} = {ph} AND {pfx}{id_col} LIKE {ph})")
            params.extend(("RNA", "ENSEMBL:ENST%"))
        if not parts:
            return SQLClause("TRUE", ())
        return SQLClause(" AND ".join(parts), tuple(params))

    def edge_where_clause(
        self,
        dialect: str = "duckdb",
        *,
        alias: str = "e",
        src_col: str = "source_id",
        tgt_col: str = "target_id",
        type_col: str = "type",
        provided_by_col: str = "provided_by",
        props_col: str = "props",
    ) -> SQLClause:
        pfx = f"{alias}." if alias else ""
        ph = _placeholder(dialect)
        parts: list[str] = []
        params: list[Any] = []

        if self.drop_edge_types:
            in_cl = _in_clause(f"UPPER({pfx}{type_col})", self.drop_edge_types, dialect)
            parts.append(f"NOT ({in_cl.sql})")
            params.extend(in_cl.params)

        if self.drop_p_edges:
            p_cl = _p_edge_predicate(
                dialect, alias=alias, type_col=type_col, provided_by_col=provided_by_col
            )
            parts.append(f"NOT ({p_cl.sql})")
            params.extend(p_cl.params)

        if self.single_k562_only:
            p_cl = _p_edge_predicate(
                dialect, alias=alias, type_col=type_col, provided_by_col=provided_by_col
            )
            k562_prov = _in_clause(
                f"COALESCE({pfx}{provided_by_col}, '')", K562_ALLOWED_PROVIDERS, dialect
            )
            props_txt = (
                f"COALESCE(CAST({pfx}{props_col} AS TEXT), '')"
                if dialect == "postgres"
                else f"COALESCE(CAST({pfx}{props_col} AS VARCHAR), '')"
            )
            parts.append(
                f"(NOT ({p_cl.sql}) OR {k562_prov.sql} OR UPPER({props_txt}) LIKE {ph})"
            )
            params.extend(p_cl.params)
            params.extend(k562_prov.params)
            params.append("%K562%")

        if self.drop_pdb_edges:
            parts.append(f"NOT ({pfx}{src_col} LIKE {ph} OR {pfx}{tgt_col} LIKE {ph})")
            params.extend(("PDB:%", "PDB:%"))

        if self.drop_hom_id_edges:
            parts.append(
                f"NOT ({pfx}{src_col} LIKE {ph} OR {pfx}{tgt_col} LIKE {ph} "
                f"OR {pfx}{src_col} LIKE {ph} OR {pfx}{tgt_col} LIKE {ph})"
            )
            params.extend(("hgnc.genegroup:%", "hgnc.genegroup:%", "SIGNOR-PF%", "SIGNOR-PF%"))

        if self.rand_del:
            salt = f"rand_{self.seed}"
            thresh = md5_hex_threshold(self.rand_f_ppm)
            parts.append(
                f"NOT (md5(concat_ws('|', {ph}, {pfx}{src_col}, {pfx}{tgt_col}, "
                f"{pfx}{type_col}, COALESCE({pfx}{provided_by_col}, ''))) < {ph})"
            )
            params.extend((salt, thresh))

        if not parts:
            return SQLClause("TRUE", ())
        return SQLClause(" AND ".join(parts), tuple(params))

    def edge_src_expr(
        self,
        dialect: str = "duckdb",
        *,
        alias: str = "e",
        src_col: str = "source_id",
        type_col: str = "type",
        provided_by_col: str = "provided_by",
    ) -> SQLClause:
        """Return SQL expression for edge ``source_id`` (applies ``swap`` on P edges)."""
        pfx = f"{alias}." if alias else ""
        src_ref = f"{pfx}{src_col}"
        if not self.swap_mapping or not self.swap_mapping.get("relabel_id"):
            return SQLClause(src_ref, ())

        relabel: Mapping[str, str] = self.swap_mapping["relabel_id"]
        ph = _placeholder(dialect)
        p_cl = _p_edge_predicate(
            dialect, alias=alias, type_col=type_col, provided_by_col=provided_by_col
        )
        when_clauses: list[str] = []
        case_params: list[Any] = []
        for old_id, new_id in sorted(relabel.items()):
            when_clauses.append(f"WHEN {ph} THEN {ph}")
            case_params.extend((old_id, new_id))
        expr = (
            f"CASE WHEN {p_cl.sql} THEN "
            f"CASE {src_ref} {' '.join(when_clauses)} ELSE {src_ref} END "
            f"ELSE {src_ref} END"
        )
        return SQLClause(expr, p_cl.params + tuple(case_params))

    def filter_node_props(
        self,
        props: Mapping[str, Any] | None,
        *,
        extra_strip_keys: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Strip internal ``_``-prefixed keys and ablation/mask node keys."""
        if not props:
            return {}
        blocked = set(self.strip_node_keys) | set(extra_strip_keys)
        return {
            k: v
            for k, v in props.items()
            if not str(k).startswith("_") and k not in blocked
        }

    def filter_edge_props(
        self,
        rel_type: str,
        provided_by: str | None,
        props: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        """Strip internal ``_``-prefixed keys and perturbation ablation keys."""
        if not props:
            return {}
        strip_p = bool(self.strip_p_edge_keys) and is_perturbation_edge(rel_type, provided_by)
        out: dict[str, Any] = {}
        for k, v in props.items():
            ks = str(k)
            if ks.startswith("_"):
                continue
            if strip_p and ks.lower() in self.strip_p_edge_keys:
                continue
            out[k] = v
        return out


def _normalize_arm_name(arm: str | None, benchmark: str = "") -> str:
    raw = (arm or "full").strip()
    low = raw.lower()
    if not low or low in ("full", "biokg", "biokn", "3m-biokn", "3m_biokn", "default"):
        return "full"

    for prefix in ("3m_biokn_", "3m-biokn_", "biokn_", "biokg_", "bioabl_"):
        if low.startswith(prefix):
            low = low[len(prefix):]
            break

    if low == "nom":
        bench = (benchmark or "").strip().upper()
        if bench in ("M2", "M3", "M3H", "3M-CHAIN", "CH3"):
            return "noM_M23"
        return "noM_M1"

    mapping = {
        "full": "full",
        "nop": "noP",
        "nom_m1": "noM_M1",
        "nom_m23": "noM_M23",
        "nos": "noS",
        "nostruct": "noStruct",
        "nohom": "noHom",
        "noanno": "noAnno",
        "nopsi": "noPSI",
        "singlek562": "singleK562",
        "noeff": "noEff",
        "noeffr": "noEffR",
        "nonull": "noNull",
        "nocell": "noCell",
        "triple": "triple",
        "tripler": "tripleR",
        "fullr": "fullR",
        "randdel": "randDel",
        "rand": "randDel",
        "randp": "randP",
        "rands": "randS",
        "swap": "swap",
        "shuffle": "shuffle",
    }
    if low in mapping:
        return mapping[low]
    raise ValueError(
        f"Unknown ablation/arm {arm!r}. Supported: {', '.join(CANONICAL_ABLATIONS)}."
    )


def resolve_ablation(
    arm: str | None = "full",
    *,
    benchmark: str = "",
    qi: int | None = None,
    swap_candidates: Sequence[str] | None = None,
    swap_symbols: Sequence[str] | None = None,
    swap_mapping: Mapping[str, Any] | None = None,
    seed: int = DEFAULT_SEED,
    f_ppm: int | None = None,
) -> AblationProfile:
    """Resolve an arm name and optional parameters into an :class:`AblationProfile`."""
    raw_low = (arm or "full").strip().lower()
    canon = _normalize_arm_name(arm, benchmark=benchmark)
    bench_u = (benchmark or "").strip().upper()
    explicit_none = raw_low.startswith("bioabl_") or bench_u == "M3H"

    if canon == "full":
        return AblationProfile(name="full", seed=seed)

    if canon == "noP":
        return AblationProfile(
            name="noP",
            drop_p_edges=True,
            perturb_available=False,
            seed=seed,
        )

    if canon == "noM_M1":
        return AblationProfile(
            name="noM_M1",
            hide_node_layers=NOM_LAYERS,
            drop_edge_types=NOM_EDGES,
            strip_node_keys=NOM_KEYS,
            residues_available=False,
            seed=seed,
        )

    if canon == "noM_M23":
        return AblationProfile(
            name="noM_M23",
            hide_node_layers=NOM_LAYERS + M23_LAYERS,
            drop_edge_types=NOM_EDGES,
            strip_node_keys=NOM_KEYS + M23_KEYS,
            residues_available=False,
            seed=seed,
        )

    if canon == "noS":
        return AblationProfile(
            name="noS",
            hide_node_layers=S_LAYERS + S_TRANSCRIPT_LAYERS,
            hide_enst_rna=True,
            residue_strip_anno=True,
            transcripts_available=False,
            exons_available=False,
            seed=seed,
        )

    if canon == "noStruct":
        return AblationProfile(
            name="noStruct",
            hide_node_layers=STRUCT_LAYERS,
            strip_node_keys=STRUCT_KEYS,
            drop_pdb_edges=True,
            residue_strip_struct=True,
            residue_explicit_none=explicit_none,
            seed=seed,
        )

    if canon == "noHom":
        return AblationProfile(
            name="noHom",
            hide_node_layers=HOM_LAYERS,
            drop_edge_types=HOM_EDGES,
            drop_hom_id_edges=True,
            residue_strip_hom=True,
            residue_explicit_none=explicit_none,
            seed=seed,
        )

    if canon == "noAnno":
        return AblationProfile(
            name="noAnno",
            hide_node_layers=ANNO_LAYERS,
            strip_node_keys=ANNO_KEYS,
            residue_strip_anno=True,
            seed=seed,
        )

    if canon == "noPSI":
        return AblationProfile(
            name="noPSI",
            psi_removed=True,
            seed=seed,
        )

    if canon == "singleK562":
        return AblationProfile(
            name="singleK562",
            single_k562_only=True,
            perturb_mode="singleK562",
            seed=seed,
        )

    if canon in ("noEff", "noEffR"):
        return AblationProfile(
            name=canon,
            strip_p_edge_keys=EFF_PROP_KEYS,
            perturb_mode=canon,
            seed=seed,
        )

    if canon == "noNull":
        return AblationProfile(
            name="noNull",
            perturb_mode="noNull",
            seed=seed,
        )

    if canon == "noCell":
        return AblationProfile(
            name="noCell",
            strip_p_edge_keys=CELL_PROP_KEYS,
            perturb_mode="noCell",
            seed=seed,
        )

    if canon in ("triple", "tripleR"):
        return AblationProfile(
            name=canon,
            strip_p_edge_keys=EFF_PROP_KEYS | CELL_PROP_KEYS,
            perturb_mode=canon,
            seed=seed,
        )

    if canon == "fullR":
        return AblationProfile(
            name="fullR",
            perturb_mode="fullR",
            seed=seed,
        )

    if canon in ("randDel", "randP", "randS"):
        default_rate = (
            RANDP_F_PPM
            if canon == "randP"
            else RANDS_F_PPM
            if canon == "randS"
            else DEFAULT_RAND_F_PPM
        )
        return AblationProfile(
            name=canon,
            rand_del=True,
            rand_f_ppm=default_rate if f_ppm is None else int(f_ppm),
            seed=seed,
        )

    if canon == "swap":
        sw: dict[str, Any] | None = dict(swap_mapping) if swap_mapping is not None else None
        if sw is None and swap_candidates is not None:
            sw = compute_swap_mapping(
                swap_candidates, swap_symbols, qi=0 if qi is None else int(qi), seed=seed
            )
        return AblationProfile(
            name="swap",
            swap_mapping=sw,
            seed=seed,
        )

    if canon == "shuffle":
        return AblationProfile(
            name="shuffle",
            residue_shuffle=True,
            seed=seed,
        )

    raise ValueError(f"Unhandled ablation profile: {canon!r}")
