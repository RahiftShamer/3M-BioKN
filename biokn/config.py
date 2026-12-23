"""Environment-driven configuration and canonical source policy constants for 3M-BioKN."""

from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, Field

# Fixed pre-registered predicted source tokens matched unconditionally on edge
# provenance (Paper Section 3.2 & Supplementary Section C; never modified by scores).
PRED_SOURCE_TOKENS: tuple[str, ...] = (
    "ornament",
    "rnact",
    "infores:abc",
    "epimap",
    "encode-re2g",
)

# Full predicted-source policy including conditional ComplexPortal predictions
# (knowledge_level='prediction') and inferred non-landmark LINCS L1000 genes.
PRED_SOURCES: frozenset[str] = frozenset(PRED_SOURCE_TOKENS) | frozenset(
    {
        "complexportal[prediction]",
        "lincs_inferred",
    }
)

# Optional extended predicted source list including homology / miRNA predictions.
PRED_SOURCES_EXTENDED: frozenset[str] = PRED_SOURCES | frozenset(
    {
        "ensembl-compara",
        "hgnc-hcop",
        "mercer",
        "mirdb",
    }
)

# Perturbation relation edge types subject to context-specific leakage masking.
PERTURBATION_EDGE_TYPES: tuple[str, ...] = (
    "PERTURBATION_AFFECTS_EXPRESSION",
    "REGULATES",
    "PERTURB_UPREGULATES",
    "PERTURB_DOWNREGULATES",
    "CHEMICALINCREASESEXPRESSION",
    "CHEMICALDECREASESEXPRESSION",
)

# Upstream sources hard-excluded from public redistributions due to licensing or
# transitive aggregation of non-redistributable databases.
HARD_EXCLUDED_SOURCES: frozenset[str] = frozenset(
    {
        "drugbank",
        "infores:drugbank",
        "ctd",
        "infores:ctd",
        "stitch",
        "infores:stitch",
        "pharmgkb",
        "infores:pharmgkb",
        "hmdb",
        "infores:hmdb",
        "who_atc",
        "elm",
        "covalentindb",
        "hetionet",
        "infores:hetionet",
        "primekg",
        "infores:primekg",
        "alzkb",
        "hena",
        "omnipath",
        "infores:rdkit",
        "rediportal",
        "humap3",
    }
)

DEFAULT_PG_DSN: str = "postgresql://biokn:biokn_local_dev@localhost:5432/biokn"


class BioKNConfig(BaseModel):
    """Runtime configuration populated exclusively from environment variables."""

    pg_dsn: str = Field(
        default_factory=lambda: os.environ.get("BIOKN_PG_DSN", DEFAULT_PG_DSN)
    )
    pg_schema: str = Field(
        default_factory=lambda: os.environ.get("BIOKN_PG_SCHEMA", "biokn")
    )
    data_dir: str = Field(
        default_factory=lambda: os.environ.get("BIOKN_DATA_DIR", "")
    )
    backend: Literal["postgres", "duckdb"] = Field(
        default_factory=lambda: (
            "postgres"
            if os.environ.get("BIOKN_BACKEND", "duckdb").lower() == "postgres"
            else "duckdb"
        )
    )
    max_tool_calls: int = Field(
        default_factory=lambda: int(os.environ.get("BIOKN_MAX_TOOL_CALLS", "60")),
        ge=1,
    )
    max_chars: int = Field(
        default_factory=lambda: int(os.environ.get("BIOKN_MAX_CHARS", "20000")),
        ge=256,
    )
    artifact_log2fc_cap: float = Field(
        default_factory=lambda: float(os.environ.get("BIOKN_ARTIFACT_LOG2FC_CAP", "8.0")),
        gt=0.0,
    )
    predicted_sources: frozenset[str] = Field(default=PRED_SOURCES)

    model_config = {"arbitrary_types_allowed": True}


def get_config() -> BioKNConfig:
    """Build a fresh BioKNConfig snapshot from the current process environment."""
    return BioKNConfig()
