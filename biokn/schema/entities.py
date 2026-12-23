"""Entities (E), concepts (C), inverted aliases, and batch-closure audit models."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, model_validator


class Concept(BaseModel):
    """A concept c in C with its biological scale level s(c) and attribute schema."""

    concept_id: str
    name: str
    scale_level_id: str
    is_molecular_domain: bool = False
    attr_schema: dict[str, Any] = Field(default_factory=dict)


class Entity(BaseModel):
    """An individual entity e in E typed by tau(e) = category in C."""

    id: str
    category: str
    name: str | None = None
    symbol_v: str | None = None
    biotype_v: str | None = None
    in_taxon_v: str | None = None
    xref: list[str] = Field(default_factory=list)
    provided_by: str | None = None
    source_license: str | None = None
    props: dict[str, Any] = Field(default_factory=dict)


class NodeAlias(BaseModel):
    """Materialized inverted alias entry linking an external identifier/name to an entity."""

    alias: str
    node_id: str
    category: str
    rank: int = Field(default=0, ge=0)


class IngestionBatch(BaseModel):
    """Audited ingestion batch enforcing loaded_count + quarantined_count == source_total."""

    batch_id: str
    stage: str
    source_name: str
    source_license: str
    source_total: int = Field(ge=0)
    loaded_count: int = Field(ge=0)
    quarantined_count: int = Field(ge=0)
    verified_by: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_closure(self) -> "IngestionBatch":
        if self.loaded_count + self.quarantined_count != self.source_total:
            raise ValueError(
                f"Batch closure violated: loaded_count ({self.loaded_count}) + "
                f"quarantined_count ({self.quarantined_count}) != source_total ({self.source_total})"
            )
        return self


class QuarantineRecord(BaseModel):
    """Quarantined source record held back during alignment/construction."""

    batch_id: str
    source_id: str | None = None
    source_relation: str | None = None
    target_id: str | None = None
    assertion_kind: str
    reason: str
    routing: str = "hold_for_review"
    raw_payload: dict[str, Any] | None = None
