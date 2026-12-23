"""Indexed relation family F = (f_r)_{r in I}, signatures, and applicability domains Z_r."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class SemanticKind(str, Enum):
    """Declared relation semantic type (distinct from evidence regime)."""

    STRUCTURAL = "structural"
    DESCRIPTIVE = "descriptive"
    PREDICTIVE = "predictive"
    INTERVENTIONAL = "interventional"


class DomainSpec(BaseModel):
    """Declared applicability domain Z_r subset of X_i x X_j x K_r x Gamma_r."""

    allowed_contexts: list[str] | None = None
    allowed_regimes: list[str] | None = None
    src_constraints: dict[str, Any] = Field(default_factory=dict)
    tgt_constraints: dict[str, Any] = Field(default_factory=dict)

    def contains(self, z: "RelationInput | dict[str, Any] | None") -> bool:
        """Check whether query input z lies inside Z_r."""
        if z is None:
            return True
        if isinstance(z, dict):
            if z.get("in_domain") is False:
                return False
            ctx = z.get("context_id")
            reg = z.get("regime_id")
            src_attrs = z.get("src_attrs", {})
            tgt_attrs = z.get("tgt_attrs", {})
        else:
            if not z.in_domain:
                return False
            ctx = z.context_id
            reg = z.regime_id
            src_attrs = z.src_attrs
            tgt_attrs = z.tgt_attrs

        if self.allowed_contexts is not None and ctx is not None:
            if ctx not in self.allowed_contexts:
                return False
        if self.allowed_regimes is not None and reg is not None:
            if reg not in self.allowed_regimes:
                return False
        for key, expected in self.src_constraints.items():
            if key in src_attrs and src_attrs[key] != expected:
                return False
        for key, expected in self.tgt_constraints.items():
            if key in tgt_attrs and tgt_attrs[key] != expected:
                return False
        return True


class RelationInput(BaseModel):
    """Typed function input z = (x_i, x_j, c, sigma)."""

    src_attrs: dict[str, Any] = Field(default_factory=dict)
    tgt_attrs: dict[str, Any] = Field(default_factory=dict)
    context_id: str | None = None
    regime_id: str | None = None
    in_domain: bool = True
    extra: dict[str, Any] = Field(default_factory=dict)


class RelationType(BaseModel):
    """Relation vocabulary entry l in L declaring signature, threshold delta_l, and priors."""

    rel_type: str
    src_concept: str | None = None
    tgt_concept: str | None = None
    semantic_kind: SemanticKind = SemanticKind.DESCRIPTIVE
    is_symmetric: bool = False
    output_type: str = "boolean"
    output_unit: str | None = None
    delta_threshold: float | None = Field(default=None, ge=0.0)
    default_prior_pi: float = Field(default=0.1, gt=0.0, lt=1.0)
    default_prior_w: float = Field(default=0.25, gt=0.0)
    domain_spec: DomainSpec = Field(default_factory=DomainSpec)
    h_definition: str = ""


class RelationInstance(BaseModel):
    """Indexed relation r = (i, j, k) in I allowing context-dependent coexistence."""

    relation_id: str
    src_id: str
    tgt_id: str
    rel_type: str
    context_id: str = "global"
    regime_id: str = "obs"
    derived_rel_type: str | None = None
    is_predicted: bool = False
    is_cross_scale: bool = False
    source_license: str | None = None
    domain_spec: DomainSpec = Field(default_factory=DomainSpec)
    props: dict[str, Any] = Field(default_factory=dict)
