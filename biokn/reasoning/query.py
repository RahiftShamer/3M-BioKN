"""Formal symbolic query psi = (e_i, e_j, l, c, sigma, B) and structured answer."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from biokn.schema.posterior import AcceptanceSet, RelationState


class SymbolicQuery(BaseModel):
    """Context- and regime-conditioned query psi = (e_i, e_j, l, c, sigma, B)."""

    src_id: str
    tgt_id: str
    rel_type: str
    context_id: str = "global"
    regime_id: str = "obs"
    acceptance_set: AcceptanceSet = Field(default_factory=AcceptanceSet)

    def as_triple(self) -> tuple[str, str, str]:
        """Project symbolic query to a conventional triple query (e_i, l, e_j)."""
        return (self.src_id, self.rel_type, self.tgt_id)


class QueryAnswer(BaseModel):
    """Structured reasoning answer returning (q_hat, state) alongside provenance."""

    query: SymbolicQuery
    q_hat: float | None = Field(default=None, ge=0.0, le=1.0)
    state: RelationState
    p_r: float | None = Field(default=None, ge=0.0, le=1.0)
    q_plus_summary: dict[str, Any] = Field(default_factory=dict)
    method: Literal["direct", "combine", "borrow", "chain"] = "direct"
    diagnostics: dict[str, Any] = Field(default_factory=dict)
