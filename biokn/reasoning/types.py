"""Typed input and output models for Eq. (4) reasoning operators (combine, borrow, chain)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from biokn.schema.posterior import RelationState
from biokn.schema.regimes import RegimeKind


class StudyEvidence(BaseModel):
    """Single study record feeding Eq. (4a) combine_studies.

    Supports either continuous effect-size evidence (beta, se) or binary
    report evidence (observed in {0, 1}, alpha = TPR, beta_fp = FPR).
    """

    study_id: str
    experiment_id: str | None = None
    shared_control_group: str = "none"
    kind: Literal["continuous", "binary"] = "continuous"
    state: RelationState = RelationState.HOLDS
    is_artifact: bool = False

    # Continuous effect-size fields
    beta: float | None = None
    se: float | None = None
    tau_sq: float = Field(default=0.0, ge=0.0)

    # Binary evidence report fields
    observed: int | None = None
    alpha: float | None = None
    beta_fp: float | None = None

    @model_validator(mode="after")
    def _validate_study(self) -> "StudyEvidence":
        if self.experiment_id is None:
            self.experiment_id = self.study_id
        if self.state in {
            RelationState.UNKNOWN,
            RelationState.OUTSIDE_DOMAIN,
            RelationState.NOT_YET_ESTIMATED,
        } or self.is_artifact:
            return self

        if self.kind == "continuous":
            if self.beta is None or self.se is None:
                raise ValueError("Continuous study evidence requires beta and se")
            if self.se <= 0.0:
                raise ValueError(f"Continuous study se must be > 0, got {self.se}")
        elif self.kind == "binary":
            if self.observed not in (0, 1):
                raise ValueError(f"Binary study observed must be 0 or 1, got {self.observed}")
            if self.alpha is None or self.beta_fp is None:
                raise ValueError("Binary study evidence requires alpha and beta_fp")
            if not (0.0 < self.alpha < 1.0) or not (0.0 < self.beta_fp < 1.0):
                raise ValueError(
                    f"Binary reliability parameters must lie in (0, 1): "
                    f"alpha={self.alpha}, beta_fp={self.beta_fp}"
                )
        return self

    def dedup_key(self) -> tuple[str, str, str]:
        return (self.study_id, self.experiment_id or self.study_id, self.shared_control_group)


class CombineResult(BaseModel):
    """Two-layer posterior output of Eq. (4a) combine_studies."""

    p_r: float = Field(ge=0.0, le=1.0)
    log_bf: float
    bf: float = Field(ge=0.0)
    mu_post: float
    var_post: float = Field(gt=0.0)
    q_hat: float = Field(ge=0.0, le=1.0)
    state: RelationState
    n_independent_studies: int = Field(ge=0)
    n_deduplicated: int = Field(ge=0)
    n_excluded: int = Field(ge=0)
    p_r_lower: float | None = Field(default=None, ge=0.0, le=1.0)
    p_r_upper: float | None = Field(default=None, ge=0.0, le=1.0)
    prior_pi: float
    prior_w: float


class DirectEvidence(BaseModel):
    """Direct observation at the target query psi."""

    q: float | None = Field(default=None, ge=0.0, le=1.0)
    state: RelationState = RelationState.HOLDS


class NeighborEvidence(BaseModel):
    """Related query psi' candidate for Eq. (4b) biological-distance borrowing."""

    neighbor_id: str
    q: float | None = Field(default=None, ge=0.0, le=1.0)
    state: RelationState = RelationState.HOLDS
    distance: float | None = Field(default=None, ge=0.0)
    correlation: float | None = Field(default=None, ge=-1.0, le=1.0)
    axis_alpha: float = Field(default=1.0, ge=0.0)
    axis: Literal["context", "scale", "view", "entity"] = "context"


class BorrowResult(BaseModel):
    """Output of Eq. (4b) borrow_estimate."""

    q_hat: float = Field(ge=0.0, le=1.0)
    state: RelationState
    direct_used: bool
    weights: dict[str, float] = Field(default_factory=dict)
    prior_weight: float = Field(ge=0.0, le=1.0)
    n_valid_neighbors: int = Field(ge=0)
    n_excluded_neighbors: int = Field(ge=0)


class ChainHop(BaseModel):
    """One directed hop psi_k in an Eq. (4c) reasoning chain."""

    src_id: str
    tgt_id: str
    rel_type: str
    context_id: str = "global"
    regime_kind: RegimeKind = RegimeKind.OBS
    q: float | None = Field(default=None, ge=0.0, le=1.0)
    state: RelationState = RelationState.HOLDS
    src_concept: str | None = None
    tgt_concept: str | None = None
    context_ancestors: list[str] = Field(default_factory=list)
    regime_invariant: bool = False
    input_unit: str | None = None
    output_unit: str | None = None
    input_domain: str | None = None
    output_domain: str | None = None


class CompatibilityReport(BaseModel):
    """Diagnostic output of the Eq. (4c) CompatibilityGate."""

    compatible: bool
    reasons: list[str] = Field(default_factory=list)


class ChainResult(BaseModel):
    """Output of Eq. (4c) chain_estimate."""

    compatible: bool
    reasons: list[str] = Field(default_factory=list)
    q_hat: float | None = Field(default=None, ge=0.0, le=1.0)
    log_q: float | None = None
    state: RelationState
    n_hops: int = Field(ge=0)
