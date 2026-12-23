"""Two-layer relation posteriors Q_r = (1 - p_r) delta_dagger + p_r Q_r^+ (Eq. 2)
and Eq. (3) five-state classification."""

from __future__ import annotations

import math
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator
from scipy.special import ndtr

from biokn.schema.relations import DomainSpec, RelationInput


class RelationState(str, Enum):
    """Eq. (3) five distinguished non-active/status states plus HOLDS for active holding relations."""

    HOLDS = "holds"
    DOES_NOT_HOLD = "does_not_hold"
    HOLDS_NO_EFFECT = "holds_no_effect"
    OUTSIDE_DOMAIN = "outside_domain"
    NOT_YET_ESTIMATED = "not_yet_estimated"
    UNKNOWN = "unknown"


EQ3_FIVE_STATES: frozenset[RelationState] = frozenset(
    {
        RelationState.DOES_NOT_HOLD,
        RelationState.HOLDS_NO_EFFECT,
        RelationState.OUTSIDE_DOMAIN,
        RelationState.NOT_YET_ESTIMATED,
        RelationState.UNKNOWN,
    }
)


class UnestimatedPolicy(str, Enum):
    """Proposition 3 handling of registered relations with unestimated posteriors."""

    KEEP = "keep"
    DROP = "drop"
    USE_PRIOR = "use_prior"


class AcceptanceSet(BaseModel):
    """Measurable outcome acceptance set B subset of Y_r for q_r(z; B)."""

    kind: Literal["default", "abs_ge", "ge", "le", "interval", "equals", "nonzero"] = "default"
    delta: float = Field(default=0.0, ge=0.0)
    lower: float | None = None
    upper: float | None = None
    value: float | None = None

    def contains_value(self, y: float) -> bool:
        if self.kind == "default":
            if self.delta > 0.0:
                return abs(y) >= self.delta
            return y != 0.0
        if self.kind == "abs_ge":
            return abs(y) >= self.delta
        if self.kind == "ge":
            return y >= self.delta
        if self.kind == "le":
            return y <= self.delta
        if self.kind == "interval":
            if self.lower is None or self.upper is None or self.lower > self.upper:
                return False
            return self.lower <= y <= self.upper
        if self.kind == "equals":
            return self.value is not None and y == self.value
        if self.kind == "nonzero":
            return y != 0.0
        return True

    def prob_under_normal(self, mu: float, var: float) -> float:
        """Compute Pr(Y in B) for Y ~ Normal(mu, var)."""
        if var < 0.0:
            raise ValueError(f"Variance must be non-negative, got {var}")
        kind = self.kind
        if kind == "default":
            if self.delta > 0.0:
                kind = "abs_ge"
            else:
                return 1.0

        if kind == "abs_ge":
            if self.delta <= 0.0:
                return 1.0
            if var == 0.0:
                return 1.0 if abs(mu) >= self.delta else 0.0
            sd = math.sqrt(var)
            p = float(ndtr((-self.delta - mu) / sd) + ndtr((-self.delta + mu) / sd))
            return min(1.0, max(0.0, p))
        if kind == "ge":
            if var == 0.0:
                return 1.0 if mu >= self.delta else 0.0
            return float(ndtr((mu - self.delta) / math.sqrt(var)))
        if kind == "le":
            if var == 0.0:
                return 1.0 if mu <= self.delta else 0.0
            return float(ndtr((self.delta - mu) / math.sqrt(var)))
        if kind == "interval":
            if self.lower is None or self.upper is None or self.lower > self.upper:
                return 0.0
            if var == 0.0:
                return 1.0 if self.lower <= mu <= self.upper else 0.0
            sd = math.sqrt(var)
            p = float(ndtr((self.upper - mu) / sd) - ndtr((self.lower - mu) / sd))
            return min(1.0, max(0.0, p))
        if kind == "equals":
            if var > 0.0:
                return 0.0
            return 1.0 if (self.value is not None and mu == self.value) else 0.0
        if kind == "nonzero":
            if var > 0.0:
                return 1.0
            return 1.0 if mu != 0.0 else 0.0
        return 1.0


class RelationPosterior(BaseModel):
    """Two-layer posterior Q_r = (1 - p_r) delta_dagger + p_r Q_r^+.

    Strictly enforces Definition 3.6.7: unestimated relations MUST have
    p_r is None and q_plus_family == 'unestimated' (never p_r = 1.0).
    """

    relation_id: str
    src_id: str
    tgt_id: str
    rel_type: str
    context_id: str = "global"
    regime_id: str = "obs"
    p_r: float | None = None
    p_r_lower: float | None = Field(default=None, ge=0.0, le=1.0)
    p_r_upper: float | None = Field(default=None, ge=0.0, le=1.0)
    prior_pi: float = Field(default=0.1, gt=0.0, lt=1.0)
    prior_w: float = Field(default=0.25, gt=0.0)
    q_plus_family: str = "unestimated"
    q_plus_params: dict[str, Any] = Field(default_factory=dict)
    domain_spec: DomainSpec = Field(default_factory=DomainSpec)
    state: RelationState = RelationState.NOT_YET_ESTIMATED
    n_independent_studies: int = Field(default=0, ge=0)
    semantic_mode: Literal["default", "frequency", "epistemic"] = "default"
    derived_rel_type: str | None = None

    @model_validator(mode="after")
    def _validate_posterior_invariants(self) -> "RelationPosterior":
        if self.p_r is None:
            if self.q_plus_family != "unestimated":
                raise ValueError(
                    "When p_r is None, q_plus_family must be 'unestimated'"
                )
        else:
            if not (0.0 <= self.p_r <= 1.0):
                raise ValueError(f"p_r must lie in [0, 1], got {self.p_r}")
            if self.q_plus_family == "unestimated":
                raise ValueError(
                    "Unestimated relations must keep p_r=None (never assign numeric p_r)"
                )
        if (
            self.p_r_lower is not None
            and self.p_r_upper is not None
            and self.p_r_lower > self.p_r_upper
        ):
            raise ValueError(
                f"p_r_lower ({self.p_r_lower}) cannot exceed p_r_upper ({self.p_r_upper})"
            )
        return self

    def classify_state(
        self,
        z: RelationInput | dict[str, Any] | None = None,
        acceptance_set: AcceptanceSet | None = None,
    ) -> RelationState:
        """Classify relation evaluation at input z under Eq. (3)."""
        if self.p_r is None or self.q_plus_family == "unestimated":
            return RelationState.NOT_YET_ESTIMATED
        if not self.domain_spec.contains(z) or self.state == RelationState.OUTSIDE_DOMAIN:
            return RelationState.OUTSIDE_DOMAIN
        if self.p_r == 0.0 or self.q_plus_family == "dagger" or self.state == RelationState.DOES_NOT_HOLD:
            return RelationState.DOES_NOT_HOLD
        if self.q_plus_family == "point_zero" or self.state == RelationState.HOLDS_NO_EFFECT:
            return RelationState.HOLDS_NO_EFFECT

        b_set = acceptance_set or AcceptanceSet()

        if self.q_plus_family == "point_mass":
            val = float(self.q_plus_params.get("value", 0.0))
            return RelationState.HOLDS if b_set.contains_value(val) else RelationState.HOLDS_NO_EFFECT

        if self.q_plus_family == "context_map":
            ctx = (
                z.get("context_id")
                if isinstance(z, dict)
                else (z.context_id if z is not None else self.context_id)
            )
            cmap = self.q_plus_params.get("context_validity", {})
            if ctx not in cmap:
                return RelationState.OUTSIDE_DOMAIN
            val = float(cmap[ctx])
            return RelationState.HOLDS if b_set.contains_value(val) else RelationState.HOLDS_NO_EFFECT

        if self.q_plus_family == "normal":
            mu = float(self.q_plus_params.get("mu", 0.0))
            var = float(self.q_plus_params.get("var", 0.0))
            prob = b_set.prob_under_normal(mu, var)
            return RelationState.HOLDS if prob > 0.0 else RelationState.HOLDS_NO_EFFECT

        return RelationState.HOLDS

    def query_prob(
        self,
        z: RelationInput | dict[str, Any] | None = None,
        acceptance_set: AcceptanceSet | None = None,
        unestimated_policy: UnestimatedPolicy | None = None,
    ) -> float | None:
        """Evaluate q_r(z; B) = Q_D(H_r = 1, g_r(theta, z) in B)."""
        if self.p_r is None or self.q_plus_family == "unestimated":
            if unestimated_policy == UnestimatedPolicy.KEEP:
                return 1.0
            if unestimated_policy == UnestimatedPolicy.USE_PRIOR:
                return self.prior_pi
            return None

        if not self.domain_spec.contains(z) or self.state == RelationState.OUTSIDE_DOMAIN:
            return 0.0
        if self.p_r == 0.0 or self.q_plus_family == "dagger" or self.state == RelationState.DOES_NOT_HOLD:
            return 0.0
        if self.q_plus_family == "point_zero" or self.state == RelationState.HOLDS_NO_EFFECT:
            return 0.0

        b_set = acceptance_set or AcceptanceSet()

        if self.q_plus_family == "point_mass":
            val = float(self.q_plus_params.get("value", 0.0))
            return self.p_r if b_set.contains_value(val) else 0.0

        if self.q_plus_family == "context_map":
            ctx = (
                z.get("context_id")
                if isinstance(z, dict)
                else (z.context_id if z is not None else self.context_id)
            )
            cmap = self.q_plus_params.get("context_validity", {})
            if ctx not in cmap:
                return 0.0
            val = float(cmap[ctx])
            return self.p_r if b_set.contains_value(val) else 0.0

        if self.q_plus_family == "normal":
            mu = float(self.q_plus_params.get("mu", 0.0))
            var = float(self.q_plus_params.get("var", 0.0))
            return self.p_r * b_set.prob_under_normal(mu, var)

        return self.p_r

    def expected_value_given_holds(
        self, z: RelationInput | dict[str, Any] | None = None
    ) -> float | None:
        """Return E[g_r(theta, z) | H_r = 1] when defined."""
        if self.p_r is None or self.q_plus_family in {"unestimated", "dagger"}:
            return None
        if self.q_plus_family == "point_zero":
            return 0.0
        if self.q_plus_family == "point_mass":
            return float(self.q_plus_params.get("value", 0.0))
        if self.q_plus_family == "normal":
            return float(self.q_plus_params.get("mu", 0.0))
        if self.q_plus_family == "context_map":
            ctx = (
                z.get("context_id")
                if isinstance(z, dict)
                else (z.context_id if z is not None else self.context_id)
            )
            cmap = self.q_plus_params.get("context_validity", {})
            return float(cmap[ctx]) if ctx in cmap else None
        return None


def classify_relation_state(
    posterior: RelationPosterior | None,
    z: RelationInput | dict[str, Any] | None = None,
    acceptance_set: AcceptanceSet | None = None,
) -> RelationState:
    """Classify an arbitrary query into Eq. (3) states; unrecorded relations yield UNKNOWN."""
    if posterior is None:
        return RelationState.UNKNOWN
    return posterior.classify_state(z=z, acceptance_set=acceptance_set)
