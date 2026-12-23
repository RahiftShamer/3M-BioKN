"""Eq. (4b) borrow: direct-match dominance, biological-distance / unsupervised
correlation kernels, missing-neighbor exclusion, and prior-shrunk normalization."""

from __future__ import annotations

import math
from typing import Sequence

from biokn.reasoning.types import BorrowResult, DirectEvidence, NeighborEvidence
from biokn.schema.posterior import RelationState


def borrow_estimate(
    *,
    direct: DirectEvidence | None = None,
    neighbors: Sequence[NeighborEvidence] = (),
    prior_pi: float = 0.1,
    lambda0: float = 1.0,
    tau_len: float = 1.0,
    d_max: float | None = None,
    gamma: float = 1.0,
    include_unestimated: bool = False,
) -> BorrowResult:
    """Borrow evidence from biologically related queries psi' under Eq. (4b).

    Axioms enforced:
    1. Direct-match dominance: if direct observation is valid, return direct.q with w = 1.
    2. Missing-neighbor exclusion: UNKNOWN, OUTSIDE_DOMAIN, and (by default)
       NOT_YET_ESTIMATED neighbors are ignored (never treated as q = 0).
    3. Prior-shrunk normalization: w_i = w_tilde_i / (lambda0 + sum w_tilde),
       guaranteeing w_i >= 0, sum w_i < 1, and smooth reversion to prior_pi as d -> inf.
    """
    if not (0.0 < prior_pi < 1.0):
        raise ValueError(f"prior_pi must lie in (0, 1), got {prior_pi}")
    if lambda0 <= 0.0:
        raise ValueError(f"lambda0 must be strictly positive, got {lambda0}")
    if tau_len <= 0.0:
        raise ValueError(f"tau_len must be strictly positive, got {tau_len}")
    if gamma <= 0.0:
        raise ValueError(f"gamma must be strictly positive, got {gamma}")

    excluded_states = {RelationState.UNKNOWN, RelationState.OUTSIDE_DOMAIN}
    if not include_unestimated:
        excluded_states.add(RelationState.NOT_YET_ESTIMATED)

    # Axiom 1: Direct-match dominance.
    if (
        direct is not None
        and direct.q is not None
        and direct.state not in excluded_states
    ):
        return BorrowResult(
            q_hat=direct.q,
            state=direct.state,
            direct_used=True,
            weights={"direct": 1.0},
            prior_weight=0.0,
            n_valid_neighbors=0,
            n_excluded_neighbors=0,
        )

    valid_items: list[tuple[str, float, float]] = []
    n_excluded = 0

    for nb in neighbors:
        if nb.state in excluded_states or nb.q is None:
            n_excluded += 1
            continue
        if nb.distance is not None:
            if d_max is not None and nb.distance > d_max:
                w_tilde = 0.0
            else:
                w_tilde = nb.axis_alpha * math.exp(-nb.distance / tau_len)
        elif nb.correlation is not None:
            w_tilde = nb.axis_alpha * (max(0.0, nb.correlation) ** gamma)
        else:
            raise ValueError(
                f"Neighbor '{nb.neighbor_id}' must supply either distance or correlation"
            )
        valid_items.append((nb.neighbor_id, nb.q, w_tilde))

    raw_sum = math.fsum(w for _, _, w in valid_items)
    denom = lambda0 + raw_sum
    prior_weight = lambda0 / denom

    weights: dict[str, float] = {}
    q_terms = [prior_weight * prior_pi]
    for nid, n_q, w_tilde in valid_items:
        w_norm = w_tilde / denom
        weights[nid] = w_norm
        q_terms.append(w_norm * n_q)

    q_hat = min(1.0, max(0.0, math.fsum(q_terms)))
    out_state = RelationState.UNKNOWN if not valid_items else RelationState.HOLDS

    return BorrowResult(
        q_hat=q_hat,
        state=out_state,
        direct_used=False,
        weights=weights,
        prior_weight=prior_weight,
        n_valid_neighbors=len(valid_items),
        n_excluded_neighbors=n_excluded,
    )
