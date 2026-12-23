"""Eq. (4c) chain: strict CompatibilityGate and log-space probability propagation."""

from __future__ import annotations

import math
from typing import Sequence

from biokn.reasoning.types import ChainHop, ChainResult, CompatibilityReport
from biokn.schema.posterior import RelationState
from biokn.schema.regimes import RegimeKind


def _contexts_compatible(h1: ChainHop, h2: ChainHop) -> bool:
    c1 = h1.context_id
    c2 = h2.context_id
    if c1 == c2 or c1 == "global" or c2 == "global":
        return True
    if c1 in h2.context_ancestors or c2 in h1.context_ancestors:
        return True
    return False


def check_chain_compatibility(hops: Sequence[ChainHop]) -> CompatibilityReport:
    """Validate all hop-to-hop transitions against the four Eq. (4c) compatibility gates:
    1. Endpoint ID and concept alignment.
    2. Biological context compatibility (forbids conflicting cell lines e.g. K562 -> RPE1).
    3. Regime compatibility (rejects obs -> int; allows int -> obs iff regime_invariant=True).
    4. Output-to-input unit and value-domain alignment.
    """
    if not hops:
        return CompatibilityReport(
            compatible=False,
            reasons=["chain must contain at least one hop"],
        )

    reasons: list[str] = []
    for idx in range(len(hops) - 1):
        h1 = hops[idx]
        h2 = hops[idx + 1]

        # 1. Endpoint and concept alignment
        if h1.tgt_id != h2.src_id:
            reasons.append(
                f"hop {idx}->{idx + 1} endpoint mismatch: {h1.tgt_id} != {h2.src_id}"
            )
        if (
            h1.tgt_concept is not None
            and h2.src_concept is not None
            and h1.tgt_concept != h2.src_concept
        ):
            reasons.append(
                f"hop {idx}->{idx + 1} concept mismatch: {h1.tgt_concept} != {h2.src_concept}"
            )

        # 2. Context compatibility
        if not _contexts_compatible(h1, h2):
            reasons.append(
                f"hop {idx}->{idx + 1} context mismatch: {h1.context_id} vs {h2.context_id}"
            )

        # 3. Regime compatibility
        is_obs_1 = h1.regime_kind == RegimeKind.OBS
        is_obs_2 = h2.regime_kind == RegimeKind.OBS
        if is_obs_1 and not is_obs_2:
            reasons.append(
                f"hop {idx}->{idx + 1} invalid regime transition: obs -> {h2.regime_kind.value}"
            )
        elif (not is_obs_1) and is_obs_2 and not h2.regime_invariant:
            reasons.append(
                f"hop {idx}->{idx + 1} invalid regime transition: "
                f"{h1.regime_kind.value} -> obs without regime_invariant=True"
            )

        # 4. Unit and domain alignment
        if (
            h1.output_unit is not None
            and h2.input_unit is not None
            and h1.output_unit != h2.input_unit
        ):
            reasons.append(
                f"hop {idx}->{idx + 1} unit mismatch: {h1.output_unit} != {h2.input_unit}"
            )
        if (
            h1.output_domain is not None
            and h2.input_domain is not None
            and h1.output_domain != h2.input_domain
        ):
            reasons.append(
                f"hop {idx}->{idx + 1} domain mismatch: {h1.output_domain} != {h2.input_domain}"
            )

    return CompatibilityReport(compatible=len(reasons) == 0, reasons=reasons)


def chain_estimate(hops: Sequence[ChainHop]) -> ChainResult:
    """Compute Eq. (4c) chain probability q_hat = exp(sum log q(psi_k)) with strict gating
    and absorbing/propagating states."""
    report = check_chain_compatibility(hops)
    if not report.compatible:
        return ChainResult(
            compatible=False,
            reasons=report.reasons,
            q_hat=None,
            log_q=None,
            state=RelationState.OUTSIDE_DOMAIN,
            n_hops=len(hops),
        )

    has_dnh = False
    has_ood = False
    has_unk = False
    has_unest = False
    has_zero = False
    log_terms: list[float] = []

    for hop in hops:
        if hop.state == RelationState.DOES_NOT_HOLD:
            has_dnh = True
        elif hop.state == RelationState.OUTSIDE_DOMAIN:
            has_ood = True
        elif hop.state == RelationState.UNKNOWN:
            has_unk = True
        elif hop.state == RelationState.NOT_YET_ESTIMATED or hop.q is None:
            has_unest = True
        elif hop.q == 0.0 or hop.state == RelationState.HOLDS_NO_EFFECT:
            has_zero = True
        else:
            log_terms.append(math.log(hop.q))

    if has_dnh:
        return ChainResult(
            compatible=True,
            q_hat=0.0,
            log_q=None,
            state=RelationState.DOES_NOT_HOLD,
            n_hops=len(hops),
        )
    if has_ood:
        return ChainResult(
            compatible=True,
            q_hat=None,
            log_q=None,
            state=RelationState.OUTSIDE_DOMAIN,
            n_hops=len(hops),
        )
    if has_unk:
        return ChainResult(
            compatible=True,
            q_hat=None,
            log_q=None,
            state=RelationState.UNKNOWN,
            n_hops=len(hops),
        )
    if has_unest:
        return ChainResult(
            compatible=True,
            q_hat=None,
            log_q=None,
            state=RelationState.NOT_YET_ESTIMATED,
            n_hops=len(hops),
        )
    if has_zero:
        return ChainResult(
            compatible=True,
            q_hat=0.0,
            log_q=None,
            state=RelationState.HOLDS_NO_EFFECT,
            n_hops=len(hops),
        )

    log_q = math.fsum(log_terms)
    return ChainResult(
        compatible=True,
        q_hat=math.exp(log_q),
        log_q=log_q,
        state=RelationState.HOLDS,
        n_hops=len(hops),
    )
