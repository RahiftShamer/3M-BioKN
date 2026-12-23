"""Propositions 1 and 3: Embeddings of conventional/probabilistic/QKG graphs
into 3M-BioKN and threshold projection Pi_t back to a conventional KG."""

from __future__ import annotations

from typing import Any, Callable, Literal

from pydantic import BaseModel, Field

from biokn.schema.attributes import AggLevel, AttributeSummary, SummaryOp
from biokn.schema.entities import Concept, Entity
from biokn.schema.posterior import (
    AcceptanceSet,
    RelationPosterior,
    RelationState,
    UnestimatedPolicy,
)
from biokn.schema.relations import DomainSpec, RelationInput
from biokn.schema.scale import ScalePoset, default_scale_poset
from biokn.schema.views import ViewRegistry


class ConventionalKG(BaseModel):
    """A conventional typed KG G_0 = (E, R, A, C) with constant attributes and binary triples."""

    entities: dict[str, Entity] = Field(default_factory=dict)
    concepts: dict[str, Concept] = Field(default_factory=dict)
    attributes: dict[tuple[str, str], Any] = Field(default_factory=dict)
    triples: frozenset[tuple[str, str, str]] = Field(default_factory=frozenset)


class ProbabilisticTriple(BaseModel):
    """A triple carrying a context-independent validity score or epistemic probability mu."""

    src_id: str
    rel_type: str
    tgt_id: str
    mu: float = Field(ge=0.0, le=1.0)


class ProbabilisticKG(BaseModel):
    """A probabilistic KG with declared semantics ('frequency' vs 'epistemic')."""

    entities: dict[str, Entity] = Field(default_factory=dict)
    concepts: dict[str, Concept] = Field(default_factory=dict)
    attributes: dict[tuple[str, str], Any] = Field(default_factory=dict)
    triples: list[ProbabilisticTriple] = Field(default_factory=list)
    semantic: Literal["frequency", "epistemic"] = "epistemic"


class QKGRelation(BaseModel):
    """A context-dependent QKG triple carrying F_tau(c) over biological contexts."""

    src_id: str
    rel_type: str
    tgt_id: str
    context_validity: dict[str, float] = Field(default_factory=dict)


class QKG(BaseModel):
    """A Quantum/Context-dependent Knowledge Graph (Wang et al. 2026)."""

    entities: dict[str, Entity] = Field(default_factory=dict)
    concepts: dict[str, Concept] = Field(default_factory=dict)
    attributes: dict[tuple[str, str], Any] = Field(default_factory=dict)
    relations: list[QKGRelation] = Field(default_factory=list)


class KnowledgeNetwork(BaseModel):
    """In-memory formal instance of K_D = (E, C, A, F, V, s)."""

    entities: dict[str, Entity] = Field(default_factory=dict)
    concepts: dict[str, Concept] = Field(default_factory=dict)
    attributes: list[AttributeSummary] = Field(default_factory=list)
    posteriors: dict[str, RelationPosterior] = Field(default_factory=dict)
    views: ViewRegistry = Field(default_factory=ViewRegistry)
    scale_poset: ScalePoset = Field(default_factory=default_scale_poset)

    model_config = {"arbitrary_types_allowed": True}


def _embed_constant_attributes(
    attributes: dict[tuple[str, str], Any]
) -> list[AttributeSummary]:
    out: list[AttributeSummary] = []
    for (eid, attr_name), val in attributes.items():
        is_num = isinstance(val, (int, float)) and not isinstance(val, bool)
        out.append(
            AttributeSummary(
                entity_id=eid,
                attr_name=attr_name,
                context_id="global",
                regime_id="obs",
                agg_level=AggLevel.POPULATION,
                summary_op=SummaryOp.CONSTANT,
                value_num=float(val) if is_num else None,
                value_json=val,
            )
        )
    return out


def embed_conventional_kg(kg: ConventionalKG) -> KnowledgeNetwork:
    """Proposition 1(1): Canonical embedding iota(G_0) into K_D.

    Single-point model space Theta = {theta_0}, constant attributes, and one
    relation instance per triple with p_r = 1.0 and g_r === 1.
    """
    posteriors: dict[str, RelationPosterior] = {}
    for idx, (src_id, rel_type, tgt_id) in enumerate(sorted(kg.triples)):
        rid = f"conv:{idx}:{src_id}:{rel_type}:{tgt_id}"
        posteriors[rid] = RelationPosterior(
            relation_id=rid,
            src_id=src_id,
            tgt_id=tgt_id,
            rel_type=rel_type,
            context_id="global",
            regime_id="obs",
            p_r=1.0,
            q_plus_family="point_mass",
            q_plus_params={"value": 1.0},
            state=RelationState.HOLDS,
            n_independent_studies=1,
        )
    return KnowledgeNetwork(
        entities=dict(kg.entities),
        concepts=dict(kg.concepts),
        attributes=_embed_constant_attributes(kg.attributes),
        posteriors=posteriors,
    )


def embed_probabilistic_kg(kg: ProbabilisticKG) -> KnowledgeNetwork:
    """Proposition 1(2): Embed a probabilistic KG preserving frequency vs epistemic semantics.

    - semantic='frequency': H_r = 1 (p_r = 1.0), g_r === mu_tau
    - semantic='epistemic': Q_r = (1 - mu_tau) delta_dagger + mu_tau delta_1 (p_r = mu_tau, g_r === 1)
    """
    posteriors: dict[str, RelationPosterior] = {}
    for idx, t in enumerate(kg.triples):
        rid = f"prob:{kg.semantic}:{idx}:{t.src_id}:{t.rel_type}:{t.tgt_id}"
        if kg.semantic == "frequency":
            p_r = 1.0
            val = t.mu
            state = RelationState.HOLDS if t.mu > 0.0 else RelationState.HOLDS_NO_EFFECT
        else:
            p_r = t.mu
            val = 1.0
            state = RelationState.HOLDS if t.mu > 0.0 else RelationState.DOES_NOT_HOLD
        posteriors[rid] = RelationPosterior(
            relation_id=rid,
            src_id=t.src_id,
            tgt_id=t.tgt_id,
            rel_type=t.rel_type,
            context_id="global",
            regime_id="obs",
            p_r=p_r,
            q_plus_family="point_mass",
            q_plus_params={"value": val},
            state=state,
            n_independent_studies=1,
            semantic_mode=kg.semantic,
        )
    return KnowledgeNetwork(
        entities=dict(kg.entities),
        concepts=dict(kg.concepts),
        attributes=_embed_constant_attributes(kg.attributes),
        posteriors=posteriors,
    )


def embed_qkg(kg: QKG) -> KnowledgeNetwork:
    """Proposition 1(3): Embed a context-dependent QKG with p_r = 1 and g_r(theta_0, z) = F_tau(c)."""
    posteriors: dict[str, RelationPosterior] = {}
    for idx, rel in enumerate(kg.relations):
        rid = f"qkg:{idx}:{rel.src_id}:{rel.rel_type}:{rel.tgt_id}"
        allowed_ctx = sorted(rel.context_validity.keys())
        posteriors[rid] = RelationPosterior(
            relation_id=rid,
            src_id=rel.src_id,
            tgt_id=rel.tgt_id,
            rel_type=rel.rel_type,
            context_id="global",
            regime_id="obs",
            p_r=1.0,
            q_plus_family="context_map",
            q_plus_params={"context_validity": dict(rel.context_validity)},
            domain_spec=DomainSpec(allowed_contexts=allowed_ctx),
            state=RelationState.HOLDS,
            n_independent_studies=1,
        )
    return KnowledgeNetwork(
        entities=dict(kg.entities),
        concepts=dict(kg.concepts),
        attributes=_embed_constant_attributes(kg.attributes),
        posteriors=posteriors,
    )


def _default_attr_readout(summaries: list[AttributeSummary]) -> dict[tuple[str, str], Any]:
    """Readout rule S_A(A) collapsing summary attributes to fixed values (preserving constants)."""
    out: dict[tuple[str, str], Any] = {}
    for s in summaries:
        key = (s.entity_id, s.attr_name)
        if s.summary_op == SummaryOp.CONSTANT:
            out[key] = s.value_json if s.value_json is not None else s.value_num
        elif key not in out:
            out[key] = s.value_num if s.value_num is not None else s.value_json
    return out


def project_to_conventional_kg(
    network: KnowledgeNetwork,
    threshold: float,
    *,
    context_id: str | None = None,
    regime_id: str | None = None,
    acceptance_set: AcceptanceSet | None = None,
    unestimated_policy: UnestimatedPolicy = UnestimatedPolicy.DROP,
    attr_readout: Callable[[list[AttributeSummary]], dict[tuple[str, str], Any]] | None = None,
) -> ConventionalKG:
    """Proposition 3: Threshold projection Pi_t(K_D) = (E, R_t, S_A(A), C).

    For any conventional KG G_0 and any t in (0, 1], with B_r = {1} (default),
    project_to_conventional_kg(embed_conventional_kg(G_0), t) == G_0 exactly.
    """
    if not (0.0 < threshold <= 1.0):
        raise ValueError(f"Projection threshold t must lie in (0, 1], got {threshold}")

    b_set = acceptance_set or AcceptanceSet(kind="equals", value=1.0)
    z_input = RelationInput(context_id=context_id, regime_id=regime_id)

    triples: set[tuple[str, str, str]] = set()
    for post in network.posteriors.values():
        if context_id is not None and post.context_id not in {context_id, "global"}:
            continue
        if regime_id is not None and post.regime_id != regime_id:
            continue

        # Use general default acceptance set for non-point-mass families when caller left default.
        eff_b = b_set
        if acceptance_set is None and post.q_plus_family != "point_mass":
            eff_b = AcceptanceSet(kind="default")

        q_r = post.query_prob(
            z=z_input,
            acceptance_set=eff_b,
            unestimated_policy=unestimated_policy,
        )
        if q_r is not None and q_r >= threshold:
            out_rel = post.derived_rel_type or post.rel_type
            triples.add((post.src_id, out_rel, post.tgt_id))

    readout_fn = attr_readout or _default_attr_readout
    return ConventionalKG(
        entities=dict(network.entities),
        concepts=dict(network.concepts),
        attributes=readout_fn(network.attributes),
        triples=frozenset(triples),
    )
