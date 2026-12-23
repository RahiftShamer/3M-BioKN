"""Invariants 1-5: Five states, Propositions 1 & 3, 12-level scale poset,
multi-modal views, summary attributes, regimes, and batch closure."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from pydantic import ValidationError

from biokn.schema import (
    DEFAULT_CONCEPTS,
    DEFAULT_SCALE_LEVELS,
    EQ3_FIVE_STATES,
    AcceptanceSet,
    AggLevel,
    AttributeStore,
    AttributeSummary,
    Concept,
    ConventionalKG,
    DomainSpec,
    Entity,
    ExonPSI,
    IngestionBatch,
    KnowledgeNetwork,
    Modality,
    OwnerKind,
    ProbabilisticKG,
    ProbabilisticTriple,
    QKG,
    QKGRelation,
    Regime,
    RegimeKind,
    RelationInput,
    RelationPosterior,
    RelationState,
    ScaleRelation,
    SummaryOp,
    UnestimatedPolicy,
    ViewRecord,
    ViewRegistry,
    classify_relation_state,
    default_scale_poset,
    embed_conventional_kg,
    embed_probabilistic_kg,
    embed_qkg,
    interventional_effect,
    is_cross_scale,
    project_to_conventional_kg,
    scale_compare,
)


class TestSchemaAndProjection(unittest.TestCase):
    """Verify Invariants 1-5 on the formal 3M-BioKN data model."""

    # ------------------------------------------------------------------
    # Invariant 1: Five states mutually exclusive & exact distinction
    # ------------------------------------------------------------------
    def test_invariant_01_five_states_mutually_exclusive(self) -> None:
        self.assertEqual(len(EQ3_FIVE_STATES), 5)

        # 1. DOES_NOT_HOLD (dagger)
        r_dnh = RelationPosterior(
            relation_id="r_dnh",
            src_id="HGNC:A",
            tgt_id="HGNC:B",
            rel_type="REGULATES",
            p_r=0.0,
            q_plus_family="dagger",
            state=RelationState.DOES_NOT_HOLD,
        )
        self.assertEqual(classify_relation_state(r_dnh), RelationState.DOES_NOT_HOLD)

        # 2. HOLDS_NO_EFFECT (measured null != unmeasured)
        r_null = RelationPosterior(
            relation_id="r_null",
            src_id="HGNC:A",
            tgt_id="HGNC:C",
            rel_type="PERTURBATION_AFFECTS_EXPRESSION",
            context_id="K562",
            regime_id="crispri_kd",
            p_r=0.8,
            q_plus_family="point_zero",
            state=RelationState.HOLDS_NO_EFFECT,
        )
        self.assertEqual(classify_relation_state(r_null), RelationState.HOLDS_NO_EFFECT)

        # 3. OUTSIDE_DOMAIN (z not in Z_r)
        r_dom = RelationPosterior(
            relation_id="r_dom",
            src_id="HGNC:CSE1L",
            tgt_id="HGNC:FDXR",
            rel_type="PERTURBATION_AFFECTS_EXPRESSION",
            context_id="K562",
            regime_id="crispri_kd",
            p_r=0.99,
            q_plus_family="normal",
            q_plus_params={"mu": -1.18, "var": 0.02},
            domain_spec=DomainSpec(allowed_contexts=["K562"]),
            state=RelationState.HOLDS,
        )
        self.assertEqual(
            classify_relation_state(r_dom, z=RelationInput(context_id="K562")),
            RelationState.HOLDS,
        )
        self.assertEqual(
            classify_relation_state(r_dom, z=RelationInput(context_id="HepG2")),
            RelationState.OUTSIDE_DOMAIN,
        )

        # 4. NOT_YET_ESTIMATED (p_r is None, never 1.0)
        r_unest = RelationPosterior(
            relation_id="r_unest",
            src_id="HGNC:A",
            tgt_id="HGNC:D",
            rel_type="REGULATES",
            p_r=None,
            q_plus_family="unestimated",
            state=RelationState.NOT_YET_ESTIMATED,
        )
        self.assertEqual(classify_relation_state(r_unest), RelationState.NOT_YET_ESTIMATED)

        # Assigning p_r=1.0 to an unestimated posterior MUST be rejected.
        with self.assertRaises(ValidationError):
            RelationPosterior(
                relation_id="r_bad",
                src_id="HGNC:A",
                tgt_id="HGNC:D",
                rel_type="REGULATES",
                p_r=1.0,
                q_plus_family="unestimated",
            )

        # 5. UNKNOWN (relation not recorded)
        self.assertEqual(classify_relation_state(None), RelationState.UNKNOWN)

        # All five Eq. (3) states are strictly distinct.
        observed_states = {
            classify_relation_state(r_dnh),
            classify_relation_state(r_null),
            classify_relation_state(r_dom, z=RelationInput(context_id="HepG2")),
            classify_relation_state(r_unest),
            classify_relation_state(None),
        }
        self.assertEqual(observed_states, EQ3_FIVE_STATES)
        self.assertNotEqual(RelationState.HOLDS_NO_EFFECT, RelationState.UNKNOWN)

    # ------------------------------------------------------------------
    # Invariant 2: Proposition 1 embeddings & Proposition 3 projection
    # ------------------------------------------------------------------
    def test_invariant_02_proposition_1_and_3_roundtrip_and_policies(self) -> None:
        g0 = ConventionalKG(
            entities={
                "HGNC:11998": Entity(id="HGNC:11998", category="Gene", name="TP53"),
                "UniProtKB:P04637": Entity(id="UniProtKB:P04637", category="Protein", name="P53"),
            },
            concepts={
                "Gene": Concept(concept_id="Gene", name="Gene", scale_level_id="L5_gene_genomic_region"),
                "Protein": Concept(concept_id="Protein", name="Protein", scale_level_id="L4_macromolecule"),
            },
            attributes={
                ("HGNC:11998", "biotype"): "protein_coding",
                ("HGNC:11998", "chr"): "17",
            },
            triples=frozenset(
                {
                    ("HGNC:11998", "TRANSLATES_TO", "UniProtKB:P04637"),
                }
            ),
        )
        embedded = embed_conventional_kg(g0)

        # Exact round-trip Pi_t(iota(G0)) == G0 for every t in (0, 1].
        for t in (0.01, 0.25, 0.5, 0.99, 1.0):
            projected = project_to_conventional_kg(embedded, threshold=t)
            self.assertEqual(projected.triples, g0.triples)
            self.assertEqual(projected.attributes, g0.attributes)
            self.assertEqual(projected.entities, g0.entities)

        # Threshold validation: t <= 0 or t > 1 must fail.
        with self.assertRaises(ValueError):
            project_to_conventional_kg(embedded, threshold=0.0)
        with self.assertRaises(ValueError):
            project_to_conventional_kg(embedded, threshold=1.1)

        # Non-injectivity: two distinct networks with q = t/2 vs q = t/3 project identically.
        t_val = 0.6
        net_a = KnowledgeNetwork(
            posteriors={
                "r1": RelationPosterior(
                    relation_id="r1",
                    src_id="A",
                    tgt_id="B",
                    rel_type="REGULATES",
                    p_r=t_val / 2.0,
                    q_plus_family="point_mass",
                    q_plus_params={"value": 1.0},
                    state=RelationState.HOLDS,
                )
            }
        )
        net_b = KnowledgeNetwork(
            posteriors={
                "r1": RelationPosterior(
                    relation_id="r1",
                    src_id="A",
                    tgt_id="B",
                    rel_type="REGULATES",
                    p_r=t_val / 3.0,
                    q_plus_family="point_mass",
                    q_plus_params={"value": 1.0},
                    state=RelationState.HOLDS,
                )
            }
        )
        self.assertNotEqual(net_a.posteriors["r1"].p_r, net_b.posteriors["r1"].p_r)
        self.assertEqual(
            project_to_conventional_kg(net_a, threshold=t_val).triples,
            project_to_conventional_kg(net_b, threshold=t_val).triples,
        )
        self.assertEqual(project_to_conventional_kg(net_a, threshold=t_val).triples, frozenset())

        # Unestimated policy test: DROP vs KEEP vs USE_PRIOR.
        net_u = KnowledgeNetwork(
            posteriors={
                "r_unest": RelationPosterior(
                    relation_id="r_unest",
                    src_id="X",
                    tgt_id="Y",
                    rel_type="REGULATES",
                    p_r=None,
                    prior_pi=0.35,
                    q_plus_family="unestimated",
                    state=RelationState.NOT_YET_ESTIMATED,
                )
            }
        )
        self.assertEqual(
            project_to_conventional_kg(net_u, threshold=0.3, unestimated_policy=UnestimatedPolicy.DROP).triples,
            frozenset(),
        )
        self.assertEqual(
            project_to_conventional_kg(net_u, threshold=0.9, unestimated_policy=UnestimatedPolicy.KEEP).triples,
            frozenset({("X", "REGULATES", "Y")}),
        )
        self.assertEqual(
            project_to_conventional_kg(net_u, threshold=0.3, unestimated_policy=UnestimatedPolicy.USE_PRIOR).triples,
            frozenset({("X", "REGULATES", "Y")}),
        )
        self.assertEqual(
            project_to_conventional_kg(net_u, threshold=0.4, unestimated_policy=UnestimatedPolicy.USE_PRIOR).triples,
            frozenset(),
        )

        # Probabilistic KG semantic distinction: (p_r=1, f===mu) vs (p_r=mu, f===1).
        mu = 0.72
        pkg_freq = ProbabilisticKG(
            triples=[ProbabilisticTriple(src_id="G1", rel_type="ASSOCIATED_WITH", tgt_id="D1", mu=mu)],
            semantic="frequency",
        )
        pkg_epis = ProbabilisticKG(
            triples=[ProbabilisticTriple(src_id="G1", rel_type="ASSOCIATED_WITH", tgt_id="D1", mu=mu)],
            semantic="epistemic",
        )
        p_freq = next(iter(embed_probabilistic_kg(pkg_freq).posteriors.values()))
        p_epis = next(iter(embed_probabilistic_kg(pkg_epis).posteriors.values()))
        self.assertEqual(p_freq.p_r, 1.0)
        self.assertAlmostEqual(p_freq.expected_value_given_holds(), mu)
        self.assertAlmostEqual(p_epis.p_r, mu)
        self.assertEqual(p_epis.expected_value_given_holds(), 1.0)
        b_eq_1 = AcceptanceSet(kind="equals", value=1.0)
        self.assertEqual(p_freq.query_prob(acceptance_set=b_eq_1), 0.0)
        self.assertAlmostEqual(p_epis.query_prob(acceptance_set=b_eq_1), mu)

        # QKG embedding preserves context-dependent validity F_tau(c).
        qkg = QKG(
            relations=[
                QKGRelation(
                    src_id="G1",
                    rel_type="REGULATES",
                    tgt_id="G2",
                    context_validity={"K562": 0.9, "HeLa": 0.0},
                )
            ]
        )
        net_qkg = embed_qkg(qkg)
        p_qkg = next(iter(net_qkg.posteriors.values()))
        self.assertEqual(p_qkg.p_r, 1.0)
        self.assertAlmostEqual(p_qkg.expected_value_given_holds({"context_id": "K562"}), 0.9)
        self.assertAlmostEqual(p_qkg.expected_value_given_holds({"context_id": "HeLa"}), 0.0)
        self.assertEqual(
            p_qkg.classify_state({"context_id": "RPE1"}),
            RelationState.OUTSIDE_DOMAIN,
        )

    # ------------------------------------------------------------------
    # Invariant 3: 12-level scale partial order axioms & cycle rejection
    # ------------------------------------------------------------------
    def test_invariant_03_scale_poset_axioms_and_incomparability(self) -> None:
        poset = default_scale_poset()
        self.assertEqual(len(DEFAULT_SCALE_LEVELS), 12)
        self.assertEqual(len(DEFAULT_CONCEPTS), 78)
        self.assertEqual(sum(1 for c in DEFAULT_CONCEPTS if c.is_molecular_domain), 53)
        self.assertEqual(sum(1 for c in DEFAULT_CONCEPTS if not c.is_molecular_domain), 25)
        self.assertTrue(poset.verify_poset_axioms())

        # Exact paper example: Pathway (L6) and Chromosome (L5) are INCOMPARABLE.
        self.assertEqual(scale_compare("Pathway", "Chromosome"), ScaleRelation.INCOMPARABLE)
        self.assertEqual(scale_compare("Chromosome", "Pathway"), ScaleRelation.INCOMPARABLE)
        self.assertTrue(is_cross_scale("Pathway", "Chromosome"))

        # Chain ordering: Exon (L3) < Transcript (L4) < Gene (L5) < CellularComponent (L7) < CellLine (L8) < Anatomy (L9)
        self.assertEqual(scale_compare("Exon", "Transcript"), ScaleRelation.LT)
        self.assertEqual(scale_compare("Transcript", "Gene"), ScaleRelation.LT)
        self.assertEqual(scale_compare("Exon", "Gene"), ScaleRelation.LT)
        self.assertEqual(scale_compare("Gene", "Exon"), ScaleRelation.GT)
        self.assertEqual(scale_compare("CellLine", "Anatomy"), ScaleRelation.LT)
        self.assertEqual(scale_compare("Protein", "Pathway"), ScaleRelation.LT)
        self.assertEqual(scale_compare("Pathway", "CellLine"), ScaleRelation.LT)

        # Same-level concepts are EQUAL and NOT cross-scale.
        self.assertEqual(scale_compare("Gene", "Gene"), ScaleRelation.EQUAL)
        self.assertEqual(scale_compare("Gene", "biolink:RegulatoryRegion"), ScaleRelation.EQUAL)
        self.assertFalse(is_cross_scale("Gene", "biolink:RegulatoryRegion"))
        self.assertTrue(is_cross_scale("Exon", "Gene"))

        # Cycle prevention rejects back-edges and self-loops.
        with self.assertRaises(ValueError):
            poset.add_edge("L7_cellular_component", "L4_macromolecule")
        with self.assertRaises(ValueError):
            poset.add_edge("L12_environment", "L1_chemical_group")
        with self.assertRaises(ValueError):
            poset.add_edge("L5_gene_genomic_region", "L5_gene_genomic_region")

    # ------------------------------------------------------------------
    # Invariant 4: Multi-modal views axioms
    # ------------------------------------------------------------------
    def test_invariant_04_multimodal_views_axioms(self) -> None:
        reg = ViewRegistry()

        # Many-to-one m: V -> M (name and text_summary both map to TEXT).
        self.assertEqual(reg.modality_of("name"), Modality.TEXT)
        self.assertEqual(reg.modality_of("text_summary"), Modality.TEXT)
        self.assertEqual(reg.modality_of("structure_3d"), Modality.STRUCTURE_3D)

        # Same (owner, view_type) stores multiple versions (PDB + AlphaFold v6).
        reg.add_view(
            ViewRecord(
                owner_kind=OwnerKind.ENTITY,
                owner_id="UniProtKB:P22570",
                view_type_id="structure_3d",
                source="PDB",
                version="3N9Y",
                is_predicted=False,
                content={"resolution_a": 1.9},
            )
        )
        reg.add_view(
            ViewRecord(
                owner_kind=OwnerKind.ENTITY,
                owner_id="UniProtKB:P22570",
                view_type_id="structure_3d",
                source="AlphaFoldDB",
                version="v6",
                is_predicted=True,
                content={"mean_plddt": 94.2},
            )
        )
        views = reg.get_views("UniProtKB:P22570", "structure_3d")
        self.assertEqual(len(views), 2)
        self.assertEqual({v.source for v in views}, {"PDB", "AlphaFoldDB"})

        # Views may also attach to relations and concepts.
        reg.add_view(
            ViewRecord(
                owner_kind=OwnerKind.RELATION,
                owner_id="rel:complex_1",
                view_type_id="structure_3d",
                source="PDB",
                version="7XYZ",
            )
        )
        self.assertEqual(
            len(reg.get_views("rel:complex_1", "structure_3d", owner_kind=OwnerKind.RELATION)),
            1,
        )

        # Unrecorded view returns [] and UNKNOWN, NEVER DOES_NOT_HOLD (dagger).
        empty, state = reg.get_views_with_state("UniProtKB:MISSING", "structure_3d")
        self.assertEqual(empty, [])
        self.assertEqual(state, RelationState.UNKNOWN)
        self.assertNotEqual(state, RelationState.DOES_NOT_HOLD)

    # ------------------------------------------------------------------
    # Invariant 5: Summary attributes, regime constraints & CSE1L->FDXR
    # ------------------------------------------------------------------
    def test_invariant_05_attributes_regimes_and_context_coexistence(self) -> None:
        # Whole-liver (TISSUE) vs hepatocyte (SINGLE_CELL) TP53 coexist without overwrite.
        store = AttributeStore()
        store.add(
            AttributeSummary(
                entity_id="HGNC:11998",
                attr_name="expression_tpm",
                context_id="UBERON:liver",
                regime_id="obs",
                agg_level=AggLevel.TISSUE,
                summary_op=SummaryOp.MEAN,
                value_num=14.2,
                unit="TPM",
            )
        )
        store.add(
            AttributeSummary(
                entity_id="HGNC:11998",
                attr_name="expression_tpm",
                context_id="CL:hepatocyte",
                regime_id="obs",
                agg_level=AggLevel.SINGLE_CELL,
                summary_op=SummaryOp.MEAN,
                value_num=9.7,
                unit="TPM",
            )
        )
        tp53_records = store.query("HGNC:11998", attr_name="expression_tpm")
        self.assertEqual(len(tp53_records), 2)
        self.assertEqual(
            {r.agg_level: r.value_num for r in tp53_records},
            {AggLevel.TISSUE: 14.2, AggLevel.SINGLE_CELL: 9.7},
        )

        # ExonPSI distinguishes measured low (PSI < 0.1) from high PSI.
        low_psi = ExonPSI(exon_id="ENSE00001", cell_line_id="K562", psi=0.04)
        high_psi = ExonPSI(exon_id="ENSE00002", cell_line_id="K562", psi=0.82)
        self.assertTrue(low_psi.is_measured_low)
        self.assertFalse(high_psi.is_measured_low)
        with self.assertRaises(ValidationError):
            ExonPSI(exon_id="ENSE00003", cell_line_id="K562", psi=0.04, is_measured_low=False)

        # Regime constraint rejects obs with intervention_op and interventional without op.
        with self.assertRaises(ValidationError):
            Regime(regime_id="bad_obs", kind=RegimeKind.OBS, intervention_op="CRISPRi_guide")
        with self.assertRaises(ValidationError):
            Regime(regime_id="bad_int", kind=RegimeKind.CRISPRI_KD, intervention_op=None)
        self.assertAlmostEqual(interventional_effect(3.2, 5.0), -1.8)

        # CSE1L -> FDXR in K562 (-1.18, -1.41) and RPE1 (+2.34) coexist without conflict.
        net = KnowledgeNetwork(
            posteriors={
                "cse1l_fdxr_k562_ess": RelationPosterior(
                    relation_id="cse1l_fdxr_k562_ess",
                    src_id="HGNC:2431",
                    tgt_id="HGNC:3638",
                    rel_type="PERTURBATION_AFFECTS_EXPRESSION",
                    context_id="K562_Essential",
                    regime_id="crispri_kd",
                    p_r=0.9999,
                    q_plus_family="normal",
                    q_plus_params={"mu": -1.18, "var": 0.015},
                    state=RelationState.HOLDS,
                ),
                "cse1l_fdxr_k562_gwps": RelationPosterior(
                    relation_id="cse1l_fdxr_k562_gwps",
                    src_id="HGNC:2431",
                    tgt_id="HGNC:3638",
                    rel_type="PERTURBATION_AFFECTS_EXPRESSION",
                    context_id="K562_GWPS",
                    regime_id="crispri_kd",
                    p_r=0.9995,
                    q_plus_family="normal",
                    q_plus_params={"mu": -1.41, "var": 0.04},
                    state=RelationState.HOLDS,
                ),
                "cse1l_fdxr_rpe1": RelationPosterior(
                    relation_id="cse1l_fdxr_rpe1",
                    src_id="HGNC:2431",
                    tgt_id="HGNC:3638",
                    rel_type="PERTURBATION_AFFECTS_EXPRESSION",
                    context_id="RPE1",
                    regime_id="crispri_kd",
                    p_r=0.99999,
                    q_plus_family="normal",
                    q_plus_params={"mu": 2.34, "var": 0.02},
                    state=RelationState.HOLDS,
                ),
            }
        )
        self.assertEqual(len(net.posteriors), 3)
        self.assertAlmostEqual(net.posteriors["cse1l_fdxr_k562_ess"].expected_value_given_holds(), -1.18)
        self.assertAlmostEqual(net.posteriors["cse1l_fdxr_k562_gwps"].expected_value_given_holds(), -1.41)
        self.assertAlmostEqual(net.posteriors["cse1l_fdxr_rpe1"].expected_value_given_holds(), 2.34)

        # Batch closure invariant: loaded + quarantined == source_total.
        ok_batch = IngestionBatch(
            batch_id="b1",
            stage="construction",
            source_name="Reactome",
            source_license="CC BY 4.0",
            source_total=100,
            loaded_count=96,
            quarantined_count=4,
        )
        self.assertEqual(ok_batch.loaded_count + ok_batch.quarantined_count, ok_batch.source_total)
        with self.assertRaises(ValidationError):
            IngestionBatch(
                batch_id="b_bad",
                stage="construction",
                source_name="Reactome",
                source_license="CC BY 4.0",
                source_total=100,
                loaded_count=96,
                quarantined_count=3,
            )


if __name__ == "__main__":
    unittest.main()
