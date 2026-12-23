"""Invariants 17-18: Eq. (4c) chain — strict CompatibilityGate (endpoints, context,
regime, unit/domain), length decay, and absorbing/propagating states."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from biokn.reasoning import ChainHop, chain_estimate, check_chain_compatibility
from biokn.schema import RegimeKind, RelationState


class TestChainGate(unittest.TestCase):
    """Verify Invariants 17-18 on Eq. (4c) chain_estimate and check_chain_compatibility."""

    # ------------------------------------------------------------------
    # Invariant 17: Strict CompatibilityGate
    # ------------------------------------------------------------------
    def test_invariant_17_compatibility_gate_rejections_and_acceptances(self) -> None:
        # 1. Endpoint mismatch rejected
        r_end = chain_estimate(
            [
                ChainHop(src_id="A", tgt_id="B", rel_type="REGULATES", context_id="K562", regime_kind=RegimeKind.CRISPRI_KD, q=0.8),
                ChainHop(src_id="X", tgt_id="C", rel_type="REGULATES", context_id="K562", regime_kind=RegimeKind.CRISPRI_KD, q=0.7),
            ]
        )
        self.assertFalse(r_end.compatible)
        self.assertIsNone(r_end.q_hat)

        # 2. Concept mismatch rejected
        r_con = chain_estimate(
            [
                ChainHop(src_id="A", tgt_id="B", tgt_concept="Gene", rel_type="REGULATES", context_id="K562", regime_kind=RegimeKind.OBS, q=0.8),
                ChainHop(src_id="B", tgt_id="C", src_concept="Protein", rel_type="BINDS_TO", context_id="K562", regime_kind=RegimeKind.OBS, q=0.7),
            ]
        )
        self.assertFalse(r_con.compatible)

        # 3. Conflicting cell-line contexts (K562 -> RPE1) rejected
        r_ctx = chain_estimate(
            [
                ChainHop(src_id="A", tgt_id="B", rel_type="PERTURBATION_AFFECTS_EXPRESSION", context_id="K562", regime_kind=RegimeKind.CRISPRI_KD, q=0.8),
                ChainHop(src_id="B", tgt_id="C", rel_type="PERTURBATION_AFFECTS_EXPRESSION", context_id="RPE1", regime_kind=RegimeKind.CRISPRI_KD, q=0.7),
            ]
        )
        self.assertFalse(r_ctx.compatible)

        # 4. Illegal obs -> int regime transition rejected
        r_obs_int = chain_estimate(
            [
                ChainHop(src_id="A", tgt_id="B", rel_type="CORRELATED_WITH", context_id="K562", regime_kind=RegimeKind.OBS, q=0.9),
                ChainHop(src_id="B", tgt_id="C", rel_type="PERTURBATION_AFFECTS_EXPRESSION", context_id="K562", regime_kind=RegimeKind.CRISPRI_KD, q=0.8),
            ]
        )
        self.assertFalse(r_obs_int.compatible)

        # 5. int -> obs rejected unless downstream declares regime_invariant=True
        r_int_obs_bad = chain_estimate(
            [
                ChainHop(src_id="A", tgt_id="B", rel_type="PERTURBATION_AFFECTS_EXPRESSION", context_id="K562", regime_kind=RegimeKind.CRISPRI_KD, q=0.8),
                ChainHop(src_id="B", tgt_id="C", rel_type="REGULATES", context_id="K562", regime_kind=RegimeKind.OBS, regime_invariant=False, q=0.7),
            ]
        )
        self.assertFalse(r_int_obs_bad.compatible)

        r_int_obs_ok = chain_estimate(
            [
                ChainHop(src_id="A", tgt_id="B", rel_type="PERTURBATION_AFFECTS_EXPRESSION", context_id="K562", regime_kind=RegimeKind.CRISPRI_KD, q=0.8),
                ChainHop(src_id="B", tgt_id="C", rel_type="TRANSLATES_TO", context_id="global", regime_kind=RegimeKind.OBS, regime_invariant=True, q=0.9),
            ]
        )
        self.assertTrue(r_int_obs_ok.compatible)
        self.assertAlmostEqual(r_int_obs_ok.q_hat, 0.72, places=12)

        # 6. Unit mismatch rejected
        r_unit = chain_estimate(
            [
                ChainHop(src_id="A", tgt_id="B", rel_type="PERTURBATION_AFFECTS_EXPRESSION", context_id="K562", regime_kind=RegimeKind.CRISPRI_KD, output_unit="log2fc", q=0.8),
                ChainHop(src_id="B", tgt_id="C", rel_type="AFFECTS", context_id="K562", regime_kind=RegimeKind.CRISPRI_KD, input_unit="pchembl", q=0.7),
            ]
        )
        self.assertFalse(r_unit.compatible)

        # 7. Compatible interventional chain with matching context/units returns prod(q_k)
        r_ok = chain_estimate(
            [
                ChainHop(
                    src_id="HGNC:RPL9",
                    tgt_id="HGNC:TP53",
                    tgt_concept="Gene",
                    rel_type="PERTURBATION_AFFECTS_EXPRESSION",
                    context_id="K562",
                    regime_kind=RegimeKind.CRISPRI_KD,
                    output_unit="log2fc",
                    q=0.85,
                ),
                ChainHop(
                    src_id="HGNC:TP53",
                    tgt_id="HGNC:AMHR2",
                    src_concept="Gene",
                    rel_type="PERTURBATION_AFFECTS_EXPRESSION",
                    context_id="K562",
                    context_ancestors=["hematopoietic"],
                    regime_kind=RegimeKind.CRISPRI_KD,
                    input_unit="log2fc",
                    q=0.60,
                ),
            ]
        )
        self.assertTrue(r_ok.compatible)
        self.assertEqual(r_ok.state, RelationState.HOLDS)
        self.assertAlmostEqual(r_ok.q_hat, 0.85 * 0.60, places=12)

        # Empty chain rejected
        self.assertFalse(check_chain_compatibility([]).compatible)

    # ------------------------------------------------------------------
    # Invariant 18: Length decay and absorbing/propagating states
    # ------------------------------------------------------------------
    def test_invariant_18_length_decay_and_absorbing_states(self) -> None:
        hops = [
            ChainHop(src_id="G0", tgt_id="G1", rel_type="REGULATES", context_id="K562", regime_kind=RegimeKind.CRISPRI_KD, q=0.9),
            ChainHop(src_id="G1", tgt_id="G2", rel_type="REGULATES", context_id="K562", regime_kind=RegimeKind.CRISPRI_KD, q=0.8),
            ChainHop(src_id="G2", tgt_id="G3", rel_type="REGULATES", context_id="K562", regime_kind=RegimeKind.CRISPRI_KD, q=0.75),
            ChainHop(src_id="G3", tgt_id="G4", rel_type="REGULATES", context_id="K562", regime_kind=RegimeKind.CRISPRI_KD, q=0.7),
        ]
        prev_q = 1.0
        for length in range(1, len(hops) + 1):
            res = chain_estimate(hops[:length])
            self.assertTrue(res.compatible)
            self.assertLess(res.q_hat, prev_q)
            prev_q = res.q_hat
        self.assertAlmostEqual(prev_q, 0.9 * 0.8 * 0.75 * 0.7, places=12)

        # DOES_NOT_HOLD absorbs to 0.0 (even when combined with UNKNOWN).
        res_dnh = chain_estimate(
            [
                hops[0],
                ChainHop(src_id="G1", tgt_id="G2", rel_type="REGULATES", context_id="K562", regime_kind=RegimeKind.CRISPRI_KD, q=0.0, state=RelationState.DOES_NOT_HOLD),
                ChainHop(src_id="G2", tgt_id="G3", rel_type="REGULATES", context_id="K562", regime_kind=RegimeKind.CRISPRI_KD, q=None, state=RelationState.UNKNOWN),
            ]
        )
        self.assertTrue(res_dnh.compatible)
        self.assertEqual(res_dnh.q_hat, 0.0)
        self.assertEqual(res_dnh.state, RelationState.DOES_NOT_HOLD)

        # UNKNOWN propagates when no hop is DOES_NOT_HOLD or OUTSIDE_DOMAIN.
        res_unk = chain_estimate(
            [
                hops[0],
                ChainHop(src_id="G1", tgt_id="G2", rel_type="REGULATES", context_id="K562", regime_kind=RegimeKind.CRISPRI_KD, q=None, state=RelationState.UNKNOWN),
            ]
        )
        self.assertTrue(res_unk.compatible)
        self.assertIsNone(res_unk.q_hat)
        self.assertEqual(res_unk.state, RelationState.UNKNOWN)

        # OUTSIDE_DOMAIN propagates.
        res_ood = chain_estimate(
            [
                hops[0],
                ChainHop(src_id="G1", tgt_id="G2", rel_type="REGULATES", context_id="K562", regime_kind=RegimeKind.CRISPRI_KD, q=None, state=RelationState.OUTSIDE_DOMAIN),
            ]
        )
        self.assertTrue(res_ood.compatible)
        self.assertIsNone(res_ood.q_hat)
        self.assertEqual(res_ood.state, RelationState.OUTSIDE_DOMAIN)


if __name__ == "__main__":
    unittest.main()
