"""Invariants 13-16: Eq. (4b) borrow — direct-match dominance, weight bounds and
prior fallback, distance monotonicity & lineage ranking, and missing-neighbor exclusion."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from biokn.reasoning import DirectEvidence, NeighborEvidence, borrow_estimate
from biokn.schema import RelationState


class TestBorrowKernel(unittest.TestCase):
    """Verify Invariants 13-16 on Eq. (4b) borrow_estimate."""

    # ------------------------------------------------------------------
    # Invariant 13: Direct-match dominance
    # ------------------------------------------------------------------
    def test_invariant_13_direct_match_dominance(self) -> None:
        direct = DirectEvidence(q=0.12, state=RelationState.HOLDS)
        neighbors = [
            NeighborEvidence(neighbor_id=f"n{i}", q=0.99, distance=0.01)
            for i in range(50)
        ]
        res = borrow_estimate(direct=direct, neighbors=neighbors, prior_pi=0.5, lambda0=0.5)
        self.assertTrue(res.direct_used)
        self.assertEqual(res.q_hat, 0.12)
        self.assertEqual(res.weights, {"direct": 1.0})
        self.assertEqual(res.prior_weight, 0.0)

        # If direct observation is UNKNOWN, borrowing MUST proceed normally.
        unknown_direct = DirectEvidence(q=None, state=RelationState.UNKNOWN)
        res_borrow = borrow_estimate(
            direct=unknown_direct, neighbors=neighbors[:2], prior_pi=0.5, lambda0=1.0
        )
        self.assertFalse(res_borrow.direct_used)
        self.assertGreater(res_borrow.q_hat, 0.5)

    # ------------------------------------------------------------------
    # Invariant 14: Weight bounds & empty-neighbor prior fallback
    # ------------------------------------------------------------------
    def test_invariant_14_weight_bounds_and_prior_fallback(self) -> None:
        prior_pi = 0.23
        empty_res = borrow_estimate(neighbors=[], prior_pi=prior_pi, lambda0=1.0)
        self.assertEqual(empty_res.q_hat, prior_pi)
        self.assertEqual(empty_res.prior_weight, 1.0)
        self.assertEqual(empty_res.weights, {})
        self.assertEqual(empty_res.state, RelationState.UNKNOWN)

        neighbors = [
            NeighborEvidence(neighbor_id="a", q=0.8, distance=0.2),
            NeighborEvidence(neighbor_id="b", q=0.4, distance=1.5),
            NeighborEvidence(neighbor_id="c", q=0.95, distance=0.0),
        ]
        res = borrow_estimate(neighbors=neighbors, prior_pi=prior_pi, lambda0=0.75, tau_len=1.0)
        for w in res.weights.values():
            self.assertGreaterEqual(w, 0.0)
        sum_w = math.fsum(res.weights.values())
        self.assertLess(sum_w, 1.0)
        self.assertAlmostEqual(sum_w + res.prior_weight, 1.0, places=12)

    # ------------------------------------------------------------------
    # Invariant 15: Distance monotonicity & unsupervised lineage ranking
    # ------------------------------------------------------------------
    def test_invariant_15_distance_monotonicity_and_lineage_ranking(self) -> None:
        prior_pi = 0.15
        q_nb = 0.90
        distances = [0.0, 0.25, 0.5, 1.0, 2.0, 5.0, 20.0]

        prev_w = float("inf")
        prev_gap = float("inf")
        for d in distances:
            res = borrow_estimate(
                neighbors=[NeighborEvidence(neighbor_id="nb", q=q_nb, distance=d)],
                prior_pi=prior_pi,
                lambda0=1.0,
                tau_len=1.0,
            )
            w = res.weights["nb"]
            gap = abs(res.q_hat - prior_pi)
            self.assertLess(w, prev_w)
            self.assertLess(gap, prev_gap)
            prev_w = w
            prev_gap = gap

        # Unsupervised ENCODE exon-PSI correlation places hematopoietic K562 (0.404)
        # strictly closer to Jurkat than epithelial HeLa (0.10).
        jurkat_borrow = borrow_estimate(
            neighbors=[
                NeighborEvidence(neighbor_id="K562", q=0.85, correlation=0.404),
                NeighborEvidence(neighbor_id="GM12878", q=0.80, correlation=0.398),
                NeighborEvidence(neighbor_id="HeLa", q=0.20, correlation=0.100),
            ],
            prior_pi=0.5,
            lambda0=0.5,
            gamma=1.0,
        )
        self.assertGreater(jurkat_borrow.weights["K562"], jurkat_borrow.weights["GM12878"])
        self.assertGreater(jurkat_borrow.weights["K562"], jurkat_borrow.weights["HeLa"])
        self.assertGreater(jurkat_borrow.q_hat, 0.5)

    # ------------------------------------------------------------------
    # Invariant 16: Missing-neighbor exclusion (zero impact)
    # ------------------------------------------------------------------
    def test_invariant_16_missing_neighbor_exclusion(self) -> None:
        valid = [
            NeighborEvidence(neighbor_id="K562", q=0.82, distance=0.5),
            NeighborEvidence(neighbor_id="RPE1", q=0.35, distance=1.2),
        ]
        missing = [
            NeighborEvidence(neighbor_id="m1", q=None, state=RelationState.UNKNOWN, distance=0.0),
            NeighborEvidence(neighbor_id="m2", q=0.0, state=RelationState.UNKNOWN, distance=0.0),
            NeighborEvidence(neighbor_id="m3", q=0.0, state=RelationState.OUTSIDE_DOMAIN, distance=0.0),
            NeighborEvidence(neighbor_id="m4", q=None, state=RelationState.NOT_YET_ESTIMATED, distance=0.0),
        ]
        res_clean = borrow_estimate(neighbors=valid, prior_pi=0.2, lambda0=1.0, tau_len=1.0)
        res_with_missing = borrow_estimate(
            neighbors=[*valid, *missing], prior_pi=0.2, lambda0=1.0, tau_len=1.0
        )
        self.assertEqual(res_with_missing.q_hat, res_clean.q_hat)
        self.assertEqual(res_with_missing.weights, res_clean.weights)
        self.assertEqual(res_with_missing.prior_weight, res_clean.prior_weight)
        self.assertEqual(res_with_missing.n_valid_neighbors, 2)
        self.assertEqual(res_with_missing.n_excluded_neighbors, len(missing))


if __name__ == "__main__":
    unittest.main()
