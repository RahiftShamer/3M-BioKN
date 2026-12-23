"""Invariants 6-12: Wakefield ABF precision, permutation invariance, Proposition 2
deduplication & Frechet bounds, conflict cancellation, neutrality, double-counting
rejection, Lindley's paradox, BH-inversion SE, and power-calibrated null variance."""

from __future__ import annotations

import itertools
import math
import sys
import unittest
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from scipy.stats import norm

from biokn.reasoning import (
    StudyEvidence,
    combine_studies,
    frechet_binary_bounds,
    invert_bh_se,
    null_effect_variance,
    wakefield_abf,
)
from biokn.schema import RelationState


class TestCombineWakefield(unittest.TestCase):
    """Verify Invariants 6-12 on Eq. (4a) combine_studies."""

    # ------------------------------------------------------------------
    # Invariant 6: Single-study Wakefield ABF analytic accuracy (< 1e-12)
    # ------------------------------------------------------------------
    def test_invariant_06_single_study_wakefield_abf_accuracy(self) -> None:
        cases = [
            (1.2, 0.25, 0.25),
            (-1.18, 0.135, 0.5),
            (0.0, 0.2, 0.25),
            (0.05, 0.02, 1.0),
            (2.34, 0.17, 0.5),
        ]
        for beta, se, w in cases:
            v = se * se
            r = w / (v + w)
            z = beta / se
            analytic = math.sqrt(1.0 - r) * math.exp(0.5 * r * z * z)
            got = wakefield_abf(beta, se, prior_w=w)
            rel_err = abs(got - analytic) / max(1e-300, analytic)
            self.assertLess(rel_err, 1e-12)

            res = combine_studies(
                [StudyEvidence(study_id="s1", kind="continuous", beta=beta, se=se)],
                prior_pi=0.2,
                prior_w=w,
            )
            self.assertLess(abs(res.bf - analytic) / max(1e-300, analytic), 1e-12)

    # ------------------------------------------------------------------
    # Invariant 7: Strict order invariance across permutations (< 1e-12)
    # ------------------------------------------------------------------
    def test_invariant_07_order_invariance_and_mode_equivalence(self) -> None:
        studies = [
            StudyEvidence(study_id="s1", kind="continuous", beta=-1.18, se=0.14),
            StudyEvidence(study_id="s2", kind="continuous", beta=-1.41, se=0.28),
            StudyEvidence(study_id="s3", kind="continuous", beta=-0.35, se=0.22),
            StudyEvidence(study_id="s4", kind="continuous", beta=0.12, se=0.31),
        ]
        ref_joint = combine_studies(
            studies, prior_pi=0.15, prior_w=0.5, delta_threshold=0.25, mode="joint_conjugate"
        )
        ref_seq = combine_studies(
            studies, prior_pi=0.15, prior_w=0.5, delta_threshold=0.25, mode="sequential_conjugate"
        )

        # Closed-form joint and sequential conjugate products must agree to < 1e-12.
        self.assertLess(abs(ref_joint.p_r - ref_seq.p_r), 1e-12)
        self.assertLess(abs(ref_joint.mu_post - ref_seq.mu_post), 1e-12)
        self.assertLess(abs(ref_joint.var_post - ref_seq.var_post), 1e-12)
        self.assertLess(abs(ref_joint.q_hat - ref_seq.q_hat), 1e-12)
        self.assertLess(abs(ref_joint.log_bf - ref_seq.log_bf), 1e-12)

        # Every permutation of the 4 studies yields identical posteriors (< 1e-12).
        for perm in itertools.permutations(studies):
            for mode in ("joint_conjugate", "sequential_conjugate"):
                res = combine_studies(
                    list(perm),
                    prior_pi=0.15,
                    prior_w=0.5,
                    delta_threshold=0.25,
                    mode=mode,
                )
                self.assertLess(abs(res.p_r - ref_joint.p_r), 1e-12)
                self.assertLess(abs(res.mu_post - ref_joint.mu_post), 1e-12)
                self.assertLess(abs(res.var_post - ref_joint.var_post), 1e-12)
                self.assertLess(abs(res.q_hat - ref_joint.q_hat), 1e-12)

    # ------------------------------------------------------------------
    # Invariant 8: Proposition 2 deduplication & Frechet sensitivity interval
    # ------------------------------------------------------------------
    def test_invariant_08_deduplication_and_frechet_bounds(self) -> None:
        # Repeating the same study_id k times produces bitwise identical posterior.
        one = StudyEvidence(study_id="orig_exp", kind="binary", observed=1, alpha=0.9, beta_fp=0.1)
        res_1 = combine_studies([one], prior_pi=0.5)
        res_5 = combine_studies([one] * 5, prior_pi=0.5)
        self.assertEqual(res_1.p_r, res_5.p_r)
        self.assertEqual(res_5.n_independent_studies, 1)
        self.assertEqual(res_5.n_deduplicated, 4)

        # Independent studies yield p_ind > p_dup; Frechet interval strictly encloses both.
        s1 = StudyEvidence(study_id="exp_1", kind="binary", observed=1, alpha=0.9, beta_fp=0.1)
        s2 = StudyEvidence(study_id="exp_2", kind="binary", observed=1, alpha=0.9, beta_fp=0.1)
        res_ind = combine_studies([s1, s2], prior_pi=0.5)
        p_dup = res_1.p_r
        p_ind = res_ind.p_r

        self.assertAlmostEqual(p_dup, 0.9, places=12)
        self.assertAlmostEqual(p_ind, 81.0 / 82.0, places=12)
        self.assertGreater(p_ind, p_dup)

        p_lo, p_hi = frechet_binary_bounds([s1, s2], prior_pi=0.5)
        self.assertAlmostEqual(p_lo, 8.0 / 9.0, places=12)
        self.assertAlmostEqual(p_hi, 1.0, places=12)
        self.assertAlmostEqual(res_ind.p_r_lower, p_lo, places=12)
        self.assertAlmostEqual(res_ind.p_r_upper, p_hi, places=12)
        self.assertLess(p_lo, p_dup)
        self.assertLess(p_dup, p_ind)
        self.assertLess(p_ind, p_hi)

    # ------------------------------------------------------------------
    # Invariant 9: Sign-conflict cancellation & power-aware null attenuation
    # ------------------------------------------------------------------
    def test_invariant_09_conflict_cancellation(self) -> None:
        prior_pi = 0.2
        prior_w = 0.5

        # (a) Equal opposite-sign effects under same (c, sigma) cancel to mu=0, p_r < pi.
        pos = StudyEvidence(study_id="s_pos", kind="continuous", beta=+1.5, se=0.2)
        neg = StudyEvidence(study_id="s_neg", kind="continuous", beta=-1.5, se=0.2)
        for mode in ("joint_conjugate", "sequential_conjugate"):
            res = combine_studies([pos, neg], prior_pi=prior_pi, prior_w=prior_w, mode=mode)
            self.assertAlmostEqual(res.mu_post, 0.0, places=12)
            self.assertLess(res.p_r, prior_pi)
            self.assertLess(res.bf, 1.0)

        # (b) Significant study + high-powered null pulls p_r down strongly.
        sig_only = combine_studies([pos], prior_pi=prior_pi, prior_w=prior_w)
        hi_null = StudyEvidence(study_id="s_hi_null", kind="continuous", beta=0.0, se=0.05)
        sig_plus_hi = combine_studies([pos, hi_null], prior_pi=prior_pi, prior_w=prior_w)
        self.assertLess(sig_plus_hi.p_r, sig_only.p_r)
        self.assertLess(sig_plus_hi.mu_post, sig_only.mu_post)

        # (c) Symmetric binary conflict (alpha = 1 - beta, E1=1, E2=0) returns exact prior_pi.
        b_pos = StudyEvidence(study_id="b1", kind="binary", observed=1, alpha=0.85, beta_fp=0.15)
        b_neg = StudyEvidence(study_id="b2", kind="binary", observed=0, alpha=0.85, beta_fp=0.15)
        res_bin_conflict = combine_studies([b_pos, b_neg], prior_pi=prior_pi)
        self.assertAlmostEqual(res_bin_conflict.p_r, prior_pi, places=12)
        self.assertAlmostEqual(res_bin_conflict.log_bf, 0.0, places=12)

        # (d) Low-powered null (se = 100.0) barely moves posterior.
        lo_null = StudyEvidence(study_id="s_lo_null", kind="continuous", beta=0.0, se=100.0)
        sig_plus_lo = combine_studies([pos, lo_null], prior_pi=prior_pi, prior_w=prior_w)
        self.assertLess(abs(sig_plus_lo.p_r - sig_only.p_r), 1e-4)

    # ------------------------------------------------------------------
    # Invariant 10: Unmeasured & artifact neutrality
    # ------------------------------------------------------------------
    def test_invariant_10_unknown_and_artifact_neutrality(self) -> None:
        base = StudyEvidence(study_id="s1", kind="continuous", beta=0.9, se=0.25)
        ref = combine_studies([base], prior_pi=0.15, prior_w=0.5, delta_threshold=0.2)

        extras = [
            StudyEvidence(study_id="u1", kind="continuous", state=RelationState.UNKNOWN),
            StudyEvidence(study_id="u2", kind="continuous", state=RelationState.OUTSIDE_DOMAIN),
            StudyEvidence(study_id="u3", kind="continuous", state=RelationState.NOT_YET_ESTIMATED),
            StudyEvidence(study_id="a1", kind="continuous", beta=1.2, se=0.1, is_artifact=True),
            StudyEvidence(study_id="a2", kind="continuous", beta=8.0, se=0.1),
            StudyEvidence(study_id="a3", kind="continuous", beta=-12.5, se=0.05),
        ]
        with_extras = combine_studies(
            [base, *extras], prior_pi=0.15, prior_w=0.5, delta_threshold=0.2
        )
        self.assertEqual(with_extras.p_r, ref.p_r)
        self.assertEqual(with_extras.mu_post, ref.mu_post)
        self.assertEqual(with_extras.var_post, ref.var_post)
        self.assertEqual(with_extras.q_hat, ref.q_hat)
        self.assertEqual(with_extras.n_independent_studies, 1)
        self.assertEqual(with_extras.n_excluded, len(extras))

    # ------------------------------------------------------------------
    # Invariant 11: Reject continuous + binary double-counting on same study_id
    # ------------------------------------------------------------------
    def test_invariant_11_forbid_double_counting(self) -> None:
        s_cont = StudyEvidence(study_id="same_study", kind="continuous", beta=1.2, se=0.2)
        s_bin = StudyEvidence(
            study_id="same_study", kind="binary", observed=1, alpha=0.9, beta_fp=0.1
        )
        with self.assertRaises(ValueError):
            combine_studies([s_cont, s_bin], prior_pi=0.1, prior_w=0.25)

    # ------------------------------------------------------------------
    # Invariant 12: Not 1 - p (Lindley's paradox) + BH-inv SE + null var
    # ------------------------------------------------------------------
    def test_invariant_12_lindley_paradox_and_se_helpers(self) -> None:
        beta = 0.05
        se = 0.02
        prior_w = 1.0
        prior_pi = 0.2

        z = beta / se
        p_val = float(2.0 * norm.sf(abs(z)))
        self.assertLess(p_val, 0.02)
        self.assertGreater(1.0 - p_val, 0.98)

        bf = wakefield_abf(beta, se, prior_w=prior_w)
        self.assertAlmostEqual(bf, 0.454542, places=4)
        self.assertLess(bf, 1.0)

        res = combine_studies(
            [StudyEvidence(study_id="lindley", kind="continuous", beta=beta, se=se)],
            prior_pi=prior_pi,
            prior_w=prior_w,
        )
        self.assertLess(res.p_r, prior_pi)

        # BH-inversion SE recovers true SE identically when padj = p * M / k.
        true_beta = -1.18
        true_se = 0.14
        true_p = float(2.0 * norm.sf(abs(true_beta / true_se)))
        m_tested = 10000
        rank = 17
        padj = min(1.0, true_p * m_tested / rank)
        recovered_se = invert_bh_se(true_beta, padj, rank=rank, m_tested=m_tested)
        self.assertAlmostEqual(recovered_se, true_se, places=10)

        # Power-calibrated null variance distinguishes n=400 vs n=5.
        v_hi = null_effect_variance(sigma_sq_expr=0.5, n_pert_de=400, n_ctrl_de=400)
        v_lo = null_effect_variance(sigma_sq_expr=0.5, n_pert_de=5, n_ctrl_de=5)
        self.assertAlmostEqual(v_lo / v_hi, 80.0, places=12)


if __name__ == "__main__":
    unittest.main()
