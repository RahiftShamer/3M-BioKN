"""Eq. (4a) combine: exact joint/sequential conjugate normal-normal Wakefield ABF,
Proposition 2 deduplication & Frechet bounds, binary LR update, BH-inversion SE,
and power-calibrated null variance."""

from __future__ import annotations

import math
from typing import Literal, Sequence

from scipy.stats import norm

from biokn.reasoning.types import CombineResult, StudyEvidence
from biokn.schema.posterior import AcceptanceSet, RelationState


def _stable_sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


def _safe_exp(log_x: float) -> float:
    if log_x > 700.0:
        return math.exp(700.0)
    if log_x < -700.0:
        return 0.0
    return math.exp(log_x)


def wakefield_log_abf(
    beta: float,
    se: float,
    prior_w: float = 0.25,
    tau_sq: float = 0.0,
) -> float:
    """Compute log Bayes Factor log P(D | H1) / P(D | H0) for a single study.

    Model: H0: beta = 0 vs H1: beta ~ N(0, W), with observed beta_hat | beta ~ N(beta, V),
    where V = se^2 + tau_sq.
    """
    if se <= 0.0:
        raise ValueError(f"Standard error se must be strictly positive, got {se}")
    if prior_w <= 0.0:
        raise ValueError(f"Prior variance prior_w must be strictly positive, got {prior_w}")
    if tau_sq < 0.0:
        raise ValueError(f"Heterogeneity variance tau_sq must be non-negative, got {tau_sq}")

    v = se * se + tau_sq
    return 0.5 * math.log(v / (v + prior_w)) + (prior_w * beta * beta) / (
        2.0 * v * (v + prior_w)
    )


def wakefield_abf(
    beta: float,
    se: float,
    prior_w: float = 0.25,
    tau_sq: float = 0.0,
) -> float:
    """Compute single-study Wakefield Approximate Bayes Factor Lambda = P(D|H1)/P(D|H0)."""
    return _safe_exp(wakefield_log_abf(beta, se, prior_w=prior_w, tau_sq=tau_sq))


def invert_bh_se(beta: float, padj: float, rank: int, m_tested: int) -> float:
    """Recover standard error SE from Benjamini-Hochberg adjusted p-value via rank inversion.

    p_hat = clamp(padj * rank / m_tested, 1e-300, 1.0)
    z = Phi^{-1}(1 - p_hat / 2) = norm.isf(p_hat / 2)
    SE = |beta| / z

    Avoids the systematic ~1.6x SE overestimation caused by substituting padj directly for p.
    """
    if m_tested < 1:
        raise ValueError(f"m_tested must be >= 1, got {m_tested}")
    if not (1 <= rank <= m_tested):
        raise ValueError(f"rank ({rank}) must satisfy 1 <= rank <= m_tested ({m_tested})")
    if not (0.0 < padj <= 1.0):
        raise ValueError(f"padj must lie in (0, 1], got {padj}")

    p_hat = min(1.0, max(1e-300, padj * (rank / m_tested)))
    if p_hat >= 1.0:
        raise ValueError("Cannot invert SE when reconstructed two-sided p-value is 1.0")
    z = float(norm.isf(p_hat / 2.0))
    if z <= 0.0 or not math.isfinite(z):
        raise ValueError(f"Non-finite or non-positive z-score ({z}) from p_hat={p_hat}")
    return abs(beta) / z


def null_effect_variance(
    sigma_sq_expr: float,
    n_pert_de: int,
    n_ctrl_de: int,
) -> float:
    """Compute power-calibrated variance V_null for a measured null perturbation pair.

    V_null = sigma^2_{s, expr} * (1 / n_pert_DE + 1 / n_ctrl_DE).
    Distinguishes well-powered null results (large n) from underpowered nulls (small n).
    """
    if sigma_sq_expr <= 0.0:
        raise ValueError(f"sigma_sq_expr must be strictly positive, got {sigma_sq_expr}")
    if n_pert_de < 1 or n_ctrl_de < 1:
        raise ValueError(
            f"Sample sizes n_pert_de ({n_pert_de}) and n_ctrl_de ({n_ctrl_de}) must be >= 1"
        )
    return sigma_sq_expr * (1.0 / n_pert_de + 1.0 / n_ctrl_de)


def frechet_binary_bounds(
    binary_studies: Sequence[StudyEvidence],
    prior_pi: float,
) -> tuple[float, float]:
    """Compute Proposition 2 Frechet-Hoeffding sensitivity interval [p_min, p_max]
    when inter-study dependence among binary reports is unknown."""
    if not (0.0 < prior_pi < 1.0):
        raise ValueError(f"prior_pi must lie in (0, 1), got {prior_pi}")
    k = len(binary_studies)
    if k == 0:
        return (prior_pi, prior_pi)

    p1_vals: list[float] = []
    p0_vals: list[float] = []
    for st in binary_studies:
        assert st.alpha is not None and st.beta_fp is not None and st.observed is not None
        if st.observed == 1:
            p1_vals.append(st.alpha)
            p0_vals.append(st.beta_fp)
        else:
            p1_vals.append(1.0 - st.alpha)
            p0_vals.append(1.0 - st.beta_fp)

    l1 = max(0.0, math.fsum(p1_vals) - (k - 1))
    u1 = min(p1_vals)
    l0 = max(0.0, math.fsum(p0_vals) - (k - 1))
    u0 = min(p0_vals)

    if l1 == 0.0:
        p_min = 0.0
    else:
        p_min = (prior_pi * l1) / (prior_pi * l1 + (1.0 - prior_pi) * u0)

    if l0 == 0.0 and u1 > 0.0:
        p_max = 1.0
    elif u1 == 0.0:
        p_max = 0.0
    else:
        p_max = (prior_pi * u1) / (prior_pi * u1 + (1.0 - prior_pi) * l0)

    return (p_min, p_max)


def combine_studies(
    studies: Sequence[StudyEvidence],
    *,
    prior_pi: float = 0.1,
    prior_w: float = 0.25,
    delta_threshold: float = 0.0,
    acceptance_set: AcceptanceSet | None = None,
    mode: Literal["joint_conjugate", "sequential_conjugate"] = "joint_conjugate",
    artifact_threshold: float = 8.0,
) -> CombineResult:
    """Combine independent study evidence under Eq. (4a) with exact conjugate updates.

    Properties guaranteed:
    - Exact sign-conflict cancellation (opposite-sign equal effects yield mu_post = 0, p_r < pi).
    - Strict order invariance across permutations of independent studies.
    - Proposition 2 deduplication by (study_id, experiment_id, shared_control_group).
    - Hard rejection of continuous + binary double-counting on the same study_id.
    - Neutrality (factor 1) for UNKNOWN / OUTSIDE_DOMAIN / NOT_YET_ESTIMATED and
      artifact records (is_artifact=True or |beta| >= artifact_threshold).
    - Proposition 2 Frechet sensitivity bounds [p_r_lower, p_r_upper] for binary reports.
    """
    if not (0.0 < prior_pi < 1.0):
        raise ValueError(f"prior_pi must lie in (0, 1), got {prior_pi}")
    if prior_w <= 0.0:
        raise ValueError(f"prior_w must be strictly positive, got {prior_w}")
    if delta_threshold < 0.0:
        raise ValueError(f"delta_threshold must be non-negative, got {delta_threshold}")
    if mode not in ("joint_conjugate", "sequential_conjugate"):
        raise ValueError(f"Unsupported combine mode: {mode}")

    # Canonical deterministic ordering ensures strict permutation invariance.
    canonical = sorted(
        enumerate(studies),
        key=lambda item: (
            item[1].dedup_key(),
            item[1].kind,
            item[1].beta if item[1].beta is not None else 0.0,
            item[1].se if item[1].se is not None else 0.0,
            item[1].observed if item[1].observed is not None else -1,
            item[0],
        ),
    )

    seen_keys: set[tuple[str, str, str]] = set()
    cont_study_ids: set[str] = set()
    bin_study_ids: set[str] = set()

    cont_studies: list[StudyEvidence] = []
    bin_studies: list[StudyEvidence] = []
    n_dedup = 0
    n_excluded = 0

    for _orig_idx, st in canonical:
        if (
            st.state
            in {
                RelationState.UNKNOWN,
                RelationState.OUTSIDE_DOMAIN,
                RelationState.NOT_YET_ESTIMATED,
            }
            or st.is_artifact
        ):
            n_excluded += 1
            continue

        if st.kind == "continuous":
            if st.beta is None or st.se is None or abs(st.beta) >= artifact_threshold:
                n_excluded += 1
                continue
            if st.study_id in bin_study_ids:
                raise ValueError(
                    f"Double-counting forbidden: study_id '{st.study_id}' supplies both "
                    "continuous effect and derived binary label"
                )
            dkey = st.dedup_key()
            if dkey in seen_keys:
                n_dedup += 1
                continue
            seen_keys.add(dkey)
            cont_study_ids.add(st.study_id)
            cont_studies.append(st)
        else:
            if st.study_id in cont_study_ids:
                raise ValueError(
                    f"Double-counting forbidden: study_id '{st.study_id}' supplies both "
                    "continuous effect and derived binary label"
                )
            dkey = st.dedup_key()
            if dkey in seen_keys:
                n_dedup += 1
                continue
            seen_keys.add(dkey)
            bin_study_ids.add(st.study_id)
            bin_studies.append(st)

    log_bf_cont = 0.0
    mu_post = 0.0
    var_post = prior_w

    if cont_studies:
        if mode == "joint_conjugate":
            inv_vars = []
            weighted_betas = []
            for st in cont_studies:
                assert st.beta is not None and st.se is not None
                v_eff = st.se * st.se + st.tau_sq
                inv_vars.append(1.0 / v_eff)
                weighted_betas.append(st.beta / v_eff)
            prec_sum = math.fsum(inv_vars)
            weighted_sum = math.fsum(weighted_betas)
            v_pool = 1.0 / prec_sum
            beta_pool = v_pool * weighted_sum

            log_bf_cont = 0.5 * math.log(v_pool / (v_pool + prior_w)) + (
                prior_w * beta_pool * beta_pool
            ) / (2.0 * v_pool * (v_pool + prior_w))
            var_post = (prior_w * v_pool) / (v_pool + prior_w)
            mu_post = (prior_w / (v_pool + prior_w)) * beta_pool
        else:
            # Exact sequential conjugate normal-normal product: prod_d Lambda_{d | <d}.
            mu_cur = 0.0
            sigma_cur = prior_w
            step_logs: list[float] = []
            for st in cont_studies:
                assert st.beta is not None and st.se is not None
                v_d = st.se * st.se + st.tau_sq
                step_log = (
                    0.5 * math.log(v_d / (sigma_cur + v_d))
                    + (st.beta * st.beta) / (2.0 * v_d)
                    - ((st.beta - mu_cur) ** 2) / (2.0 * (sigma_cur + v_d))
                )
                step_logs.append(step_log)
                sigma_next = 1.0 / (1.0 / sigma_cur + 1.0 / v_d)
                mu_next = sigma_next * (mu_cur / sigma_cur + st.beta / v_d)
                mu_cur, sigma_cur = mu_next, sigma_next
            log_bf_cont = math.fsum(step_logs)
            mu_post = mu_cur
            var_post = sigma_cur

    bin_logs: list[float] = []
    for st in bin_studies:
        assert st.alpha is not None and st.beta_fp is not None and st.observed is not None
        if st.observed == 1:
            bin_logs.append(math.log(st.alpha / st.beta_fp))
        else:
            bin_logs.append(math.log((1.0 - st.alpha) / (1.0 - st.beta_fp)))
    log_bf_bin = math.fsum(bin_logs)

    log_bf_total = log_bf_cont + log_bf_bin
    bf_out = _safe_exp(log_bf_total)
    log_odds_post = math.log(prior_pi / (1.0 - prior_pi)) + log_bf_total
    p_r = _stable_sigmoid(log_odds_post)

    # Second-layer query probability q_hat = p_r * Pr_{Q_r^+}(Y in B).
    if cont_studies:
        if acceptance_set is not None:
            q_hat = p_r * acceptance_set.prob_under_normal(mu_post, var_post)
        elif delta_threshold > 0.0:
            b_set = AcceptanceSet(kind="abs_ge", delta=delta_threshold)
            q_hat = p_r * b_set.prob_under_normal(mu_post, var_post)
        else:
            q_hat = p_r
    else:
        q_hat = p_r

    p_r_lower: float | None = None
    p_r_upper: float | None = None
    if bin_studies and not cont_studies:
        p_r_lower, p_r_upper = frechet_binary_bounds(bin_studies, prior_pi)

    n_ind = len(cont_studies) + len(bin_studies)
    if n_ind == 0:
        out_state = RelationState.UNKNOWN
    elif p_r == 0.0:
        out_state = RelationState.DOES_NOT_HOLD
    elif q_hat == 0.0:
        out_state = RelationState.HOLDS_NO_EFFECT
    else:
        out_state = RelationState.HOLDS

    return CombineResult(
        p_r=p_r,
        log_bf=log_bf_total,
        bf=bf_out,
        mu_post=mu_post,
        var_post=var_post,
        q_hat=q_hat,
        state=out_state,
        n_independent_studies=n_ind,
        n_deduplicated=n_dedup,
        n_excluded=n_excluded,
        p_r_lower=p_r_lower,
        p_r_upper=p_r_upper,
        prior_pi=prior_pi,
        prior_w=prior_w,
    )
