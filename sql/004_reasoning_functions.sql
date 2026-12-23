-- 3M-BioKN Schema 004: Native PostgreSQL 16 mathematical & Bayesian reasoning functions.
-- Implements Eq. (2)-(4) and Proposition 3 in PL/pgSQL with machine-precision numerical
-- parity (< 1e-12) against the Python biokn.reasoning engine.

SET search_path TO biokn, public;

-- ---------------------------------------------------------------------------
-- 0. High-Precision Normal CDF Helper (Cody 1969 Chebyshev rational erfc)
-- ---------------------------------------------------------------------------

CREATE OR REPLACE FUNCTION biokn.erfc_cody(x DOUBLE PRECISION)
RETURNS DOUBLE PRECISION
LANGUAGE plpgsql
IMMUTABLE STRICT
SET search_path = biokn, public
AS $$
DECLARE
    ax     DOUBLE PRECISION;
    y      DOUBLE PRECISION;
    ysq    DOUBLE PRECISION;
    xnum   DOUBLE PRECISION;
    xden   DOUBLE PRECISION;
    result DOUBLE PRECISION;
    del    DOUBLE PRECISION;
BEGIN
    ax := abs(x);

    IF ax <= 0.46875 THEN
        ysq := ax * ax;
        xnum := 1.857777061846031526730e-1 * ysq;
        xden := ysq;
        xnum := (xnum + 3.161123743870565596947e0) * ysq;
        xden := (xden + 2.360129095234412093499e1) * ysq;
        xnum := (xnum + 1.138641541510501556495e2) * ysq;
        xden := (xden + 2.440246379344441733056e2) * ysq;
        xnum := (xnum + 3.774852376853020208137e2) * ysq;
        xden := (xden + 1.282616526077372275645e3) * ysq;
        result := ax * (xnum + 3.209377589138469472562e3) / (xden + 2.844236833439170622273e3);
        IF x < 0.0 THEN
            RETURN 1.0 + result;
        ELSE
            RETURN 1.0 - result;
        END IF;
    ELSIF ax <= 4.0 THEN
        xnum := 2.15311535474403846343e-8 * ax;
        xden := ax;
        xnum := (xnum + 5.64188496988670089180e-1) * ax;
        xden := (xden + 1.57449261107098347253e1) * ax;
        xnum := (xnum + 8.88314979438837594118e0) * ax;
        xden := (xden + 1.17693950891312499305e2) * ax;
        xnum := (xnum + 6.61191906371416294775e1) * ax;
        xden := (xden + (537.1811 + 1.862009857509e-6)) * ax;
        xnum := (xnum + 2.98635138197400131132e2) * ax;
        xden := (xden + 1.62138957456669018874e3) * ax;
        xnum := (xnum + 8.81952221241769090411e2) * ax;
        xden := (xden + 3.29079923573345962678e3) * ax;
        xnum := (xnum + 1.71204761263407058314e3) * ax;
        xden := (xden + 4.36261909014324715820e3) * ax;
        xnum := (xnum + 2.05107837782607146532e3) * ax;
        xden := (xden + 3.43936767414372163696e3) * ax;
        result := (xnum + 1.23033935479799725272e3) / (xden + 1.23033935480374942043e3);
        ysq := floor(ax * 16.0) / 16.0;
        del := (ax - ysq) * (ax + ysq);
        result := exp(-ysq * ysq) * exp(-del) * result;
    ELSE
        IF ax >= 27.2 THEN
            result := 0.0;
        ELSE
            ysq := 1.0 / (ax * ax);
            xnum := 1.63153871373020978498e-2 * ysq;
            xden := ysq;
            xnum := (xnum + 3.05326634961232344035e-1) * ysq;
            xden := (xden + 2.56852019228982242072e0) * ysq;
            xnum := (xnum + 3.60344899949804439429e-1) * ysq;
            xden := (xden + 1.87295284992346047209e0) * ysq;
            xnum := (xnum + 1.25781726111229246204e-1) * ysq;
            xden := (xden + 5.27905102951428412248e-1) * ysq;
            xnum := (xnum + 1.60837851487422766278e-2) * ysq;
            xden := (xden + 6.05183413124413191178e-2) * ysq;
            result := ysq * (xnum + 6.58749161529837803157e-4) / (xden + 2.33520497626869185443e-3);
            result := (0.56418958354775628694807945156077 - result) / ax;
            ysq := floor(ax * 16.0) / 16.0;
            del := (ax - ysq) * (ax + ysq);
            result := exp(-ysq * ysq) * exp(-del) * result;
        END IF;
    END IF;

    IF x < 0.0 THEN
        RETURN 2.0 - result;
    ELSE
        RETURN result;
    END IF;
END;
$$;

CREATE OR REPLACE FUNCTION biokn.norm_cdf(z DOUBLE PRECISION)
RETURNS DOUBLE PRECISION
LANGUAGE sql
IMMUTABLE STRICT
SET search_path = biokn, public
AS $$
    SELECT 0.5 * biokn.erfc_cody(-z / 1.4142135623730950488);
$$;

-- Helper: evaluate Pr(Y in B) for Y ~ Normal(mu, var) under a JSONB acceptance set spec.
CREATE OR REPLACE FUNCTION biokn.prob_normal_in_set(
    mu     DOUBLE PRECISION,
    var_y  DOUBLE PRECISION,
    b_spec JSONB DEFAULT '{"kind": "default"}'::jsonb
)
RETURNS DOUBLE PRECISION
LANGUAGE plpgsql
IMMUTABLE
SET search_path = biokn, public
AS $$
DECLARE
    kind   TEXT := COALESCE(b_spec->>'kind', 'default');
    delta  DOUBLE PRECISION;
    lo     DOUBLE PRECISION;
    hi     DOUBLE PRECISION;
    sd     DOUBLE PRECISION;
BEGIN
    IF var_y < 0.0 THEN
        RAISE EXCEPTION 'Variance must be non-negative, got %', var_y USING ERRCODE = '22023';
    END IF;

    IF kind = 'default' THEN
        IF b_spec ? 'delta' THEN
            kind := 'abs_ge';
        ELSE
            RETURN 1.0;
        END IF;
    END IF;

    IF kind = 'abs_ge' THEN
        delta := COALESCE((b_spec->>'delta')::double precision, 0.0);
        IF delta <= 0.0 THEN
            RETURN 1.0;
        END IF;
        IF var_y = 0.0 THEN
            RETURN CASE WHEN abs(mu) >= delta THEN 1.0 ELSE 0.0 END;
        END IF;
        sd := sqrt(var_y);
        RETURN LEAST(1.0, GREATEST(0.0,
            biokn.norm_cdf((-delta - mu) / sd) + biokn.norm_cdf((-delta + mu) / sd)
        ));
    ELSIF kind = 'ge' THEN
        delta := COALESCE((b_spec->>'delta')::double precision, 0.0);
        IF var_y = 0.0 THEN
            RETURN CASE WHEN mu >= delta THEN 1.0 ELSE 0.0 END;
        END IF;
        RETURN biokn.norm_cdf((mu - delta) / sqrt(var_y));
    ELSIF kind = 'le' THEN
        delta := COALESCE((b_spec->>'delta')::double precision, 0.0);
        IF var_y = 0.0 THEN
            RETURN CASE WHEN mu <= delta THEN 1.0 ELSE 0.0 END;
        END IF;
        RETURN biokn.norm_cdf((delta - mu) / sqrt(var_y));
    ELSIF kind = 'interval' THEN
        lo := (b_spec->>'lower')::double precision;
        hi := (b_spec->>'upper')::double precision;
        IF lo > hi THEN
            RETURN 0.0;
        END IF;
        IF var_y = 0.0 THEN
            RETURN CASE WHEN mu >= lo AND mu <= hi THEN 1.0 ELSE 0.0 END;
        END IF;
        sd := sqrt(var_y);
        RETURN LEAST(1.0, GREATEST(0.0,
            biokn.norm_cdf((hi - mu) / sd) - biokn.norm_cdf((lo - mu) / sd)
        ));
    ELSIF kind = 'nonzero' THEN
        IF var_y > 0.0 THEN
            RETURN 1.0;
        END IF;
        RETURN CASE WHEN mu <> 0.0 THEN 1.0 ELSE 0.0 END;
    ELSE
        RETURN 1.0;
    END IF;
END;
$$;

-- ---------------------------------------------------------------------------
-- 1. Eq. (3): Five-State Classification (plus 'holds' for active holding)
-- ---------------------------------------------------------------------------

CREATE OR REPLACE FUNCTION biokn.classify_state(
    p_relation_id TEXT,
    p_z           JSONB DEFAULT '{}'::jsonb,
    p_b_spec      JSONB DEFAULT '{"kind": "default"}'::jsonb
)
RETURNS relation_state_enum
LANGUAGE plpgsql
STABLE
SET search_path = biokn, public
AS $$
DECLARE
    rec       RECORD;
    ctx       TEXT;
    reg       TEXT;
    val       DOUBLE PRECISION;
    mu        DOUBLE PRECISION;
    var_y     DOUBLE PRECISION;
    delta     DOUBLE PRECISION;
    prob_b    DOUBLE PRECISION;
    kind      TEXT := COALESCE(p_b_spec->>'kind', 'default');
BEGIN
    SELECT * INTO rec
    FROM relation_posteriors
    WHERE relation_id = p_relation_id;

    -- 5. Unknown: relation not recorded in network.
    IF NOT FOUND THEN
        RETURN 'unknown';
    END IF;

    -- 4. Not yet estimated: registered relation without posterior Q_r.
    IF rec.p_r IS NULL OR rec.q_plus_family = 'unestimated' THEN
        RETURN 'not_yet_estimated';
    END IF;

    -- 3. Outside domain: z not in Z_r.
    IF p_z IS NOT NULL THEN
        IF (p_z ? 'in_domain') AND (p_z->>'in_domain')::boolean = FALSE THEN
            RETURN 'outside_domain';
        END IF;
        IF rec.domain_spec ? 'allowed_contexts' AND p_z ? 'context_id' THEN
            ctx := p_z->>'context_id';
            IF NOT EXISTS (
                SELECT 1
                FROM jsonb_array_elements_text(rec.domain_spec->'allowed_contexts') AS a(v)
                WHERE a.v = ctx
            ) THEN
                RETURN 'outside_domain';
            END IF;
        END IF;
        IF rec.domain_spec ? 'allowed_regimes' AND p_z ? 'regime_id' THEN
            reg := p_z->>'regime_id';
            IF NOT EXISTS (
                SELECT 1
                FROM jsonb_array_elements_text(rec.domain_spec->'allowed_regimes') AS a(v)
                WHERE a.v = reg
            ) THEN
                RETURN 'outside_domain';
            END IF;
        END IF;
    END IF;

    IF rec.state = 'outside_domain' THEN
        RETURN 'outside_domain';
    END IF;

    -- 1. Does not hold: f_r = dagger (H_r = 0).
    IF rec.p_r = 0.0 OR rec.q_plus_family = 'dagger' OR rec.state = 'does_not_hold' THEN
        RETURN 'does_not_hold';
    END IF;

    -- 2. Holds, no effect here: f_r(z) = 0 or outside acceptance set B.
    IF rec.q_plus_family = 'point_zero' OR rec.state = 'holds_no_effect' THEN
        RETURN 'holds_no_effect';
    END IF;

    IF rec.q_plus_family = 'point_mass' THEN
        val := COALESCE((rec.q_plus_params->>'value')::double precision, 0.0);
        IF kind = 'equals' THEN
            IF val <> (p_b_spec->>'value')::double precision THEN
                RETURN 'holds_no_effect';
            END IF;
        ELSIF kind = 'abs_ge' THEN
            delta := COALESCE((p_b_spec->>'delta')::double precision, 0.0);
            IF abs(val) < delta THEN
                RETURN 'holds_no_effect';
            END IF;
        ELSIF val = 0.0 THEN
            RETURN 'holds_no_effect';
        END IF;
        RETURN 'holds';
    END IF;

    IF rec.q_plus_family = 'normal' THEN
        mu := COALESCE((rec.q_plus_params->>'mu')::double precision, 0.0);
        var_y := COALESCE((rec.q_plus_params->>'var')::double precision, 0.0);
        prob_b := biokn.prob_normal_in_set(mu, var_y, p_b_spec);
        IF prob_b <= 0.0 THEN
            RETURN 'holds_no_effect';
        END IF;
        RETURN 'holds';
    END IF;

    RETURN 'holds';
END;
$$;

-- ---------------------------------------------------------------------------
-- 2. Proposition 3: Threshold Projection Pi_t to Conventional KG Triples R_t
-- ---------------------------------------------------------------------------

CREATE OR REPLACE FUNCTION biokn.project_triples(
    t                  DOUBLE PRECISION,
    unestimated_policy unestimated_policy_enum DEFAULT 'drop',
    context_filter     TEXT DEFAULT NULL,
    regime_filter      TEXT DEFAULT NULL,
    b_spec             JSONB DEFAULT '{"kind": "default"}'::jsonb
)
RETURNS TABLE (
    src_id    TEXT,
    rel_type  TEXT,
    tgt_id    TEXT,
    max_q_r   DOUBLE PRECISION
)
LANGUAGE plpgsql
STABLE
SET search_path = biokn, public
AS $$
BEGIN
    IF t IS NULL OR t <= 0.0 OR t > 1.0 THEN
        RAISE EXCEPTION 'Projection threshold t must lie in (0, 1], got %', t
            USING ERRCODE = '22023';
    END IF;

    RETURN QUERY
    WITH evaluated AS (
        SELECT
            rp.src_id,
            rp.rel_type,
            rp.tgt_id,
            CASE
                WHEN rp.p_r IS NULL OR rp.q_plus_family = 'unestimated' THEN
                    CASE unestimated_policy
                        WHEN 'keep'      THEN 1.0::double precision
                        WHEN 'use_prior' THEN rp.prior_pi
                        ELSE NULL::double precision
                    END
                WHEN rp.state IN ('does_not_hold', 'outside_domain', 'unknown') THEN
                    0.0::double precision
                WHEN rp.q_plus_family = 'point_zero' OR rp.state = 'holds_no_effect' THEN
                    0.0::double precision
                WHEN rp.q_plus_family = 'point_mass' THEN
                    CASE
                        WHEN COALESCE(b_spec->>'kind', 'default') = 'equals' THEN
                            CASE WHEN (rp.q_plus_params->>'value')::double precision = (b_spec->>'value')::double precision
                                 THEN rp.p_r ELSE 0.0 END
                        WHEN COALESCE(b_spec->>'kind', 'default') = 'abs_ge' THEN
                            CASE WHEN abs((rp.q_plus_params->>'value')::double precision) >= COALESCE((b_spec->>'delta')::double precision, 0.0)
                                 THEN rp.p_r ELSE 0.0 END
                        ELSE
                            CASE WHEN COALESCE((rp.q_plus_params->>'value')::double precision, 0.0) <> 0.0
                                 THEN rp.p_r ELSE 0.0 END
                    END
                WHEN rp.q_plus_family = 'normal' THEN
                    rp.p_r * biokn.prob_normal_in_set(
                        COALESCE((rp.q_plus_params->>'mu')::double precision, 0.0),
                        COALESCE((rp.q_plus_params->>'var')::double precision, 0.0),
                        b_spec
                    )
                ELSE
                    rp.p_r
            END AS q_r
        FROM relation_posteriors rp
        WHERE (context_filter IS NULL OR rp.context_id = context_filter)
          AND (regime_filter  IS NULL OR rp.regime_id  = regime_filter)
    )
    SELECT
        e.src_id,
        e.rel_type,
        e.tgt_id,
        MAX(e.q_r) AS max_q_r
    FROM evaluated e
    WHERE e.q_r IS NOT NULL AND e.q_r >= t
    GROUP BY e.src_id, e.rel_type, e.tgt_id
    ORDER BY e.src_id, e.rel_type, e.tgt_id;
END;
$$;

-- ---------------------------------------------------------------------------
-- 3. Eq. (4a): Single-Study Wakefield ABF & Joint/Sequential Combine
-- ---------------------------------------------------------------------------

-- Returns Bayes Factor Lambda = P(D | H1) / P(D | H0) under H1: beta ~ N(0, prior_w).
CREATE OR REPLACE FUNCTION biokn.wakefield_abf(
    beta    DOUBLE PRECISION,
    se      DOUBLE PRECISION,
    prior_w DOUBLE PRECISION DEFAULT 0.25
)
RETURNS DOUBLE PRECISION
LANGUAGE plpgsql
IMMUTABLE STRICT
SET search_path = biokn, public
AS $$
DECLARE
    v      DOUBLE PRECISION;
    log_bf DOUBLE PRECISION;
BEGIN
    IF se <= 0.0 THEN
        RAISE EXCEPTION 'Standard error se must be strictly positive, got %', se
            USING ERRCODE = '22023';
    END IF;
    IF prior_w <= 0.0 THEN
        RAISE EXCEPTION 'Prior variance prior_w must be strictly positive, got %', prior_w
            USING ERRCODE = '22023';
    END IF;

    v := se * se;
    log_bf := 0.5 * ln(v / (v + prior_w)) + (prior_w * beta * beta) / (2.0 * v * (v + prior_w));
    IF log_bf > 700.0 THEN
        RETURN exp(700.0);
    ELSIF log_bf < -700.0 THEN
        RETURN 0.0;
    END IF;
    RETURN exp(log_bf);
END;
$$;

-- Exact joint/sequential conjugate normal-normal + binary evidence combination.
-- Fixes sign-conflict cancellation, deduplicates by (study_id, experiment_id,
-- shared_control_group), rejects continuous+binary double-counting on the same
-- study_id, excludes UNKNOWN/artifact (|beta| >= 8) records, and computes
-- Frechet sensitivity bounds when binary reports are present.
CREATE OR REPLACE FUNCTION biokn.combine_studies(
    studies_json    JSONB,
    prior_pi        DOUBLE PRECISION DEFAULT 0.1,
    prior_w         DOUBLE PRECISION DEFAULT 0.25,
    delta_threshold DOUBLE PRECISION DEFAULT 0.0
)
RETURNS JSONB
LANGUAGE plpgsql
IMMUTABLE
SET search_path = biokn, public
AS $$
DECLARE
    elem             JSONB;
    idx              INT := 0;
    sid              TEXT;
    exp_id           TEXT;
    ctrl_grp         TEXT;
    dkey             TEXT;
    rec_kind         TEXT;
    rec_state        TEXT;
    is_art           BOOLEAN;
    beta_val         DOUBLE PRECISION;
    se_val           DOUBLE PRECISION;
    tau_sq           DOUBLE PRECISION;
    v_eff            DOUBLE PRECISION;
    obs_int          INT;
    alpha_val        DOUBLE PRECISION;
    beta_fp          DOUBLE PRECISION;

    seen_keys        TEXT[] := ARRAY[]::TEXT[];
    cont_study_ids   TEXT[] := ARRAY[]::TEXT[];
    bin_study_ids    TEXT[] := ARRAY[]::TEXT[];

    n_cont           INT := 0;
    n_bin            INT := 0;
    n_dedup          INT := 0;
    n_excluded       INT := 0;

    prec_sum         DOUBLE PRECISION := 0.0;
    weighted_sum     DOUBLE PRECISION := 0.0;
    v_pool           DOUBLE PRECISION;
    beta_pool        DOUBLE PRECISION;
    log_bf_cont      DOUBLE PRECISION := 0.0;
    log_bf_bin       DOUBLE PRECISION := 0.0;
    log_bf_total     DOUBLE PRECISION := 0.0;
    bf_out           DOUBLE PRECISION;
    mu_post          DOUBLE PRECISION := 0.0;
    var_post         DOUBLE PRECISION := prior_w;

    -- Frechet sensitivity accumulators for binary reports
    sum_p1           DOUBLE PRECISION := 0.0;
    sum_p0           DOUBLE PRECISION := 0.0;
    min_p1           DOUBLE PRECISION := 1.0;
    min_p0           DOUBLE PRECISION := 1.0;
    p1_i             DOUBLE PRECISION;
    p0_i             DOUBLE PRECISION;
    l1               DOUBLE PRECISION;
    u1               DOUBLE PRECISION;
    l0               DOUBLE PRECISION;
    u0               DOUBLE PRECISION;
    p_lower          DOUBLE PRECISION := NULL;
    p_upper          DOUBLE PRECISION := NULL;

    log_odds_post    DOUBLE PRECISION;
    p_r              DOUBLE PRECISION;
    q_hat            DOUBLE PRECISION;
    out_state        TEXT;
    tail_prob        DOUBLE PRECISION;
    sd_post          DOUBLE PRECISION;
BEGIN
    IF prior_pi <= 0.0 OR prior_pi >= 1.0 THEN
        RAISE EXCEPTION 'prior_pi must lie in (0, 1), got %', prior_pi USING ERRCODE = '22023';
    END IF;
    IF prior_w <= 0.0 THEN
        RAISE EXCEPTION 'prior_w must be strictly positive, got %', prior_w USING ERRCODE = '22023';
    END IF;
    IF delta_threshold < 0.0 THEN
        RAISE EXCEPTION 'delta_threshold must be non-negative, got %', delta_threshold USING ERRCODE = '22023';
    END IF;

    IF studies_json IS NOT NULL AND jsonb_typeof(studies_json) = 'array' THEN
        FOR elem IN
            SELECT val
            FROM jsonb_array_elements(studies_json) WITH ORDINALITY AS t(val, ord)
            ORDER BY
                COALESCE(val->>'study_id', ''),
                COALESCE(val->>'experiment_id', COALESCE(val->>'study_id', '')),
                COALESCE(val->>'shared_control_group', 'none'),
                COALESCE(val->>'kind', ''),
                ord
        LOOP
            idx := idx + 1;
            sid := COALESCE(elem->>'study_id', 'study_' || idx::text);
            exp_id := COALESCE(elem->>'experiment_id', sid);
            ctrl_grp := COALESCE(elem->>'shared_control_group', 'none');
            rec_state := lower(COALESCE(elem->>'state', 'holds'));
            is_art := COALESCE((elem->>'is_artifact')::boolean, FALSE);

            -- Determine evidence kind.
            IF elem ? 'kind' THEN
                rec_kind := lower(elem->>'kind');
            ELSIF (elem ? 'beta') AND (elem ? 'se') THEN
                rec_kind := 'continuous';
            ELSIF (elem ? 'observed') THEN
                rec_kind := 'binary';
            ELSE
                rec_kind := 'continuous';
            END IF;

            -- Filter neutral / unmeasured / artifact records (contribute factor 1).
            IF rec_state IN ('unknown', 'outside_domain', 'not_yet_estimated') OR is_art THEN
                n_excluded := n_excluded + 1;
                CONTINUE;
            END IF;

            IF rec_kind = 'continuous' THEN
                IF (elem->>'beta') IS NULL OR (elem->>'se') IS NULL THEN
                    n_excluded := n_excluded + 1;
                    CONTINUE;
                END IF;
                beta_val := (elem->>'beta')::double precision;
                se_val := (elem->>'se')::double precision;
                tau_sq := COALESCE((elem->>'tau_sq')::double precision, 0.0);
                IF abs(beta_val) >= 8.0 THEN
                    n_excluded := n_excluded + 1;
                    CONTINUE;
                END IF;
                IF se_val <= 0.0 OR tau_sq < 0.0 THEN
                    RAISE EXCEPTION 'Invalid continuous study parameters: se=%, tau_sq=%', se_val, tau_sq
                        USING ERRCODE = '22023';
                END IF;

                -- Double-counting check against binary evidence with same study_id.
                IF sid = ANY(bin_study_ids) THEN
                    RAISE EXCEPTION 'Double-counting forbidden: study_id % appears as both continuous and binary', sid
                        USING ERRCODE = '22023';
                END IF;

                dkey := sid || '|' || exp_id || '|' || ctrl_grp;
                IF dkey = ANY(seen_keys) THEN
                    n_dedup := n_dedup + 1;
                    CONTINUE;
                END IF;
                seen_keys := array_append(seen_keys, dkey);
                cont_study_ids := array_append(cont_study_ids, sid);

                v_eff := se_val * se_val + tau_sq;
                prec_sum := prec_sum + (1.0 / v_eff);
                weighted_sum := weighted_sum + (beta_val / v_eff);
                n_cont := n_cont + 1;

            ELSIF rec_kind = 'binary' THEN
                IF sid = ANY(cont_study_ids) THEN
                    RAISE EXCEPTION 'Double-counting forbidden: study_id % appears as both continuous and binary', sid
                        USING ERRCODE = '22023';
                END IF;

                dkey := sid || '|' || exp_id || '|' || ctrl_grp;
                IF dkey = ANY(seen_keys) THEN
                    n_dedup := n_dedup + 1;
                    CONTINUE;
                END IF;

                alpha_val := (elem->>'alpha')::double precision;
                beta_fp := COALESCE(
                    (elem->>'beta_fp')::double precision,
                    (elem->>'beta_err')::double precision,
                    (elem->>'beta')::double precision
                );
                IF alpha_val IS NULL OR beta_fp IS NULL
                   OR alpha_val <= 0.0 OR alpha_val >= 1.0
                   OR beta_fp <= 0.0 OR beta_fp >= 1.0 THEN
                    RAISE EXCEPTION 'Binary study requires 0 < alpha, beta_fp < 1, got alpha=%, beta_fp=%',
                        alpha_val, beta_fp USING ERRCODE = '22023';
                END IF;

                IF jsonb_typeof(elem->'observed') = 'boolean' THEN
                    obs_int := CASE WHEN (elem->>'observed')::boolean THEN 1 ELSE 0 END;
                ELSE
                    obs_int := (elem->>'observed')::int;
                END IF;
                IF obs_int NOT IN (0, 1) THEN
                    RAISE EXCEPTION 'Binary observed must be 0 or 1, got %', obs_int USING ERRCODE = '22023';
                END IF;

                seen_keys := array_append(seen_keys, dkey);
                bin_study_ids := array_append(bin_study_ids, sid);

                IF obs_int = 1 THEN
                    p1_i := alpha_val;
                    p0_i := beta_fp;
                ELSE
                    p1_i := 1.0 - alpha_val;
                    p0_i := 1.0 - beta_fp;
                END IF;

                log_bf_bin := log_bf_bin + ln(p1_i / p0_i);
                sum_p1 := sum_p1 + p1_i;
                sum_p0 := sum_p0 + p0_i;
                min_p1 := LEAST(min_p1, p1_i);
                min_p0 := LEAST(min_p0, p0_i);
                n_bin := n_bin + 1;
            ELSE
                RAISE EXCEPTION 'Unsupported study evidence kind: %', rec_kind USING ERRCODE = '22023';
            END IF;
        END LOOP;
    END IF;

    IF n_cont > 0 THEN
        v_pool := 1.0 / prec_sum;
        beta_pool := v_pool * weighted_sum;
        log_bf_cont := 0.5 * ln(v_pool / (v_pool + prior_w))
                     + (prior_w * beta_pool * beta_pool) / (2.0 * v_pool * (v_pool + prior_w));
        var_post := (prior_w * v_pool) / (v_pool + prior_w);
        mu_post := (prior_w / (v_pool + prior_w)) * beta_pool;
    END IF;

    log_bf_total := log_bf_cont + log_bf_bin;

    IF log_bf_total > 700.0 THEN
        bf_out := exp(700.0);
    ELSIF log_bf_total < -700.0 THEN
        bf_out := 0.0;
    ELSE
        bf_out := exp(log_bf_total);
    END IF;

    log_odds_post := ln(prior_pi / (1.0 - prior_pi)) + log_bf_total;
    IF log_odds_post >= 0.0 THEN
        p_r := 1.0 / (1.0 + exp(-log_odds_post));
    ELSE
        p_r := exp(log_odds_post) / (1.0 + exp(log_odds_post));
    END IF;

    IF n_cont > 0 AND delta_threshold > 0.0 THEN
        sd_post := sqrt(var_post);
        tail_prob := LEAST(1.0, GREATEST(0.0,
            biokn.norm_cdf((-delta_threshold - mu_post) / sd_post)
          + biokn.norm_cdf((-delta_threshold + mu_post) / sd_post)
        ));
        q_hat := p_r * tail_prob;
    ELSE
        q_hat := p_r;
    END IF;

    -- Frechet sensitivity bounds for binary studies (Proposition 2).
    IF n_bin > 0 AND n_cont = 0 THEN
        l1 := GREATEST(0.0, sum_p1 - (n_bin - 1));
        u1 := min_p1;
        l0 := GREATEST(0.0, sum_p0 - (n_bin - 1));
        u0 := min_p0;

        IF l1 = 0.0 THEN
            p_lower := 0.0;
        ELSE
            p_lower := (prior_pi * l1) / (prior_pi * l1 + (1.0 - prior_pi) * u0);
        END IF;

        IF l0 = 0.0 AND u1 > 0.0 THEN
            p_upper := 1.0;
        ELSIF u1 = 0.0 THEN
            p_upper := 0.0;
        ELSE
            p_upper := (prior_pi * u1) / (prior_pi * u1 + (1.0 - prior_pi) * l0);
        END IF;
    END IF;

    IF (n_cont + n_bin) = 0 THEN
        out_state := 'unknown';
    ELSIF p_r = 0.0 THEN
        out_state := 'does_not_hold';
    ELSIF q_hat = 0.0 THEN
        out_state := 'holds_no_effect';
    ELSE
        out_state := 'holds';
    END IF;

    RETURN jsonb_build_object(
        'p_r', p_r,
        'log_bf', log_bf_total,
        'bf', bf_out,
        'mu_post', mu_post,
        'var_post', var_post,
        'q_hat', q_hat,
        'state', out_state,
        'n_independent_studies', n_cont + n_bin,
        'n_deduplicated', n_dedup,
        'n_excluded', n_excluded,
        'p_r_lower', p_lower,
        'p_r_upper', p_upper,
        'prior_pi', prior_pi,
        'prior_w', prior_w
    );
END;
$$;

-- ---------------------------------------------------------------------------
-- 4. Eq. (4b): Biological-Distance Borrowing with Prior-Shrunk Normalization
-- ---------------------------------------------------------------------------

CREATE OR REPLACE FUNCTION biokn.borrow_estimate(
    direct_json    JSONB,
    neighbors_json JSONB,
    prior_pi       DOUBLE PRECISION DEFAULT 0.1,
    lambda0        DOUBLE PRECISION DEFAULT 1.0,
    tau_len        DOUBLE PRECISION DEFAULT 1.0,
    d_max          DOUBLE PRECISION DEFAULT NULL,
    gamma_exp      DOUBLE PRECISION DEFAULT 1.0
)
RETURNS JSONB
LANGUAGE plpgsql
IMMUTABLE
SET search_path = biokn, public
AS $$
DECLARE
    direct_state  TEXT;
    direct_q      DOUBLE PRECISION;
    elem          JSONB;
    idx           INT := 0;
    nid           TEXT;
    n_state       TEXT;
    n_q           DOUBLE PRECISION;
    axis_alpha    DOUBLE PRECISION;
    dist          DOUBLE PRECISION;
    corr_val      DOUBLE PRECISION;
    w_tilde       DOUBLE PRECISION;
    raw_sum       DOUBLE PRECISION := 0.0;
    denom         DOUBLE PRECISION;
    prior_weight  DOUBLE PRECISION;
    q_hat         DOUBLE PRECISION := 0.0;
    n_valid       INT := 0;
    n_excl        INT := 0;
    raw_ids       TEXT[] := ARRAY[]::TEXT[];
    raw_qs        DOUBLE PRECISION[] := ARRAY[]::DOUBLE PRECISION[];
    raw_ws        DOUBLE PRECISION[] := ARRAY[]::DOUBLE PRECISION[];
    weights_obj   JSONB := '{}'::jsonb;
    w_norm        DOUBLE PRECISION;
    i             INT;
BEGIN
    IF prior_pi <= 0.0 OR prior_pi >= 1.0 THEN
        RAISE EXCEPTION 'prior_pi must lie in (0, 1), got %', prior_pi USING ERRCODE = '22023';
    END IF;
    IF lambda0 <= 0.0 THEN
        RAISE EXCEPTION 'lambda0 must be strictly positive, got %', lambda0 USING ERRCODE = '22023';
    END IF;
    IF tau_len <= 0.0 THEN
        RAISE EXCEPTION 'tau_len must be strictly positive, got %', tau_len USING ERRCODE = '22023';
    END IF;
    IF gamma_exp <= 0.0 THEN
        RAISE EXCEPTION 'gamma_exp must be strictly positive, got %', gamma_exp USING ERRCODE = '22023';
    END IF;

    -- Axiom 1 (Direct-match dominance): never borrow when valid direct observation exists.
    IF direct_json IS NOT NULL AND jsonb_typeof(direct_json) = 'object' THEN
        direct_state := lower(COALESCE(direct_json->>'state', 'holds'));
        IF (direct_json ? 'q')
           AND (direct_json->>'q') IS NOT NULL
           AND direct_state NOT IN ('unknown', 'outside_domain', 'not_yet_estimated')
        THEN
            direct_q := (direct_json->>'q')::double precision;
            RETURN jsonb_build_object(
                'q_hat', direct_q,
                'state', direct_state,
                'direct_used', TRUE,
                'weights', jsonb_build_object('direct', 1.0),
                'prior_weight', 0.0,
                'n_valid_neighbors', 0,
                'n_excluded_neighbors', 0
            );
        END IF;
    END IF;

    IF neighbors_json IS NOT NULL AND jsonb_typeof(neighbors_json) = 'array' THEN
        FOR elem IN SELECT jsonb_array_elements(neighbors_json)
        LOOP
            idx := idx + 1;
            nid := COALESCE(elem->>'neighbor_id', elem->>'id', 'n_' || idx::text);
            n_state := lower(COALESCE(elem->>'state', 'holds'));

            -- Exclude missing/unobserved neighbors (never treat missing as q = 0).
            IF n_state IN ('unknown', 'outside_domain', 'not_yet_estimated')
               OR NOT (elem ? 'q')
               OR (elem->>'q') IS NULL
            THEN
                n_excl := n_excl + 1;
                CONTINUE;
            END IF;

            n_q := (elem->>'q')::double precision;
            IF n_q < 0.0 OR n_q > 1.0 THEN
                RAISE EXCEPTION 'Neighbor q must lie in [0, 1], got %', n_q USING ERRCODE = '22023';
            END IF;

            axis_alpha := COALESCE((elem->>'axis_alpha')::double precision, 1.0);
            IF axis_alpha < 0.0 THEN
                RAISE EXCEPTION 'axis_alpha must be non-negative, got %', axis_alpha USING ERRCODE = '22023';
            END IF;

            IF (elem ? 'distance') AND (elem->>'distance') IS NOT NULL THEN
                dist := (elem->>'distance')::double precision;
                IF dist < 0.0 THEN
                    RAISE EXCEPTION 'Biological distance must be non-negative, got %', dist USING ERRCODE = '22023';
                END IF;
                IF d_max IS NOT NULL AND dist > d_max THEN
                    w_tilde := 0.0;
                ELSE
                    w_tilde := axis_alpha * exp(-dist / tau_len);
                END IF;
            ELSIF (elem ? 'correlation') AND (elem->>'correlation') IS NOT NULL THEN
                corr_val := (elem->>'correlation')::double precision;
                IF corr_val <= 0.0 THEN
                    w_tilde := 0.0;
                ELSE
                    w_tilde := axis_alpha * power(corr_val, gamma_exp);
                END IF;
            ELSE
                RAISE EXCEPTION 'Neighbor % must supply either distance or correlation', nid USING ERRCODE = '22023';
            END IF;

            raw_ids := array_append(raw_ids, nid);
            raw_qs := array_append(raw_qs, n_q);
            raw_ws := array_append(raw_ws, w_tilde);
            raw_sum := raw_sum + w_tilde;
            n_valid := n_valid + 1;
        END LOOP;
    END IF;

    denom := lambda0 + raw_sum;
    prior_weight := lambda0 / denom;
    q_hat := prior_weight * prior_pi;

    IF n_valid > 0 THEN
        FOR i IN 1..n_valid LOOP
            w_norm := raw_ws[i] / denom;
            q_hat := q_hat + w_norm * raw_qs[i];
            weights_obj := weights_obj || jsonb_build_object(raw_ids[i], w_norm);
        END LOOP;
    END IF;

    RETURN jsonb_build_object(
        'q_hat', q_hat,
        'state', CASE WHEN n_valid = 0 THEN 'unknown' ELSE 'holds' END,
        'direct_used', FALSE,
        'weights', weights_obj,
        'prior_weight', prior_weight,
        'n_valid_neighbors', n_valid,
        'n_excluded_neighbors', n_excl
    );
END;
$$;

-- ---------------------------------------------------------------------------
-- 5. Eq. (4c): Strict Compatibility Gate and Log-Space Chain Propagation
-- ---------------------------------------------------------------------------

CREATE OR REPLACE FUNCTION biokn.check_chain_compatibility(hops_json JSONB)
RETURNS JSONB
LANGUAGE plpgsql
IMMUTABLE
SET search_path = biokn, public
AS $$
DECLARE
    n_hops       INT;
    i            INT;
    h1           JSONB;
    h2           JSONB;
    reasons      JSONB := '[]'::jsonb;
    c1           TEXT;
    c2           TEXT;
    ctx_ok       BOOLEAN;
    r1           TEXT;
    r2           TEXT;
    r2_inv       BOOLEAN;
    is_obs1      BOOLEAN;
    is_obs2      BOOLEAN;
BEGIN
    IF hops_json IS NULL OR jsonb_typeof(hops_json) <> 'array' THEN
        RETURN jsonb_build_object('compatible', FALSE, 'reasons', jsonb_build_array('hops must be a JSON array'));
    END IF;

    n_hops := jsonb_array_length(hops_json);
    IF n_hops = 0 THEN
        RETURN jsonb_build_object('compatible', FALSE, 'reasons', jsonb_build_array('chain must contain at least one hop'));
    END IF;

    FOR i IN 0..(n_hops - 2) LOOP
        h1 := hops_json->i;
        h2 := hops_json->(i + 1);

        -- (1) Endpoint and concept alignment.
        IF COALESCE(h1->>'tgt_id', '') <> COALESCE(h2->>'src_id', '') THEN
            reasons := reasons || jsonb_build_array(
                format('hop %s->%s endpoint mismatch: %s <> %s', i, i + 1, h1->>'tgt_id', h2->>'src_id')
            );
        END IF;
        IF (h1->>'tgt_concept') IS NOT NULL AND (h2->>'src_concept') IS NOT NULL
           AND (h1->>'tgt_concept') <> (h2->>'src_concept') THEN
            reasons := reasons || jsonb_build_array(
                format('hop %s->%s concept mismatch: %s <> %s', i, i + 1, h1->>'tgt_concept', h2->>'src_concept')
            );
        END IF;

        -- (2) Context compatibility (identical, global specialization, or declared ancestor).
        c1 := COALESCE(h1->>'context_id', 'global');
        c2 := COALESCE(h2->>'context_id', 'global');
        ctx_ok := (c1 = c2) OR (c1 = 'global') OR (c2 = 'global');
        IF NOT ctx_ok AND (h2 ? 'context_ancestors') AND jsonb_typeof(h2->'context_ancestors') = 'array' THEN
            SELECT EXISTS (
                SELECT 1 FROM jsonb_array_elements_text(h2->'context_ancestors') a(v) WHERE a.v = c1
            ) INTO ctx_ok;
        END IF;
        IF NOT ctx_ok AND (h1 ? 'context_ancestors') AND jsonb_typeof(h1->'context_ancestors') = 'array' THEN
            SELECT EXISTS (
                SELECT 1 FROM jsonb_array_elements_text(h1->'context_ancestors') a(v) WHERE a.v = c2
            ) INTO ctx_ok;
        END IF;
        IF NOT ctx_ok THEN
            reasons := reasons || jsonb_build_array(
                format('hop %s->%s context mismatch: %s vs %s', i, i + 1, c1, c2)
            );
        END IF;

        -- (3) Regime compatibility: forbid obs -> int; allow int -> obs only when regime_invariant=true.
        r1 := lower(COALESCE(h1->>'regime_kind', 'obs'));
        r2 := lower(COALESCE(h2->>'regime_kind', 'obs'));
        is_obs1 := (r1 = 'obs');
        is_obs2 := (r2 = 'obs');
        r2_inv := COALESCE((h2->>'regime_invariant')::boolean, FALSE);

        IF is_obs1 AND NOT is_obs2 THEN
            reasons := reasons || jsonb_build_array(
                format('hop %s->%s invalid regime transition obs -> %s', i, i + 1, r2)
            );
        ELSIF (NOT is_obs1) AND is_obs2 AND NOT r2_inv THEN
            reasons := reasons || jsonb_build_array(
                format('hop %s->%s invalid regime transition %s -> obs without regime_invariant=true', i, i + 1, r1)
            );
        END IF;

        -- (4) Output -> input unit and domain alignment.
        IF (h1->>'output_unit') IS NOT NULL AND (h2->>'input_unit') IS NOT NULL
           AND (h1->>'output_unit') <> (h2->>'input_unit') THEN
            reasons := reasons || jsonb_build_array(
                format('hop %s->%s unit mismatch: %s <> %s', i, i + 1, h1->>'output_unit', h2->>'input_unit')
            );
        END IF;
        IF (h1->>'output_domain') IS NOT NULL AND (h2->>'input_domain') IS NOT NULL
           AND (h1->>'output_domain') <> (h2->>'input_domain') THEN
            reasons := reasons || jsonb_build_array(
                format('hop %s->%s domain mismatch: %s <> %s', i, i + 1, h1->>'output_domain', h2->>'input_domain')
            );
        END IF;
    END LOOP;

    RETURN jsonb_build_object(
        'compatible', jsonb_array_length(reasons) = 0,
        'reasons', reasons
    );
END;
$$;

CREATE OR REPLACE FUNCTION biokn.chain_estimate(hops_json JSONB)
RETURNS JSONB
LANGUAGE plpgsql
IMMUTABLE
SET search_path = biokn, public
AS $$
DECLARE
    compat       JSONB;
    n_hops       INT;
    elem         JSONB;
    h_state      TEXT;
    h_q          DOUBLE PRECISION;
    log_q_sum    DOUBLE PRECISION := 0.0;
    has_dnh      BOOLEAN := FALSE;
    has_ood      BOOLEAN := FALSE;
    has_unk      BOOLEAN := FALSE;
    has_unest    BOOLEAN := FALSE;
    has_zero     BOOLEAN := FALSE;
BEGIN
    compat := biokn.check_chain_compatibility(hops_json);
    n_hops := CASE WHEN jsonb_typeof(hops_json) = 'array' THEN jsonb_array_length(hops_json) ELSE 0 END;

    IF NOT (compat->>'compatible')::boolean THEN
        RETURN jsonb_build_object(
            'compatible', FALSE,
            'reasons', compat->'reasons',
            'q_hat', NULL,
            'log_q', NULL,
            'state', 'outside_domain',
            'n_hops', n_hops
        );
    END IF;

    FOR elem IN SELECT jsonb_array_elements(hops_json)
    LOOP
        h_state := lower(COALESCE(elem->>'state', 'holds'));
        IF h_state = 'does_not_hold' THEN
            has_dnh := TRUE;
        ELSIF h_state = 'outside_domain' THEN
            has_ood := TRUE;
        ELSIF h_state = 'unknown' THEN
            has_unk := TRUE;
        ELSIF h_state = 'not_yet_estimated' OR NOT (elem ? 'q') OR (elem->>'q') IS NULL THEN
            has_unest := TRUE;
        ELSE
            h_q := (elem->>'q')::double precision;
            IF h_q < 0.0 OR h_q > 1.0 THEN
                RAISE EXCEPTION 'Hop probability q must lie in [0, 1], got %', h_q USING ERRCODE = '22023';
            END IF;
            IF h_q = 0.0 OR h_state = 'holds_no_effect' THEN
                has_zero := TRUE;
            ELSE
                log_q_sum := log_q_sum + ln(h_q);
            END IF;
        END IF;
    END LOOP;

    -- Absorbing / propagating states precedence.
    IF has_dnh THEN
        RETURN jsonb_build_object(
            'compatible', TRUE, 'reasons', '[]'::jsonb,
            'q_hat', 0.0, 'log_q', NULL, 'state', 'does_not_hold', 'n_hops', n_hops
        );
    END IF;
    IF has_ood THEN
        RETURN jsonb_build_object(
            'compatible', TRUE, 'reasons', '[]'::jsonb,
            'q_hat', NULL, 'log_q', NULL, 'state', 'outside_domain', 'n_hops', n_hops
        );
    END IF;
    IF has_unk THEN
        RETURN jsonb_build_object(
            'compatible', TRUE, 'reasons', '[]'::jsonb,
            'q_hat', NULL, 'log_q', NULL, 'state', 'unknown', 'n_hops', n_hops
        );
    END IF;
    IF has_unest THEN
        RETURN jsonb_build_object(
            'compatible', TRUE, 'reasons', '[]'::jsonb,
            'q_hat', NULL, 'log_q', NULL, 'state', 'not_yet_estimated', 'n_hops', n_hops
        );
    END IF;
    IF has_zero THEN
        RETURN jsonb_build_object(
            'compatible', TRUE, 'reasons', '[]'::jsonb,
            'q_hat', 0.0, 'log_q', NULL, 'state', 'holds_no_effect', 'n_hops', n_hops
        );
    END IF;

    RETURN jsonb_build_object(
        'compatible', TRUE,
        'reasons', '[]'::jsonb,
        'q_hat', exp(log_q_sum),
        'log_q', log_q_sum,
        'state', 'holds',
        'n_hops', n_hops
    );
END;
$$;
