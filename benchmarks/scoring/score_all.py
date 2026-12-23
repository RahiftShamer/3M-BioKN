#!/usr/bin/env python3
"""Standalone offline evaluator reproducing Paper Table 2 (162 cells),
3M-Chain (32 cells), targeted/cross-property/counterfactual ablations,
hyperparameter sweeps, and fixed-pipeline controls.

Reads ONLY local files inside benchmarks/tasks/ and results/predictions/,
requiring no database connection and no external API calls.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[2]
TASKS_DIR = REPO_ROOT / "benchmarks" / "tasks"
RESULTS_DIR = REPO_ROOT / "results"
PRED_DIR = RESULTS_DIR / "predictions"

EX_ORDER = ["P1", "P2", "P3", "M1", "M2", "M3H", "S1", "S2", "S3"]
MODEL_ORDER = ["iquest_q1", "deepseek_flash", "glm_5_3_flash"]
P2_MAIN_ARMS = ["none", "primekg", "hetionet", "optimuskg", "3m_biokn", "3m_biokn_noP"]
SEED_P2_NOISE = 20261111


def r3(x: float) -> str:
    return str(Decimal(str(x)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def load_gz_jsonl(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def group_by_arm_qi(records: list[dict[str, Any]]) -> dict[str, dict[int, dict[str, Any]]]:
    out: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for rec in records:
        out[rec["arm"]][int(rec["qi"])] = rec
    return dict(out)


# =============================================================================
# Core Metric Functions (self-contained, exact match with official evaluation)
# =============================================================================
def auc_per_gene(keys: list[tuple[str, str]], pred: np.ndarray, true: np.ndarray) -> float:
    groups: dict[str, list[int]] = defaultdict(list)
    for i, (_, gene) in enumerate(keys):
        groups[gene].append(i)
    scores: list[float] = []
    for idx in groups.values():
        ts = true[idx]
        if ts.sum() == 0 or ts.sum() == len(ts):
            continue
        scores.append(float(roc_auc_score(ts, pred[idx])))
    return float(np.mean(scores))


def weighted_auroc(y: np.ndarray, s: np.ndarray, w: np.ndarray) -> float:
    _, vi = np.unique(s, return_inverse=True)
    nv = int(vi.max()) + 1
    pw = np.bincount(vi, weights=w * y, minlength=nv)
    nw = np.bincount(vi, weights=w * (1 - y), minlength=nv)
    below = np.cumsum(nw) - nw
    p_tot, n_tot = pw.sum(), nw.sum()
    return float((pw * (below + 0.5 * nw)).sum() / (p_tot * n_tot)) if p_tot > 0 and n_tot > 0 else float("nan")


def pairwise_concordance(y: np.ndarray, s: np.ndarray) -> float:
    y_arr, s_arr = np.asarray(y, dtype=float), np.asarray(s, dtype=float)
    dy = y_arr[:, None] - y_arr[None, :]
    ds = s_arr[:, None] - s_arr[None, :]
    iu = np.triu_indices(len(y_arr), 1)
    dy, ds = dy[iu], ds[iu]
    mask = dy != 0
    if not mask.any():
        return float("nan")
    vals = np.where(ds[mask] * dy[mask] > 0, 1.0, np.where(ds[mask] == 0, 0.5, 0.0))
    return float(vals.mean())


def official_proteingym_spearman(df_exp: pd.DataFrame) -> float:
    return float(df_exp.groupby(["cat", "acc"])["rho"].mean().groupby(level=0).mean().mean())


# =============================================================================
# Per-Benchmark Scorers
# =============================================================================
def score_p1(by_arm: dict[str, dict[int, dict[str, Any]]], qis: list[int] | None = None) -> dict[str, float]:
    qs = [json.loads(line) for line in open(TASKS_DIR / "P1" / "questions.jsonl", encoding="utf-8")]
    sub_qis = qis if qis is not None else json.load(open(TASKS_DIR / "P1" / "subset_P1.json"))["qis"]
    lab = pd.read_parquet(TASKS_DIR / "P1" / "test_pairs.parquet").set_index(["pert", "gene"])["label"]
    out: dict[str, float] = {}
    for arm, amap in by_arm.items():
        keys, preds, trues = [], [], []
        for qi in sub_qis:
            if qi not in amap:
                continue
            gene = qs[qi]["gene"]
            perts = qs[qi]["perturbations"]
            pred = amap[qi].get("pred") or {}
            for p in perts:
                keys.append((p, gene))
                preds.append(float(pred.get(p, 0.5)))
                trues.append(int(lab[(p, gene)]))
        out[arm] = auc_per_gene(keys, np.asarray(preds, float), np.asarray(trues, int))
    return out


def score_p2(
    by_arm: dict[str, dict[int, dict[str, Any]]],
    use_main_noise: bool = True,
    qis: list[int] | None = None,
) -> dict[str, float]:
    qs = json.load(open(TASKS_DIR / "P2" / "questions.json", encoding="utf-8"))
    n = len(qs)
    rng = np.random.default_rng(SEED_P2_NOISE)
    noise_main = {a: [rng.random(5) * 1e-9 for _ in range(n)] for a in P2_MAIN_ARMS}
    out: dict[str, float] = {}
    for arm, amap in by_arm.items():
        use_qis = sorted(amap.keys()) if qis is None else qis
        arm_noise = noise_main[arm] if (use_main_noise and arm in noise_main) else noise_main["3m_biokn"]
        hits = []
        for qi in use_qis:
            q = qs[qi]
            pred = amap[qi].get("pred") or {}
            vals = np.array([float(pred.get(s, 0.2)) for s in q["cand_sym"]]) + arm_noise[qi]
            hits.append(float(int(np.argmax(vals)) == q["cand_sym"].index(q["answer_sym"])))
        out[arm] = float(np.mean(hits))
    return out


def score_p3(by_arm: dict[str, dict[int, dict[str, Any]]]) -> dict[str, float]:
    meta = json.load(open(TASKS_DIR / "P3" / "questions_199.json", encoding="utf-8"))
    y = np.array([int(x["y"]) for x in meta])
    out: dict[str, float] = {}
    for arm, amap in by_arm.items():
        scores = np.array([
            0.5 if amap[qi].get("pred") is None else float(amap[qi]["pred"]["strong"])
            for qi in range(len(meta))
        ])
        out[arm] = float(roc_auc_score(y, scores))
    return out


def score_m1(by_arm: dict[str, dict[int, dict[str, Any]]]) -> dict[str, float]:
    qs = [json.loads(line) for line in open(TASKS_DIR / "M1" / "questions.jsonl", encoding="utf-8")]
    ans_df = pd.read_parquet(TASKS_DIR / "M1" / "answers.parquet")
    items = {}
    for qi, q in enumerate(qs):
        aa = ans_df[(ans_df["DMS_id"] == q["dms_id"]) & (ans_df["batch"] == q["batch"])].set_index("mutant")
        mapping = {s["canonical"]: s["mutant"] for s in q["substitutions"]}
        keys = list(mapping.keys())
        items[qi] = {
            "keys": keys,
            "dms": q["dms_id"],
            "acc": q["accession"],
            "cat": q["coarse_selection_type"],
            "s": aa.loc[[mapping[k] for k in keys], "DMS_score"].values,
        }
    out: dict[str, float] = {}
    for arm, amap in by_arm.items():
        rows = []
        for qi, t in items.items():
            pred = (amap.get(qi) or {}).get("pred") or {}
            p = np.array([float(pred.get(k, 0.5)) for k in t["keys"]], dtype=float)
            const = bool(np.allclose(p, p[0]))
            rho = 0.0 if const else float(pd.Series(p).corr(pd.Series(t["s"]), method="spearman"))
            rows.append({"dms": t["dms"], "acc": t["acc"], "cat": t["cat"], "rho": rho})
        df_exp = pd.DataFrame(rows).groupby(["dms", "acc", "cat"], as_index=False)["rho"].mean()
        out[arm] = official_proteingym_spearman(df_exp)
    return out


def score_m2(by_arm: dict[str, dict[int, dict[str, Any]]]) -> dict[str, float]:
    q_df = pd.read_parquet(TASKS_DIR / "M2" / "questions.parquet")
    sub_qis = set(json.load(open(TASKS_DIR / "M2" / "subset_M2.json"))["qis"])
    q_df = q_df[q_df["qi"].isin(sub_qis)].reset_index(drop=True)
    y = q_df["Y2H_score"].values.astype(int)
    out: dict[str, float] = {}
    for arm, amap in by_arm.items():
        s = np.array([
            float(((amap.get(int(q)) or {}).get("pred") or {}).get(p, 0.5))
            for q, p in zip(q_df["qi"], q_df["psym"])
        ])
        out[arm] = float(roc_auc_score(y, s))
    return out


def score_m3h(by_arm: dict[str, dict[int, dict[str, Any]]]) -> dict[str, float]:
    q_df = pd.read_parquet(TASKS_DIR / "M3H" / "questions.parquet")
    qs = sorted(int(q) for q in q_df["qi"].unique())
    grp = {q: q_df[q_df["qi"] == q].sort_values("pos") for q in qs}
    out: dict[str, float] = {}
    for arm, amap in by_arm.items():
        vals = []
        for q in qs:
            rec = amap.get(q) or {}
            pred = rec.get("pred")
            if pred is None:
                pred = rec.get("partial_pred") or {}
            scores = [float(pred.get(f"M{p}", 0.5)) for p in grp[q]["pos"]]
            vals.append(pairwise_concordance(grp[q]["y"].values, np.asarray(scores, float)))
        out[arm] = float(np.nanmean(vals))
    return out


def score_s1(by_arm: dict[str, dict[int, dict[str, Any]]]) -> dict[str, float]:
    q_df = pd.read_parquet(TASKS_DIR / "S1" / "questions.parquet").sort_values("qi").reset_index(drop=True)
    gold = {int(r.qi): ("A" if int(r.y) == 1 else "B") for r in q_df.itertuples()}
    sub_qis = json.load(open(TASKS_DIR / "S1" / "subset_S1.json"))["qis"]
    out: dict[str, float] = {}
    for arm, amap in by_arm.items():
        vals = []
        for qi in sub_qis:
            pred = amap[qi].get("pred")
            vals.append(0.5 if pred is None else float(pred["answer"] == gold[qi]))
        out[arm] = float(np.mean(vals))
    return out


def score_s2(by_arm: dict[str, dict[int, dict[str, Any]]]) -> dict[str, float]:
    q_df = pd.read_parquet(TASKS_DIR / "S2" / "questions.parquet").reset_index(drop=True)
    y = q_df["retained"].values.astype(int)
    nq = q_df.groupby("qi")["qi"].transform("size").values
    w0 = 1.0 / nq
    out: dict[str, float] = {}
    for arm, amap in by_arm.items():
        s = np.array([
            float(((amap.get(int(q)) or {}).get("pred") or {}).get(p, 0.5))
            for q, p in zip(q_df["qi"], q_df["partner"])
        ])
        out[arm] = weighted_auroc(y, s, w0)
    return out


def score_s3(by_arm: dict[str, dict[int, dict[str, Any]]]) -> dict[str, float]:
    q_df = pd.read_parquet(TASKS_DIR / "S3" / "questions.parquet")
    qs = sorted(int(q) for q in q_df["qi"].unique())
    grp = {q: q_df[q_df["qi"] == q] for q in qs}
    out: dict[str, float] = {}
    for arm, amap in by_arm.items():
        vals = []
        for q in qs:
            g = grp[q]
            pred = (amap.get(q) or {}).get("pred") or {}
            s = np.array([float(pred.get(lbl, 0.5)) for lbl in g["label"]])
            vals.append(float(roc_auc_score(g["y"].values, s)))
        out[arm] = float(np.nanmean(vals))
    return out


def score_3m_chain(by_arm: dict[str, dict[int, dict[str, Any]]]) -> dict[str, dict[str, float]]:
    q_df = pd.read_parquet(TASKS_DIR / "3M_Chain" / "questions.parquet")
    c_df = pd.read_parquet(TASKS_DIR / "3M_Chain" / "candidates.parquet")
    lab = {(int(r.qi), str(r.gene)): (str(r.e_hi), str(r.m_plus)) for r in c_df.itertuples()}
    out: dict[str, dict[str, float]] = {}
    for arm, amap in by_arm.items():
        ps, ss, ms, js = [], [], [], []
        for q in q_df.itertuples():
            rec = amap[int(q.qi)]
            pred = rec.get("pred")
            if pred:
                p_ok = float(pred["gene"] == q.target)
                e_hi, m_plus = lab[(int(q.qi), pred["gene"])]
                s_ok = float(pred["exon"] == e_hi)
                m_ok = float(pred["site"] == m_plus)
                j_ok = float(p_ok and s_ok and m_ok)
            else:
                p_ok, s_ok, m_ok, j_ok = 0.25, 0.5, 0.5, 0.0625
            ps.append(p_ok)
            ss.append(s_ok)
            ms.append(m_ok)
            js.append(j_ok)
        out[arm] = {
            "joint": float(np.mean(js)),
            "P": float(np.mean(ps)),
            "S": float(np.mean(ss)),
            "M": float(np.mean(ms)),
        }
    return out


SCORERS = {
    "P1": score_p1,
    "P2": score_p2,
    "P3": score_p3,
    "M1": score_m1,
    "M2": score_m2,
    "M3H": score_m3h,
    "S1": score_s1,
    "S2": score_s2,
    "S3": score_s3,
}


# =============================================================================
# Fixed-Pipeline Control Verification (same-question subsets)
# =============================================================================
def score_fixed_pipeline() -> dict[str, dict[str, float]]:
    results: dict[str, dict[str, float]] = {}

    qs_p1 = [json.loads(line) for line in open(TASKS_DIR / "P1" / "questions.jsonl", encoding="utf-8")]
    sub_p1 = json.load(open(TASKS_DIR / "P1" / "subset_P1.json"))["qis"]
    sub_genes = {qs_p1[qi]["gene"] for qi in sub_p1}
    lab_p1 = pd.read_parquet(TASKS_DIR / "P1" / "test_pairs.parquet").set_index(["pert", "gene"])["label"]
    fp_p1 = load_gz_jsonl(PRED_DIR / "fixed_pipeline" / "P1.jsonl.gz")
    by_arm_p1: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in fp_p1:
        if rec["gene"] in sub_genes:
            by_arm_p1[rec["arm"]].append(rec)
    results["P1"] = {}
    for arm, recs in by_arm_p1.items():
        keys, preds, trues = [], [], []
        for rec in recs:
            pmap = rec.get("preds") or {}
            for p in rec["perts"]:
                keys.append((p, rec["gene"]))
                preds.append(float(pmap.get(p, 0.5)))
                trues.append(int(lab_p1[(p, rec["gene"])]))
        results["P1"][arm] = auc_per_gene(keys, np.asarray(preds, float), np.asarray(trues, int))

    for ex in ["P2", "P3", "M2", "M3H", "S1", "S2", "S3"]:
        recs = load_gz_jsonl(PRED_DIR / "fixed_pipeline" / f"{ex}.jsonl.gz")
        by_arm: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
        for rec in recs:
            parsed = rec.get("parsed") or {}
            if ex == "P3":
                pred = {"strong": float(parsed["strong"])} if "strong" in parsed else None
            elif ex == "S1":
                pred = {"answer": parsed["answer"]} if parsed.get("answer") else None
            else:
                pred = parsed
            by_arm[rec["arm"]][int(rec["qi"])] = {"pred": pred}
        results[ex] = SCORERS[ex](dict(by_arm))

    qs_m1 = [json.loads(line) for line in open(TASKS_DIR / "M1" / "questions.jsonl", encoding="utf-8")]
    qid_to_qi = {q["qid"]: qi for qi, q in enumerate(qs_m1)}
    recs_m1 = load_gz_jsonl(PRED_DIR / "fixed_pipeline" / "M1.jsonl.gz")
    by_arm_m1: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for rec in recs_m1:
        by_arm_m1[rec["arm"]][qid_to_qi[rec["qid"]]] = {"pred": rec.get("pred") or {}}
    results["M1"] = score_m1(dict(by_arm_m1))

    return results


# =============================================================================
# Ablation, Counterfactual & Hyperparameter Evaluation
# =============================================================================
def score_ablations() -> dict[str, Any]:
    out: dict[str, Any] = {
        "bioabl": {},
        "cross_property_xabl": {},
        "counterfactuals": {},
        "representation_ladders": {},
        "hyperparameters": {},
    }

    for ex in ["P2", "M3H", "S3"]:
        recs = load_gz_jsonl(PRED_DIR / "ablations" / f"bioabl_{ex}.jsonl.gz")
        out["bioabl"][ex] = SCORERS[ex](group_by_arm_qi(recs))
    out["bioabl"]["M1"] = score_m1(group_by_arm_qi(load_gz_jsonl(PRED_DIR / "ablations" / "m1_parts.jsonl.gz")))

    for ex in ["P2", "M1", "S3"]:
        recs = load_gz_jsonl(PRED_DIR / "ablations" / f"xabl_{ex}.jsonl.gz")
        out["cross_property_xabl"][ex] = SCORERS[ex](group_by_arm_qi(recs))

    out["counterfactuals"]["M1_shuffle"] = score_m1(
        group_by_arm_qi(load_gz_jsonl(PRED_DIR / "ablations" / "m1_shuffle.jsonl.gz"))
    )
    swap_recs = group_by_arm_qi(load_gz_jsonl(PRED_DIR / "ablations" / "p2_swap.jsonl.gz"))
    out["counterfactuals"]["P2_swap_200q"] = score_p2(swap_recs, use_main_noise=False)

    out["representation_ladders"]["P2_rand"] = score_p2(
        group_by_arm_qi(load_gz_jsonl(PRED_DIR / "ablations" / "p2_rand.jsonl.gz")), use_main_noise=False
    )
    out["representation_ladders"]["P2_step"] = score_p2(
        group_by_arm_qi(load_gz_jsonl(PRED_DIR / "ablations" / "p2_step.jsonl.gz")), use_main_noise=False
    )
    out["representation_ladders"]["P2_step_repr"] = score_p2(
        group_by_arm_qi(load_gz_jsonl(PRED_DIR / "ablations" / "p2_step_repr.jsonl.gz")), use_main_noise=False
    )
    p1_step_recs = group_by_arm_qi(load_gz_jsonl(PRED_DIR / "ablations" / "p1_step.jsonl.gz"))
    p1_step_qis = sorted(next(iter(p1_step_recs.values())).keys())
    p1_main_recs = group_by_arm_qi(load_gz_jsonl(PRED_DIR / "iquest_q1" / "P1.jsonl.gz"))
    p1_ref_100q = score_p1(
        {arm: p1_main_recs[arm] for arm in ("3m_biokn", "train", "3m_biokn_noP")},
        qis=p1_step_qis,
    )
    out["representation_ladders"]["P1_step_100q"] = {
        **p1_ref_100q,
        **score_p1(p1_step_recs, qis=p1_step_qis),
    }

    out["hyperparameters"]["P2_budget_100q"] = {}
    for b in ["10", "20", "30"]:
        brecs = group_by_arm_qi(load_gz_jsonl(PRED_DIR / "ablations" / f"p2_budget_{b}.jsonl.gz"))
        out["hyperparameters"]["P2_budget_100q"][b] = score_p2(brecs, use_main_noise=False)
    out["hyperparameters"]["P2_rerun_200q"] = score_p2(
        group_by_arm_qi(load_gz_jsonl(PRED_DIR / "ablations" / "p2_rerun.jsonl.gz")), use_main_noise=False
    )
    out["hyperparameters"]["P1_train_frac_100q"] = {
        "100%": {
            "3m_biokn": p1_ref_100q["3m_biokn"],
            "train": p1_ref_100q["train"],
        }
    }
    for frac_tag, frac_lbl in [("25", "25%"), ("50", "50%")]:
        frecs = group_by_arm_qi(load_gz_jsonl(PRED_DIR / "ablations" / f"p1_train_{frac_tag}.jsonl.gz"))
        fqis = sorted(next(iter(frecs.values())).keys())
        out["hyperparameters"]["P1_train_frac_100q"][frac_lbl] = score_p1(frecs, qis=fqis)

    return out


# =============================================================================
# Main Verification Entrypoint
# =============================================================================
def main() -> int:
    parser = argparse.ArgumentParser(description="Reproduce all 3M-BioKN paper tables offline.")
    parser.add_argument("--table2-only", action="store_true", help="Score only Paper Table 2 and 3M-Chain.")
    parser.add_argument("--json-out", type=str, default="", help="Optional path to save full recomputed JSON.")
    parser.add_argument("--no-strict", action="store_true", help="Do not exit non-zero on mismatch.")
    args = parser.parse_args()

    exp_t2 = json.load(open(RESULTS_DIR / "expected_table2.json", encoding="utf-8"))
    exp_3m = json.load(open(RESULTS_DIR / "expected_3m_chain.json", encoding="utf-8"))

    t2_matched = 0
    t2_total = 0
    t2_mismatches: list[str] = []
    recomputed_t2: dict[str, Any] = {}

    print("=== Paper Table 2 Reproduction (162 cells: 3 models x 9 benchmarks x 6 settings) ===")
    hdr = f"{'Model':<16} {'Bench':<5} {'None':>6} {'Hetio':>6} {'Prime':>6} {'Optim':>6} {'3M-KN':>6} {'NoProp':>6}  Status"
    print(hdr)
    print("-" * len(hdr))

    for model_id in MODEL_ORDER:
        recomputed_t2[model_id] = {}
        m_exp = exp_t2["models"][model_id]["benchmarks"]
        for ex in EX_ORDER:
            recs = load_gz_jsonl(PRED_DIR / model_id / f"{ex}.jsonl.gz")
            raw_scores = SCORERS[ex](group_by_arm_qi(recs))
            none_key = m_exp[ex]["none_arm_key"]
            abl_key = m_exp[ex]["ablation_arm_key"]
            cols = {
                "none": raw_scores[none_key],
                "hetionet": raw_scores["hetionet"],
                "primekg": raw_scores["primekg"],
                "optimuskg": raw_scores["optimuskg"],
                "3m_biokn": raw_scores["3m_biokn"],
                "without_property": raw_scores[abl_key],
            }
            recomputed_t2[model_id][ex] = {k: round(v, 4) for k, v in cols.items()}
            row_ok = True
            for col_name, val in cols.items():
                t2_total += 1
                got_3dp = r3(round(val, 4))
                want_3dp = m_exp[ex]["scores_3dp"][col_name]
                if got_3dp == want_3dp:
                    t2_matched += 1
                else:
                    row_ok = False
                    t2_mismatches.append(f"{model_id}/{ex}/{col_name}: got={got_3dp} ({val:.6f}) want={want_3dp}")
            status = "EXACT" if row_ok else "DIFF"
            print(
                f"{model_id:<16} {ex:<5} "
                f"{r3(round(cols['none'], 4)):>6} {r3(round(cols['hetionet'], 4)):>6} "
                f"{r3(round(cols['primekg'], 4)):>6} {r3(round(cols['optimuskg'], 4)):>6} "
                f"{r3(round(cols['3m_biokn'], 4)):>6} {r3(round(cols['without_property'], 4)):>6}  {status}"
            )

    print(f"\nTable 2 exact 3-decimal match: {t2_matched}/{t2_total}")
    for msg in t2_mismatches:
        print("  MISMATCH:", msg)

    ch_recs = load_gz_jsonl(PRED_DIR / "iquest_q1" / "3m_chain.jsonl.gz")
    ch_scores = score_3m_chain(group_by_arm_qi(ch_recs))
    ch_matched = 0
    ch_total = 0
    ch_mismatches: list[str] = []

    print("\n=== 3M-Chain Integrated Benchmark Reproduction (32 cells: 8 arms x 4 metrics) ===")
    hdr2 = f"{'Arm':<16} {'Joint':>6} {'P':>6} {'S':>6} {'M':>6}  Status"
    print(hdr2)
    print("-" * len(hdr2))
    arm_display_order = [
        "3m_biokn", "3m_biokn_noM", "3m_biokn_noP", "3m_biokn_noS",
        "optimuskg", "hetionet", "none", "primekg",
    ]
    for arm in arm_display_order:
        row_ok = True
        for met in ["joint", "P", "S", "M"]:
            ch_total += 1
            got_3dp = r3(round(ch_scores[arm][met], 4))
            want_3dp = exp_3m["arms"][arm][f"{met}_3dp"]
            if got_3dp == want_3dp:
                ch_matched += 1
            else:
                row_ok = False
                ch_mismatches.append(f"3M-Chain/{arm}/{met}: got={got_3dp} want={want_3dp}")
        status = "EXACT" if row_ok else "DIFF"
        print(
            f"{arm:<16} "
            f"{r3(round(ch_scores[arm]['joint'], 4)):>6} "
            f"{r3(round(ch_scores[arm]['P'], 4)):>6} "
            f"{r3(round(ch_scores[arm]['S'], 4)):>6} "
            f"{r3(round(ch_scores[arm]['M'], 4)):>6}  {status}"
        )
    print(f"\n3M-Chain exact 3-decimal match: {ch_matched}/{ch_total}")
    for msg in ch_mismatches:
        print("  MISMATCH:", msg)

    summary: dict[str, Any] = {
        "table2_exact_matches": f"{t2_matched}/{t2_total}",
        "chain_exact_matches": f"{ch_matched}/{ch_total}",
        "table2": recomputed_t2,
        "3m_chain": {a: {k: round(v, 4) for k, v in d.items()} for a, d in ch_scores.items()},
    }

    if not args.table2_only:
        abl = score_ablations()
        exp_abl = json.load(open(RESULTS_DIR / "expected_ablations.json", encoding="utf-8"))
        abl_matched = abl_total = 0
        abl_mismatches: list[str] = []

        def cmp_dict(prefix: str, got_d: dict[str, float], want_d: dict[str, float]) -> None:
            nonlocal abl_matched, abl_total
            for k, want_v in want_d.items():
                abl_total += 1
                if k not in got_d:
                    abl_mismatches.append(f"{prefix}/{k}: MISSING in recomputed output (want={r3(want_v)})")
                    continue
                if r3(round(got_d[k], 4)) == r3(want_v):
                    abl_matched += 1
                else:
                    abl_mismatches.append(f"{prefix}/{k}: got={r3(round(got_d[k], 4))} want={r3(want_v)}")

        for ex in ["P2", "M3H", "S3", "M1"]:
            cmp_dict(f"bioabl/{ex}", abl["bioabl"][ex], exp_abl["bioabl"][ex])
        for ex in ["P2", "M1", "S3"]:
            cmp_dict(f"xabl/{ex}", abl["cross_property_xabl"][ex], exp_abl["cross_property_xabl"][ex])
        cmp_dict("counterfactual/M1_shuffle", abl["counterfactuals"]["M1_shuffle"], {"3m_biokn_shuffle": exp_abl["counterfactuals"]["M1_shuffle"]["official_spearman_imputed"]})
        cmp_dict("counterfactual/P2_swap", abl["counterfactuals"]["P2_swap_200q"], {"3m_biokn_swap": exp_abl["counterfactuals"]["P2_swap_200q"]["top1_3m_biokn_swap"]})
        cmp_dict("ladder/P2_rand", abl["representation_ladders"]["P2_rand"], {"3m_biokn_rand": exp_abl["representation_ladders"]["P2_rand"]})
        cmp_dict("ladder/P2_step", abl["representation_ladders"]["P2_step"], exp_abl["representation_ladders"]["P2_step"])
        cmp_dict("ladder/P2_step_repr", abl["representation_ladders"]["P2_step_repr"], exp_abl["representation_ladders"]["P2_step_repr"])
        cmp_dict("ladder/P1_step", abl["representation_ladders"]["P1_step_100q"], exp_abl["representation_ladders"]["P1_step_100q"])
        for b in ["10", "20", "30"]:
            cmp_dict(f"hyper/P2_budget_{b}", abl["hyperparameters"]["P2_budget_100q"][b], exp_abl["hyperparameters"]["P2_budget_100q"][b])
        cmp_dict("hyper/P2_rerun", abl["hyperparameters"]["P2_rerun_200q"], exp_abl["hyperparameters"]["P2_rerun_200q"])
        for frac in ["25%", "50%", "100%"]:
            cmp_dict(f"hyper/P1_train_{frac}", abl["hyperparameters"]["P1_train_frac_100q"][frac], exp_abl["hyperparameters"]["P1_train_frac_100q"][frac])

        print(f"\nAblations & hyperparameters exact 3-decimal match: {abl_matched}/{abl_total}")
        for msg in abl_mismatches:
            print("  MISMATCH:", msg)

        fp = score_fixed_pipeline()
        exp_fp = json.load(open(RESULTS_DIR / "expected_fixed_pipeline.json", encoding="utf-8"))
        fp_matched = fp_total = 0
        fp_mismatches: list[str] = []
        for ex in EX_ORDER:
            for arm, want_3dp in exp_fp["benchmarks"][ex]["scores_3dp"].items():
                fp_total += 1
                val = fp[ex][arm]
                got_3dp = r3(val) if ex == "M3H" else r3(round(val, 4))
                if got_3dp == want_3dp:
                    fp_matched += 1
                else:
                    fp_mismatches.append(f"fixed_pipeline/{ex}/{arm}: got={got_3dp} want={want_3dp}")
        print(f"Fixed-pipeline exact 3-decimal match: {fp_matched}/{fp_total}")
        for msg in fp_mismatches:
            print("  MISMATCH:", msg)

        summary["ablations_exact_matches"] = f"{abl_matched}/{abl_total}"
        summary["fixed_pipeline_exact_matches"] = f"{fp_matched}/{fp_total}"
        summary["ablations"] = abl
        summary["fixed_pipeline"] = {ex: {a: round(v, 4) for a, v in d.items()} for ex, d in fp.items()}

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    ok = (t2_matched == t2_total == 162) and (ch_matched == ch_total == 32)
    if not args.table2_only:
        ok = (
            ok
            and (abl_total > 0 and abl_matched == abl_total)
            and (fp_total > 0 and fp_matched == fp_total == 56)
        )
    if not ok and not args.no_strict:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
