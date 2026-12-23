# 3M-BioKN Official Predictions and Reference Results

This directory bundles all official model prediction archives (`predictions/`, **58,243** per-question records in compact gzipped JSONL format, ~2.5 MB) together with the 4 reference score tables (`expected_*.json`) needed to reproduce the paper's quantitative results offline with zero database download.

## Offline Verification (No `data_a3` Download Required)

```bash
python benchmarks/scoring/score_all.py
```

`score_all.py` reads the ground-truth benchmark slices in [`../benchmarks/tasks/`](../benchmarks/tasks/README.md) and the gzipped prediction archives below, recomputing every metric from scratch and asserting exact 3-decimal agreement across all **293** reference cells (`162 + 32 + 43 + 56`) in the 4 reference JSON files.

## Reference Score Files

| File | Contents | Paper / Supplement Coverage |
|---|---|---|
| [`expected_table2.json`](expected_table2.json) | All **162** primary agent scores (3 models × 9 single-property benchmarks × 6 settings), plus model-alone (`pure_none`) baselines for P1 and M3H | Main Table 2, Fig. 2a,d,g,i,j, Table S4, Table S6a |
| [`expected_3m_chain.json`](expected_3m_chain.json) | All **32** primary 3M-Chain scores (8 arms × 4 metrics: Joint, P, S, M) across 97 questions (40 genes, 6 cell lines, IQuest-Q1), plus conditional accuracies (`S_given_P`, `M_given_P`) and paired 95% bootstrap CIs (by question and by gene) | Main Section 4.3, Fig. 2c, Table S9 |
| [`expected_ablations.json`](expected_ablations.json) | All **43** reference metrics covering targeted biological ablations (`bioabl`), cross-property ablations (`cross_property_xabl`), counterfactual swaps/rotations (`counterfactuals`), representation ladders (`representation_ladders`), and hyperparameter sweeps (`hyperparameters`: tool budgets 10/20/30, independent rerun, 25%/50%/100% training fractions) for IQuest-Q1 | Main Section 4.3--4.4, Fig. 2e,f,h, Table S8, Supplementary Section D |
| [`expected_fixed_pipeline.json`](expected_fixed_pipeline.json) | All **56** fixed-pipeline retrieval control scores evaluated with IQuest-Q1 on the exact same question subsets as Paper Table 2 (including both `none` and `train` tiers on P1 and M3H) | Main Section 4.2, Table S5 |

## Prediction Archives Layout (`predictions/`)

| Subdirectory | Files | Rows | Description |
|---|---:|---:|---|
| `predictions/iquest_q1/` | 10 | 11,364 | IQuest-Q1 agent predictions across all 9 single-property benchmarks (`P1`--`S3`) plus `3m_chain.jsonl.gz` (97 questions × 8 arms = 776 rows) |
| `predictions/deepseek_flash/` | 9 | 10,588 | DeepSeek-Flash (`DeepSeek-V4.1-Flash-1017`) agent predictions across all 9 single-property benchmarks |
| `predictions/glm_5_3_flash/` | 9 | 10,588 | GLM-5.3-Flash (`glm-5.3-flash`) agent predictions across all 9 single-property benchmarks |
| `predictions/ablations/` | 19 | 6,460 | IQuest-Q1 targeted biological ablations (`bioabl_*`, `m1_parts`), cross-property ablations (`xabl_*`), counterfactuals (`p2_swap`, `m1_shuffle`), representation ladders (`p1_step`, `p2_step*`, `p2_rand`), and hyperparameter sweeps (`p2_budget_*`, `p2_rerun`, `p1_train_*`) |
| `predictions/fixed_pipeline/` | 9 | 19,243 | IQuest-Q1 fixed-pipeline retrieval predictions across all 9 single-property benchmarks. For the three subsampled tasks, these archives contain the **full unsubsampled pools** (`P1`: 665 questions × 7 arms = 4,655 rows; `M2`: 300 × 6 = 1,800 rows; `S1`: 1,000 × 6 = 6,000 rows), supporting **Table S5** (matched 200-question subsets), **Table S6b** (full-pool scores), and **Table S7** (10 / 100 / 1,000-draw subsampling robustness) |
| **Total** | **56** | **58,243** | **39,000 agentic + 19,243 fixed-pipeline predictions** |

## Arm-Key Legend

Each line in `predictions/*/*.jsonl.gz` is a compact JSON record containing `arm`, `qi` (question index), parsed prediction fields, and summary metadata. Common arm keys:

- `3m_biokn`: Full 3M-BioKN network under the benchmark's leakage mask.
- `3m_biokn_noP`, `3m_biokn_noM`, `3m_biokn_noS`: Property ablations removing perturbation, modality, or scale data, respectively.
- `hetionet`, `primekg`, `optimuskg`: Rival biomedical KGs evaluated under the identical 7-tool interface and domain scope.
- `none`: No network or graph (on `P1` and `M3H`, `none` is the model-alone tier without benchmark training examples, whereas `train` includes the benchmark's training examples and maps to the `None` column of Paper Table 2).
- Targeted/structural ablation arms (in `predictions/ablations/`): `3m_biokn_noStruct`, `3m_biokn_noHom`, `3m_biokn_noAnno`, `3m_biokn_noPSI`, `3m_biokn_singleK562`, `3m_biokn_fullR`, `3m_biokn_noEff`, `3m_biokn_noEffR`, `3m_biokn_noNull`, `3m_biokn_noCell`, `3m_biokn_triple`, `3m_biokn_tripleR`, `3m_biokn_rand`, `3m_biokn_swap`, `3m_biokn_shuffle`.
