# 3M-BioKN Benchmark Tasks

This directory contains self-contained task definitions, ground-truth labels, training examples (where applicable), and fixed subset indices for all 10 benchmarks evaluated in the 3M-BioKN paper (matching Supplementary Table S1).

## Benchmark Overview

| ID | Benchmark | Dimension | Metric | Evaluated / Pool | Items (Eval) | Items (Pool) | Primary & Curated Sources |
|---|---|---|---|---:|---:|---:|---|
| `P1` | PerturbQA | Perturbation (P) | Per-gene AUROC (`auc_per_gene`) | 200 / 665 | 1,778 pairs | 5,641 pairs | Wu et al. (2025); Replogle et al. (2022) |
| `P2` | Knockdown identification | Perturbation (P) | Top-1 accuracy (5-way) | 200 / 200 | 1,000 candidates | 1,000 candidates | Huang et al. (2025) X-Atlas/Orion HCT116 |
| `P3` | Compound response | Perturbation (P) | Pooled AUROC | 199 / 199 | 199 compounds | 199 compounds | Srivatsan et al. (2020) via Chem-PerturBridge (Szałata et al., 2026); Hadjikyriacou et al. (2025) DRUG-seq |
| `M1` | ProteinGym | Modality (M) | Official hierarchical Spearman | 210 / 210 | 8,383 variants | 8,383 variants | Notin et al. (2023) (53 human DMS assays) |
| `M2` | Mutation--interaction | Modality (M) | Pooled AUROC | 200 / 300 | 474 pairs | 692 pairs | Sahni et al. (2015); Fragoza et al. (2019) via MutPred-PPI (Stewart et al., 2025) |
| `M3H` | Methionine oxidation (`M3`) | Modality (M) | Per-question pairwise concordance | 200 / 200 | 1,293 sites | 1,293 sites | Walker et al. (2019) *PNAS* (HR-SPROX) |
| `S1` | TrIP-seq | Scale (S) | Pairwise accuracy | 200 / 1,000 | 200 pairs | 1,000 pairs | Floor and Doudna (2016) *eLife* |
| `S2` | TFIso1 | Scale (S) | Question-equal weighted AUROC | 89 / 89 | 1,366 pairs | 1,366 pairs | Lambourne et al. (2025) *Molecular Cell* 85(7):1445--1466.e13 |
| `S3` | Exon usage | Scale (S) | Per-question AUROC | 200 / 200 | 1,228 exons | 1,228 exons | ENCODE Project Consortium (2020) (Jurkat) |
| `3M-Chain` | Integrated 3M-Chain | P + M + S | Joint 16-way + stepwise P / S / M acc. | 97 / 97 | 388 candidates | 388 candidates | Multi-context CRISPRi/KO (Replogle 2022; Nadig 2025; Huang 2025; GSE295214; GSE345058) + ENCODE PSI + Walker et al. (2019) |

## Task File Notes

- **P1 (`PerturbQA`)**: `P1/test_pairs.parquet` retains all 23,212 test-split knockdown--gene pairs across 4,118 downstream genes from the official PerturbQA split; following the official per-gene AUROC definition, the 665 downstream genes exhibiting both positive and negative test knockdowns constitute the qualifying benchmark pool (`P1/questions.jsonl`: 665 questions, **5,641 pairs**), from which 200 questions (**1,778 pairs**, `P1/subset_P1.json`, seed `20261117`) are evaluated.
- **M1 (`ProteinGym`)**: `M1/questions.jsonl` and `M1/answers.parquet` cover all **53** human DMS test assays (210 questions, 8,383 substitutions across 43 proteins). `M1/assay_test.json` contains curated primary-publication readout annotations for the **45** non-Tsuboyama assays; the remaining 8 assays are Mega-scale folding stability scans from Tsuboyama et al. (2023, *Nature* 620:434--444), whose readout descriptions are embedded directly in `M1/questions.jsonl` and [`../prompts/M1.jsonl.gz`](../prompts/prompt_templates.md).
- **M3 (`M3H`)**: Machine task key `M3H` corresponds to benchmark **M3** (Methionine oxidation, native-lysate HR-SPROX) in the paper. `M3H/train_examples.parquet` holds the 30 disjoint training-example proteins included in the prompt for all settings except the model-alone control.
- **Subsampled Benchmarks (`P1`, `M2`, `S1`)**: Fixed subset files (`P1/subset_P1.json`, `M2/subset_M2.json`, `S1/subset_S1.json`) record the pre-specified 200-question subsets (seed `20261117` for P1 and M2; indices `0--199` of seed `20261109` for S1). Full-pool fixed-pipeline predictions supporting Supplementary Tables S6b and S7 are archived in [`../../results/`](../../results/README.md).

## Leakage Prevention

All leakage-exclusion rules enforced during evaluation are declared explicitly in [`../benchmark_masks.json`](../benchmark_masks.json). Machine-readable file lists, item counts, and citations are recorded in [`tasks_manifest.json`](tasks_manifest.json).
