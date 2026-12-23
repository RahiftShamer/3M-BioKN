# 3M-BioKN: A Knowledge Network as Symbolic Memory for Biomedical AI Agents

[![Code License: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)
[![Data Collection License: CC BY-NC-SA 4.0](https://img.shields.io/badge/Data-CC%20BY--NC--SA%204.0-lightgrey.svg)](LICENSE-DATA)
[![Data Provenance](https://img.shields.io/badge/Provenance-Audited-brightgreen.svg)](DATA_LICENSES.md)
[![PostgreSQL 16](https://img.shields.io/badge/PostgreSQL-16-336791.svg)](docker-compose.yml)
[![DuckDB](https://img.shields.io/badge/DuckDB-Zero--Install-FFF000.svg)](biokn/backends/duckdb_backend.py)
[![Hugging Face Dataset](https://img.shields.io/badge/HuggingFace-rahift%2F3M--BioKN-FFD21E.svg)](https://huggingface.co/datasets/rahift/3M-BioKN)
[![Zenodo DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25567724-blue.svg)](https://doi.org/10.5281/zenodo.25567724)

**3M-BioKN** is a neuro-symbolic biomedical knowledge network that extends conventional triple-based knowledge graphs along three biological dimensions (**3M**):

- **Multi-Perturbation (P)**: Relations are modeled as context- and regime-dependent effect functions $f_r(z)$ with two-layer uncertainty $Q_r = (1 - p_r)\delta_\dagger + p_r Q_r^+$ (Eq. 2) and five explicit states distinguishing *measured null effect* ($f_r(z)=0$) from *out-of-domain* and *untested/unknown* (Eq. 3), backed by **79** frozen CRISPRi/KO perturbation screens (`128,547` profiles across `45` cell contexts; `78` verified screens covering `128,330` profiles in Paper Table 1) and **720,216** LINCS L1000 compound signatures (`34,419` compound rows in `lincs_compounds.parquet`; `34,418` active compounds in Paper Section 3.2).
- **Multi-Modal (M)**: Entities carry versioned, provenance-tracked representations $V_{x,k} = \{(\text{content}, \text{source}, \text{version})\}$ spanning **1,411,700** molecular views: `64,440` reviewed UniProt protein sequences, `63,467` AlphaFold DB v6 3D views (`32.55M` per-residue pLDDT, DSSP, and RSA records), `20,491` Ensembl Compara homologous alignments, `8,305` experimental PDB secondary-structure segment mappings, **`126,306`** RNAcentral R2DT RNA 2D structures, and `1,128,691` canonical compound SMILES (`1,108,131` ChEMBL + `20,560` ChEBI).
- **Multi-Scale (S)**: Concepts are positioned on a strict 12-level partial order $(\mathcal{S}, \preceq)$ (e.g., `scale_compare('Pathway', 'Chromosome') = 'INCOMPARABLE'`), separating residues, sites, exons (`1,322,941` exons + `1,262,584` ENCODE baseline PSI measurements across 16 cell lines), transcripts (`646,989` isoforms, `9,811,158` transcript parts), proteins, genes, complexes, pathways, and cells.

Across **10 biomedical tasks** (9 single-property benchmarks across 3 language models + the integrated **3M-Chain** benchmark), the same AI agent always achieves its highest score with 3M-BioKN -- leading the strongest of Hetionet, PrimeKG, and OptimusKG by up to **+0.415** in top-1 accuracy and **+0.420** in joint accuracy, and improving over no network by up to **+0.495** in AUROC.

Evaluated language models:
- **IQuest-Q1** (`arXiv:2610.30949`)
- **DeepSeek-Flash** (`DeepSeek-V4.1-Flash-1017`, 17 October 2026)
- **GLM-5.3-Flash** (`glm-5.3-flash`, 26 August 2026)

<p align="center">
  <img src="assets/fig1_overview.png" alt="Figure 1: 3M-BioKN architecture and AI agent workflow" width="100%">
</p>
<p align="center"><em><b>Figure 1.</b> 3M-BioKN as symbolic memory for a biomedical AI agent: (a) entities and relations around FDXR; (b) multi-perturbation (P), multi-modal (M), and multi-scale (S) design; (c) unified query tools and a real agent reasoning trace.</em></p>

---

## Step 1: 10-Second Offline Paper Reproduction (Zero `data_a3` Download Required)

> **No external database download is needed for Step 1.** This repository (~7 MB total) bundles all 10 benchmark task slices (`benchmarks/tasks/`) and official model predictions (`results/predictions/`, ~5.2 MB combined: **39,000** agentic predictions across IQuest-Q1, DeepSeek-V4.1-Flash-1017, `glm-5.3-flash`, 3M-Chain, and ablations + **19,243** fixed-pipeline predictions, **58,243** total).

Reproduce **all 293 reference cells** -- all **162** cells of Paper Table 2, all **32** cells of 3M-Chain (Fig. 2c / Table S9), **43** targeted/cross-property/counterfactual/representation-ladder/hyperparameter ablation metrics (Fig. 2e,f,h / Table S8 / Supp. Section D), and **56** fixed-pipeline retrieval metrics (Table S5) -- offline with **0.000 diff**:

```bash
pip install numpy pandas scikit-learn pyarrow
python benchmarks/scoring/score_all.py
```

Expected verification summary:
```text
Table 2 exact 3-decimal match: 162/162
3M-Chain exact 3-decimal match: 32/32
Ablations & hyperparameters exact 3-decimal match: 43/43
Fixed-pipeline exact 3-decimal match: 56/56
```

`results/predictions/fixed_pipeline/` also bundles the full unsubsampled pools for PerturbQA (665 questions), Mutation--interaction (300 questions), and TrIP-seq (1,000 isoform pairs) supporting Supplementary Tables S5, S6b, and S7. See [`results/README.md`](results/README.md) for the complete reference-file and prediction-archive guide.

### Paper Table 2 Summary (3M-BioKN vs. Strongest Rival KG & Property Ablation)

| Benchmark (Metric) | IQuest-Q1 (3M-BioKN / Best KG / No Prop) | DeepSeek-Flash (3M-BioKN / Best KG / No Prop) | GLM-5.3-Flash (3M-BioKN / Best KG / No Prop) |
|---|---|---|---|
| PerturbQA (AUROC) | **0.774** / 0.725 / 0.713 | **0.807** / 0.746 / 0.738 | **0.781** / 0.711 / 0.710 |
| Knockdown identification (Top-1) | **0.750** / 0.335 / 0.335 | **0.745** / 0.385 / 0.395 | **0.710** / 0.330 / 0.305 |
| Compound response (AUROC) | **0.875** / 0.836 / 0.815 | **0.890** / 0.816 / 0.823 | **0.862** / 0.790 / 0.754 |
| ProteinGym (Spearman) | **0.396** / 0.259 / 0.272 | **0.430** / 0.325 / 0.336 | **0.419** / 0.306 / 0.309 |
| Mutation--interaction (AUROC) | **0.669** / 0.647 / 0.614 | **0.732** / 0.676 / 0.692 | **0.757** / 0.675 / 0.621 |
| Methionine oxidation (Concordance) | **0.638** / 0.550 / 0.527 | **0.652** / 0.574 / 0.550 | **0.638** / 0.549 / 0.533 |
| TrIP-seq (Accuracy) | **0.670** / 0.565 / 0.535 | **0.670** / 0.580 / 0.555 | **0.680** / 0.605 / 0.530 |
| TFIso1 (AUROC) | **0.683** / 0.536 / 0.577 | **0.735** / 0.557 / 0.562 | **0.670** / 0.590 / 0.517 |
| Exon usage (AUROC) | **0.976** / 0.799 / 0.505 | **0.978** / 0.831 / 0.515 | **0.982** / 0.829 / 0.519 |
| **3M-Chain** (Joint / P / S / M, IQuest-Q1) | **0.527** / **0.686** / **0.969** / **0.763** (Best KG: 0.108 joint) | -- | -- |

---

## Network Scope Reconciliation

To clarify how the open public Parquet release (`data_a3`) relates to Paper Table 1 and Supplementary Table S2:

| Scope | Paper Reference | Entities | Edges | Concept Coverage | Scope Description |
|---|---|---:|---:|---|---|
| **Full live database** | Main Table 1 & §3.2 | 70.6M | ~0.85B | 78 concepts | Full internal PostgreSQL database across all 12 scales, including clinical/genomic-interval layers, inferred non-landmark LINCS edges (~281M), and restricted upstream sources |
| **Frozen eval snapshot** | Table S2 (26 Oct 2026) | 43,353,609 | 225,933,077 | 53 molecular concepts | Unified domain-restricted snapshot (clinical, tissue, genomic-interval, and variant layers removed across all evaluated networks/KGs) |
| **Open public release (`data_a3`)** | [Hugging Face](https://huggingface.co/datasets/rahift/3M-BioKN) & Zenodo [`10.5281/zenodo.25567724`](https://doi.org/10.5281/zenodo.25567724) (`5.93 GiB`) | 3,972,874 | 53,673,202 | 31 populated node tables + 22 sub-gene/aux molecular concepts (`78` in schema) | License-audited open-redistribution Parquet collection (0 restricted, GPL, or internal records) plus `1.32M` exons, `647K` transcripts, `1.26M` ENCODE PSI, `1.41M` molecular views (`126,306` RNA 2D, `32.55M` AlphaFold residue records), `79` perturbation screens (`128,547` profiles), and `720,216` LINCS landmark signatures |

Precision notes matching the paper and supplement:
- **Perturbation screens (`78` vs `79`)**: Main text Table 1 & Section 3.2 report **78** verified screens (`75` CRISPRi + `3` CRISPRko, `128,330` profiles across 45 cell contexts), whereas the frozen evaluation snapshot and `data_a3/perturbation_screens.parquet` retain **79** screens (`128,547` profiles, matching Supplementary Section B.4; `77` `CC-BY-4.0` + `2` Orion `CC-BY-NC-SA-4.0`, including 1 unverified 217-profile screen).
- **LINCS L1000 compounds (`34,418` vs `34,419`)**: Main text Section 3.2 reports `34,418` active compounds, while `data_a3/lincs_compounds.parquet` contains `34,419` rows (including 1 reference/control entry; both `lincs_compounds` and `lincs_signatures` carry `source_license = 'Academic-NC'`).

---

## Data Download (`data_a3`, ~5.93 GiB)

**Step 1 (`score_all.py`) does NOT require downloading `data_a3`.** Download `data_a3` (107 standard Apache Parquet files + `MANIFEST.json`, `5.926 GiB`) only if you want to query 3M-BioKN locally via DuckDB (Mode 2), load it into PostgreSQL 16 (Mode 1), launch the 7-tool MCP server, or run live agent evaluations with `run_agent.py`.

### Option A: Hugging Face Datasets (Recommended — Per-File Download)

```bash
pip install huggingface_hub
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='rahift/3M-BioKN', repo_type='dataset', local_dir='./data_a3')"
export BIOKN_DATA_DIR="$(pwd)/data_a3"
```

Repository: [`https://huggingface.co/datasets/rahift/3M-BioKN`](https://huggingface.co/datasets/rahift/3M-BioKN)

### Option B: Zenodo Permanent Archival DOI

Download `3m_biokn_v1.0_a3.tar` from [`https://doi.org/10.5281/zenodo.25567724`](https://doi.org/10.5281/zenodo.25567724) and extract it directly to `./data_a3/`:

```bash
curl -L "https://zenodo.org/records/25567724/files/3m_biokn_v1.0_a3.tar?download=1" -o 3m_biokn_v1.0_a3.tar
tar -xf 3m_biokn_v1.0_a3.tar
export BIOKN_DATA_DIR="$(pwd)/data_a3"
```

Source code & benchmarks: [`https://github.com/RahiftShamer/3M-BioKN`](https://github.com/RahiftShamer/3M-BioKN) (also archived as `3M-BioKN-v1.0.0-code.tar.gz` under the same Zenodo DOI).

---

## Installation & Dual-Backend Quickstart

Install the `biokn` Python package together with the benchmark and test dependencies (Eq. 1--4 formal schema, Bayesian reasoning library, dual PostgreSQL/DuckDB backends, 7-tool MCP server, scoring, and agent runners):

```bash
pip install -e ".[benchmarks,dev]"
```

### Mode 1: One-Command PostgreSQL 16 (Standard Relational Deployment)

The relational schema in [`sql/`](sql/) implements Eq. 1--4 natively in PostgreSQL 16: partitioned `nodes` and `edges`, 12-level scale partial order with cycle-prevention triggers (`001_enums_and_scales.sql`), two-layer posteriors and batch-closure auditing (`002_core_network.sql`), versioned molecular views, 1.26M ENCODE exon PSI, and normalized perturbation/LINCS tables (`003_attributes_and_views.sql`), plus SQL/PLpgSQL Eq. (4) Bayesian functions (`004_reasoning_functions.sql`).

```bash
# 1. Start PostgreSQL 16 with automatic schema initialization (sql/001..004)
export BIOKN_DATA_DIR="$(pwd)/data_a3"
docker compose up -d

# 2. Load the public Parquet tables from data_a3 into PostgreSQL 16
export BIOKN_PG_DSN="postgresql://biokn:biokn_local_dev@localhost:5432/biokn"
bash scripts/load_postgres.sh "${BIOKN_DATA_DIR}"

# 3. Verify partial-order scale algebra and Eq. (4) SQL functions directly in Postgres
psql "${BIOKN_PG_DSN}" -c "SELECT biokn.scale_compare('Pathway', 'Chromosome');"
# -> INCOMPARABLE
```

> *Note:* `data_a3` distributes standard Parquet tables (no separate PostgreSQL dump file is required). `scripts/load_postgres.sh` loads all 24 relational, dense-perturbation, and LINCS Parquet tables into PostgreSQL 16 while skipping 3 schema-preseeded metadata tables (`concepts`, `scale_levels`, `scale_order`, already seeded by `sql/001_enums_and_scales.sql`) and 3 DuckDB-only lookup helpers (`protein_gene_alias`, `protein_names`, `transcript_genes`).

### Mode 2: Zero-Install DuckDB Backend (Direct Parquet Querying)

Query the exact same `data_a3` Parquet tables directly in Python with zero database server setup:

```python
from biokn.backends import create_backend
from biokn.tools import ToolSuite

backend = create_backend(
    "duckdb",
    data_dir="./data_a3",
    benchmark="P2",   # automatically enforces transparent leakage mask from benchmark_masks.json
    arm="full",
)
tools = ToolSuite(backend)
print(tools.find_entity("CSE1L"))
print(tools.perturbation_results("CSE1L", genes="FDXR"))
backend.close()
```

---

## Executable Eq. (4) Bayesian Reasoning Library (`biokn.reasoning`)

[`biokn/reasoning/`](biokn/reasoning/) provides standalone, numerically audited Python implementations of the Eq. (4) reasoning operators (`combine_studies`, `borrow_estimate`, `chain_estimate`) matching the PostgreSQL functions in [`sql/004_reasoning_functions.sql`](sql/004_reasoning_functions.sql) to `< 1e-12`:

```python
from biokn.reasoning import StudyEvidence, NeighborEvidence, combine_studies, borrow_estimate
from biokn.schema.posterior import RelationState

# Eq. (4a) combine: joint conjugate normal-normal Wakefield ABF
# Opposite-sign studies under the same condition cancel toward the prior rather than inflating posterior odds.
res = combine_studies(
    [
        StudyEvidence(study_id="screen_A", beta=+1.5, se=0.25),
        StudyEvidence(study_id="screen_B", beta=-1.5, se=0.25),
    ],
    prior_pi=0.10,
    prior_w=0.25,
)
assert abs(res.mu_post) < 1e-12 and res.p_r < 0.10

# Eq. (4b) borrow: biological-similarity weighting with missing-neighbor exclusion
b = borrow_estimate(
    neighbors=[
        NeighborEvidence(neighbor_id="CellLine:GM12878", q=0.92, correlation=0.4428),
        NeighborEvidence(neighbor_id="CellLine:K562",    q=0.89, correlation=0.4341),
        NeighborEvidence(neighbor_id="CellLine:HeLa",    q=0.12, correlation=0.3246),
        NeighborEvidence(neighbor_id="CellLine:H1",      q=None, state=RelationState.UNKNOWN, correlation=0.3650),
    ],
    prior_pi=0.50,
    lambda0=0.01,
    gamma=4.0,
)
print(f"q_hat={b.q_hat:.4f}, weights={b.weights}")
```

---

## 7-Tool MCP Server & Portable Agent Evaluation

Launch the standard stdio MCP server (also installed as console command `biokn-mcp-server`), exposing `find_entity`, `get_entity`, `neighbors`, `edges_between`, `perturbation_results`, `residues`, and `transcripts` with a 60-call budget, 20,000-character truncation, measured-before-predicted sorting, and transparent leakage masking:

```bash
python -m biokn.mcp_server \
    --backend duckdb \
    --data-dir "${BIOKN_DATA_DIR}" \
    --benchmark P2 \
    --arm full \
    --max-calls 60
```

Run any OpenAI-compatible language model on any of the 10 benchmarks with full per-turn reasoning trace logging:

```bash
export OPENAI_BASE_URL="https://api.openai.com/v1"   # or DeepSeek / GLM / vLLM endpoint
export OPENAI_API_KEY="your-api-key"

python benchmarks/runners/run_agent.py \
    --benchmark P2 \
    --arm 3m_biokn \
    --model your-model-id \
    --qis 0,1,2 \
    --backend duckdb \
    --data-dir "${BIOKN_DATA_DIR}" \
    --max-calls 60 \
    --out-dir ./runs_smoke
```

### Accepted `--arm` Values

- **Full network**: `full` or `3m_biokn` (equivalent aliases for the full 3M-BioKN backend under the benchmark's leakage mask).
- **No-tool controls** (`run_agent.py`): `none` (model alone) and `train` (model + benchmark training examples on `P1` and `M3H`).
- **Property & fine-grained ablations** (accepted bare or with `3m_biokn_` prefix): `noP`, `noM` (automatically selects `noM_M1` on `M1` and `noM_M23` on `M2`/`M3H`/`3M-Chain`), `noS`, `noStruct`, `noHom`, `noAnno`, `noPSI`, `singleK562`, `noEff`, `noEffR`, `noNull`, `noCell`, `triple`, `tripleR`, `fullR`, `randDel`, `swap`, `shuffle`.
- **Rival KGs** (`hetionet`, `primekg`, `optimuskg`): Invoked via `RivalKGAdapter` in [`benchmarks/rivals/rival_adapters.py`](benchmarks/rivals/README.md) rather than `run_agent.py --arm`.

---

## Rival Knowledge Graph Comparisons

Third-party rival knowledge graphs are **not** redistributed here. Reproduce Hetionet v1.0, PrimeKG (v2.1), and OptimusKG (v3.2) locally under the identical 7-tool interface and domain scope (see [`benchmarks/rivals/README.md`](benchmarks/rivals/README.md)):

```bash
bash benchmarks/rivals/fetch_rivals.sh ./data/rivals
python benchmarks/rivals/build_rivals.py --raw-dir ./data/rivals --out-dir ./data/rivals_duckdb --scope pert --build-pdb-ss
```

---

## Paper Results & Biological Case Studies

### Benchmark Evaluation, Ablation & Interpretability Atlas (Figure 2)

<p align="center">
  <img src="assets/fig2_ablation_interp.png" alt="Figure 2: Evaluation, ablation and interpretability atlas of 3M-BioKN" width="100%">
</p>
<p align="center"><em><b>Figure 2.</b> Evaluation across all 27 runs (9 benchmarks × 3 language models), integrated 3M-Chain benchmark, fine-grained ablations, counterfactual swap/rotation tests, and per-question paired outcomes.</em></p>

### Population-Scale Biophysical & Transcriptomic Grounding (Figure 3)

<p align="center">
  <img src="assets/fig3_bio_landscape.png" alt="Figure 3: Population-scale biophysical and transcriptomic grounding" width="100%">
</p>
<p align="center"><em><b>Figure 3.</b> Proteome-wide 3D burial × conservation phase maps on ProteinGym, 15-cell-line ENCODE exon inclusion landscapes, and cross-context calibration on knockdown identification and TFIso1.</em></p>

### Single-Property Biological Case Studies (Figure 4)

<p align="center">
  <img src="assets/fig4_case_studies.png" alt="Figure 4: Single-property biological case studies" width="100%">
</p>
<p align="center"><em><b>Figure 4.</b> Representative single-question reasoning comparisons across perturbation (TMA16 vs. NOP2 in HCT116), modality (NPC1 AlphaFold burial &amp; conservation), and scale (ATP1B3 exon PSI in Jurkat).</em></p>

---

## Automated Invariant Test Suite

Run the **35+ automated tests (40 test cases) covering 22 numbered invariants** (formal math, scale partial order, PostgreSQL/DuckDB session config, tool sorting, ablation purity, leakage masks, and open-source hygiene):

```bash
pytest -v
# Include live DuckDB 7-tool smoke & deep Parquet hygiene verification against data_a3:
BIOKN_DATA_DIR=./data_a3 pytest -v
```

---

## Repository Structure

```text
3M-BioKN/
├── README.md                              # Project overview, scope reconciliation & quickstart
├── LICENSE                                # MIT License (source code)
├── LICENSE-DATA                           # CC BY-NC-SA 4.0 Collection license (data/benchmarks/predictions)
├── DATA_LICENSES.md                       # Complete upstream provenance, license inventory & exclusions
├── pyproject.toml                         # Package metadata & optional [benchmarks,dev,all] extras (Python >= 3.10)
├── docker-compose.yml                     # PostgreSQL 16 + auto-init sql/001..004
├── sql/                                   # PostgreSQL 16 DDL, 12-level scale order & Eq. (4) SQL functions
├── assets/                                # Paper figures (Figures 1–4) rendered for documentation
├── biokn/                                 # Core Python package (schema, reasoning, PG/DuckDB backends, 7 tools, MCP)
├── benchmarks/
│   ├── benchmark_masks.json               # Transparent leakage-exclusion rules for all 10 benchmarks
│   ├── tasks/                             # Self-contained task slices, truth labels & subset indices
│   ├── prompts/                           # Verbatim prompt archives & tool instructions for all 10 benchmarks
│   ├── scoring/                           # score_all.py (offline 293-cell reproduction across 4 suites)
│   ├── runners/                           # Portable OpenAI-compatible + MCP agent runner (run_agent.py)
│   └── rivals/                            # Hetionet / PrimeKG / OptimusKG upstream fetch, build & 7-tool adapters
├── results/                               # Official prediction archives (58,243 rows), 4 expected JSONs & README.md
├── scripts/                               # Public release builder, PostgreSQL loader & optional restricted-source template
└── tests/                                 # 40 automated tests covering 22 numbered invariants
```

---

## Licensing and Data Governance

- **Source Code**: [MIT License](LICENSE)
- **Data, Benchmarks, and Official Predictions**: [CC BY-NC-SA 4.0 Collection](LICENSE-DATA) (upstream Tier A permissive and Tier B CC BY-SA records remain governed by their upstream `source_license`, not re-licensed under CC BY-NC-SA 4.0)
- **Provenance & Exclusions**: See [`DATA_LICENSES.md`](DATA_LICENSES.md) for the complete source-by-source license audit, hard-excluded restricted/GPL sources (e.g., DrugBank, CTD, STITCH, PharmGKB, HMDB, WHO ATC, ELM, ENCORI, TTD, ICELLNET), `source_license` SQL filtering, and [`scripts/optional_restricted_ingest.py`](scripts/optional_restricted_ingest.py) for licensed local ingestion.

---

## Authors & Contact

**Hongyu Chen**<sup>1,2</sup>, **Bingkun Zhao**<sup>2</sup>, **Zhuorui Jiang**<sup>1,2</sup>, **Cheng Gui**<sup>2</sup>, **Yi Luo**<sup>1,2</sup>, **Beining Bao**<sup>1,2</sup>, **Hongsen Liang**<sup>3</sup>, **Tianchi Lu**<sup>4</sup>, **Yao Wang**<sup>2</sup>, **Xiaoyun Huang**<sup>2</sup>, **Maolin Wang**<sup>2,*</sup>, **Jun Yan**<sup>1,2,*</sup>

1. Department of Biostatistics, City University of Hong Kong, Hong Kong SAR, China
2. Hong Kong Institute of AI for Science (HKAI-Sci), City University of Hong Kong, Hong Kong SAR, China
3. Department of Biomedical Sciences, City University of Hong Kong, Hong Kong SAR, China
4. The Hong Kong Polytechnic University, Hong Kong SAR, China

<sup>*</sup>**Corresponding authors:** Jun Yan (`yan.jun@cityu.edu.hk`), Maolin Wang (`morin.wang@my.cityu.edu.hk`)

---

## Citation

If you use 3M-BioKN, its formal reasoning library, or its 10-benchmark suite, please cite:

```bibtex
@article{chen2027_3mbiokn,
  title   = {3M-BioKN: A Knowledge Network as Symbolic Memory for Biomedical AI Agents},
  author  = {Chen, Hongyu and Zhao, Bingkun and Jiang, Zhuorui and Gui, Cheng and Luo, Yi and Bao, Beining and Liang, Hongsen and Lu, Tianchi and Wang, Yao and Huang, Xiaoyun and Wang, Maolin and Yan, Jun},
  journal = {Bioinformatics},
  year    = {2027}
}
```
