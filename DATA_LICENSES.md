# 3M-BioKN Data Provenance and Upstream License Audit

The **3M-BioKN public Parquet release (`data_a3`, v1.0-a3)** is distributed as a
**Collection** under **CC BY-NC-SA 4.0** (free for non-commercial academic and
research use, consistent with *Bioinformatics* open-availability guidelines).

> **Collection & Upstream License Preservation Notice:** Distributing the
> combined 3M-BioKN Collection under CC BY-NC-SA 4.0 does **not** re-license
> upstream records under more restrictive terms. **Tier A** permissive records
> (`CC0-1.0`, `Public-Domain`, `MIT`, `Apache-2.0`, `CC-BY-4.0`) and **Tier B**
> ShareAlike records (`CC-BY-SA-3.0`, `CC-BY-SA-4.0`: ChEMBL, BindingDB, Human
> Protein Atlas [HPA], and TRRUST v2) remain governed by their respective
> upstream licenses recorded in the `source_license` column. Only the original
> compilation, relational schema annotations, benchmark slices, and predictions
> — together with **Tier C** non-commercial academic records (`CC-BY-NC-SA-4.0`
> and `Academic-NC`) — restrict the combined Collection as a whole to
> non-commercial research.

---

## 1. Exact `source_license` Distribution Across All 8 Licensed Tables

Every core entity, edge, molecular-view, protein-feature, exon-PSI, genetic
perturbation screen, and LINCS L1000 table carries a non-null `source_license`
column (**0 `NULL` values** across all 8 tables in `data_a3/MANIFEST.json`):

| Table | Total Rows | `source_license` Breakdown |
|---|---:|---|
| `nodes` (`nodes/*.parquet`, 31 files) | 3,972,874 | `CC-BY-4.0`: 1,384,602; `CC-BY-SA-3.0`: 1,131,836; `Apache-2.0`: 873,377; `CC0-1.0`: 527,158; `Academic-NC`: 55,901 |
| `edges` (`edges/*.parquet`, 48 files) | 53,673,202 | `CC-BY-4.0`: 44,791,245; `CC-BY-SA-3.0`: 4,405,616; `CC0-1.0`: 1,980,320; `MIT`: 1,527,914; `Apache-2.0`: 619,856; `CC-BY-NC-SA-4.0`: 241,921; `Academic-NC`: 55,958; `Public-Domain`: 42,027; `CC-BY-SA-4.0`: 8,345 |
| `molecular_views` | 1,411,700 | `CC-BY-SA-3.0`: 1,108,131; `CC-BY-4.0`: 148,467; `CC0-1.0`: 134,611; `Apache-2.0`: 20,491 |
| `protein_features` | 461,982 | `CC-BY-4.0`: 406,081; `Academic-NC`: 55,901 |
| `exon_psi` | 1,262,584 | `CC-BY-4.0`: 1,262,584 |
| `perturbation_screens` | 79 | `CC-BY-4.0`: 77; `CC-BY-NC-SA-4.0`: 2 |
| `lincs_compounds` | 34,419 | `Academic-NC`: 34,419 |
| `lincs_signatures` | 720,216 | `Academic-NC`: 720,216 |

The remaining 22 auxiliary, structural, and metadata tables inherit provenance
from their parent tables or Ensembl release 116 (`Apache-2.0` for `transcripts`,
`exons`, `transcript_parts`, and `transcript_genes`), and all **20/20** audited
ingestion batches pass exact closure (`loaded_count + quarantined_count ==
source_total`) in `ingestion_batches.parquet` and `ingestion_quarantine.parquet`.

---

## 2. Complete Active Upstream Resource Inventory

### Tier A -- Permissive Upstream Resources (`CC0-1.0`, `Public-Domain`, `MIT`, `Apache-2.0`, `CC-BY-4.0`)

| Domain / Layer | Upstream Resource | `source_license` | Role & Verified Counts in `data_a3` |
|---|---|---|---|
| Genes, Transcripts & Exons | Ensembl (Release 116, GRCh38) | `Apache-2.0` | `454,767` Ensembl nodes + `418,587` RNA coding-potential/property nodes, `473,215` edges, `646,989` transcripts, `1,322,941` exons, `9,811,158` transcript parts |
| Computed Genomic Overlaps | Ensembl GRCh38 host-gene overlap | `CC-BY-4.0` | `541,279` computed host-gene/RNA genomic overlap edges |
| Homology | Ensembl Compara | `Apache-2.0` | `146,641` homology edges and `20,491` cross-species alignment views (`molecular_views`) |
| Gene Nomenclature & Orthology | HGNC & HGNC-HCOP | `CC0-1.0` | `47,434` nodes (`45,024` human genes + `2,410` gene families), `38,337` HGNC edges, `346,657` HGNC-HCOP edges |
| Reference Transcripts | RefSeq & GENCODE | `Public-Domain` | `34,406` RefSeq + `7,621` GENCODE edges |
| Non-Coding RNA & 2D Views | RNAcentral (r26), miRBase | `CC0-1.0` / `CC-BY-4.0` | `338,311` RNAcentral nodes, `106,376` edges, **`126,306`** R2DT RNA 2D dot-bracket structures (`molecular_views`); `1,854` miRBase nodes (`CC-BY-4.0`) |
| Non-Coding RNA Catalogs & Interactions | NONCODE, LncBook, NPInter, RISE | `CC-BY-4.0` (`Apache-2.0` for 23 LncBook nodes) | `70,230` NONCODE nodes; `123` LncBook nodes (`100` CC-BY-4.0 + `23` Apache-2.0) + `13` edges; `52,381` NPInter edges; `113` RISE RNA--RNA edges |
| Predicted RBP--RNA Interactions | oRNAment, RNAct | `CC-BY-4.0` | `15,114,581` oRNAment edges; `1,674,057` RNAct edges + `82` nodes (explicitly tagged `evidence=predicted` and ordered after measured edges) |
| Transcriptional Binding & Cis-Regulation | ReMap, ENCODE (cCRE & baseline PSI), ORegAnno, ABC, EpiMap, ENCODE-rE2G, SilencerDB | `CC-BY-4.0` | `8,994,882` ReMap edges; `655,349` ENCODE cCRE/ORegAnno nodes; `1,262,584` ENCODE exon PSI rows across 16 cell lines (`exon_psi`); `842,011` ORegAnno edges; `934,753` ABC, `690,313` EpiMap, and `554,580` ENCODE-rE2G predicted enhancer--gene edges; `5,793` SilencerDB nodes + `6,507` edges |
| Proteins, Domains & Sites | UniProtKB / Swiss-Prot, UniProtKB-GOA, InterPro | `CC-BY-4.0` | `64,440` reviewed protein sequences (`molecular_views`), `495,596` UniProt protein/part/disulfide nodes, `699,542` UniProtKB + `322,905` GOA edges, `350,410` `protein_features`; `16,152` InterPro nodes + `231,303` edges |
| 3D Structure Views (Predicted) | AlphaFold DB v6 | `CC-BY-4.0` | `63,467` protein 3D structural views (`molecular_views`) spanning 32.55M per-residue records (pLDDT, DSSP secondary structure, RSA) |
| Experimental 3D Structures | RCSB PDB / SIFTS | `CC0-1.0` | `77,490` macromolecular structure nodes, `137,695` SIFTS edges, and `8,305` experimental PDB secondary-structure segment views (`molecular_views`) |
| Specialized Residue Annotations | MEROPS, DisProt, M-CSA, MobiDB-lite | `CC-BY-4.0` | MEROPS (`50,923` nodes, `50,940` edges, `52,633` `protein_features`); DisProt (`2,618` nodes, `3,109` edges, `2,618` `protein_features`); M-CSA (`404` nodes, `404` edges, `404` `protein_features`); MobiDB-lite (`16` nodes, `17` edges, `16` `protein_features`) |
| Protein & Signaling Interactions | BioGRID, IntAct, HuRI, SIGNOR | `MIT` (BioGRID) / `CC-BY-4.0` | `1,527,811` BioGRID edges (`MIT`); `544,866` IntAct, `50,445` HuRI, and `29,900` SIGNOR edges (`875` SIGNOR nodes) |
| Functional Associations | STRING v12 | `CC-BY-4.0` | `6,851,913` protein functional association edges |
| Complexes, Pathways & Gene Sets | ComplexPortal, Reactome, WikiPathways, MSigDB | `CC0-1.0` / `CC-BY-4.0` | `4,446` ComplexPortal nodes + `75,457` edges (`CC-BY-4.0`; predicted complexes tagged); `62,793` Reactome nodes + `1,259,878` edges (`CC0-1.0`); `1,130` WikiPathways nodes + `41,758` edges (`CC0-1.0`); `28` MSigDB Hallmark gene-set nodes (`CC-BY-4.0`) |
| Ontologies & Cell Taxonomies | Gene Ontology (GO), ChEBI, Cell Ontology (CL), Rhea, PSI-MOD, PCL, Monarch Initiative, CellMark, SEA_AD, AD Multi-Region | `CC-BY-4.0` | GO (`45,272` nodes, `75,904` edges); ChEBI (`20,865` nodes, `586` edges, `20,560` SMILES views); Cell Ontology (`3,335` nodes, `204,212` edges); Rhea (`6,151` nodes, `16,338` edges); PSI-MOD (`2,116` nodes); PCL (`1,660` nodes, `1,297` edges); Monarch Initiative (`591` edges); CellMark (`69` nodes); SEA_AD (`549` nodes, `17,464` edges); AD Multi-Region (`73` nodes, `22,762` edges) |
| Open Drug--Target & Essentiality | Open Targets, DGIdb, DTC, TDG Clinical Trial, DepMap | `CC0-1.0` / `MIT` / `CC-BY-4.0` | Open Targets (`49,619` edges, `CC0-1.0`); DGIdb (`103` `MIT` edges); DTC (`10,730` edges, `CC-BY-4.0`); TDG Clinical Trial (`185` edges, `CC-BY-4.0`); DepMap (`1,418,048` essentiality edges, `CC-BY-4.0`) |
| Genetic Perturbations (77 of 79 frozen screens) | Replogle 2022 (K562, RPE1), Nadig 2025 (HepG2, Jurkat), VIPerturb 2026, Feng 2024, Jiang 2025, Zhu 2025, scPerturb, public GEO / IGVF derived DE summaries (incl. GSE295214 H1, GSE345058 A549 KO) | `CC-BY-4.0` | `77` screens in `perturbation_screens` (`4,756,857` perturbation edges + normalized profiles, observations, and dense matrices; `46` perturbation/cell-line nodes) |

> **Screen Count Reconciliation (`78` vs `79`):** Main text Table 1 and Section 3.2 report **78 verified screens** (`75` CRISPRi + `3` CRISPRko covering `128,330` profiles across 45 cell contexts). `data_a3/perturbation_screens.parquet` retains all **79 frozen screens** (`128,547` profiles, matching Supplementary Section B.4), comprising **77** `CC-BY-4.0` screens and **2** Orion `CC-BY-NC-SA-4.0` screens (including 1 unverified 217-profile screen present in the frozen evaluation snapshot).

### Tier B -- ShareAlike Open Resources (`CC-BY-SA-3.0` / `CC-BY-SA-4.0`)

Tier B records remain governed by their upstream CC BY-SA licenses recorded in `source_license` and are **not** re-licensed under CC BY-NC-SA 4.0:

| Domain / Layer | Upstream Resource | `source_license` | Role & Verified Counts in `data_a3` |
|---|---|---|---|
| Small Molecules & Bioactivity | ChEMBL | `CC-BY-SA-3.0` | `1,130,381` nodes, `3,046,808` edges, and `1,108,131` canonical SMILES (`molecular_views`) |
| Binding Affinities | BindingDB | `CC-BY-SA-3.0` | `395,005` protein--ligand binding edges |
| Expression & Subcellular | Human Protein Atlas (HPA) | `CC-BY-SA-3.0` | `1,455` nodes (including 68 cell-class/cell-group nodes), `963,801` edges (+ 2 DGIdb/HPA edges) |
| Transcriptional Regulation | TRRUST v2 | `CC-BY-SA-4.0` | `8,345` curated TF--target regulatory edges |

### Tier C -- Non-Commercial Academic Resources (`CC-BY-NC-SA-4.0` / `Academic-NC`)

| Domain / Layer | Upstream Resource | `source_license` | Role & Verified Counts in `data_a3` |
|---|---|---|---|
| Genetic Perturbations (2 of 79 frozen screens) | X-Atlas / Orion 2025 (`Orion2025_HCT116`, `Orion2025_HEK293T`; DOI `10.25452/figshare.plus.29190726`) | `CC-BY-NC-SA-4.0` | `2` genome-wide CRISPRi screens in `perturbation_screens` and `241,921` edges (`147,994` HCT116 + `93,927` HEK293T; `Orion2025_HCT116` is masked during P2 evaluation) |
| Compound Perturbations | Broad CLUE LINCS L1000 (2020 `trt_cp`, 978 directly measured landmark genes) | `Academic-NC` | `34,419` rows in `lincs_compounds` (main text Section 3.2 reports `34,418` active compounds) and `720,216` compound signatures across 230 cell lines in `lincs_signatures` |
| Ligand Binding Sites | BioLiP2 | `Academic-NC` | `55,901` `ProteinSite` nodes, `55,958` edges, and `55,901` `protein_features` rows |

---

## 3. Filtering to a Strictly Permissive Subset in SQL

Downstream workflows requiring strictly permissive (commercial-compatible, non-ShareAlike, non-NC) records can filter directly on `source_license` in PostgreSQL 16 or DuckDB:

```sql
SELECT *
FROM biokn.edges
WHERE source_license IN (
    'CC0-1.0',
    'Public-Domain',
    'MIT',
    'Apache-2.0',
    'CC-BY-4.0'
);
```

Apply the same predicate to `biokn.nodes`, `biokn.molecular_views`, `biokn.protein_features`, `biokn.perturbation_screens`, `biokn.lincs_compounds`, and `biokn.lincs_signatures` (`lincs_compounds` and `lincs_signatures` carry `source_license = 'Academic-NC'` and are excluded by this permissive filter).

---

## 4. Concept Scope Split (`78 = 31 + 22 + 25`) and Hard-Excluded Sources

`concepts.parquet` defines all **78** biomedical concepts of the full 3M-BioKN schema across three groups:

- **31 populated molecular, cellular, and chemical node tables** (`nodes/*.parquet`, `3,972,874` entities, including all `45,024` HGNC human genes and `20,420` reviewed human Swiss-Prot proteins);
- **22 sub-gene and auxiliary molecular concepts** (whose records live in specialized relational tables such as `exons.parquet` [`1,322,941` exons], `transcript_parts.parquet` [`9,811,158` CDS/UTR/codon/intron segments], and `protein_features.parquet`, or remain unpopulated in `nodes/`);
- **25 excluded non-molecular concepts** (clinical, disease, phenotype, symptom, side-effect, cohort, sample, treatment, tissue/anatomy, genomic-interval, chromosome, TAD, repeat, and variant layers outside the 53-concept molecular evaluation domain).

The following upstream databases, GPL-licensed resources, private clinical data, and internal layers are **100% excluded** from `data_a3` (verified **0 data rows** and **0 nested `props` references** across all entity, edge, alias, view, and feature tables):

| Excluded Resource / Layer | Reason for Exclusion | Open Replacement Included in 3M-BioKN |
|---|---|---|
| **DrugBank** | Commercial license prohibits bulk redistribution | ChEMBL, BindingDB, ChEBI, Open Targets, DGIdb |
| **CTD** (Comparative Toxicogenomics Database) | Prohibits bulk redistribution without agreement | Open Targets, ChEMBL, LINCS L1000, Reactome |
| **STITCH** | Academic / non-redistributable compound--protein links | ChEMBL, BindingDB, DGIdb, STRING v12 |
| **PharmGKB**, **HMDB**, **WHO ATC**, **CovalentInDB** | Redistribution restricted by upstream license | ChEBI, ChEMBL, UniProtKB, InterPro |
| **ELM**, **ENCORI**, **TTD**, **DoRothEA (non-academic)**, **TFLink**, **GeneCards**, **AlzData**, **AlzGPS** | Academic/non-redistributable or license-restricted upstream resources | UniProtKB, InterPro, MEROPS, DisProt, NPInter, ReMap, TRRUST v2 |
| **ICELLNET** | Upstream **GPL-3.0** copyleft license | ComplexPortal, IntAct, SIGNOR, Reactome |
| **Mixed-Aggregator KGs** (Hetionet, PrimeKG, AlzKB, HENA, unfiltered OmniPath) | Embed restricted upstream subsets (e.g., DrugBank, OMIM, SIDER) | Primary open sources: UniProt-GOA, Reactome, BioGRID, IntAct, STRING v12, ChEMBL |
| **Private Clinical / GWAS Data** (NIAGADS) & **25 Non-Molecular Concepts** | Clinical, disease, phenotype, tissue, genomic-interval, and variant layers outside the 53-concept molecular evaluation scope | 31 populated molecular/cellular/chemical node tables + 22 sub-gene/auxiliary molecular concepts |
| **Derivative / Bulky Tables** (RDKit fragment scaffolds, REDIportal editing sites, huMAP 3.0) | Partly derived from restricted SMILES or non-essential bulk size | Core molecular tables + ComplexPortal |
| **KEGG, PhosphoSitePlus, HGMD, OMIM** | Confirmed **0 records** in the molecular domain | Reactome, WikiPathways, UniProtKB |

---

## 5. Optional User-Supplied Restricted Ingestion

Users who independently hold official licenses from restricted providers (such as
DrugBank or CTD) may ingest their own locally obtained files into their local
PostgreSQL 16 instance of 3M-BioKN using the pure-code template
`scripts/optional_restricted_ingest.py` in the 3M-BioKN code repository:

```bash
python scripts/optional_restricted_ingest.py --help
```

`scripts/optional_restricted_ingest.py` contains **zero restricted data**,
performs **no network downloads**, and logs every loaded and quarantined record
in `biokn.ingestion_batches` and `biokn.ingestion_quarantine`.

---

## 6. Rival Knowledge Graphs (Hetionet, PrimeKG, OptimusKG)

No third-party rival knowledge graph files are redistributed in this release.
To reproduce rival comparisons locally, use `benchmarks/rivals/fetch_rivals.sh`
and `benchmarks/rivals/build_rivals.py` from the 3M-BioKN code repository to
download authoritative upstream releases directly from GitHub and Harvard
Dataverse.
