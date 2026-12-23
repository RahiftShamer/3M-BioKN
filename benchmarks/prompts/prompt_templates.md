# Prompt Templates for All 10 3M-BioKN Benchmarks

All prompts reproduce verbatim the text supplied to the models during evaluation (matching Supplementary Section B, which uses the generic term `"knowledge graph"` across all backends). Complete question-by-question prompt archives are stored in the accompanying `.jsonl.gz` files (including training-free model-alone archives `P1_none.jsonl.gz`, `M3H_none.jsonl.gz`, and `3M_Chain_none.jsonl.gz`); machine-readable replacement strings are stored in [`tool_instructions.json`](tool_instructions.json).

All single-property agentic settings replace the placeholder line:

```text
Use the information above together with your own knowledge.
```

with the **Tool-Enabled Instruction** (for 3M-BioKN, ablations, and rival KGs; `k = 60` calls):

```text
Use the tools to gather evidence before answering. Your only tools are the ones provided in this session (names starting with mcp__kg__); there is no shell, no file access and no internet. You may make at most 60 tool calls in total.

Combine your own biological knowledge with what the tools return. It may be incomplete, weak or noisy, so weigh each piece by how informative it is rather than relying on it alone.
```

or the **No-Tool Control Instruction** (`none` and `train` controls):

```text
Answer from your own knowledge. No tools are available in this session; there is no shell, no file access and no internet.
```

---

## P1 (PerturbQA -- Training-Examples + Tools)

Source archive: `P1_train.jsonl.gz` (example `qi=0`).

**User prompt:**
````text
You are an expert molecular biologist. In K562 cells (a human chronic myelogenous leukemia cell line), each gene listed below was knocked down by CRISPRi, one at a time. For each knockdown, predict whether it causes significant differential expression of the target gene AATF.

Give every perturbation gene a probability between 0 and 1 that its knockdown significantly changes the expression of AATF in K562. The probabilities are evaluated by how well they rank the perturbation genes against each other for this target gene, so order them as informatively as you can.

Target gene: AATF

## K562 training results for AATF
In the training part of this K562 CRISPRi screen (knockdowns of other genes, not the ones asked below), AATF was measured under 32 knockdowns.
- AATF significantly CHANGED under 1 of them: CENPJ
- AATF did NOT significantly change under 31 of them: ACSS2, ALG11, ATAD3A, ATP6AP1, CCDC125, DCAF11, DYNC1I2, EIF1AX, HERC1, HIRIP3, IFT80, IST1, MBNL1, MRPL13, MRPL23, MTHFD1, MUTYH, NAA15, NAE1, NDC1, NKAPD1, NSA2, NXT1, PTGR2, RNF31, SMARCA5, TNRC6A, TSEN2, UBE2H, ZNF462, ZNHIT6

Take the K562 training results above into account. Use the information above together with your own knowledge.

## Perturbation genes (7)
- EPRS
- INTS5
- PSMD11
- ALG13
- ILF2
- MED20
- BYSL

Do not try to reconstruct exact genomic coordinates, sequences or specific database records (for example a particular ClinVar entry) from memory. If a piece of information is not available to you, do not keep trying to recall it; decide from what you have.

## Output format
Think it through, then end your answer with one JSON code block that lists every perturbation gene above exactly once:
```json
{"predictions": [{"perturbation": "<gene>", "probability": <number between 0 and 1>, "reason": "<one short sentence>"}, ...]}
```
````

## P2 (Knockdown Identification)

Source archive: `P2.jsonl.gz` (example `qi=0`).

**System prompt:**
```text
You are an expert in functional genomics, gene regulation and single-cell perturbation screens.
```

**User prompt:**
```text
In a genome-scale CRISPR interference (knockdown) Perturb-seq screen in HCT116 cells (a colorectal carcinoma cell line), one gene was knocked down. Compared with control cells, the most strongly changed genes (adjusted p < 0.05; the candidate genes themselves are not shown) were:
UP (20): SPRR2D (+4.10); LURAP1L (+2.42); LCN2 (+2.39); UPP1 (+2.36); LAMB3 (+2.27); CREB5 (+2.06); C1orf116 (+1.79); SLFN5 (+1.59); JUN (+1.52); LAMC2 (+1.49); DDIT3 (+1.27); HBEGF (+1.24); DUSP1 (+1.20); PPP1R15A (+1.19); KDM7A (+1.14); BTG1 (+1.12); GJB3 (+1.00); FGF19 (+0.98); GTPBP2 (+0.98); SUN3 (+0.98)
DOWN (20): VSNL1 (-1.35); FBXO17 (-1.06); ADAM19 (-0.60); EMP2 (-0.58); SIGIRR (-0.52); TSEN34 (-0.51); NTHL1 (-0.50); ESCO2 (-0.49); BLOC1S1 (-0.48); IL1RAPL1 (-0.48); POLR2G (-0.44); DDI2 (-0.41); GMNN (-0.39); FSCN1 (-0.38); CPOX (-0.37); RRM2 (-0.36); TECR (-0.36); C9orf16 (-0.35); HMGB2 (-0.35); COMMD4 (-0.35)
Which of these five candidate genes was knocked down? Candidates: PSMC3, ZNF260, DOHH, PELO, AFG3L2

Use the information above together with your own knowledge.

Respond only with a JSON object that maps each candidate gene symbol, exactly as listed above, to the probability (a number between 0 and 1) that it is the knocked-down gene; the five probabilities should sum to 1, in the format {"GENE1": <probability>, "GENE2": <probability>, ...}.

Do not try to reconstruct exact genomic coordinates, sequences or specific database records (for example a particular ClinVar entry) from memory. If a piece of information is not available to you, do not keep trying to recall it; decide from what you have.
```

## P3 (Compound Response)

Source archive: `P3.jsonl.gz` (example `qi=0`).

**System prompt:**
```text
You are an expert in pharmacology, cancer cell biology and transcriptomics.
```

**User prompt:**
```text
A high-throughput single-cell chemical screen treated human MCF7 cells (a breast adenocarcinoma cell line) with each of a panel of compounds at 10 µM for 24 hours. For each compound, the strength of the transcriptional response was measured as the number of genes significantly differentially expressed (adjusted p < 0.05) between the treated cells and vehicle (DMSO)-treated cells, from a pseudobulk comparison with replicates combined, among the 14,317 genes tested. Compounds with fewer than 30 treated cells in total were excluded, leaving 183 compounds. The 183 compounds were ranked by the number of significant genes: "strong" means the compound is in the top third of this ranking (the most significant genes), and "weak" means it is in the bottom third (the fewest). The compound below is in one of these two groups; compounds in the middle third are not asked.
Cell line: MCF7
Compound: meprednisone
InChIKey: PIDANAQULIKBQS-RNUIGHNZSA-N
Dose and time: 10 µM, 24 hours
Is the transcriptional response of MCF7 cells to meprednisone in the strongest third or in the weakest third of the 183 compounds?

Use the information above together with your own knowledge.

Respond only with a JSON object giving the probability (a number between 0 and 1) that the transcriptional response of MCF7 cells to meprednisone is in the strongest third (rather than the weakest third) of the 183 compounds, in the format {"strong": <probability>}.

Do not try to reconstruct exact genomic coordinates, sequences or specific database records (for example a particular ClinVar entry) from memory. If a piece of information is not available to you, do not keep trying to recall it; decide from what you have.
```

## M1 (ProteinGym)

Source archive: `M1.jsonl.gz` (example `qi=0`; double braces in the JSON output example are preserved verbatim as sent to the models).

**User prompt:**
````text
Task: zero-shot prediction of a deep mutational scanning (DMS) experiment on a human protein.

Protein: A4_HUMAN (UniProt P05067), 770 amino acids.
What the experiment measured: nucleation of amyloid-β (Aβ42) fibrils, measured in a yeast selection in which Aβ fused to Sup35N seeds Sup35 aggregation and lets cells grow without adenine; the score is the nucleation score relative to wild-type Aβ42 (wild type = 0, higher = faster nucleation).
What a high score means here: the variant nucleates amyloid aggregation about as fast as wild-type Aβ42 or faster (variants that slow or abolish aggregation score low).

Below are 40 single amino-acid substitutions, numbered on the canonical UniProt sequence (e.g. L7P = leucine at position 7 replaced by proline). For each one, estimate the probability (0 to 1) that the substitution gets a high score in this experiment, i.e. that the variant nucleates amyloid aggregation about as fast as wild-type Aβ42 or faster (variants that slow or abolish aggregation score low). The probabilities will be used to rank these substitutions against each other, so make them reflect your relative confidence across them.

Substitutions: D672V, F675M, R676V, H677W, D678Q, D678W, S679E, G680I, G680T, Y681A, Y681C, Y681E, Y681W, H684T, H685M, Q686D, K687P, L688R, F690V, F691K, E693C, G696F, N698P, G700C, A701E, I702M, I702P, G704M, G704N, G704S, L705E, L705V, G709C, G709V, V710E, V710Y, I712A, I712S, A713I, A713T


Per-substitution information:
- D672V: aspartate (negatively charged) → valine (hydrophobic aliphatic); charge -1 → +0; similar size; much more hydrophobic
- F675M: phenylalanine (aromatic) → methionine (hydrophobic aliphatic); similar size
- R676V: arginine (positively charged) → valine (hydrophobic aliphatic); charge +1 → +0; smaller (173 → 140 Å³); much more hydrophobic
... [37 more lines, one per substitution; full verbatim list in M1.jsonl.gz]


Do not try to reconstruct exact genomic coordinates, sequences or specific database records (for example a particular ClinVar entry) from memory. If a piece of information is not available to you, do not keep trying to recall it; decide from what you have.
Combine your own knowledge with the information above. Some of it may be incomplete, weak or noisy; weigh it by how relevant and reliable it is for what this experiment measured.
End your reply with one JSON code block that maps every substitution above to a probability, for example:
```json
{{"L7P": 0.2, "P8H": 0.7}}
```
````

## M2 (Mutation--Interaction)

Source archive: `M2.jsonl.gz` (example `qi=0`).

**System prompt:**
```text
You are an expert in protein structure, protein–protein interactions and human genetics.
```

**User prompt:**
```text
A yeast two-hybrid screen tested whether a missense variant in a human protein disrupts its interactions with partner proteins that the wild-type protein binds.
Protein: A0A024R3X4 (UniProt A0A024R3X4); variant: V98I (Val98Ile)
The wild-type protein interacts with every partner listed below. Partners (2): B4DP66; Q8IW47
For each partner, estimate the probability that the variant disrupts the interaction.

Use the information above together with your own knowledge.

Respond only with a JSON object that maps each partner gene name, exactly as listed above, to the probability (a number between 0 and 1) that the variant disrupts the interaction with that partner, for example {"PARTNER1": 0.8, "PARTNER2": 0.3}.

Do not try to reconstruct exact genomic coordinates, sequences or specific database records (for example a particular ClinVar entry) from memory. If a piece of information is not available to you, do not keep trying to recall it; decide from what you have.
```

## M3H (Methionine Oxidation -- Training-Examples + Tools)

Source archive: `M3H_train.jsonl.gz` (example `qi=0`).

**System prompt:**
```text
You are an expert in protein biochemistry, protein folding and redox proteomics.
```

**User prompt:**
```text
Methionine oxidation in native human cell lysate (a proteome-wide mass spectrometry experiment, HR-SPROX). Lysate of human diploid fibroblasts was kept under native conditions (no denaturant) and briefly exposed to hydrogen peroxide (3% H2O2, 1 minute). Quantitative mass spectrometry of tryptic peptides then measured, for each methionine, the fraction that had been oxidized to methionine sulfoxide, which is called its baseline oxidation. The scale runs from 0 (the unoxidized control) to 1 (the oxidation reached when the same protein is fully denatured). A higher baseline oxidation means the methionine is oxidized more readily in the native protein; a lower one means it is better protected. For a methionine covered by several peptides the baseline oxidation is the mean over those peptides. Every methionine listed below was measured in this experiment.
Protein: PLEC (UniProt Q15149); length 4684 aa
Methionines (38); each with ten residues of sequence on either side, the methionine in brackets:
- M344: …IHRHKPLLID[M]NKVYRQTNLE…
- M399: …ITYVSSLYDA[M]PRVPDVQDGV…
- M432: …RELVLLLLQW[M]RHHTAAFEER…
... [35 more lines, one per methionine; full verbatim list in M3H_train.jsonl.gz]
For each methionine, estimate how high its baseline oxidation is relative to the other methionines of this protein.

Examples from other proteins with known outcomes (the same experiment; the methionine is shown in brackets with ten residues on each side):
- GANAB (UniProt Q14697), M666: …EPELLVRWYQ[M]GAYQPFFRAH… → baseline oxidation 0.21
- PCNA (UniProt P12004), M139: …PEQEYSCVVK[M]PSGEFARICR… → baseline oxidation 0.29
- EHD2 (UniProt Q9NZN4), M394: …EMLTHDIAKL[M]PLLRQEELES… → baseline oxidation 0.76
... [27 more lines, one per training example; full verbatim list in M3H_train.jsonl.gz]

Use the information above together with your own knowledge.

Respond only with a JSON object that maps each methionine label exactly as listed above (for example "M123") to a score (a number between 0 and 1) where a higher score means a higher baseline oxidation (more easily oxidized in the native protein), for example {"M10": 0.8, "M25": 0.3}.

Do not try to reconstruct exact genomic coordinates, sequences or specific database records (for example a particular ClinVar entry) from memory. If a piece of information is not available to you, do not keep trying to recall it; decide from what you have.
```

## S1 (TrIP-seq)

Source archive: `S1.jsonl.gz` (example `qi=0`).

**System prompt:**
```text
You are an expert in molecular biology, RNA biology and translational control.
```

**User prompt:**
```text
Polysome profiling in human HEK293T cells measured, for each mRNA isoform, the average number of ribosomes bound per mRNA molecule, a measure of how efficiently that isoform is translated.
Gene: COX7A2
Isoform A: ENST00000460985
Isoform B: ENST00000509698
Which of the two isoforms is more heavily translated (carries more ribosomes per mRNA on average)?

Use the information above together with your own knowledge.

Respond only with a JSON object: {"answer": "A" or "B", "confidence": a number between 0 and 1, "reason": "one sentence"}

Do not try to reconstruct exact genomic coordinates, sequences or specific database records (for example a particular ClinVar entry) from memory. If a piece of information is not available to you, do not keep trying to recall it; decide from what you have.
```

## S2 (TFIso1)

Source archive: `S2.jsonl.gz` (example `qi=0`).

**System prompt:**
```text
You are an expert in molecular biology, transcription factors and protein–protein interactions.
```

**User prompt:**
```text
Yeast two-hybrid assays tested which partner proteins interact with protein isoforms of the human transcription factor ARNTL.
Gene: ARNTL
Isoform A (reference isoform): ENST00000389707
Isoform B (alternative isoform): ENST00000403482
Isoform A interacts with every partner listed below. Partners (2): CLOCK; NPAS2
For each partner, estimate the probability that isoform B also interacts with it.

Use the information above together with your own knowledge.

Respond only with a JSON object that maps each partner gene name, exactly as listed above, to the probability (a number between 0 and 1) that isoform B still interacts with that partner, for example {"PARTNER1": 0.8, "PARTNER2": 0.3}.

Do not try to reconstruct exact genomic coordinates, sequences or specific database records (for example a particular ClinVar entry) from memory. If a piece of information is not available to you, do not keep trying to recall it; decide from what you have.
```

## S3 (Exon Usage)

Source archive: `S3.jsonl.gz` (example `qi=0`).

**System prompt:**
```text
You are an expert in RNA biology, alternative splicing and functional genomics.
```

**User prompt:**
```text
Exon inclusion in the human Jurkat cell line was measured by RNA-seq (ENCODE baseline RNA-seq; percent spliced in, PSI, estimated per splicing event: the fraction of the transcripts of the event that include the exon). Every exon below has a measured PSI in Jurkat cells that is either high (PSI >= 0.8, mostly included) or low (PSI <= 0.2, mostly skipped or rarely used); the gene has at least one exon of each kind.
Gene: M6PR
Exons (7; GRCh38 coordinates, numbered in transcription direction):
- E1: chr12:8946229-8946405 (- strand), 177 nt
- E2: chr12:8946229-8946387 (- strand), 159 nt
- E3: chr12:8941649-8941940 (- strand), 292 nt
- E4: chr12:8940751-8940903 (- strand), 153 nt
- E5: chr12:8940365-8941940 (- strand), 1576 nt
- E6: chr12:8940363-8941940 (- strand), 1578 nt
- E7: chr12:8940363-8940869 (- strand), 507 nt
For each exon, estimate the probability that it is highly included (high PSI) in Jurkat cells.

Use the information above together with your own knowledge.

Respond only with a JSON object that maps each exon label exactly as listed above (for example "E1") to the probability (a number between 0 and 1) that this exon is highly included (high PSI) in Jurkat cells, for example {"E1": 0.7, "E2": 0.2}.

Do not try to reconstruct exact genomic coordinates, sequences or specific database records (for example a particular ClinVar entry) from memory. If a piece of information is not available to you, do not keep trying to recall it; decide from what you have.
```

## 3M-Chain (Integrated 3-Step Benchmark -- Tools)

Source archive: `3M_Chain_tools.jsonl.gz` (example `qi=0`; `3M_Chain_none.jsonl.gz` provides the corresponding no-tool prompts).

**User prompt:**
```text
You are an expert in functional genomics, RNA splicing, and protein structural biology.

In human HepG2 cells, a single-gene CRISPR interference (CRISPRi knockdown) screen produced the differential expression signature below (genes with |log2FC| > 0.2 and adjusted p < 0.05; perturbed-candidate symbols removed):
- Up-regulated (20): RRAD (+4.07); HEPN1 (+3.42); SULF2 (+3.14); CYGB (+3.06); FAXDC2 (+3.04); NECTIN4 (+3.02); EVL (+2.96); LURAP1L (+2.92); CDKN1A (+2.91); RHOU (+2.90); CD109 (+2.81); LGALS7B (+2.81); REEP2 (+2.80); S100A6 (+2.75); MOSPD1 (+2.73); CD9 (+2.66); TP53I3 (+2.64); AREG (+2.58); SMOX (+2.52); CYP3A5 (+2.52)
- Down-regulated (20): KIF14 (-4.29); NCAPD3 (-4.10); POLE (-3.92); FOXM1 (-3.45); NDC1 (-3.29); ASF1B (-3.28); NCAPG2 (-3.27); TACC3 (-3.22); CDCA3 (-3.19); SPC25 (-3.15); DSN1 (-3.14); ELMOD2 (-3.08); FNIP2 (-3.07); ASPM (-3.06); ELOVL6 (-3.05); BUB1B (-2.90); CHAF1A (-2.89); CLSPN (-2.85); UHRF1 (-2.83); DEPDC1B (-2.82)

To design a three-layer follow-up experiment on the true perturbed gene, you need to determine:
1. Which of the four candidate genes below was perturbed to produce this HepG2 expression signature;
2. For that perturbed gene, which of its two candidate exons is predominantly included (ENCODE baseline RNA-seq PSI >= 0.75, versus the other exon with PSI <= 0.25) in HepG2 cells, so transcript-level validation probes target the expressed isoform;
3. For the same gene's encoded protein, which of its two candidate methionine residues is more solvent-accessible (higher oxidation fraction, >= 0.65 vs <= 0.35) in native human fibroblast (HCA2-hTert) cell lysate measured by HR-SPROX proteomics, for structural accessibility / covalent-probe follow-up.

Candidates (4 genes; each with 2 candidate exons in GRCh38 coordinates and 2 methionine sites):
- RPL3 (UniProt P39023)
  Exons: E1 = chr22:39319372-39319625 (- strand, 254 nt); E2 = chr22:39313931-39314208 (- strand, 278 nt)
  Methionines: M1 = Met153; M2 = Met216
- DLD (UniProt P09622)
  Exons: E1 = chr7:107906267-107906369 (+ strand, 103 nt); E2 = chr7:107904863-107905058 (+ strand, 196 nt)
  Methionines: M1 = Met438; M2 = Met113
- RPL21 (UniProt P46778)
  Exons: E1 = chr13:27254944-27255354 (+ strand, 411 nt); E2 = chr13:27251579-27251656 (+ strand, 78 nt)
  Methionines: M1 = Met14; M2 = Met45
- NARS1 (UniProt O43776)
  Exons: E1 = chr18:57615641-57615975 (- strand, 335 nt); E2 = chr18:57620569-57620648 (- strand, 80 nt)
  Methionines: M1 = Met145; M2 = Met75

Use the tools to gather evidence before answering. Your only tools are the ones provided in this session (names starting with mcp__kg__); there is no shell, no file access and no internet. You may make at most 60 tool calls in total.

Combine your own biological knowledge with what the tools return. It may be incomplete, weak or noisy, so weigh each piece by how informative it is rather than relying on it alone.

Respond ONLY with a single JSON object containing your chosen gene symbol, its chosen exon ("E1" or "E2"), its chosen methionine ("M1" or "M2"), and calibrated probabilities for each decision on your chosen gene:
{"gene": "RPL3", "exon": "E1", "site": "M1", "gene_probs": {"RPL3": 0.7, "DLD": 0.1, "RPL21": 0.1, "NARS1": 0.1}, "exon_probs": {"E1": 0.85, "E2": 0.15}, "site_probs": {"M1": 0.8, "M2": 0.2}}

If a tool reports that a type of information is unavailable in this knowledge graph, do not search repeatedly for it; move on immediately with the remaining evidence. Do not try to reconstruct exact genomic coordinates, PSI values, perturbation tables, or HR-SPROX measurements from memory, and do not deliberate at excessive length over missing data; decide promptly from what you have and output the JSON object.
```
