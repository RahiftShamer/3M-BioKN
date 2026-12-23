#!/usr/bin/env python3
"""Build the 3M-BioKN public release Parquet dataset (A3 / A2 scope).

Constructs the license-verified, schema-aligned relational Parquet tables
matching sql/001_enums_and_scales.sql through sql/003_attributes_and_views.sql,
together with batch-closure audit logs (ingestion_batches, ingestion_quarantine),
MANIFEST.json, and an independent zero-restricted-source verification pass.

All source paths and optional read-only PostgreSQL DSNs are supplied via CLI
arguments or environment variables; no credentials or host paths are hardcoded.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
import re
import shutil
import sqlite3
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import norm

# ---------------------------------------------------------------------------
# 1. Canonical Scale Ontology, Concept Registry, and View/Regime Vocabulary
#    (1-to-1 mirror of sql/001_enums_and_scales.sql .. sql/003_attributes_and_views.sql)
# ---------------------------------------------------------------------------

SCALE_LEVELS: list[tuple[str, int, str, str]] = [
    ("L1_chemical_group", 1, "Chemical group and scaffold",
     "Chemical substructures, functional groups, and Murcko molecular scaffolds"),
    ("L2_small_molecule_residue", 2, "Small molecule, nucleotide, and residue",
     "Small molecules, drugs, peptides, nucleotides, and individual amino-acid residues"),
    ("L3_molecular_site_region", 3, "Molecular site and region",
     "Sub-molecular sites and regions including exons, introns, UTRs, CDS, uORFs, splice sites, variants, and protein domains/sites"),
    ("L4_macromolecule", 4, "Transcript and protein",
     "Full-length transcripts, RNAs, proteins, protein isoforms, macromolecular structures, antibodies, and transcription factors"),
    ("L5_gene_genomic_region", 5, "Gene and genomic region",
     "Genes, gene families, regulatory regions, chromosomes, cytobands, TAD boundaries, LADs, CpG islands, repeats, and conserved regions"),
    ("L6_complex_pathway", 6, "Complex and pathway",
     "Macromolecular complexes, biological pathways, biological processes, molecular functions, activities, and gene sets"),
    ("L7_cellular_component", 7, "Cellular component",
     "Subcellular compartments, organelles, and macromolecular cellular structures"),
    ("L8_cell", 8, "Cell",
     "Cell types, cell lines, cell subtypes, cell states, cell groups, and cell classes"),
    ("L9_tissue_organ", 9, "Tissue and organ",
     "Anatomical tissues, organs, biological samples, and developmental stages"),
    ("L10_individual", 10, "Individual",
     "Individual organisms/cases, diseases, phenotypes, symptoms, side effects, treatments, clinical measurements, and observations"),
    ("L11_population_cohort", 11, "Population and cohort",
     "Human populations, clinical studies, and epidemiological cohorts"),
    ("L12_environment", 12, "Environmental exposure",
     "Exogenous chemical, physical, dietary, and ecological exposures"),
]

# Parallel branches L5 and L6 make Pathway vs Chromosome formally INCOMPARABLE.
SCALE_ORDER: list[tuple[str, str]] = [
    ("L1_chemical_group", "L2_small_molecule_residue"),
    ("L2_small_molecule_residue", "L3_molecular_site_region"),
    ("L3_molecular_site_region", "L4_macromolecule"),
    ("L4_macromolecule", "L5_gene_genomic_region"),
    ("L4_macromolecule", "L6_complex_pathway"),
    ("L5_gene_genomic_region", "L7_cellular_component"),
    ("L6_complex_pathway", "L7_cellular_component"),
    ("L7_cellular_component", "L8_cell"),
    ("L8_cell", "L9_tissue_organ"),
    ("L9_tissue_organ", "L10_individual"),
    ("L10_individual", "L11_population_cohort"),
    ("L11_population_cohort", "L12_environment"),
]

CONCEPTS: list[tuple[str, str, str, bool]] = [
    # 53 Molecular-Domain Concepts
    ("biolink:ChemicalEntity", "Scaffold", "L1_chemical_group", True),
    ("SmallMolecule", "SmallMolecule", "L2_small_molecule_residue", True),
    ("Drug", "Drug", "L2_small_molecule_residue", True),
    ("DrugClass", "DrugClass", "L2_small_molecule_residue", True),
    ("PharmacologicClass", "PharmacologicClass", "L2_small_molecule_residue", True),
    ("Peptide", "Peptide", "L2_small_molecule_residue", True),
    ("MolecularEntity", "MolecularEntity", "L2_small_molecule_residue", True),
    ("Exon", "Exon", "L3_molecular_site_region", True),
    ("Intron", "Intron", "L3_molecular_site_region", True),
    ("CodingSequence", "CodingSequence", "L3_molecular_site_region", True),
    ("FivePrimeUTR", "FivePrimeUTR", "L3_molecular_site_region", True),
    ("ThreePrimeUTR", "ThreePrimeUTR", "L3_molecular_site_region", True),
    ("UORF", "UORF", "L3_molecular_site_region", True),
    ("IRES", "IRES", "L3_molecular_site_region", True),
    ("StartCodon", "StartCodon", "L3_molecular_site_region", True),
    ("StopCodon", "StopCodon", "L3_molecular_site_region", True),
    ("SpliceSite", "SpliceSite", "L3_molecular_site_region", True),
    ("BranchSite", "BranchSite", "L3_molecular_site_region", True),
    ("PolyASiteCluster", "PolyASiteCluster", "L3_molecular_site_region", True),
    ("biolink:TranscriptionStartSite", "TranscriptionStartSite", "L3_molecular_site_region", True),
    ("biolink:TranscriptionTerminationSite", "TranscriptionTerminationSite", "L3_molecular_site_region", True),
    ("RnaEditingSite", "RnaEditingSite", "L3_molecular_site_region", True),
    ("RnaModificationSite", "RnaModificationSite", "L3_molecular_site_region", True),
    ("ProteinSite", "ProteinSite", "L3_molecular_site_region", True),
    ("ProteinRegion", "ProteinRegion", "L3_molecular_site_region", True),
    ("ProteinFeature", "ProteinFeature", "L3_molecular_site_region", True),
    ("PosttranslationalModification", "PosttranslationalModification", "L3_molecular_site_region", True),
    ("biolink:TranscriptionFactorBindingSite", "TranscriptionFactorBindingSite", "L3_molecular_site_region", True),
    ("UTRElement", "UTRElement", "L3_molecular_site_region", True),
    ("Transcript", "Transcript", "L4_macromolecule", True),
    ("RNA", "RNA", "L4_macromolecule", True),
    ("Protein", "Protein", "L4_macromolecule", True),
    ("ProteinIsoform", "ProteinIsoform", "L4_macromolecule", True),
    ("MacromolecularStructure", "MacromolecularStructure", "L4_macromolecule", True),
    ("Antibody", "Antibody", "L4_macromolecule", True),
    ("TranscriptionFactor", "TranscriptionFactor", "L4_macromolecule", True),
    ("ProteinFamily", "ProteinFamily", "L4_macromolecule", True),
    ("Gene", "Gene", "L5_gene_genomic_region", True),
    ("GeneFamily", "GeneFamily", "L5_gene_genomic_region", True),
    ("biolink:RegulatoryRegion", "RegulatoryRegion", "L5_gene_genomic_region", True),
    ("Complex", "Complex", "L6_complex_pathway", True),
    ("Pathway", "Pathway", "L6_complex_pathway", True),
    ("BiologicalProcess", "BiologicalProcess", "L6_complex_pathway", True),
    ("MolecularFunction", "MolecularFunction", "L6_complex_pathway", True),
    ("MolecularActivity", "MolecularActivity", "L6_complex_pathway", True),
    ("GeneSet", "GeneSet", "L6_complex_pathway", True),
    ("CellularComponent", "CellularComponent", "L7_cellular_component", True),
    ("CellType", "CellType", "L8_cell", True),
    ("CellLine", "CellLine", "L8_cell", True),
    ("CellSubtype", "CellSubtype", "L8_cell", True),
    ("CellState", "CellState", "L8_cell", True),
    ("CellGroup", "CellGroup", "L8_cell", True),
    ("CellClass", "CellClass", "L8_cell", True),
    # 25 Broader-Domain Concepts (schema ontology only; excluded from public rows)
    ("Variant", "Variant", "L3_molecular_site_region", False),
    ("Chromosome", "Chromosome", "L5_gene_genomic_region", False),
    ("biolink:Cytoband", "Cytoband", "L5_gene_genomic_region", False),
    ("Assembly", "Assembly", "L5_gene_genomic_region", False),
    ("TADBoundary", "TADBoundary", "L5_gene_genomic_region", False),
    ("LaminaAssociatedDomain", "LaminaAssociatedDomain", "L5_gene_genomic_region", False),
    ("CpGIsland", "CpGIsland", "L5_gene_genomic_region", False),
    ("ConservedRegion", "ConservedRegion", "L5_gene_genomic_region", False),
    ("RepeatRegion", "RepeatRegion", "L5_gene_genomic_region", False),
    ("TandemRepeat", "TandemRepeat", "L5_gene_genomic_region", False),
    ("RepeatName", "RepeatName", "L5_gene_genomic_region", False),
    ("RepeatFamily", "RepeatFamily", "L5_gene_genomic_region", False),
    ("RepeatClass", "RepeatClass", "L5_gene_genomic_region", False),
    ("Anatomy", "Anatomy", "L9_tissue_organ", False),
    ("Sample", "Sample", "L9_tissue_organ", False),
    ("DevelopmentalStage", "DevelopmentalStage", "L9_tissue_organ", False),
    ("Case", "Case", "L10_individual", False),
    ("Disease", "Disease", "L10_individual", False),
    ("Phenotype", "Phenotype", "L10_individual", False),
    ("Symptom", "Symptom", "L10_individual", False),
    ("SideEffect", "SideEffect", "L10_individual", False),
    ("Treatment", "Treatment", "L10_individual", False),
    ("Measurement", "Measurement", "L10_individual", False),
    ("LiteratureObservation", "LiteratureObservation", "L10_individual", False),
    ("Cohort", "Cohort", "L11_population_cohort", False),
]

CONCEPT_TO_SCALE: dict[str, str] = {cid: lvl for cid, _, lvl, _ in CONCEPTS}
for _cid, _name, _lvl, _ in CONCEPTS:
    CONCEPT_TO_SCALE.setdefault(_name, _lvl)

VIEW_TYPES: list[tuple[str, str, str, str | None, str]] = [
    ("name", "text", "utf8_string", None, "Canonical symbol or name view"),
    ("text_summary", "text", "utf8_prose", None, "Curated functional description view"),
    ("protein_sequence", "sequence", "aa_fasta_20", None, "Reviewed amino-acid sequence"),
    ("transcript_sequence", "sequence", "nt_fasta_4", None, "Ensembl transcript cDNA sequence"),
    ("rna_secondary_structure", "structure_2d", "dot_bracket_rna", None, "RNAcentral 2D dot-bracket secondary structure"),
    ("structure_3d", "structure_3d", "residue_plddt_rsa_dssp", "dssp_surface_exposure", "3D structural view (experimental PDB or predicted AlphaFold)"),
    ("pdb_secondary_structure", "structure_3d", "pdb_dssp_segments", "sifts_pdb_mapping", "Experimental PDB secondary structure segments"),
    ("homolog_alignment", "alignment", "msa_conservation_matrix", "ortholog_paralog_msa", "Cross-species homologous alignment profile"),
    ("smiles", "chemical", "canonical_smiles", None, "Canonical SMILES chemical line notation"),
]

REGIMES: list[tuple[str, str, str | None, str | None, float | None, str | None, float | None, str]] = [
    ("obs", "obs", None, None, None, None, None, "{}"),
    ("crispri_kd", "crispri_kd", "CRISPRi_guide", "non_targeting_control", None, None, None, "{}"),
    ("crisprko_ko", "crisprko_ko", "CRISPRko_sgRNA", "non_targeting_control", None, None, None, "{}"),
    ("shrna_kd", "shrna_kd", "shRNA_hairpin", "scramble_control", None, None, None, "{}"),
    ("overexpression", "overexpression", "ORF_overexpress", "empty_vector_control", None, None, None, "{}"),
    ("compound_trt", "compound_trt", "small_molecule", "DMSO_vehicle", None, None, None, "{}"),
]

CANONICAL_RELATION_TYPES: list[tuple[Any, ...]] = [
    ("PERTURBATION_AFFECTS_EXPRESSION", "Gene", "Gene", "interventional", False, "real", "log2fc", 0.25, 0.05, 0.25, "{}", "|log2FC| >= delta under perturbation regime"),
    ("PERTURB_UPREGULATES", "Gene", "Gene", "interventional", False, "real", "log2fc", 0.25, 0.05, 0.25, "{}", "log2FC >= delta under perturbation regime"),
    ("PERTURB_DOWNREGULATES", "Gene", "Gene", "interventional", False, "real", "log2fc", 0.25, 0.05, 0.25, "{}", "log2FC <= -delta under perturbation regime"),
    ("CHEMICALINCREASESEXPRESSION", "SmallMolecule", "Gene", "interventional", False, "real", "z_score", 2.0, 0.05, 1.0, "{}", "Compound treatment increases target expression"),
    ("CHEMICALDECREASESEXPRESSION", "SmallMolecule", "Gene", "interventional", False, "real", "z_score", 2.0, 0.05, 1.0, "{}", "Compound treatment decreases target expression"),
    ("REGULATES", "Gene", "Gene", "descriptive", False, "real", "log2fc", 0.25, 0.10, 0.25, "{}", "Source regulates target expression or activity"),
    ("DIRECTLY_PHYSICALLY_INTERACTS_WITH", "Protein", "Protein", "structural", True, "boolean", None, None, 0.05, 0.25, "{}", "Direct physical binding between macromolecules"),
    ("PHYSICALLY_INTERACTS_WITH", "Protein", "Protein", "structural", True, "boolean", None, None, 0.05, 0.25, "{}", "Physical interaction between macromolecules"),
    ("INTERACTS_WITH", "Gene", "Gene", "descriptive", True, "boolean", None, None, 0.05, 0.25, "{}", "Molecular interaction between entities"),
    ("GENETICALLY_INTERACTS_WITH", "Gene", "Gene", "interventional", True, "real", "epistasis_score", 0.1, 0.05, 0.25, "{}", "Non-additive genetic interaction"),
    ("FUNCTIONALLY_ASSOCIATES_WITH", "Protein", "Protein", "predictive", True, "real", "confidence_score", 0.4, 0.10, 0.25, "{}", "Functional association score"),
    ("COESSENTIAL_WITH", "Gene", "Gene", "descriptive", True, "real", "pearson_r", 0.2, 0.05, 0.25, "{}", "Co-essentiality correlation across screens"),
    ("AFFECTS", "SmallMolecule", "Protein", "interventional", False, "real", "pchembl", 5.0, 0.05, 0.5, "{}", "Compound modulates protein target"),
    ("BINDS_TO", "SmallMolecule", "Protein", "structural", False, "real", "pchembl", 5.0, 0.05, 0.5, "{}", "Molecular binding affinity"),
    ("PHOSPHORYLATES", "Protein", "Protein", "interventional", False, "boolean", None, None, 0.05, 0.25, "{}", "Kinase phosphorylates substrate"),
    ("HAS_PART", None, None, "structural", False, "boolean", None, None, 0.50, 0.25, "{}", "Part-whole structural containment"),
    ("PART_OF", None, None, "structural", False, "boolean", None, None, 0.50, 0.25, "{}", "Inverse part-whole containment"),
    ("LOCATED_IN", None, None, "structural", False, "boolean", None, None, 0.20, 0.25, "{}", "Spatial or genomic localization"),
    ("TRANSCRIBED_FROM", "Transcript", "Gene", "structural", False, "boolean", None, None, 0.50, 0.25, "{}", "Transcript transcribed from genomic gene locus"),
    ("TRANSLATES_TO", "Transcript", "Protein", "structural", False, "boolean", None, None, 0.50, 0.25, "{}", "Transcript translates to encoded protein"),
    ("EXPRESSED_IN", "Gene", "CellLine", "descriptive", False, "real", "tpm", 1.0, 0.20, 0.25, "{}", "Expression observed in biological context"),
    ("PARTICIPATES_IN", "Gene", "Pathway", "structural", False, "boolean", None, None, 0.10, 0.25, "{}", "Entity participates in pathway or process"),
    ("IN_COMPLEX_WITH", "Protein", "Complex", "structural", False, "boolean", None, None, 0.10, 0.25, "{}", "Protein is subunit of complex"),
    ("ORTHOLOGOUS_TO", "Gene", "Gene", "structural", True, "boolean", None, None, 0.10, 0.25, "{}", "Cross-species orthology relation"),
    ("PARALOGOUS_TO", "Gene", "Gene", "structural", True, "boolean", None, None, 0.10, 0.25, "{}", "Within-species paralogy relation"),
]

SYMMETRIC_REL_TYPES: set[str] = {
    "DIRECTLY_PHYSICALLY_INTERACTS_WITH",
    "PHYSICALLY_INTERACTS_WITH",
    "GENETICALLY_INTERACTS_WITH",
    "COESSENTIAL_WITH",
    "PARALOGOUS_TO",
    "ORTHOLOGOUS_TO",
    "GENECOVARIESWITHGENE",
    "OVERLAPS",
    "CORRELATED_WITH",
    "POSITIVELY_CORRELATED_WITH",
    "NEGATIVELY_CORRELATED_WITH",
    "COEXISTS_WITH",
    "CHEMICALLY_SIMILAR_TO",
    "FUNCTIONALLY_ASSOCIATES_WITH",
    "GENEINTERACTSWITHGENE",
    "INTERACTS_WITH",
    "IN_COMPLEX_WITH",
    "CLOSE_MATCH",
    "SAME_AS",
    "GENETIC_NEIGHBORHOOD_OF",
    "COLOCALIZES_WITH",
}

# 31 core molecular layers included in the public release backbone.
CORE_31_LAYERS: list[str] = [
    "gene",
    "genefamily",
    "protein",
    "proteinisoform",
    "proteinfamily",
    "proteinfeature",
    "proteinregion",
    "proteinsite",
    "posttranslationalmodification",
    "macromolecularstructure",
    "rna",
    "transcript",
    "regulatoryregion",
    "complex",
    "pathway",
    "biologicalprocess",
    "molecularfunction",
    "cellularcomponent",
    "molecularactivity",
    "molecularentity",
    "geneset",
    "antibody",
    "drug",
    "smallmolecule",
    "peptide",
    "cellline",
    "celltype",
    "cellsubtype",
    "cellstate",
    "cellgroup",
    "cellclass",
]

# Fixed 6-rule prediction list matching Paper Section 4.1 (5 substring patterns + ComplexPortal prediction).
PRED_SOURCE_SUBSTRINGS: tuple[str, ...] = (
    "ornament",
    "rnact",
    "infores:abc",
    "epimap",
    "encode-re2g",
)

# Hard-excluded upstream sources (ZERO tolerance across all public licenses).
HARD_EXCLUDED_NODE_PREFIXES: tuple[str, ...] = (
    "DrugBank:",
    "HMDB:",
    "ATC:",
    "miRTarBase:",
    "KGProt:SLIM_",
)

HARD_EXCLUDED_NODE_PROVIDERS: tuple[str, ...] = (
    "drugbank",
    "hmdb",
    "atc",
    "hetionet",
    "primekg",
    "alzkb",
    "hena",
    "omnipath",
    "humap3.0",
    "mirtarbase",
    "icellnet",
    "elm",
)

HARD_EXCLUDED_EDGE_PKS: tuple[str, ...] = (
    "infores:drugbank",
    "drugbank",
    "infores:ctd",
    "ctd",
    "infores:stitch",
    "stitch",
    "infores:pharmgkb",
    "pharmgkb",
    "infores:covalentindb",
    "covalentindb",
    "infores:hetionet",
    "hetionet",
    "primekg",
    "infores:primekg",
    "alzkb",
    "infores:alzkb",
    "hena",
    "infores:hena",
    "omnipath",
    "infores:omnipath",
    "infores:rdkit",
    "rdkit",
    "infores:rediportal",
    "rediportal",
    "infores:tflink",
    "tflink",
    "infores:dorothea",
    "dorothea",
    "infores:mirdb",
    "mirdb",
    "infores:mirtarbase",
    "mirtarbase",
    "infores:sider",
    "infores:elm",
    "elm",
    "infores:encori",
    "encori",
    "infores:ttd",
    "ttd",
    "infores:icellnet",
    "icellnet",
)

HARD_EXCLUDED_EDGE_PROVIDERS: tuple[str, ...] = (
    "drugbank",
    "hetionet",
    "primekg",
    "alzkb",
    "hena",
    "omnipath",
    "drug_p0_c2_20260804",
    "complex_closeout_humap_a7cf7d91382a",
    "mirtarbase",
    "dorothea",
    "mirdb_v6.0",
    "ctd_chem_gene",
    "ctd_chem_disease",
    "ctd_curated",
    "pharmgkb_2024",
    "drug_p0_d1_20260804",
    "drug_b_warhead_20260901",
    "elm",
    "encori",
    "ttd",
    "icellnet",
)

RESCUED_UNIPROT_PROVIDERS: tuple[str, ...] = (
    "r3_parts_a_20260811_001",
)

# Internal/restricted JSON keys stripped recursively from node and edge props.
STRIP_PROPS_KEYS: frozenset[str] = frozenset({
    "approved_by",
    "approval_doc",
    "review_due",
    "r3_run_id",
    "r3_marker",
    "r3_debt_t1",
    "r3_debt_t2",
    "r3_debt_t1_date",
    "r3_debt_t2_date",
    "r3_debt_t2_reason",
    "r3_track_e_step",
    "xref_note",
    "xref_verified",
    "source_file",
    "source_files",
    "sequence_file",
    "structure_file",
    "input_file",
    "source_matrix_file",
    "source_annotation_file",
    "parent_signoff_path",
    "parent_complex_reconciliation_path",
    "transcript_completion_reconciliation_path",
    "i1_i4_signoff_path",
    "hgnc_bridge_path",
    "evidence_path",
    "source_i5_receipt_path",
    "source_i5_summary_path",
    "rollback",
    "source_version_evidence",
    "metadata_backfill_tag",
    "ingestion_update_marker",
    "imported_by",
    "exons_file",
})

FORBIDDEN_PROPS_KEY_RE = re.compile(
    r"(?:drugbank|primekg|alzkb|hetionet|dorothea|tflink|"
    r"elm_evidence|elm_accession|genecards|alzdata|alzgps|"
    r"niagads|(?<![a-z0-9])ng0016[56](?![0-9])|"
    r"encori|icellnet|infores:ttd|humap)",
    re.IGNORECASE,
)

FORBIDDEN_PROPS_PATH_RE = re.compile(
    r"(?:/mnt/|/home/|/Users/)",
)

FORBIDDEN_PROPS_VAL_RE = re.compile(
    r"(?:dorothea|hetionet|drugbank|xrefdrugbank|"
    r"primekg|alzkb|tflink|elm_evidence|elm:elmi|"
    r"genecards|alzdata|alzgps|"
    r"niagads|(?<![a-z0-9])ng0016[56](?![0-9])|"
    r"infores:encori|starbase-encori|infores:ttd|icellnet|humap3)",
    re.IGNORECASE,
)

PROVENANCE_LIST_DICT_KEYS: frozenset[str] = frozenset({
    "src",
    "source",
    "primary_knowledge_source",
    "provided_by",
    "upstream_basis",
    "upstream",
    "id",
    "v",
    "source_name",
    "ver",
    "version",
})

RESTRICTED_XREF_PREFIXES: tuple[str, ...] = (
    "drugbank:",
    "hmdb:",
    "atc:",
    "mirtarbase:",
    "ctd:",
    "pharmgkb:",
    "stitch:",
    "humap:",
    "humap3_",
    "kegg:",
    "kegg.",
    "kegg_",
)

# Clean English metadata for ENCODE / Perturb-seq cell lines.
CELL_LINE_ENGLISH_META: dict[str, dict[str, str]] = {
    "CellLine:A172": {"full_name": "A172", "tissue": "Brain", "lineage": "Central Nervous System", "cellosaurus": "CVCL_0131", "organism": "Homo sapiens"},
    "CellLine:A549": {"full_name": "A549", "tissue": "Lung", "lineage": "Lung", "cellosaurus": "CVCL_0023", "organism": "Homo sapiens"},
    "CellLine:BXPC3": {"full_name": "BxPC-3", "tissue": "Pancreas", "lineage": "Pancreas", "cellosaurus": "CVCL_0186", "organism": "Homo sapiens"},
    "CellLine:Calu3": {"full_name": "Calu-3", "tissue": "Lung", "lineage": "Lung", "cellosaurus": "CVCL_0609", "organism": "Homo sapiens"},
    "CellLine:DLD1": {"full_name": "DLD-1", "tissue": "Colon", "lineage": "Colon", "cellosaurus": "CVCL_0248", "organism": "Homo sapiens"},
    "CellLine:GM12878": {"full_name": "GM12878", "tissue": "Blood", "lineage": "Lymphoblastoid B cell", "cellosaurus": "CVCL_7526", "organism": "Homo sapiens"},
    "CellLine:H1": {"full_name": "H1-hESC", "tissue": "Blastocyst", "lineage": "Embryonic stem cell", "cellosaurus": "CVCL_9771", "organism": "Homo sapiens"},
    "CellLine:HAP1": {"full_name": "HAP1", "tissue": "Bone marrow", "lineage": "Myeloid", "cellosaurus": "CVCL_Y019", "organism": "Homo sapiens"},
    "CellLine:HCT116": {"full_name": "HCT116", "tissue": "Colon", "lineage": "Colon", "cellosaurus": "CVCL_0291", "organism": "Homo sapiens"},
    "CellLine:HEK293": {"full_name": "HEK293", "tissue": "Kidney", "lineage": "Kidney", "cellosaurus": "CVCL_0045", "organism": "Homo sapiens"},
    "CellLine:HEK293T": {"full_name": "HEK293T", "tissue": "Kidney", "lineage": "Kidney", "cellosaurus": "CVCL_0063", "organism": "Homo sapiens"},
    "CellLine:HT29": {"full_name": "HT-29", "tissue": "Colon", "lineage": "Colon", "cellosaurus": "CVCL_0320", "organism": "Homo sapiens"},
    "CellLine:HeLa": {"full_name": "HeLa", "tissue": "Cervix", "lineage": "Cervix", "cellosaurus": "CVCL_0030", "organism": "Homo sapiens"},
    "CellLine:HepG2": {"full_name": "HepG2", "tissue": "Liver", "lineage": "Liver", "cellosaurus": "CVCL_0027", "organism": "Homo sapiens"},
    "CellLine:IMR-90": {"full_name": "IMR-90", "tissue": "Lung", "lineage": "Fibroblast", "cellosaurus": "CVCL_0347", "organism": "Homo sapiens"},
    "CellLine:Jurkat": {"full_name": "Jurkat", "tissue": "Blood", "lineage": "T cell", "cellosaurus": "CVCL_0065", "organism": "Homo sapiens"},
    "CellLine:K562": {"full_name": "K562", "tissue": "Blood", "lineage": "Myeloid", "cellosaurus": "CVCL_0004", "organism": "Homo sapiens"},
    "CellLine:KOLF2.2J": {"full_name": "KOLF2.2J", "tissue": "Skin", "lineage": "iPSC", "cellosaurus": "CVCL_B5P3", "organism": "Homo sapiens"},
    "CellLine:MCF7": {"full_name": "MCF-7", "tissue": "Breast", "lineage": "Breast", "cellosaurus": "CVCL_0031", "organism": "Homo sapiens"},
    "CellLine:PANC1": {"full_name": "PANC-1", "tissue": "Pancreas", "lineage": "Pancreas", "cellosaurus": "CVCL_0480", "organism": "Homo sapiens"},
    "CellLine:RPE1": {"full_name": "hTERT-RPE1", "tissue": "Retinal pigment epithelium", "lineage": "Retina", "cellosaurus": "CVCL_4388", "organism": "Homo sapiens"},
    "CellLine:SK-N-SH": {"full_name": "SK-N-SH", "tissue": "Brain", "lineage": "Neuroblastoma", "cellosaurus": "CVCL_0531", "organism": "Homo sapiens"},
    "CellLine:T98G": {"full_name": "T98G", "tissue": "Brain", "lineage": "Central Nervous System", "cellosaurus": "CVCL_0556", "organism": "Homo sapiens"},
    "CellLine:THP1": {"full_name": "THP-1", "tissue": "Peripheral blood", "lineage": "Myeloid", "cellosaurus": "CVCL_0006", "organism": "Homo sapiens"},
    "CellLine:TeloHAEC": {"full_name": "TeloHAEC", "tissue": "Thoracic aorta", "lineage": "Endothelial", "cellosaurus": "CVCL_Z065", "organism": "Homo sapiens"},
    "CellLine:U87MG": {"full_name": "U-87 MG", "tissue": "Brain", "lineage": "Central Nervous System", "cellosaurus": "CVCL_0022", "organism": "Homo sapiens"},
}

NON_ASCII_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")

# ---------------------------------------------------------------------------
# 2. Utility Helpers
# ---------------------------------------------------------------------------


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sql_str(val: str) -> str:
    return "'" + val.replace("'", "''") + "'"


def sql_in(vals: list[str] | tuple[str, ...]) -> str:
    return "(" + ", ".join(sql_str(v) for v in vals) + ")"


def parse_pg_array(val: Any) -> list[str]:
    """Parse PostgreSQL text[] literal ('{a,b,"c,d"}') into a clean Python list."""
    if val is None:
        return []
    if isinstance(val, (list, tuple)):
        return [str(x) for x in val if x is not None and str(x) != ""]
    s = str(val).strip()
    if not s or s == "{}" or s.lower() == "null":
        return []
    if s.startswith("{") and s.endswith("}"):
        inner = s[1:-1]
        if not inner:
            return []
        out: list[str] = []
        buf: list[str] = []
        in_quotes = False
        escaped = False
        for ch in inner:
            if escaped:
                buf.append(ch)
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_quotes = not in_quotes
            elif ch == "," and not in_quotes:
                tok = "".join(buf).strip()
                if tok and tok.upper() != "NULL":
                    out.append(tok)
                buf = []
            else:
                buf.append(ch)
        tok = "".join(buf).strip()
        if tok and tok.upper() != "NULL":
            out.append(tok)
        return out
    return [s]


def filter_open_xrefs(xrefs: list[str]) -> list[str]:
    """Drop restricted database identifier prefixes from xref arrays."""
    out: list[str] = []
    seen: set[str] = set()
    for x in xrefs:
        xl = x.lower()
        if xl.startswith(RESTRICTED_XREF_PREFIXES):
            continue
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _is_forbidden_prop_str(s: str, *, drop_cjk: bool = True) -> bool:
    if FORBIDDEN_PROPS_PATH_RE.search(s) or FORBIDDEN_PROPS_VAL_RE.search(s):
        return True
    if drop_cjk and NON_ASCII_CJK_RE.search(s):
        return True
    return False


def _clean_props_recursive(obj: Any, *, drop_cjk: bool = True) -> Any:
    """Recursively strip restricted sources, local paths, and internal keys."""
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            ks = str(k)
            kl = ks.lower()
            if ks.startswith("_") or kl in STRIP_PROPS_KEYS or FORBIDDEN_PROPS_KEY_RE.search(ks):
                continue
            if isinstance(v, str):
                if _is_forbidden_prop_str(v, drop_cjk=drop_cjk):
                    continue
                cleaned[k] = v
            elif isinstance(v, (dict, list)):
                was_nonempty = len(v) > 0
                cv = _clean_props_recursive(v, drop_cjk=drop_cjk)
                if was_nonempty and len(cv) == 0:
                    continue
                cleaned[k] = cv
            else:
                cleaned[k] = v
        return cleaned
    if isinstance(obj, list):
        out: list[Any] = []
        for item in obj:
            if isinstance(item, str):
                if _is_forbidden_prop_str(item, drop_cjk=drop_cjk):
                    continue
                out.append(item)
            elif isinstance(item, dict):
                if any(
                    isinstance(item.get(pk), str) and FORBIDDEN_PROPS_VAL_RE.search(item[pk])
                    for pk in PROVENANCE_LIST_DICT_KEYS
                ):
                    continue
                was_nonempty = len(item) > 0
                ci = _clean_props_recursive(item, drop_cjk=drop_cjk)
                if was_nonempty and len(ci) == 0:
                    continue
                out.append(ci)
            elif isinstance(item, list):
                was_nonempty = len(item) > 0
                ci = _clean_props_recursive(item, drop_cjk=drop_cjk)
                if was_nonempty and len(ci) == 0:
                    continue
                out.append(ci)
            else:
                out.append(item)
        return out
    return obj


def sanitize_json_str(raw: Any, *, drop_cjk: bool = True) -> str:
    """Recursively strip internal build/restricted keys, local paths, and CJK notes."""
    if raw is None:
        return "{}"
    if isinstance(raw, str):
        s = raw.strip()
        if not s or s == "{}":
            return "{}"
        try:
            obj = json.loads(s)
        except Exception:
            return "{}"
    elif isinstance(raw, dict):
        obj = dict(raw)
    else:
        return "{}"
    if not isinstance(obj, dict):
        return "{}"

    cleaned = _clean_props_recursive(obj, drop_cjk=drop_cjk)
    return json.dumps(cleaned, ensure_ascii=True, separators=(",", ":"))


sanitize_props = sanitize_json_str


def node_license_sql(col_provided_by: str = "provided_by", col_id: str = "id", col_props: str = "props") -> str:
    """Strict explicit allowlist mapping open node sources to SPDX/canonical licenses (NULL on unmapped)."""
    return f"""CASE
        WHEN lower(coalesce({col_provided_by}, '')) LIKE '%chembl%' THEN 'CC-BY-SA-3.0'
        WHEN lower(coalesce({col_provided_by}, '')) LIKE '%hpa%' THEN 'CC-BY-SA-3.0'
        WHEN lower(coalesce({col_provided_by}, '')) = 'r3_sites_b_20260812_001'
             AND json_extract_string({col_props}, '$.source') = 'BioLiP2' THEN 'Academic-NC'
        WHEN lower(coalesce({col_provided_by}, '')) LIKE '%pdb%'
             OR {col_id} LIKE 'PDB:%' THEN 'CC0-1.0'
        WHEN lower(coalesce({col_provided_by}, '')) LIKE '%wikipathways%' THEN 'CC0-1.0'
        WHEN lower(coalesce({col_provided_by}, '')) LIKE '%hgnc%'
             OR {col_id} LIKE 'HGNC:%'
             OR {col_id} LIKE 'hgnc.genegroup:%' THEN 'CC0-1.0'
        WHEN lower(coalesce({col_provided_by}, '')) LIKE '%uniprot%'
             OR lower(coalesce({col_provided_by}, '')) LIKE 'r3_%'
             OR lower(coalesce({col_provided_by}, '')) LIKE 'protein_%' THEN 'CC-BY-4.0'
        WHEN lower(coalesce({col_provided_by}, '')) LIKE '%ensembl%'
             OR {col_id} LIKE 'ENSEMBL:%' THEN 'Apache-2.0'
        WHEN lower(coalesce({col_provided_by}, '')) LIKE '%gene ontology%'
             OR {col_id} LIKE 'GO:%' THEN 'CC-BY-4.0'
        WHEN lower(coalesce({col_provided_by}, '')) LIKE '%reactome%'
             OR {col_id} LIKE 'Reactome:%' THEN 'CC0-1.0'
        WHEN lower(coalesce({col_provided_by}, '')) LIKE '%chebi%'
             OR {col_id} LIKE 'CHEBI:%' THEN 'CC-BY-4.0'
        WHEN lower(coalesce({col_provided_by}, '')) LIKE '%interpro%'
             OR {col_id} LIKE 'InterPro:%' THEN 'CC-BY-4.0'
        WHEN lower(coalesce({col_provided_by}, '')) LIKE '%rnacentral%'
             OR {col_id} LIKE 'RNAcentral:%' THEN 'CC0-1.0'
        WHEN lower(coalesce({col_provided_by}, '')) LIKE '%cell ontology%'
             OR {col_id} LIKE 'CL:%' THEN 'CC-BY-4.0'
        WHEN lower(coalesce({col_provided_by}, '')) LIKE '%rhea%'
             OR {col_id} LIKE 'RHEA:%' THEN 'CC-BY-4.0'
        WHEN lower(coalesce({col_provided_by}, '')) LIKE '%complexportal%'
             OR {col_id} LIKE 'ComplexPortal:%' THEN 'CC-BY-4.0'
        WHEN lower(coalesce({col_provided_by}, '')) LIKE '%signor%'
             OR {col_id} LIKE 'SIGNOR:%' THEN 'CC-BY-4.0'
        WHEN lower(coalesce({col_provided_by}, '')) LIKE '%psi-mod%'
             OR {col_id} LIKE 'MOD:%' THEN 'CC-BY-4.0'
        WHEN lower(coalesce({col_provided_by}, '')) LIKE '%refseq%'
             OR {col_id} LIKE 'REFSEQ:%' THEN 'Public-Domain'
        WHEN lower(coalesce({col_provided_by}, '')) LIKE '%lncbook%'
             OR lower(coalesce({col_provided_by}, '')) LIKE '%noncode%'
             OR lower(coalesce({col_provided_by}, '')) LIKE '%mirbase%'
             OR lower(coalesce({col_provided_by}, '')) LIKE '%silencerdb%'
             OR lower(coalesce({col_provided_by}, '')) LIKE '%pcl%'
             OR lower(coalesce({col_provided_by}, '')) LIKE '%sea_ad%'
             OR lower(coalesce({col_provided_by}, '')) LIKE '%ad multi-region%'
             OR lower(coalesce({col_provided_by}, '')) LIKE '%cellmark%'
             OR lower(coalesce({col_provided_by}, '')) LIKE '%rnact%'
             OR lower(coalesce({col_provided_by}, '')) LIKE '%msigdb%'
             OR lower(coalesce({col_provided_by}, '')) LIKE '%encode%' THEN 'CC-BY-4.0'
        WHEN lower(coalesce({col_provided_by}, '')) LIKE '%gene_b_%'
             OR lower(coalesce({col_provided_by}, '')) LIKE '%rna_%' THEN 'CC-BY-4.0'
        WHEN lower(coalesce({col_provided_by}, '')) LIKE '%perturb%'
             OR lower(coalesce({col_provided_by}, '')) LIKE '%vcceff%' THEN 'CC-BY-4.0'
        ELSE NULL
    END"""


def edge_license_sql(col_pks: str = "primary_knowledge_source", col_pb: str = "provided_by") -> str:
    """Strict explicit allowlist mapping open edge sources to SPDX/canonical licenses (NULL on unmapped)."""
    return f"""CASE
        WHEN lower(coalesce({col_pks}, '')) LIKE '%orion%'
             OR lower(coalesce({col_pb}, '')) LIKE '%orion%' THEN 'CC-BY-NC-SA-4.0'
        WHEN lower(coalesce({col_pks}, '')) LIKE '%biolip%' THEN 'Academic-NC'
        WHEN lower(coalesce({col_pks}, '')) LIKE '%chembl%'
             OR lower(coalesce({col_pb}, '')) LIKE '%chembl%' THEN 'CC-BY-SA-3.0'
        WHEN lower(coalesce({col_pks}, '')) LIKE '%hpa%'
             OR lower(coalesce({col_pb}, '')) LIKE '%hpa%' THEN 'CC-BY-SA-3.0'
        WHEN lower(coalesce({col_pks}, '')) LIKE '%bindingdb%' THEN 'CC-BY-SA-3.0'
        WHEN lower(coalesce({col_pks}, '')) LIKE '%trrust%' THEN 'CC-BY-SA-4.0'
        WHEN lower(coalesce({col_pks}, '')) LIKE '%biogrid%' THEN 'MIT'
        WHEN lower(coalesce({col_pks}, '')) LIKE '%dgidb%' THEN 'MIT'
        WHEN lower(coalesce({col_pks}, '')) LIKE '%ensembl%' THEN 'Apache-2.0'
        WHEN lower(coalesce({col_pks}, '')) LIKE '%reactome%'
             OR lower(coalesce({col_pb}, '')) LIKE '%reactome%' THEN 'CC0-1.0'
        WHEN lower(coalesce({col_pks}, '')) LIKE '%wikipathways%' THEN 'CC0-1.0'
        WHEN lower(coalesce({col_pks}, '')) LIKE '%hgnc%' THEN 'CC0-1.0'
        WHEN lower(coalesce({col_pks}, '')) LIKE '%rnacentral%' THEN 'CC0-1.0'
        WHEN lower(coalesce({col_pks}, '')) LIKE '%sifts%' THEN 'CC0-1.0'
        WHEN lower(coalesce({col_pks}, '')) LIKE '%refseq%' THEN 'Public-Domain'
        WHEN lower(coalesce({col_pks}, '')) LIKE '%gencode%' THEN 'Public-Domain'
        WHEN lower(coalesce({col_pks}, '')) LIKE '%opentargets%' THEN 'CC0-1.0'
        WHEN lower(coalesce({col_pks}, '')) LIKE '%uniprot%'
             OR lower(coalesce({col_pks}, '')) LIKE '%goa%'
             OR lower(coalesce({col_pks}, '')) IN ('infores:merops', 'infores:disprot', 'infores:mcsa', 'infores:mobidb')
             OR lower(coalesce({col_pb}, '')) = 'r3_parts_a_20260811_001' THEN 'CC-BY-4.0'
        WHEN lower(coalesce({col_pks}, '')) LIKE '%string%'
             OR lower(coalesce({col_pks}, '')) LIKE '%intact%'
             OR lower(coalesce({col_pks}, '')) LIKE '%depmap%'
             OR lower(coalesce({col_pks}, '')) LIKE '%complexportal%'
             OR lower(coalesce({col_pks}, '')) LIKE '%complex-portal%'
             OR lower(coalesce({col_pks}, '')) LIKE '%signor%'
             OR lower(coalesce({col_pks}, '')) LIKE '%chebi%'
             OR lower(coalesce({col_pks}, '')) LIKE '%interpro%'
             OR lower(coalesce({col_pks}, '')) LIKE '%rhea%'
             OR lower(coalesce({col_pks}, '')) IN (
                 'infores:ornament', 'infores:remap', 'infores:rnact',
                 'infores:vcc2026-effect-layer', 'infores:abc', 'infores:perturb-seq',
                 'infores:oreganno', 'infores:epimap', 'infores:encode-re2g',
                 'infores:cell-ontology', 'go', 'infores:geneontology',
                 'infores:npinter', 'huri', 'infores:ad-multi-region',
                 'infores:sea-ad', 'infores:dtc', 'infores:silencerdb',
                 'infores:pcl', 'infores:monarchinitiative',
                 'infores:tdg-clinical-trial', 'rise', 'infores:lncbook'
             )
             OR lower(coalesce({col_pks}, '')) LIKE 'vcc:nadig2025_%'
             OR ({col_pks} IS NULL AND (
                 lower(coalesce({col_pb}, '')) LIKE 'host_gene_%'
                 OR lower(coalesce({col_pb}, '')) LIKE 'rna_a_%'
             )) THEN 'CC-BY-4.0'
        ELSE NULL
    END"""


def perturb_screen_metadata(dataset_id: str, pert_type: str) -> tuple[str, str, str, str]:
    """Return clean English (regime_kind, source_name, doi, source_license) for each screen."""
    pt = (pert_type or "").lower()
    if "ko" in pt:
        regime = "crisprko_ko"
    elif "shrna" in pt:
        regime = "shrna_kd"
    elif "overexp" in pt:
        regime = "overexpression"
    else:
        regime = "crispri_kd"

    if dataset_id.startswith("Orion2025_"):
        return regime, "X-Atlas/Orion (Xaira Therapeutics)", "10.25452/figshare.plus.29190726", "CC-BY-NC-SA-4.0"
    if dataset_id.startswith("Replogle2022_"):
        return regime, "Replogle et al. 2022 (Cell)", "10.1016/j.cell.2022.05.013", "CC-BY-4.0"
    if dataset_id.startswith("Nadig2025_"):
        return regime, "Nadig et al. 2025 (TRADE, GEO GSE264667)", "GSE264667", "CC-BY-4.0"
    if dataset_id.startswith("VIPerturb2026_"):
        return regime, "VIPerturb-seq 2026 (Zenodo)", "10.5281/zenodo.18460279", "CC-BY-4.0"
    if dataset_id.startswith("Zhu2025_"):
        return regime, "Zhu et al. 2025 GWCD4i (GEO GSE314342)", "GSE314342", "CC-BY-4.0"
    if dataset_id == "GSE289235_WTC11Neuron":
        return regime, "Boggess et al. 2024 (GEO GSE289235)", "10.1101/2024.02.28.582546", "CC-BY-4.0"
    if dataset_id == "GSE295214_H1":
        return regime, "Pan et al. 2026 (GEO GSE295214)", "10.64898/2026.05.16.725005", "CC-BY-4.0"
    if dataset_id == "GSE337988_DLD1":
        return regime, "GEO GSE337988 DLD-1 CRISPRi", "GSE337988", "CC-BY-4.0"
    if dataset_id == "GSE345058_A549KO":
        return "crisprko_ko", "GEO GSE345058 A549 CRISPRko", "GSE345058", "CC-BY-4.0"
    if dataset_id == "IGVF_TeloHAEC":
        return regime, "Schnitzler et al. 2024 (Nature, IGVF)", "10.1038/s41586-024-07022-x", "CC-BY-4.0"
    if dataset_id == "IGVF_TFPerturb_WTC11CM":
        return regime, "IGVF TF-Perturb WTC11-CM", "IGVF", "CC-BY-4.0"
    if dataset_id.startswith("v13_Feng2024__"):
        return regime, "Feng et al. 2024 (bioRxiv)", "10.1101/2024.11.28.625833", "CC-BY-4.0"
    if dataset_id.startswith("v13_Jiang2025__"):
        return regime, "Jiang et al. 2025 (Nat Cell Biol)", "10.1038/s41556-025-01622-z", "CC-BY-4.0"
    if dataset_id.startswith("v13_McFaline2024__"):
        return regime, "McFaline-Figueroa et al. 2024 (Cell Genomics)", "10.1016/j.xgen.2023.100487", "CC-BY-4.0"
    if dataset_id.startswith("v13_Frangieh2021__"):
        return "crisprko_ko", "Frangieh et al. 2021 (Nat Genet)", "10.1038/s41588-021-00779-1", "CC-BY-4.0"
    if dataset_id.startswith("v13_Sunshine2023__"):
        return regime, "Sunshine et al. 2023 (Nat Commun)", "10.1038/s41467-023-41788-4", "CC-BY-4.0"
    if dataset_id.startswith("v13_Tian2021__"):
        return regime, "Tian et al. 2021 (Nat Neurosci)", "10.1038/s41593-021-00862-0", "CC-BY-4.0"
    if dataset_id.startswith("v13_VCC2025__"):
        return regime, "Virtual Cell Challenge 2025 (Cell)", "10.1016/j.cell.2025.06.008", "CC-BY-4.0"
    if dataset_id.startswith("v13_Xu2023__"):
        return regime, "Xu et al. 2023 PerturbSci-Kinetics (Nat Biotechnol)", "10.1038/s41587-023-01948-9", "CC-BY-4.0"
    if dataset_id.startswith("v13_Yao2024_KO__"):
        return "crisprko_ko", "Yao et al. 2024 (Nat Biotechnol)", "10.1038/s41587-023-01964-9", "CC-BY-4.0"
    if dataset_id.startswith("v13_Yao2024_CRISPRi__"):
        return regime, "Yao et al. 2024 (Nat Biotechnol)", "10.1038/s41587-023-01964-9", "CC-BY-4.0"
    if dataset_id.startswith("v13_IGVF_HCASMC__"):
        return regime, "IGVF HCASMC Perturb-seq", "10.65695/IGVFDS6248NDUW", "CC-BY-4.0"
    if dataset_id.startswith("v13_GSE337804__"):
        return regime, "GEO GSE337804 A549 Perturb-seq", "GSE337804", "CC-BY-4.0"
    if dataset_id.startswith("v13_GSE343369__"):
        return regime, "GEO GSE343369 KOLF2.2J Perturb-seq", "GSE343369", "CC-BY-4.0"
    return regime, dataset_id, "", "CC-BY-4.0"


# ---------------------------------------------------------------------------
# 3. Audit Ledger (Closure Guarantee: loaded_count + quarantined_count == source_total)
# ---------------------------------------------------------------------------


class AuditLedger:
    def __init__(self, out_dir: Path) -> None:
        self.out_dir = out_dir
        self.batches: list[dict[str, Any]] = []
        self.quarantines: list[dict[str, Any]] = []

    def add_batch(
        self,
        batch_id: str,
        stage: str,
        source_name: str,
        source_license: str,
        source_total: int,
        loaded_count: int,
        quarantined_count: int,
        meta: dict[str, Any] | None = None,
    ) -> None:
        assert loaded_count + quarantined_count == source_total, (
            f"Closure violation in {batch_id}: {loaded_count} + {quarantined_count} != {source_total}"
        )
        self.batches.append(
            {
                "batch_id": batch_id,
                "stage": stage,
                "source_name": source_name,
                "source_license": source_license,
                "source_total": int(source_total),
                "loaded_count": int(loaded_count),
                "quarantined_count": int(quarantined_count),
                "verified_by": "build_public_release.py",
                "verified_at": datetime.now(timezone.utc),
                "meta": json.dumps(meta or {}, ensure_ascii=True),
            }
        )

    def add_quarantine(
        self,
        batch_id: str,
        source_id: str | None,
        source_relation: str | None,
        target_id: str | None,
        assertion_kind: str,
        reason: str,
        routing: str = "excluded_by_license_policy",
        raw_payload: dict[str, Any] | None = None,
    ) -> None:
        self.quarantines.append(
            {
                "batch_id": batch_id,
                "source_id": source_id,
                "source_relation": source_relation,
                "target_id": target_id,
                "assertion_kind": assertion_kind,
                "reason": reason,
                "routing": routing,
                "raw_payload": json.dumps(raw_payload or {}, ensure_ascii=True),
            }
        )

    def write(self) -> None:
        # Merge with any existing stage audit records when running partial stages
        b_path = self.out_dir / "ingestion_batches.parquet"
        q_path = self.out_dir / "ingestion_quarantine.parquet"

        b_schema = pa.schema(
            [
                ("batch_id", pa.string()),
                ("stage", pa.string()),
                ("source_name", pa.string()),
                ("source_license", pa.string()),
                ("source_total", pa.int64()),
                ("loaded_count", pa.int64()),
                ("quarantined_count", pa.int64()),
                ("verified_by", pa.string()),
                ("verified_at", pa.timestamp("us", tz="UTC")),
                ("meta", pa.string()),
            ]
        )
        q_schema = pa.schema(
            [
                ("batch_id", pa.string()),
                ("source_id", pa.string()),
                ("source_relation", pa.string()),
                ("target_id", pa.string()),
                ("assertion_kind", pa.string()),
                ("reason", pa.string()),
                ("routing", pa.string()),
                ("raw_payload", pa.string()),
            ]
        )
        pq.write_table(
            pa.Table.from_pylist(self.batches, schema=b_schema),
            b_path,
            compression="zstd",
        )
        pq.write_table(
            pa.Table.from_pylist(self.quarantines, schema=q_schema),
            q_path,
            compression="zstd",
        )
        log(
            f"Wrote audit tables: {len(self.batches)} batches, "
            f"{len(self.quarantines)} quarantine summary records."
        )


# ---------------------------------------------------------------------------
# 4. Benchmark Entity Discovery (10 Benchmarks -> Seeds & 783 Bench Genes)
# ---------------------------------------------------------------------------


def collect_benchmark_entities(benchmarks_dir: Path | None) -> dict[str, set[str]]:
    """Collect HGNCs, symbols, UniProts, ENSTs, ENSGs, and compounds from the 10 benchmarks."""
    result: dict[str, set[str]] = {
        "hgnc": set(),
        "bench_perturb_hgnc": set(),
        "symbol": set(),
        "uniprot": set(),
        "enst": set(),
        "ensg": set(),
        "inchikey": set(),
        "compound_name": set(),
    }
    if benchmarks_dir is None or not benchmarks_dir.is_dir():
        return result

    # P1 (read blocked perturbation genes from benchmark_masks.json if sibling exists)
    tasks_root = benchmarks_dir / "tasks" if (benchmarks_dir / "tasks").is_dir() else benchmarks_dir
    masks_json = benchmarks_dir / "benchmark_masks.json"
    if masks_json.is_file():
        md = json.loads(masks_json.read_text(encoding="utf-8"))
        for g in md.get("benchmarks", {}).get("P1", {}).get("leakage_mask", {}).get("blocked_hgnc_ids", []):
            result["hgnc"].add(g)
            result["bench_perturb_hgnc"].add(g)
    p1_tp = tasks_root / "P1" / "test_pairs.parquet"
    if p1_tp.is_file():
        df = pd.read_parquet(p1_tp)
        result["symbol"].update(df["pert"].dropna().astype(str))
        result["symbol"].update(df["gene"].dropna().astype(str))

    # P2
    p2_q = tasks_root / "P2" / "questions.json"
    if p2_q.is_file():
        for q in json.loads(p2_q.read_text(encoding="utf-8")):
            for g in q.get("cands", []) + ([q["answer"]] if q.get("answer") else []):
                result["hgnc"].add(g)
                result["bench_perturb_hgnc"].add(g)
            for k in ("up", "dn"):
                for item in q.get(k, []):
                    if len(item) >= 2:
                        result["symbol"].add(str(item[1]))

    # P3
    p3_csv = tasks_root / "P3" / "items.csv"
    if p3_csv.is_file():
        df = pd.read_csv(p3_csv)
        result["inchikey"].update(df["inchikey"].dropna().astype(str))
        result["compound_name"].update(df["name"].dropna().astype(str))

    # M1
    m1_q = tasks_root / "M1" / "questions.jsonl"
    if m1_q.is_file():
        with open(m1_q, "rt", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("accession"):
                    result["uniprot"].add(str(rec["accession"]))
                if rec.get("molecule_name"):
                    result["symbol"].add(str(rec["molecule_name"]))

    # M2
    m2_q = tasks_root / "M2" / "questions.parquet"
    if m2_q.is_file():
        df = pd.read_parquet(m2_q)
        for col in ("acc", "pacc"):
            if col in df.columns:
                result["uniprot"].update(df[col].dropna().astype(str))
        for col in ("gsym", "psym"):
            if col in df.columns:
                result["symbol"].update(df[col].dropna().astype(str))

    # M3H
    m3_q = tasks_root / "M3H" / "questions.parquet"
    if m3_q.is_file():
        df = pd.read_parquet(m3_q)
        if "acc" in df.columns:
            result["uniprot"].update(df["acc"].dropna().astype(str))
        if "gsym" in df.columns:
            result["symbol"].update(df["gsym"].dropna().astype(str))

    # S1
    s1_q = tasks_root / "S1" / "questions.parquet"
    if s1_q.is_file():
        df = pd.read_parquet(s1_q)
        if "gene" in df.columns:
            result["ensg"].update(df["gene"].dropna().astype(str))
        for col in ("a", "b"):
            if col in df.columns:
                result["enst"].update(df[col].dropna().astype(str))
        if "symbol" in df.columns:
            result["symbol"].update(df["symbol"].dropna().astype(str))

    # S2
    s2_q = tasks_root / "S2" / "questions.parquet"
    if s2_q.is_file():
        df = pd.read_parquet(s2_q)
        for col in ("ref_tx", "alt_tx"):
            if col in df.columns:
                result["enst"].update(df[col].dropna().astype(str))
        for col in ("gene", "partner"):
            if col in df.columns:
                result["symbol"].update(df[col].dropna().astype(str))

    # S3
    s3_q = tasks_root / "S3" / "questions.parquet"
    if s3_q.is_file():
        df = pd.read_parquet(s3_q)
        if "ensg" in df.columns:
            result["ensg"].update(df["ensg"].dropna().astype(str))
        if "gsym" in df.columns:
            result["symbol"].update(df["gsym"].dropna().astype(str))

    # 3M-Chain
    ch_q = tasks_root / "3M_Chain" / "questions.parquet"
    ch_c = tasks_root / "3M_Chain" / "candidates.parquet"
    if ch_q.is_file():
        df = pd.read_parquet(ch_q)
        for g in df["target_hgnc"].dropna().astype(str):
            result["hgnc"].add(g)
            result["bench_perturb_hgnc"].add(g)
    if ch_c.is_file():
        df = pd.read_parquet(ch_c)
        for g in df["hgnc"].dropna().astype(str):
            result["hgnc"].add(g)
            result["bench_perturb_hgnc"].add(g)
        if "ensg" in df.columns:
            result["ensg"].update(df["ensg"].dropna().astype(str))
        if "acc" in df.columns:
            result["uniprot"].update(df["acc"].dropna().astype(str))
        if "gene" in df.columns:
            result["symbol"].update(df["gene"].dropna().astype(str))

    log(
        f"Collected benchmark entities: hgnc={len(result['hgnc'])}, "
        f"bench_perturb_hgnc={len(result['bench_perturb_hgnc'])}, "
        f"uniprot={len(result['uniprot'])}, enst={len(result['enst'])}, "
        f"ensg={len(result['ensg'])}, inchikey={len(result['inchikey'])}"
    )
    return result


# ---------------------------------------------------------------------------
# 5. Stage 1: Ontology & Metadata Tables
# ---------------------------------------------------------------------------


def build_meta_tables(out_dir: Path, scope: str, license_id: str) -> None:
    log("Stage [meta]: writing scale_levels, scale_order, concepts, view_types, regimes, biokn_release...")

    pq.write_table(
        pa.Table.from_pylist(
            [
                {"level_id": lid, "rank_hint": rh, "name": nm, "description": desc}
                for lid, rh, nm, desc in SCALE_LEVELS
            ],
            schema=pa.schema(
                [
                    ("level_id", pa.string()),
                    ("rank_hint", pa.int16()),
                    ("name", pa.string()),
                    ("description", pa.string()),
                ]
            ),
        ),
        out_dir / "scale_levels.parquet",
        compression="zstd",
    )

    pq.write_table(
        pa.Table.from_pylist(
            [{"lower_level": lo, "upper_level": hi} for lo, hi in SCALE_ORDER],
            schema=pa.schema([("lower_level", pa.string()), ("upper_level", pa.string())]),
        ),
        out_dir / "scale_order.parquet",
        compression="zstd",
    )

    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "concept_id": cid,
                    "name": nm,
                    "scale_level_id": lvl,
                    "is_molecular_domain": is_mol,
                    "attr_schema": "{}",
                }
                for cid, nm, lvl, is_mol in CONCEPTS
            ],
            schema=pa.schema(
                [
                    ("concept_id", pa.string()),
                    ("name", pa.string()),
                    ("scale_level_id", pa.string()),
                    ("is_molecular_domain", pa.bool_()),
                    ("attr_schema", pa.string()),
                ]
            ),
        ),
        out_dir / "concepts.parquet",
        compression="zstd",
    )

    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "view_type_id": vt,
                    "modality": mod,
                    "representation_space": rs,
                    "derivation_map": dm,
                    "description": desc,
                }
                for vt, mod, rs, dm, desc in VIEW_TYPES
            ],
            schema=pa.schema(
                [
                    ("view_type_id", pa.string()),
                    ("modality", pa.string()),
                    ("representation_space", pa.string()),
                    ("derivation_map", pa.string()),
                    ("description", pa.string()),
                ]
            ),
        ),
        out_dir / "view_types.parquet",
        compression="zstd",
    )

    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "regime_id": rid,
                    "kind": knd,
                    "intervention_op": iop,
                    "reference_op": rop,
                    "dose_value": dv,
                    "dose_unit": du,
                    "duration_hours": dh,
                    "protocol_meta": pm,
                }
                for rid, knd, iop, rop, dv, du, dh, pm in REGIMES
            ],
            schema=pa.schema(
                [
                    ("regime_id", pa.string()),
                    ("kind", pa.string()),
                    ("intervention_op", pa.string()),
                    ("reference_op", pa.string()),
                    ("dose_value", pa.float64()),
                    ("dose_unit", pa.string()),
                    ("duration_hours", pa.float64()),
                    ("protocol_meta", pa.string()),
                ]
            ),
        ),
        out_dir / "regimes.parquet",
        compression="zstd",
    )

    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "release_id": f"3m-biokn-v1.0-{scope}-{license_id}",
                    "scope": scope,
                    "license": license_id,
                    "built_at": datetime.now(timezone.utc),
                    "schema_version": "1.0.0",
                    "meta": json.dumps(
                        {
                            "core_molecular_layers": len(CORE_31_LAYERS),
                            "pred_sources_rules": list(PRED_SOURCE_SUBSTRINGS) + ["complexportal[prediction]"],
                        },
                        ensure_ascii=True,
                    ),
                }
            ],
            schema=pa.schema(
                [
                    ("release_id", pa.string()),
                    ("scope", pa.string()),
                    ("license", pa.string()),
                    ("built_at", pa.timestamp("us", tz="UTC")),
                    ("schema_version", pa.string()),
                    ("meta", pa.string()),
                ]
            ),
        ),
        out_dir / "biokn_release.parquet",
        compression="zstd",
    )


# ---------------------------------------------------------------------------
# 6. Stage 2: General Molecular Backbone (nodes/, edges/, relation_types, node_aliases)
# ---------------------------------------------------------------------------


def pull_live_pg_edges_to_parquet(
    dsn: str,
    sql_query: str,
    out_parquet: Path,
    *,
    tag: str,
) -> int:
    """Stream read-only edges from PostgreSQL via COPY TO STDOUT into a temporary Parquet file."""
    import psycopg2

    t0 = time.time()
    conn = psycopg2.connect(dsn)
    conn.set_session(readonly=True)
    tmp_csv = out_parquet.with_suffix(".tmp.csv")
    try:
        with conn.cursor() as cur:
            cur.execute("SET statement_timeout = '30min'")
            with open(tmp_csv, "wb") as fh:
                cur.copy_expert(f"COPY ({sql_query}) TO STDOUT WITH (FORMAT csv, HEADER true)", fh)
    finally:
        conn.close()

    ddb = duckdb.connect(":memory:")
    ddb.execute("SET threads = 4")
    ddb.execute(
        f"""
        COPY (
            SELECT
                source_id::VARCHAR AS source_id,
                target_id::VARCHAR AS target_id,
                type::VARCHAR AS type,
                predicate::VARCHAR AS predicate,
                primary_knowledge_source::VARCHAR AS primary_knowledge_source,
                provided_by::VARCHAR AS provided_by,
                publications::VARCHAR AS publications,
                knowledge_level::VARCHAR AS knowledge_level,
                knowledge_mode::VARCHAR AS knowledge_mode,
                lower(coalesce(has_numeric_evidence, 'f')) IN ('t', 'true', '1') AS has_numeric_evidence,
                coalesce(props, '{{}}')::VARCHAR AS props
            FROM read_csv({sql_str(str(tmp_csv))}, header=true, all_varchar=true, max_line_size=10485760)
        ) TO {sql_str(str(out_parquet))} (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    cnt = ddb.execute(f"SELECT COUNT(*) FROM read_parquet({sql_str(str(out_parquet))})").fetchone()[0]
    ddb.close()
    tmp_csv.unlink(missing_ok=True)
    log(f"  Pulled live {tag}: {cnt:,} rows in {time.time() - t0:.1f}s")
    return int(cnt)


def build_backbone(
    snapshot_dir: Path,
    mst_dir: Path,
    lincs_dir: Path | None,
    hgnc_file: Path | None,
    bench_entities: dict[str, set[str]],
    out_dir: Path,
    scope: str,
    license_id: str,
    live_pg_dsn: str,
    include_string_v12: bool,
    threads: int,
    memory_limit: str,
    audit: AuditLedger,
    resume_edges: bool = False,
) -> dict[str, Any]:
    log(f"Stage [backbone]: building scope={scope}, license={license_id} from {snapshot_dir}...")
    t0 = time.time()

    nodes_out_dir = out_dir / "nodes"
    edges_out_dir = out_dir / "edges"
    nodes_out_dir.mkdir(parents=True, exist_ok=True)
    edges_out_dir.mkdir(parents=True, exist_ok=True)
    for old_f in list(nodes_out_dir.glob("*.parquet")):
        old_f.unlink()
    if not resume_edges:
        for old_f in list(edges_out_dir.glob("*.parquet")):
            old_f.unlink()

    tmp_dir = out_dir / ".tmp_backbone"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(":memory:")
    con.execute(f"SET threads = {int(threads)}")
    con.execute(f"SET memory_limit = {sql_str(memory_limit)}")
    con.execute(f"SET temp_directory = {sql_str(str(tmp_dir))}")
    con.execute("SET max_temp_directory_size = '500GB'")
    con.execute("SET preserve_insertion_order = false")

    # 2a. Audit non-core layers in snapshot (quarantined by domain scope)
    all_node_files = sorted((snapshot_dir / "nodes").glob("nodes_*.parquet"))
    core_node_files: list[str] = []
    non_core_node_files: list[str] = []
    core_set = set(CORE_31_LAYERS)
    for fp in all_node_files:
        layer_name = fp.stem.removeprefix("nodes_")
        if layer_name in core_set:
            core_node_files.append(str(fp))
        else:
            non_core_node_files.append(str(fp))

    if non_core_node_files:
        non_core_cnt = con.execute(
            f"SELECT COUNT(*) FROM read_parquet({non_core_node_files!r})"
        ).fetchone()[0]
        audit.add_batch(
            batch_id="backbone_non_core_layers",
            stage="backbone_nodes",
            source_name="kgx_snapshot_non_core_layers",
            source_license="mixed_excluded",
            source_total=int(non_core_cnt),
            loaded_count=0,
            quarantined_count=int(non_core_cnt),
            meta={"excluded_layer_files": len(non_core_node_files)},
        )
        audit.add_quarantine(
            batch_id="backbone_non_core_layers",
            source_id="*",
            source_relation="LAYER_FILTER",
            target_id="*",
            assertion_kind="node",
            reason="Outside 31 core molecular layers (private clinical/genomic-interval or bloat layers)",
            routing="excluded_by_domain_scope",
            raw_payload={"count": int(non_core_cnt), "n_files": len(non_core_node_files)},
        )

    # 2b. Audit & filter restricted nodes within the 31 core layers
    def make_node_excl_cond(alias: str = "") -> str:
        p = f"{alias}." if alias else ""
        return (
            "("
            + " OR ".join(f"{p}id LIKE {sql_str(pfx + '%')}" for pfx in HARD_EXCLUDED_NODE_PREFIXES)
            + f" OR lower(coalesce({p}provided_by, '')) IN {sql_in(HARD_EXCLUDED_NODE_PROVIDERS)}"
            + ")"
        )

    node_excl_cond = make_node_excl_cond("")
    node_excl_cond_n = make_node_excl_cond("n")

    core_total_nodes = con.execute(
        f"SELECT COUNT(*) FROM read_parquet({core_node_files!r})"
    ).fetchone()[0]

    excl_node_breakdown = con.execute(
        f"""
        SELECT category, coalesce(provided_by, 'NULL') AS pb, split_part(id, ':', 1) AS pfx, COUNT(*) AS n
        FROM read_parquet({core_node_files!r})
        WHERE {node_excl_cond}
        GROUP BY 1, 2, 3 ORDER BY 4 DESC
        """
    ).fetchall()
    excl_node_total = sum(r[3] for r in excl_node_breakdown)
    for cat, pb, pfx, cnt in excl_node_breakdown:
        audit.add_quarantine(
            batch_id="backbone_core_nodes",
            source_id=f"{pfx}:*",
            source_relation="NODE_LICENSE_EXCLUDE",
            target_id=cat,
            assertion_kind="node",
            reason=f"Hard-excluded restricted/mixed node provider={pb}, prefix={pfx}",
            routing="excluded_by_license_policy",
            raw_payload={"category": cat, "provided_by": pb, "prefix": pfx, "count": int(cnt)},
        )
    log(f"  Core 31 layers total={core_total_nodes:,}, hard-excluded restricted nodes={excl_node_total:,}")

    # Register benchmark seed IDs + M-layer reviewed proteins
    bench_ids: set[str] = set()
    bench_ids.update(bench_entities["hgnc"])
    for acc in bench_entities["uniprot"]:
        bench_ids.add(acc if acc.startswith("UniProtKB:") else f"UniProtKB:{acc}")
    for tid in bench_entities["enst"]:
        bench_ids.add(tid if tid.startswith("ENSEMBL:") else f"ENSEMBL:{tid}")
    for ensg in bench_entities["ensg"]:
        bench_ids.add(ensg if ensg.startswith("ENSEMBL:") else f"ENSEMBL:{ensg}")

    # Also include all 64,440 M-layer sequence proteins so M-layer views link cleanly
    seq_pq = mst_dir / "residues" / "sequence.parquet"
    m_protein_ids: set[str] = set()
    if seq_pq.is_file():
        m_protein_ids.update(pq.read_table(seq_pq, columns=["node_id"]).column("node_id").to_pylist())

    con.register("bench_id_tbl", pd.DataFrame({"id": sorted(bench_ids)}))
    con.register("bench_sym_tbl", pd.DataFrame({"sym": sorted({s.upper() for s in bench_entities["symbol"]})}))
    con.register("bench_cname_tbl", pd.DataFrame({"nm": sorted({s.lower() for s in bench_entities["compound_name"]})}))
    con.register("m_prot_tbl", pd.DataFrame({"id": sorted(m_protein_ids)}))

    # Build clean_node_pool with is_seed flag
    if scope == "a3":
        seed_expr = """(
            (category = 'Gene' AND id LIKE 'HGNC:%')
            OR (category = 'Protein' AND provided_by = 'UniProtKB' AND json_extract_string(props, '$.in_taxon') = 'NCBITaxon:9606')
            OR category IN (
                'BiologicalProcess', 'MolecularFunction', 'CellularComponent', 'Pathway', 'Complex',
                'Drug', 'CellLine', 'CellType', 'CellSubtype', 'CellState', 'CellGroup', 'CellClass',
                'GeneFamily', 'ProteinFamily', 'PosttranslationalModification',
                'GeneSet', 'Antibody', 'MolecularEntity'
            )
            OR id IN (SELECT id FROM bench_id_tbl)
            OR (category = 'Gene' AND upper(coalesce(symbol_v, '')) IN (SELECT sym FROM bench_sym_tbl))
            OR (category IN ('Drug', 'SmallMolecule') AND lower(coalesce(name, '')) IN (SELECT nm FROM bench_cname_tbl))
        )"""
    else:  # a2: benchmark seeds + core ontology/cell-line backbone
        seed_expr = """(
            id IN (SELECT id FROM bench_id_tbl)
            OR (category = 'Gene' AND upper(coalesce(symbol_v, '')) IN (SELECT sym FROM bench_sym_tbl))
            OR (category IN ('Drug', 'SmallMolecule') AND lower(coalesce(name, '')) IN (SELECT nm FROM bench_cname_tbl))
            OR category IN ('CellLine', 'CellType')
        )"""

    # Build concept -> integer scale rank lookup directly on clean_pool (eliminates 2 extra joins per edge!)
    scale_rank_map = {lid: idx for idx, (lid, _, _, _) in enumerate(SCALE_LEVELS, 1)}
    con.register(
        "concept_scale_tbl",
        pd.DataFrame(
            [{"cat_key": k, "scale_id": scale_rank_map[v]} for k, v in CONCEPT_TO_SCALE.items()]
        ),
    )

    con.execute(
        f"""
        CREATE TEMP TABLE clean_pool AS
        SELECT
            n.id,
            n.category,
            coalesce(cs.scale_id, 0)::TINYINT AS scale_id,
            {seed_expr} AS is_seed,
            (n.id IN (SELECT id FROM m_prot_tbl)) AS is_m_prot
        FROM read_parquet({core_node_files!r}) n
        LEFT JOIN concept_scale_tbl cs ON cs.cat_key = n.category
        WHERE NOT {node_excl_cond_n}
        """
    )
    # Deduplicate clean_pool on id just in case
    con.execute(
        """
        CREATE TEMP TABLE clean_pool_u AS
        SELECT id, ANY_VALUE(category) AS category, ANY_VALUE(scale_id)::TINYINT AS scale_id,
               BOOL_OR(is_seed) AS is_seed, BOOL_OR(is_m_prot) AS is_m_prot
        FROM clean_pool GROUP BY id
        """
    )
    con.execute("DROP TABLE clean_pool")
    con.execute("ALTER TABLE clean_pool_u RENAME TO clean_pool")

    pool_cnt, seed_cnt = con.execute(
        "SELECT COUNT(*), SUM(CASE WHEN is_seed THEN 1 ELSE 0 END) FROM clean_pool"
    ).fetchone()
    log(f"  Clean 31-layer node pool={pool_cnt:,}, seeds={seed_cnt:,}")

    # 2c. Filter snapshot edges & compute exact quarantine counts
    edge_glob = str(snapshot_dir / "edges" / "*.parquet")

    def make_edge_excl_cond(alias: str = "") -> str:
        p = f"{alias}." if alias else ""
        orion_sql = (
            f" OR lower(coalesce({p}primary_knowledge_source, '')) LIKE '%orion%' "
            f"OR lower(coalesce({p}provided_by, '')) LIKE '%orion%'"
            if license_id == "cc-by-sa-4.0"
            else ""
        )
        return (
            "("
            f"lower(coalesce({p}primary_knowledge_source, '')) IN {sql_in(HARD_EXCLUDED_EDGE_PKS)}"
            f" OR lower(coalesce({p}provided_by, '')) IN {sql_in(HARD_EXCLUDED_EDGE_PROVIDERS)}"
            f" OR (lower(coalesce({p}primary_knowledge_source, '')) = 'infores:complexportal' "
            f"AND lower(coalesce({p}knowledge_level, '')) = 'prediction')"
            + "".join(
                f" OR {p}source_id LIKE {sql_str(pfx + '%')} OR {p}target_id LIKE {sql_str(pfx + '%')}"
                for pfx in HARD_EXCLUDED_NODE_PREFIXES
            )
            + orion_sql
            + ")"
        )

    edge_excl_cond = make_edge_excl_cond("")
    edge_excl_cond_e = make_edge_excl_cond("e")

    # Audit edge exclusions across the entire snapshot
    snap_edge_total = con.execute(f"SELECT COUNT(*) FROM read_parquet({sql_str(edge_glob)})").fetchone()[0]
    excl_edge_breakdown = con.execute(
        f"""
        SELECT coalesce(primary_knowledge_source, 'NULL') AS pks,
               coalesce(provided_by, 'NULL') AS pb,
               COUNT(*) AS n
        FROM read_parquet({sql_str(edge_glob)})
        WHERE {edge_excl_cond}
        GROUP BY 1, 2 ORDER BY 3 DESC
        """
    ).fetchall()
    excl_edge_license_total = sum(r[2] for r in excl_edge_breakdown)
    for pks, pb, cnt in excl_edge_breakdown:
        audit.add_quarantine(
            batch_id="backbone_snapshot_edges",
            source_id="*",
            source_relation=f"{pks}|{pb}",
            target_id="*",
            assertion_kind="edge",
            reason=f"Hard-excluded restricted/mixed/bloat edge source pks={pks}, provided_by={pb}",
            routing="excluded_by_license_policy",
            raw_payload={"primary_knowledge_source": pks, "provided_by": pb, "count": int(cnt)},
        )
    log(f"  Snapshot edges total={snap_edge_total:,}, hard-excluded by license/bloat={excl_edge_license_total:,}")

    pred_sql = (
        "("
        + " OR ".join(
            f"lower(coalesce(e.primary_knowledge_source, e.provided_by, '')) LIKE {sql_str('%' + s + '%')}"
            for s in PRED_SOURCE_SUBSTRINGS
        )
        + " OR (lower(coalesce(e.primary_knowledge_source, '')) = 'infores:complexportal' "
        "AND lower(coalesce(e.knowledge_level, '')) = 'prediction')"
        + ")"
    )

    # Known internal/restricted edge props keys stripped via vectorized json_merge_patch
    strip_edge_keys = [
        "_build", "_meta", "_merge", "_orig_target", "_b1_run", "_b2_run", "_b3_run", "_b4_run",
        "_c1_run", "_c2_run", "_d1_run", "_d4_run", "_migration", "_migrated_by", "_migrated_at",
        "_migrated_from", "_conflicts", "_multi_mapping", "_mapping_fanout", "_prov_primary",
        "approved_by", "approval_doc", "review_due", "r3_run_id", "r3_marker",
        "alzkb", "hetionet", "primekg", "drugbank",
    ]
    strip_patch = json.dumps({k: None for k in strip_edge_keys})

    con.create_function(
        "sanitize_edge_props",
        lambda s: sanitize_json_str(s, drop_cjk=True),
        [duckdb.typing.VARCHAR],
        duckdb.typing.VARCHAR,
        null_handling="special",
    )

    # Stream each snapshot edge-type file directly to out_dir/edges/ (pure streaming, zero RAM sort!)
    all_edge_files = sorted((snapshot_dir / "edges").glob("edges_*.parquet"))
    snap_loaded_edges = 0
    rescued_cnt = 0
    written_edge_files: list[str] = []
    if resume_edges and list(edges_out_dir.glob("edges_*.parquet")):
        written_edge_files = sorted(str(p) for p in edges_out_dir.glob("edges_*.parquet"))
        cnt, rcnt = con.execute(
            f"""
            SELECT COUNT(*),
                   SUM(CASE WHEN provided_by IN {sql_in(RESCUED_UNIPROT_PROVIDERS)} THEN 1 ELSE 0 END)
            FROM read_parquet({written_edge_files!r})
            """
        ).fetchone()
        snap_loaded_edges = int(cnt)
        rescued_cnt = int(rcnt or 0)
        log(f"  Resumed {len(written_edge_files)} existing snapshot edge files: edges={snap_loaded_edges:,}, rescued={rescued_cnt:,}")
    else:
        for ef_i, ef in enumerate(all_edge_files, 1):
            out_epq = edges_out_dir / ef.name
            con.execute(
                f"""
                COPY (
                    SELECT
                        e.source_id,
                        e.target_id,
                        e.type,
                        e.predicate,
                        CASE
                            WHEN e.primary_knowledge_source IS NULL
                                 AND e.provided_by IN {sql_in(RESCUED_UNIPROT_PROVIDERS)}
                            THEN 'infores:uniprot'
                            ELSE e.primary_knowledge_source
                        END AS primary_knowledge_source,
                        e.provided_by,
                        CASE
                            WHEN e.publications IS NULL OR trim(e.publications) IN ('', '{{}}') THEN []::VARCHAR[]
                            ELSE list_filter(
                                list_transform(string_split(trim(e.publications, '{{}}'), ','), lambda x: trim(x, '" ')),
                                lambda x: x <> '' AND upper(x) <> 'NULL'
                            )
                        END AS publications,
                        e.knowledge_level,
                        e.knowledge_mode,
                        {pred_sql} AS is_predicted,
                        (ns.scale_id <> nt.scale_id) AS is_cross_scale,
                        {edge_license_sql('e.primary_knowledge_source', 'e.provided_by')} AS source_license,
                        coalesce(e.has_numeric_evidence, FALSE) AS has_numeric_evidence,
                        CASE
                            WHEN e.props IS NULL OR e.props = '{{}}' THEN '{{}}'
                            ELSE sanitize_edge_props(e.props)
                        END AS props
                    FROM read_parquet({sql_str(str(ef))}) e
                    JOIN clean_pool ns ON ns.id = e.source_id
                    JOIN clean_pool nt ON nt.id = e.target_id
                    WHERE (
                        ns.is_seed OR nt.is_seed
                        OR (e.primary_knowledge_source IS NULL AND e.provided_by IN {sql_in(RESCUED_UNIPROT_PROVIDERS)})
                    )
                    AND NOT {edge_excl_cond_e}
                ) TO {sql_str(str(out_epq))} (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 500000)
                """
            )
            cnt, rcnt = con.execute(
                f"""
                SELECT COUNT(*),
                       SUM(CASE WHEN provided_by IN {sql_in(RESCUED_UNIPROT_PROVIDERS)} THEN 1 ELSE 0 END)
                FROM read_parquet({sql_str(str(out_epq))})
                """
            ).fetchone()
            if cnt == 0:
                out_epq.unlink(missing_ok=True)
            else:
                snap_loaded_edges += int(cnt)
                rescued_cnt += int(rcnt or 0)
                written_edge_files.append(str(out_epq))
            if ef_i % 25 == 0 or ef_i == len(all_edge_files):
                log(f"    streamed {ef_i}/{len(all_edge_files)} edge files -> cum_edges={snap_loaded_edges:,} ({time.time() - t0:.1f}s)")

    log(
        f"  Streamed 1-hop snapshot edges={snap_loaded_edges:,} across {len(written_edge_files)} files "
        f"(rescued UniProt site/region edges={rescued_cnt:,}) in {time.time() - t0:.1f}s"
    )

    # Record snapshot edges batch closure
    snap_out_of_scope_edges = snap_edge_total - excl_edge_license_total - snap_loaded_edges
    if snap_out_of_scope_edges > 0:
        audit.add_quarantine(
            batch_id="backbone_snapshot_edges",
            source_id="*",
            source_relation="SCOPE_1HOP_31LAYERS",
            target_id="*",
            assertion_kind="edge",
            reason=f"Outside {scope.upper()} 1-hop 31-core-layer induced subgraph",
            routing="excluded_by_domain_scope",
            raw_payload={"count": int(snap_out_of_scope_edges)},
        )
    audit.add_batch(
        batch_id="backbone_snapshot_edges",
        stage="backbone_edges",
        source_name="kgx_snapshot_edges",
        source_license=license_id,
        source_total=int(snap_edge_total),
        loaded_count=int(snap_loaded_edges),
        quarantined_count=int(snap_edge_total - snap_loaded_edges),
        meta={
            "license_excluded": int(excl_edge_license_total),
            "scope_excluded": int(snap_out_of_scope_edges),
            "rescued_uniprot_edges": int(rescued_cnt),
        },
    )

    # Final node set = seeds U 1-hop edge endpoints U M-layer reviewed proteins (column-projected scan!)
    con.execute(
        f"""
        CREATE TEMP TABLE final_node_ids AS
        SELECT DISTINCT id FROM (
            SELECT id FROM clean_pool WHERE is_seed OR is_m_prot
            UNION ALL SELECT source_id AS id FROM read_parquet({written_edge_files!r})
            UNION ALL SELECT target_id AS id FROM read_parquet({written_edge_files!r})
        )
        """
    )
    final_node_cnt_snap = con.execute("SELECT COUNT(*) FROM final_node_ids").fetchone()[0]
    log(f"  Final A3/A2 snapshot node set={final_node_cnt_snap:,}")

    # 2d. Materialize human UniProtKB-GOA edges from reviewed human Swiss-Prot props.go_terms
    #     (replaces non-open GO edges with CC-BY-4.0 human Swiss-Prot annotations only)
    live_edge_files: list[str] = []
    goa_clean = tmp_dir / "human_uniprot_goa.parquet"
    prot_pq = str(snapshot_dir / "nodes" / "nodes_protein.parquet")
    go_node_pqs = [
        str(snapshot_dir / "nodes" / f"nodes_{g}.parquet")
        for g in ("biologicalprocess", "molecularfunction", "cellularcomponent")
    ]
    con.execute(
        f"""
        COPY (
            WITH go_terms_tbl AS (
                SELECT id AS go_id, category AS go_cat
                FROM read_parquet({go_node_pqs!r})
            ),
            prot_go AS (
                SELECT DISTINCT
                    p.id AS source_id,
                    json_extract_string(unnest(json_extract(p.props, '$.go_terms')::JSON[]), '$') AS target_id
                FROM read_parquet({sql_str(prot_pq)}) p
                JOIN final_node_ids f ON f.id = p.id
                WHERE p.provided_by = 'UniProtKB'
                  AND json_extract_string(p.props, '$.in_taxon') = 'NCBITaxon:9606'
                  AND json_extract(p.props, '$.go_terms') IS NOT NULL
            )
            SELECT
                pg.source_id,
                pg.target_id,
                CASE g.go_cat
                    WHEN 'BiologicalProcess' THEN 'ACTIVELY_INVOLVED_IN'
                    WHEN 'MolecularFunction' THEN 'ENABLES'
                    ELSE 'LOCATED_IN'
                END AS type,
                CASE g.go_cat
                    WHEN 'BiologicalProcess' THEN 'biolink:actively_involved_in'
                    WHEN 'MolecularFunction' THEN 'biolink:enables'
                    ELSE 'biolink:located_in'
                END AS predicate,
                'infores:goa' AS primary_knowledge_source,
                'UniProtKB-GOA' AS provided_by,
                []::VARCHAR[] AS publications,
                'knowledge_assertion' AS knowledge_level,
                'curated' AS knowledge_mode,
                FALSE AS is_predicted,
                TRUE AS is_cross_scale,
                'CC-BY-4.0' AS source_license,
                FALSE AS has_numeric_evidence,
                '{{}}' AS props
            FROM prot_go pg
            JOIN go_terms_tbl g ON g.go_id = pg.target_id
            JOIN final_node_ids ft ON ft.id = pg.target_id
        ) TO {sql_str(str(goa_clean))} (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    goa_kept = con.execute(f"SELECT COUNT(*) FROM read_parquet({sql_str(str(goa_clean))})").fetchone()[0]
    audit.add_batch(
        batch_id="human_uniprot_goa_edges",
        stage="backbone_edges",
        source_name="UniProtKB-GOA (human Swiss-Prot go_terms)",
        source_license="CC-BY-4.0",
        source_total=int(goa_kept),
        loaded_count=int(goa_kept),
        quarantined_count=0,
        meta={"note": "CC-BY-4.0 UniProtKB-GOA human Swiss-Prot GO annotations"},
    )
    live_edge_files.append(str(goa_clean))
    log(f"  Generated human UniProtKB-GOA edges={goa_kept:,} (CC-BY-4.0)")

    # Pull live STRING v12 from read-only PostgreSQL (if DSN provided)
    if live_pg_dsn:
        if include_string_v12:
            str_tmp = tmp_dir / "live_string_v12.parquet"
            str_sql = (
                "SELECT source_id, target_id, type, predicate, 'infores:string'::text AS primary_knowledge_source, "
                "'STRING_v12'::text AS provided_by, ''::text AS publications, "
                "knowledge_level, knowledge_mode, has_numeric_evidence, "
                "(coalesce(props, '{}'::jsonb) - '_build')::text AS props "
                "FROM edges_functionally_associates_with "
                "WHERE provided_by = 'hzw_string_v12_20261111_010'"
            )
            str_src_cnt = pull_live_pg_edges_to_parquet(live_pg_dsn, str_sql, str_tmp, tag="STRING v12")
            str_clean = tmp_dir / "live_string_v12_filtered.parquet"
            con.execute(
                f"""
                COPY (
                    SELECT
                        e.source_id, e.target_id, e.type, e.predicate,
                        'infores:string' AS primary_knowledge_source,
                        'STRING_v12' AS provided_by,
                        []::VARCHAR[] AS publications,
                        e.knowledge_level,
                        e.knowledge_mode,
                        FALSE AS is_predicted,
                        FALSE AS is_cross_scale,
                        'CC-BY-4.0' AS source_license,
                        e.has_numeric_evidence,
                        e.props
                    FROM read_parquet({sql_str(str(str_tmp))}) e
                    JOIN final_node_ids fs ON fs.id = e.source_id
                    JOIN final_node_ids ft ON ft.id = e.target_id
                ) TO {sql_str(str(str_clean))} (FORMAT PARQUET, COMPRESSION ZSTD)
                """
            )
            str_kept = con.execute(f"SELECT COUNT(*) FROM read_parquet({sql_str(str(str_clean))})").fetchone()[0]
            audit.add_batch(
                batch_id="live_string_v12_edges",
                stage="backbone_edges",
                source_name="STRING v12 (live infores:string)",
                source_license="CC-BY-4.0",
                source_total=int(str_src_cnt),
                loaded_count=int(str_kept),
                quarantined_count=int(str_src_cnt - str_kept),
                meta={"reason_for_quarantine": "endpoints outside final node set"},
            )
            if str_src_cnt - str_kept > 0:
                audit.add_quarantine(
                    batch_id="live_string_v12_edges",
                    source_id="*",
                    source_relation="infores:string",
                    target_id="*",
                    assertion_kind="edge",
                    reason="Endpoint outside final human/core node set",
                    routing="excluded_by_domain_scope",
                    raw_payload={"count": int(str_src_cnt - str_kept)},
                )
            live_edge_files.append(str(str_clean))
            log(f"  Live STRING v12 kept={str_kept:,} / {str_src_cnt:,}")

    # 2e. Materialize clean nodes per category (sanitizing props, backfilling in_taxon_v, converting xref to LIST<TEXT>)
    log("  Writing partitioned clean nodes/*.parquet...")
    node_schema = pa.schema(
        [
            ("id", pa.string()),
            ("category", pa.string()),
            ("name", pa.string()),
            ("symbol_v", pa.string()),
            ("biotype_v", pa.string()),
            ("in_taxon_v", pa.string()),
            ("xref", pa.list_(pa.string())),
            ("provided_by", pa.string()),
            ("source_license", pa.string()),
            ("props", pa.string()),
        ]
    )

    total_nodes_written = 0
    extra_cl_added = 0
    node_counts_by_cat: dict[str, int] = {}
    smiles_rows: list[dict[str, Any]] = []
    seen_cell_line_ids: set[str] = set()

    for nf in core_node_files:
        layer_name = Path(nf).stem.removeprefix("nodes_")
        # Pull rows in final_node_ids with license & taxon backfill via DuckDB
        rel = con.execute(
            f"""
            SELECT DISTINCT ON (n.id)
                n.id,
                n.category,
                n.name,
                n.symbol_v,
                n.biotype_v,
                coalesce(n.in_taxon_v, json_extract_string(n.props, '$.in_taxon')) AS in_taxon_v,
                n.xref,
                n.provided_by,
                {node_license_sql('n.provided_by', 'n.id', 'n.props')} AS source_license,
                n.props
            FROM read_parquet({sql_str(nf)}) n
            JOIN final_node_ids f ON f.id = n.id
            WHERE NOT {node_excl_cond_n}
            ORDER BY n.id
            """
        )
        out_pq = nodes_out_dir / f"nodes_{layer_name}.parquet"
        writer = pq.ParquetWriter(out_pq, node_schema, compression="zstd")
        layer_written = 0
        cat_label = None
        while True:
            chunk = rel.fetchmany(50000)
            if not chunk:
                break
            py_rows: list[dict[str, Any]] = []
            for row in chunk:
                nid, cat, nm, sym, bio, tax, xr_raw, pb, lic, pr_raw = row
                cat_label = cat
                xr_list = filter_open_xrefs(parse_pg_array(xr_raw))
                if cat == "CellLine":
                    seen_cell_line_ids.add(nid)
                    meta_en = CELL_LINE_ENGLISH_META.get(nid)
                    if meta_en is not None:
                        pr_clean = json.dumps(meta_en, ensure_ascii=True, separators=(",", ":"))
                    else:
                        pr_clean = sanitize_json_str(pr_raw, drop_cjk=True)
                    if pb and ("v13small" in pb or NON_ASCII_CJK_RE.search(pb)):
                        pb = "Perturb-seq"
                else:
                    pr_clean = sanitize_json_str(pr_raw, drop_cjk=True)

                # Collect open SMILES for included Drug / SmallMolecule nodes
                if cat in ("Drug", "SmallMolecule") and pr_clean != "{}":
                    try:
                        pdict = json.loads(pr_clean)
                        smi = pdict.get("smiles") or pdict.get("canonical_smiles")
                        if smi and isinstance(smi, str) and smi.strip():
                            smiles_rows.append(
                                {
                                    "owner_id": nid,
                                    "source": pb or "ChEMBL",
                                    "source_license": lic,
                                    "smiles": smi.strip(),
                                }
                            )
                    except Exception:
                        pass

                py_rows.append(
                    {
                        "id": nid,
                        "category": cat,
                        "name": nm,
                        "symbol_v": sym,
                        "biotype_v": bio,
                        "in_taxon_v": tax,
                        "xref": xr_list,
                        "provided_by": pb,
                        "source_license": lic,
                        "props": pr_clean,
                    }
                )
            writer.write_table(pa.Table.from_pylist(py_rows, schema=node_schema))
            layer_written += len(py_rows)

        # Ensure all 16 ENCODE cell lines exist in nodes_cellline.parquet
        if layer_name == "cellline":
            extra_cells = []
            for cid, meta_en in sorted(CELL_LINE_ENGLISH_META.items()):
                if cid not in seen_cell_line_ids:
                    short_name = cid.split(":", 1)[1]
                    extra_cells.append(
                        {
                            "id": cid,
                            "category": "CellLine",
                            "name": short_name,
                            "symbol_v": None,
                            "biotype_v": None,
                            "in_taxon_v": "NCBITaxon:9606",
                            "xref": [f"Cellosaurus:{meta_en['cellosaurus']}"] if meta_en.get("cellosaurus") else [],
                            "provided_by": "ENCODE",
                            "source_license": "CC-BY-4.0",
                            "props": json.dumps(meta_en, ensure_ascii=True, separators=(",", ":")),
                        }
                    )
            if extra_cells:
                writer.write_table(pa.Table.from_pylist(extra_cells, schema=node_schema))
                layer_written += len(extra_cells)
                extra_cl_added += len(extra_cells)

        writer.close()
        if layer_written == 0:
            out_pq.unlink(missing_ok=True)
        else:
            total_nodes_written += layer_written
            node_counts_by_cat[cat_label or layer_name] = layer_written

    # Record core node batch closure (loaded + license_excluded + scope_excluded == core_total_nodes)
    snap_nodes_kept = total_nodes_written - extra_cl_added
    scope_excl_nodes = core_total_nodes - excl_node_total - snap_nodes_kept
    if scope_excl_nodes > 0:
        audit.add_quarantine(
            batch_id="backbone_core_nodes",
            source_id="*",
            source_relation="SCOPE_1HOP",
            target_id="*",
            assertion_kind="node",
            reason=f"Unconnected non-seed node outside {scope.upper()} 1-hop subgraph",
            routing="excluded_by_domain_scope",
            raw_payload={"count": int(scope_excl_nodes)},
        )
    audit.add_batch(
        batch_id="backbone_core_nodes",
        stage="backbone_nodes",
        source_name="kgx_snapshot_31_core_layers",
        source_license=license_id,
        source_total=int(core_total_nodes),
        loaded_count=int(snap_nodes_kept),
        quarantined_count=int(core_total_nodes - snap_nodes_kept),
        meta={
            "license_excluded": int(excl_node_total),
            "scope_excluded": int(scope_excl_nodes),
            "extra_encode_celllines_added": int(extra_cl_added),
        },
    )
    if extra_cl_added > 0:
        audit.add_batch(
            batch_id="encode_cellline_nodes",
            stage="backbone_nodes",
            source_name="ENCODE_celllines",
            source_license="CC-BY-4.0",
            source_total=int(extra_cl_added),
            loaded_count=int(extra_cl_added),
            quarantined_count=0,
        )

    # Save open smiles staging table for Stage 3 (molecular_views)
    if smiles_rows:
        pq.write_table(
            pa.Table.from_pylist(smiles_rows),
            tmp_dir / "open_smiles.parquet",
            compression="zstd",
        )
    log(f"  Wrote {total_nodes_written:,} clean nodes across {len(node_counts_by_cat)} categories ({len(smiles_rows):,} open SMILES).")

    # 2f. Merge live GOA and live STRING v12 into their matching edges_<type>.parquet files
    if live_edge_files:
        log("  Merging live GOA / STRING v12 into matching edges/*.parquet files...")
        live_union_sql = " UNION ALL ".join(f"SELECT * FROM read_parquet({sql_str(lf)})" for lf in live_edge_files)
        live_types = [
            r[0]
            for r in con.execute(f"SELECT DISTINCT type FROM ({live_union_sql}) ORDER BY 1").fetchall()
        ]
        for et in live_types:
            safe_et = re.sub(r"[^a-z0-9_]", "_", et.lower())
            out_epq = edges_out_dir / f"edges_{safe_et}.parquet"
            merged_tmp = tmp_dir / f"merged_{safe_et}.parquet"
            if out_epq.is_file():
                con.execute(
                    f"""
                    COPY (
                        SELECT * FROM read_parquet({sql_str(str(out_epq))})
                        UNION ALL
                        SELECT * FROM ({live_union_sql}) WHERE type = {sql_str(et)}
                    ) TO {sql_str(str(merged_tmp))} (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 500000)
                    """
                )
            else:
                con.execute(
                    f"""
                    COPY (
                        SELECT * FROM ({live_union_sql}) WHERE type = {sql_str(et)}
                    ) TO {sql_str(str(merged_tmp))} (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 500000)
                    """
                )
            shutil.move(str(merged_tmp), str(out_epq))

    # Summarize final edges/*.parquet across all written relation types
    final_edge_glob = str(edges_out_dir / "edges_*.parquet")
    type_counts = con.execute(
        f"SELECT type, COUNT(*) FROM read_parquet({sql_str(final_edge_glob)}) GROUP BY 1 ORDER BY 1"
    ).fetchall()
    edge_types = [r[0] for r in type_counts]
    edge_counts_by_type = {r[0]: int(r[1]) for r in type_counts}
    total_edges_written = sum(edge_counts_by_type.values())
    log(f"  Final clean edges={total_edges_written:,} across {len(edge_types)} relation types in {time.time() - t0:.1f}s.")

    # 2g. Write relation_types.parquet (25 canonical + any additional observed edge types)
    rt_map = {row[0]: row for row in CANONICAL_RELATION_TYPES}
    for et in edge_types:
        if et not in rt_map:
            rt_map[et] = (
                et,
                None,
                None,
                "descriptive",
                et.upper() in SYMMETRIC_REL_TYPES,
                "boolean",
                None,
                None,
                0.10,
                0.25,
                "{}",
                f"Molecular relation {et}",
            )
    rt_rows = [
        {
            "rel_type": r[0],
            "src_concept": r[1],
            "tgt_concept": r[2],
            "semantic_kind": r[3],
            "is_symmetric": r[4],
            "output_type": r[5],
            "output_unit": r[6],
            "delta_threshold": r[7],
            "default_prior_pi": r[8],
            "default_prior_w": r[9],
            "domain_spec": r[10],
            "h_definition": r[11],
        }
        for _, r in sorted(rt_map.items())
    ]
    pq.write_table(
        pa.Table.from_pylist(
            rt_rows,
            schema=pa.schema(
                [
                    ("rel_type", pa.string()),
                    ("src_concept", pa.string()),
                    ("tgt_concept", pa.string()),
                    ("semantic_kind", pa.string()),
                    ("is_symmetric", pa.bool_()),
                    ("output_type", pa.string()),
                    ("output_unit", pa.string()),
                    ("delta_threshold", pa.float64()),
                    ("default_prior_pi", pa.float64()),
                    ("default_prior_w", pa.float64()),
                    ("domain_spec", pa.string()),
                    ("h_definition", pa.string()),
                ]
            ),
        ),
        out_dir / "relation_types.parquet",
        compression="zstd",
    )

    # 2h. Build ranked inverted node_aliases.parquet (rank 0..4)
    log("  Building ranked inverted node_aliases.parquet (rank 0..4)...")
    t_al = time.time()
    con.execute("CREATE TEMP TABLE al_raw (alias VARCHAR, node_id VARCHAR, category VARCHAR, rank SMALLINT)")

    clean_nodes_glob = str(nodes_out_dir / "nodes_*.parquet")

    # Rank 0 & 1: HGNC approved / prev / alias symbols
    if hgnc_file is not None and hgnc_file.is_file():
        h = pd.read_csv(hgnc_file, sep="\t", dtype=str)
        h = h[h["status"] == "Approved"]
        hg_rows = []
        for hid, sym, pv, al in zip(h["hgnc_id"], h["symbol"], h["prev_symbol"], h["alias_symbol"]):
            if isinstance(sym, str) and sym.strip():
                hg_rows.append((sym.strip().lower(), hid, 0))
            for col in (pv, al):
                if isinstance(col, str):
                    for tok in col.split("|"):
                        tok = tok.strip()
                        if tok:
                            hg_rows.append((tok.lower(), hid, 1))
        con.register("hg_df", pd.DataFrame(hg_rows, columns=["alias", "node_id", "rank"]))
        con.execute(
            f"""
            INSERT INTO al_raw
            SELECT h.alias, n.id, n.category, h.rank::SMALLINT
            FROM hg_df h
            JOIN read_parquet({sql_str(clean_nodes_glob)}) n ON n.id = h.node_id
            """
        )

    # Rank 0: UniProt accession (bare lowercase), canonical HGNC symbol_v
    con.execute(
        f"""
        INSERT INTO al_raw
        SELECT lower(symbol_v), id, category, 0::SMALLINT
        FROM read_parquet({sql_str(clean_nodes_glob)})
        WHERE symbol_v IS NOT NULL AND symbol_v <> ''
        """
    )
    con.execute(
        f"""
        INSERT INTO al_raw
        SELECT lower(split_part(id, ':', 2)), id, category, 0::SMALLINT
        FROM read_parquet({sql_str(clean_nodes_glob)})
        WHERE category = 'Protein' AND id LIKE 'UniProtKB:%'
        """
    )
    # Rank 1: UniProt entry_name & gene_alias.parquet symbols/aliases
    con.execute(
        f"""
        INSERT INTO al_raw
        SELECT lower(json_extract_string(props, '$.entry_name')), id, category, 1::SMALLINT
        FROM read_parquet({sql_str(clean_nodes_glob)})
        WHERE category = 'Protein' AND json_extract_string(props, '$.entry_name') IS NOT NULL
        """
    )
    ga_pq = mst_dir / "residues" / "gene_alias.parquet"
    if ga_pq.is_file():
        con.execute(
            f"""
            INSERT INTO al_raw
            SELECT lower(g.symbol), n.id, n.category, 1::SMALLINT
            FROM read_parquet({sql_str(str(ga_pq))}) g
            JOIN read_parquet({sql_str(clean_nodes_glob)}) n ON n.id = g.uniprot_node_id
            WHERE g.symbol IS NOT NULL AND g.symbol <> ''
            """
        )
        for col in ("alias_symbols", "prev_symbols"):
            con.execute(
                f"""
                INSERT INTO al_raw
                SELECT lower(trim(tok)), n.id, n.category, 2::SMALLINT
                FROM (
                    SELECT uniprot_node_id, unnest(string_split({col}, '|')) AS tok
                    FROM read_parquet({sql_str(str(ga_pq))})
                    WHERE {col} IS NOT NULL AND {col} <> ''
                ) g
                JOIN read_parquet({sql_str(clean_nodes_glob)}) n ON n.id = g.uniprot_node_id
                WHERE trim(tok) <> ''
                """
            )

    # Rank 2: lower(name) for all nodes + protein names.parquet
    con.execute(
        f"""
        INSERT INTO al_raw
        SELECT lower(trim(name)), id, category, 2::SMALLINT
        FROM read_parquet({sql_str(clean_nodes_glob)})
        WHERE name IS NOT NULL AND trim(name) <> ''
        """
    )
    names_pq = mst_dir / "residues" / "names.parquet"
    if names_pq.is_file():
        con.execute(
            f"""
            INSERT INTO al_raw
            SELECT lower(trim(nm.name)), n.id, n.category, 2::SMALLINT
            FROM read_parquet({sql_str(str(names_pq))}) nm
            JOIN read_parquet({sql_str(clean_nodes_glob)}) n ON n.id = nm.node_id
            WHERE nm.name IS NOT NULL AND trim(nm.name) <> ''
            """
        )

    # Rank 3: node IDs (full + suffix if non-numeric), open xrefs (full + suffix if non-numeric),
    # drug/compound compact alphanumeric names, ChEMBL IDs, InChIKeys
    con.execute(
        f"""
        INSERT INTO al_raw
        SELECT lower(id), id, category, 3::SMALLINT
        FROM read_parquet({sql_str(clean_nodes_glob)})
        """
    )
    con.execute(
        f"""
        INSERT INTO al_raw
        SELECT lower(split_part(id, ':', 2)), id, category, 3::SMALLINT
        FROM read_parquet({sql_str(clean_nodes_glob)})
        WHERE strpos(id, ':') > 0
          AND NOT regexp_matches(split_part(id, ':', 2), '^[0-9]+$')
        """
    )
    con.execute(
        f"""
        INSERT INTO al_raw
        SELECT lower(x), id, category, 3::SMALLINT
        FROM (
            SELECT id, category, unnest(xref) AS x
            FROM read_parquet({sql_str(clean_nodes_glob)})
            WHERE len(xref) > 0
        )
        WHERE x IS NOT NULL AND x <> ''
          AND NOT regexp_matches(x, '^[0-9]+$')
        """
    )
    con.execute(
        f"""
        INSERT INTO al_raw
        SELECT lower(split_part(x, ':', 2)), id, category, 3::SMALLINT
        FROM (
            SELECT id, category, unnest(xref) AS x
            FROM read_parquet({sql_str(clean_nodes_glob)})
            WHERE len(xref) > 0
        )
        WHERE strpos(x, ':') > 0
          AND NOT regexp_matches(split_part(x, ':', 2), '^[0-9]+$')
        """
    )
    # Drug / SmallMolecule compact alphanumeric names & InChIKeys from props + LINCS compounds
    con.execute(
        f"""
        INSERT INTO al_raw
        SELECT regexp_replace(lower(name), '[^a-z0-9]', '', 'g'), id, category, 3::SMALLINT
        FROM read_parquet({sql_str(clean_nodes_glob)})
        WHERE category IN ('Drug', 'SmallMolecule') AND name IS NOT NULL
          AND length(regexp_replace(lower(name), '[^a-z0-9]', '', 'g')) >= 3
        """
    )
    for ik_key in ("$.inchi_key", "$.inchikey", "$.standard_inchi_key"):
        con.execute(
            f"""
            INSERT INTO al_raw
            SELECT lower(json_extract_string(props, {sql_str(ik_key)})), id, category, 3::SMALLINT
            FROM read_parquet({sql_str(clean_nodes_glob)})
            WHERE category IN ('Drug', 'SmallMolecule')
              AND json_extract_string(props, {sql_str(ik_key)}) IS NOT NULL
            """
        )
    if lincs_dir is not None and (lincs_dir / "compounds.parquet").is_file():
        lc_pq = str(lincs_dir / "compounds.parquet")
        con.execute(
            f"""
            INSERT INTO al_raw
            SELECT lower(c.inchi_key), n.id, n.category, 3::SMALLINT
            FROM read_parquet({sql_str(lc_pq)}) c
            JOIN read_parquet({sql_str(clean_nodes_glob)}) n
              ON n.category IN ('Drug', 'SmallMolecule')
             AND lower(n.name) = lower(c.cmap_name)
            WHERE c.inchi_key IS NOT NULL AND c.inchi_key <> ''
            """
        )
        con.execute(
            f"""
            INSERT INTO al_raw
            SELECT lower(c.ik14), n.id, n.category, 3::SMALLINT
            FROM read_parquet({sql_str(lc_pq)}) c
            JOIN read_parquet({sql_str(clean_nodes_glob)}) n
              ON n.category IN ('Drug', 'SmallMolecule')
             AND lower(n.name) = lower(c.cmap_name)
            WHERE c.ik14 IS NOT NULL AND c.ik14 <> ''
            """
        )

    # Rank 4: ENST transcript IDs mapped to parent Gene nodes + Transcript nodes (from MST tx_nodes & genes)
    tx_nodes_pq = mst_dir / "transcripts" / "tx_nodes.parquet"
    tx_genes_pq = mst_dir / "transcripts" / "genes.parquet"
    if tx_nodes_pq.is_file() and tx_genes_pq.is_file():
        con.execute(
            f"""
            CREATE TEMP TABLE ensg_to_hgnc AS
            WITH e_exp AS (
                SELECT gene_node, trim(e_id) AS ensg
                FROM (SELECT gene_node, unnest(string_split(ensg, ';')) AS e_id FROM read_parquet({sql_str(str(tx_genes_pq))}) WHERE ensg IS NOT NULL)
                WHERE trim(e_id) <> ''
            ),
            h_exp AS (
                SELECT gene_node, trim(h_id) AS hgnc
                FROM (SELECT gene_node, unnest(string_split(hgnc, ';')) AS h_id FROM read_parquet({sql_str(str(tx_genes_pq))}) WHERE hgnc IS NOT NULL AND hgnc <> '')
                WHERE trim(h_id) <> ''
            )
            SELECT DISTINCT e_exp.ensg, h_exp.hgnc
            FROM e_exp JOIN h_exp ON e_exp.gene_node = h_exp.gene_node
            """
        )
        # ENSG -> Gene (rank 3)
        con.execute(
            f"""
            INSERT INTO al_raw
            SELECT lower(m.ensg), n.id, n.category, 3::SMALLINT
            FROM ensg_to_hgnc m
            JOIN read_parquet({sql_str(clean_nodes_glob)}) n ON n.id = m.hgnc
            """
        )
        # ENST -> Gene (rank 4)
        con.execute(
            f"""
            INSERT INTO al_raw
            SELECT lower(replace(t.id, 'ENSEMBL:', '')), n.id, n.category, 4::SMALLINT
            FROM read_parquet({sql_str(str(tx_nodes_pq))}) t
            JOIN ensg_to_hgnc m ON m.ensg = t.parent_gene_ensg
            JOIN read_parquet({sql_str(clean_nodes_glob)}) n ON n.id = m.hgnc
            WHERE t.id IS NOT NULL
            """
        )

    aliases_pq = out_dir / "node_aliases.parquet"
    con.execute(
        f"""
        COPY (
            SELECT alias, node_id, category, MIN(rank)::SMALLINT AS rank
            FROM al_raw
            WHERE alias IS NOT NULL AND trim(alias) <> ''
              AND length(alias) <= 256
              AND NOT alias LIKE 'drugbank:%'
              AND NOT alias LIKE 'hmdb:%'
              AND NOT alias LIKE 'atc:%'
            GROUP BY alias, node_id, category
            ORDER BY alias, rank, node_id
        ) TO {sql_str(str(aliases_pq))} (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 500000)
        """
    )
    alias_cnt = con.execute(f"SELECT COUNT(*) FROM read_parquet({sql_str(str(aliases_pq))})").fetchone()[0]
    log(f"  Wrote node_aliases.parquet: {alias_cnt:,} ranked alias rows in {time.time() - t_al:.1f}s.")

    con.close()
    return {
        "nodes_written": total_nodes_written,
        "edges_written": total_edges_written,
        "aliases_written": int(alias_cnt),
        "rescued_uniprot_edges": int(rescued_cnt),
        "node_counts_by_cat": node_counts_by_cat,
        "edge_counts_by_type": edge_counts_by_type,
        "tmp_smiles_path": str(tmp_dir / "open_smiles.parquet") if smiles_rows else None,
        "tmp_dir": str(tmp_dir),
    }


# ---------------------------------------------------------------------------
# 7. Stage 3: Modality (M) Tables (molecular_views, protein_features)
# ---------------------------------------------------------------------------


def build_modality_tables(
    mst_dir: Path,
    out_dir: Path,
    license_id: str,
    live_pg_dsn: str,
    smiles_parquet: Path | None,
    audit: AuditLedger,
) -> dict[str, int]:
    log("Stage [modality]: building molecular_views.parquet and protein_features.parquet...")
    t0 = time.time()
    res_dir = mst_dir / "residues"

    # 3a. protein_features.parquet (from features.parquet: retain open allowlisted sources only, rescue NULL -> UniProt)
    feat_df = pd.read_parquet(res_dir / "features.parquet")
    feat_total = len(feat_df)

    src_col = feat_df["source"].astype("object")
    open_pf_sources = {"UniProt", "BioLiP2", "MEROPS", "DisProt", "M-CSA", "MobiDB-lite"}
    is_elm = src_col.fillna("").str.upper() == "ELM"
    is_nonpublic = (~src_col.isna()) & (~is_elm) & (~src_col.isin(open_pf_sources))
    is_biolip = src_col.fillna("") == "BioLiP2"
    drop_mask = is_elm | is_nonpublic | (is_biolip if license_id == "cc-by-sa-4.0" else False)

    n_elm = int(is_elm.sum())
    n_nonpublic = int(is_nonpublic.sum())
    n_biolip_dropped = int(is_biolip.sum()) if license_id == "cc-by-sa-4.0" else 0
    n_rescued_disulfide = int(src_col.isna().sum())

    kept_df = feat_df.loc[~drop_mask].copy()
    kept_df["source"] = kept_df["source"].fillna("UniProt")

    def feat_license(s: str) -> str:
        if s == "BioLiP2":
            return "Academic-NC"
        return "CC-BY-4.0"

    kept_df["source_license"] = kept_df["source"].map(feat_license)
    kept_df["feature_id"] = np.arange(1, len(kept_df) + 1, dtype=np.int64)
    kept_df["start_pos"] = pd.array(kept_df["start"], dtype="Int32")
    kept_df["end_pos"] = pd.array(kept_df["end"], dtype="Int32")
    kept_df["position"] = pd.array(kept_df["position"], dtype="Int32")

    pf_cols = [
        "feature_id",
        "acc",
        "kind",
        "ft",
        "start_pos",
        "end_pos",
        "position",
        "note",
        "ligand",
        "residue",
        "source",
        "source_license",
    ]
    pf_schema = pa.schema(
        [
            ("feature_id", pa.int64()),
            ("acc", pa.string()),
            ("kind", pa.string()),
            ("ft", pa.string()),
            ("start_pos", pa.int32()),
            ("end_pos", pa.int32()),
            ("position", pa.int32()),
            ("note", pa.string()),
            ("ligand", pa.string()),
            ("residue", pa.string()),
            ("source", pa.string()),
            ("source_license", pa.string()),
        ]
    )
    pq.write_table(
        pa.Table.from_pandas(kept_df[pf_cols], schema=pf_schema, preserve_index=False),
        out_dir / "protein_features.parquet",
        compression="zstd",
    )

    audit.add_batch(
        batch_id="modality_protein_features",
        stage="modality",
        source_name="UniProt_BioLiP2_MEROPS_DisProt_MCSA_MobiDB",
        source_license=license_id,
        source_total=feat_total,
        loaded_count=len(kept_df),
        quarantined_count=int(drop_mask.sum()),
        meta={
            "elm_quarantined": n_elm,
            "nonpublic_dataset_quarantined": n_nonpublic,
            "biolip2_quarantined": n_biolip_dropped,
            "rescued_null_disulfide_to_uniprot": n_rescued_disulfide,
        },
    )
    if n_elm > 0:
        audit.add_quarantine(
            batch_id="modality_protein_features",
            source_id="*",
            source_relation="ELM",
            target_id="ProteinRegion",
            assertion_kind="protein_feature",
            reason="Hard-excluded ELM academic-restricted motif database",
            routing="excluded_by_license_policy",
            raw_payload={"count": n_elm},
        )
    if n_nonpublic > 0:
        audit.add_quarantine(
            batch_id="modality_protein_features",
            source_id="*",
            source_relation="nonpublic_phosphosite",
            target_id="ProteinSite",
            assertion_kind="protein_feature",
            reason="Non-public phosphosite dataset excluded from public release",
            routing="excluded_by_license_policy",
            raw_payload={"count": n_nonpublic},
        )
    if n_biolip_dropped > 0:
        audit.add_quarantine(
            batch_id="modality_protein_features",
            source_id="*",
            source_relation="BioLiP2",
            target_id="ProteinSite",
            assertion_kind="protein_feature",
            reason="Academic-NC BioLiP2 excluded under commercial CC-BY-SA-4.0 build",
            routing="excluded_by_license_policy",
            raw_payload={"count": n_biolip_dropped},
        )
    log(
        f"  Wrote protein_features.parquet: {len(kept_df):,} rows "
        f"(ELM quarantined={n_elm}, nonpublic quarantined={n_nonpublic}, rescued NULL disulfide={n_rescued_disulfide:,})."
    )

    # 3b. molecular_views.parquet (streaming ParquetWriter for low RAM)
    mv_schema = pa.schema(
        [
            ("owner_kind", pa.string()),
            ("owner_id", pa.string()),
            ("view_type_id", pa.string()),
            ("source", pa.string()),
            ("version", pa.string()),
            ("is_predicted", pa.bool_()),
            ("source_license", pa.string()),
            ("seq_text", pa.string()),
            ("ss_text", pa.string()),
            ("plddt_arr", pa.list_(pa.float32())),
            ("rsa_arr", pa.list_(pa.float32())),
            ("hom_matrix", pa.binary()),
            ("hom_meta", pa.string()),
            ("payload_json", pa.string()),
        ]
    )
    mv_path = out_dir / "molecular_views.parquet"
    writer = pq.ParquetWriter(mv_path, mv_schema, compression="zstd")
    mv_counts: dict[str, int] = {}

    def flush_rows(rows: list[dict[str, Any]]) -> None:
        if rows:
            writer.write_table(pa.Table.from_pylist(rows, schema=mv_schema))

    # (i) UniProt sequences (64,440 rows) + merged protein metadata (gene_symbol, entry_name, full_name, ptm_features)
    seq_df = pd.read_parquet(res_dir / "sequence.parquet")
    prot_df = pd.read_parquet(res_dir / "proteins.parquet")
    prot_meta_map: dict[str, dict[str, Any]] = {}
    pdb_rows_src: list[tuple[str, str]] = []
    for r in prot_df.itertuples(index=False):
        meta: dict[str, Any] = {}
        if pd.notna(r.gene_symbol):
            meta["gene_symbol"] = str(r.gene_symbol)
        if pd.notna(r.entry_name):
            meta["entry_name"] = str(r.entry_name)
        if pd.notna(r.full_name):
            meta["full_name"] = str(r.full_name)
        if pd.notna(r.organism_id):
            meta["organism_id"] = str(r.organism_id)
        if pd.notna(r.alphafold_id):
            meta["alphafold_id"] = str(r.alphafold_id)
        if isinstance(r.ptm_features, str) and r.ptm_features not in ("", "[]"):
            try:
                meta["ptm_features"] = json.loads(r.ptm_features)
            except Exception:
                pass
        prot_meta_map[r.node_id] = meta
        if isinstance(r.pdb_segments, str) and r.pdb_segments not in ("", "[]"):
            pdb_rows_src.append((r.node_id, r.pdb_segments))

    batch: list[dict[str, Any]] = []
    seen_seq: set[str] = set()
    for r in seq_df.itertuples(index=False):
        if r.node_id in seen_seq:
            continue
        seen_seq.add(r.node_id)
        meta = prot_meta_map.get(r.node_id, {})
        batch.append(
            {
                "owner_kind": "entity",
                "owner_id": r.node_id,
                "view_type_id": "protein_sequence",
                "source": "UniProt",
                "version": str(r.source_version or "2026_03"),
                "is_predicted": False,
                "source_license": "CC-BY-4.0",
                "seq_text": str(r.sequence),
                "ss_text": None,
                "plddt_arr": None,
                "rsa_arr": None,
                "hom_matrix": None,
                "hom_meta": None,
                "payload_json": json.dumps(meta, ensure_ascii=True, separators=(",", ":")) if meta else "{}",
            }
        )
        if len(batch) >= 10000:
            flush_rows(batch)
            batch = []
    flush_rows(batch)
    mv_counts["protein_sequence"] = len(seen_seq)
    audit.add_batch(
        batch_id="modality_protein_sequence",
        stage="modality",
        source_name="UniProtKB_sequences",
        source_license="CC-BY-4.0",
        source_total=len(seq_df),
        loaded_count=len(seen_seq),
        quarantined_count=len(seq_df) - len(seen_seq),
    )
    log(f"  [molecular_views] protein_sequence: {len(seen_seq):,} rows")

    # (ii) AlphaFold v6 per-protein arrays (63,467 rows)
    af_idx = pd.read_parquet(res_dir / "af_index.parquet")
    af_plddt = np.load(res_dir / "af_plddt.f32.npy", mmap_mode="r")
    af_rsa = np.load(res_dir / "af_rsa.f32.npy", mmap_mode="r")
    af_ss = np.load(res_dir / "af_ss.u8.npy", mmap_mode="r")
    af_aa = np.load(res_dir / "af_aa.u8.npy", mmap_mode="r")

    batch = []
    seen_af: set[str] = set()
    for r in af_idx.itertuples(index=False):
        if r.node_id in seen_af:
            continue
        seen_af.add(r.node_id)
        off = int(r.offset)
        n = int(r.n)
        pl_slice = af_plddt[off : off + n].tolist()
        rs_slice = af_rsa[off : off + n].tolist()
        ss_str = af_ss[off : off + n].tobytes().decode("ascii", errors="replace")
        aa_str = af_aa[off : off + n].tobytes().decode("ascii", errors="replace")
        payload = {
            "af_entry": str(r.af_entry) if pd.notna(r.af_entry) else None,
            "n": n,
            "max_pos": int(r.max_pos),
            "contiguous": bool(r.contiguous),
        }
        batch.append(
            {
                "owner_kind": "entity",
                "owner_id": r.node_id,
                "view_type_id": "structure_3d",
                "source": "AlphaFoldDB",
                "version": str(r.af_version or "v6"),
                "is_predicted": True,
                "source_license": "CC-BY-4.0",
                "seq_text": aa_str,
                "ss_text": ss_str,
                "plddt_arr": pl_slice,
                "rsa_arr": rs_slice,
                "hom_matrix": None,
                "hom_meta": None,
                "payload_json": json.dumps(payload, ensure_ascii=True, separators=(",", ":")),
            }
        )
        if len(batch) >= 2000:
            flush_rows(batch)
            batch = []
    flush_rows(batch)
    mv_counts["structure_3d"] = len(seen_af)
    audit.add_batch(
        batch_id="modality_alphafold_v6",
        stage="modality",
        source_name="AlphaFoldDB_v6",
        source_license="CC-BY-4.0",
        source_total=len(af_idx),
        loaded_count=len(seen_af),
        quarantined_count=len(af_idx) - len(seen_af),
    )
    log(f"  [molecular_views] structure_3d (AlphaFold v6): {len(seen_af):,} rows")

    # (iii) Homolog MSA matrices (20,491 rows; layout = (1 + n_orth + n_para) * L uint8 bytes)
    hom_idx = pd.read_parquet(res_dir / "hom_index.parquet")
    hom_bytes_all = (res_dir / "hom_matrix.u8.bin").read_bytes()
    acc_to_name: dict[str, str] = {}
    if (res_dir / "names.parquet").is_file():
        nm_df = pd.read_parquet(res_dir / "names.parquet")
        for r_nm in nm_df.itertuples(index=False):
            if pd.notna(r_nm.acc) and pd.notna(r_nm.name):
                acc_to_name[str(r_nm.acc)] = str(r_nm.name)
    batch = []
    seen_hom: set[str] = set()
    for r in hom_idx.itertuples(index=False):
        if r.node_id in seen_hom:
            continue
        seen_hom.add(r.node_id)
        L = int(r.L)
        n_orth = int(r.n_orth)
        n_para = int(r.n_para)
        n_tot = 1 + n_orth + n_para
        off = int(r.offset)
        nbytes = L * n_tot
        mat_b = hom_bytes_all[off : off + nbytes]
        orth_list = (
            json.loads(r.orth_ids)
            if isinstance(r.orth_ids, str) and r.orth_ids.startswith("[")
            else ([x.strip() for x in re.split(r"[;,]", str(r.orth_ids)) if x.strip()] if pd.notna(r.orth_ids) and str(r.orth_ids) else [])
        )
        para_list = (
            json.loads(r.para_ids)
            if isinstance(r.para_ids, str) and r.para_ids.startswith("[")
            else ([x.strip() for x in re.split(r"[;,]", str(r.para_ids)) if x.strip()] if pd.notna(r.para_ids) and str(r.para_ids) else [])
        )
        hnames = {gid: acc_to_name[gid] for gid in (orth_list + para_list) if gid in acc_to_name}
        hmeta = {
            "length": L,
            "L": L,
            "n_orth": n_orth,
            "n_para": n_para,
            "orth_ids": orth_list,
            "para_ids": para_list,
            "homolog_names": hnames,
        }
        batch.append(
            {
                "owner_kind": "entity",
                "owner_id": r.node_id,
                "view_type_id": "homolog_alignment",
                "source": "Ensembl_Compara",
                "version": "116",
                "is_predicted": False,
                "source_license": "Apache-2.0",
                "seq_text": None,
                "ss_text": None,
                "plddt_arr": None,
                "rsa_arr": None,
                "hom_matrix": mat_b,
                "hom_meta": json.dumps(hmeta, ensure_ascii=True, separators=(",", ":")),
                "payload_json": None,
            }
        )
        if len(batch) >= 2000:
            flush_rows(batch)
            batch = []
    flush_rows(batch)
    mv_counts["homolog_alignment"] = len(seen_hom)
    audit.add_batch(
        batch_id="modality_homolog_msa",
        stage="modality",
        source_name="Ensembl_Compara_116_MSA",
        source_license="Apache-2.0",
        source_total=len(hom_idx),
        loaded_count=len(seen_hom),
        quarantined_count=len(hom_idx) - len(seen_hom),
    )
    log(f"  [molecular_views] homolog_alignment: {len(seen_hom):,} rows")

    # (iv) PDB experimental secondary-structure segments (8,305 rows)
    batch = []
    seen_pdb: set[str] = set()
    for nid, segs_str in pdb_rows_src:
        if nid in seen_pdb:
            continue
        try:
            segs = json.loads(segs_str)
        except Exception:
            continue
        if not segs:
            continue
        seen_pdb.add(nid)
        batch.append(
            {
                "owner_kind": "entity",
                "owner_id": nid,
                "view_type_id": "pdb_secondary_structure",
                "source": "PDB_SIFTS",
                "version": "2026-08",
                "is_predicted": False,
                "source_license": "CC0-1.0",
                "seq_text": None,
                "ss_text": None,
                "plddt_arr": None,
                "rsa_arr": None,
                "hom_matrix": None,
                "hom_meta": None,
                "payload_json": json.dumps({"segments": segs}, ensure_ascii=True, separators=(",", ":")),
            }
        )
        if len(batch) >= 4000:
            flush_rows(batch)
            batch = []
    flush_rows(batch)
    mv_counts["pdb_secondary_structure"] = len(seen_pdb)
    audit.add_batch(
        batch_id="modality_pdb_ss",
        stage="modality",
        source_name="PDB_SIFTS_secondary_structure",
        source_license="CC0-1.0",
        source_total=len(pdb_rows_src),
        loaded_count=len(seen_pdb),
        quarantined_count=len(pdb_rows_src) - len(seen_pdb),
    )
    log(f"  [molecular_views] pdb_secondary_structure: {len(seen_pdb):,} rows")

    # (v) RNA 2D structures from live source database v_rna_2d (if live_pg_dsn provided)
    rna2d_count = 0
    if live_pg_dsn:
        import psycopg2

        conn = psycopg2.connect(live_pg_dsn)
        conn.set_session(readonly=True)
        seen_rna2d: set[str] = set()
        raw_rna2d_total = 0
        try:
            with conn.cursor(name="rna2d_cur") as cur:
                cur.itersize = 10000
                cur.execute(
                    "SELECT node_id, urs, secondary_structure, model_id, model_coverage, "
                    "sequence_coverage, basepair_count, should_show FROM v_rna_2d"
                )
                batch = []
                for row in cur:
                    raw_rna2d_total += 1
                    nid, urs, ss, mid, mcov, scov, bpc, show = row
                    if not nid or not ss or nid in seen_rna2d:
                        continue
                    seen_rna2d.add(nid)
                    payload = {
                        "urs": urs,
                        "model_id": mid,
                        "model_coverage": float(mcov) if mcov is not None else None,
                        "sequence_coverage": float(scov) if scov is not None else None,
                        "basepair_count": int(bpc) if bpc is not None else None,
                        "should_show": bool(show) if show is not None else None,
                    }
                    batch.append(
                        {
                            "owner_kind": "entity",
                            "owner_id": nid,
                            "view_type_id": "rna_secondary_structure",
                            "source": "RNAcentral",
                            "version": "r26",
                            "is_predicted": False,
                            "source_license": "CC0-1.0",
                            "seq_text": None,
                            "ss_text": ss,
                            "plddt_arr": None,
                            "rsa_arr": None,
                            "hom_matrix": None,
                            "hom_meta": None,
                            "payload_json": json.dumps(payload, ensure_ascii=True, separators=(",", ":")),
                        }
                    )
                    if len(batch) >= 10000:
                        flush_rows(batch)
                        batch = []
                flush_rows(batch)
        finally:
            conn.close()
        rna2d_count = len(seen_rna2d)
        mv_counts["rna_secondary_structure"] = rna2d_count
        audit.add_batch(
            batch_id="modality_rna_2d",
            stage="modality",
            source_name="RNAcentral_r26_R2DT",
            source_license="CC0-1.0",
            source_total=raw_rna2d_total,
            loaded_count=rna2d_count,
            quarantined_count=raw_rna2d_total - rna2d_count,
        )
        log(f"  [molecular_views] rna_secondary_structure: {rna2d_count:,} rows")

    # (vi) Open compound SMILES for included Drug / SmallMolecule nodes (ZERO DrugBank/HMDB)
    smiles_count = 0
    if smiles_parquet is not None and smiles_parquet.is_file():
        sm_df = pd.read_parquet(smiles_parquet)
        sm_total = len(sm_df)
        sm_df = sm_df.drop_duplicates(subset=["owner_id"])
        batch = []
        for r in sm_df.itertuples(index=False):
            if str(r.owner_id).startswith(("DrugBank:", "HMDB:")):
                continue
            batch.append(
                {
                    "owner_kind": "entity",
                    "owner_id": str(r.owner_id),
                    "view_type_id": "smiles",
                    "source": str(r.source),
                    "version": "2026-10",
                    "is_predicted": False,
                    "source_license": str(r.source_license),
                    "seq_text": str(r.smiles),
                    "ss_text": None,
                    "plddt_arr": None,
                    "rsa_arr": None,
                    "hom_matrix": None,
                    "hom_meta": None,
                    "payload_json": None,
                }
            )
            if len(batch) >= 25000:
                flush_rows(batch)
                batch = []
        flush_rows(batch)
        smiles_count = len(sm_df)
        mv_counts["smiles"] = smiles_count
        audit.add_batch(
            batch_id="modality_open_smiles",
            stage="modality",
            source_name="ChEMBL_ChEBI_open_SMILES",
            source_license="CC-BY-SA-3.0",
            source_total=sm_total,
            loaded_count=smiles_count,
            quarantined_count=sm_total - smiles_count,
        )
        log(f"  [molecular_views] open smiles: {smiles_count:,} rows")

    writer.close()

    # Copy auxiliary protein identity resolution tables (clean open UniProt/HGNC)
    for aux_name, dst_name in [("names.parquet", "protein_names.parquet"), ("gene_alias.parquet", "protein_gene_alias.parquet")]:
        src_p = res_dir / aux_name
        if src_p.is_file():
            pq.write_table(pq.read_table(src_p), out_dir / dst_name, compression="zstd")

    log(f"Stage [modality] finished in {time.time() - t0:.1f}s. Total molecular_views={sum(mv_counts.values()):,}.")
    return {"protein_features": len(kept_df), "molecular_views": sum(mv_counts.values()), **mv_counts}


# ---------------------------------------------------------------------------
# 8. Stage 4: Scale (S) Tables (transcripts, exons, transcript_parts, exon_psi, context_similarity)
# ---------------------------------------------------------------------------


def build_scale_tables(
    mst_dir: Path,
    exons_dir: Path,
    btrack_psi: Path,
    out_dir: Path,
    threads: int,
    audit: AuditLedger,
) -> dict[str, Any]:
    log("Stage [scale]: building transcripts, exons, transcript_parts, exon_psi, context_similarity...")
    t0 = time.time()
    tx_dir = mst_dir / "transcripts"
    con = duckdb.connect(":memory:")
    con.execute(f"SET threads = {int(threads)}")

    # 4a. exons.parquet from exons.sqlite (canonical 'exon' table only; exclude auxiliary tables)
    sq_con = sqlite3.connect(f"file:{exons_dir / 'exons.sqlite'}?mode=ro", uri=True)
    exon_df = pd.read_sql("SELECT ense, ensg, chr, start AS start_pos, end AS end_pos, usage AS exon_usage FROM exon", sq_con)
    aux_tables = [
        r[0]
        for r in sq_con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name <> 'exon' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    ]
    aux_exon_cnt = sum(int(sq_con.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]) for t in aux_tables)
    sq_con.close()

    exon_df["exon_usage"] = exon_df["exon_usage"].fillna("{}")
    exon_schema = pa.schema(
        [
            ("ense", pa.string()),
            ("ensg", pa.string()),
            ("chr", pa.string()),
            ("start_pos", pa.int32()),
            ("end_pos", pa.int32()),
            ("exon_usage", pa.string()),
        ]
    )
    pq.write_table(
        pa.Table.from_pandas(exon_df, schema=exon_schema, preserve_index=False),
        out_dir / "exons.parquet",
        compression="zstd",
    )
    audit.add_batch(
        batch_id="scale_exons",
        stage="scale",
        source_name="Ensembl_116_exons",
        source_license="Apache-2.0",
        source_total=len(exon_df) + int(aux_exon_cnt),
        loaded_count=len(exon_df),
        quarantined_count=int(aux_exon_cnt),
        meta={"excluded_auxiliary_exon_rows": int(aux_exon_cnt)},
    )
    if aux_exon_cnt > 0:
        audit.add_quarantine(
            batch_id="scale_exons",
            source_id="*",
            source_relation="auxiliary_exon_table",
            target_id="Exon",
            assertion_kind="exon",
            reason="Non-canonical auxiliary exon table excluded from public release",
            routing="excluded_by_release_boundary",
            raw_payload={"count": int(aux_exon_cnt)},
        )
    log(f"  Wrote exons.parquet: {len(exon_df):,} rows (excluded auxiliary={aux_exon_cnt:,})")

    # 4b. transcripts.parquet (646,989 rows) & transcript_parts.parquet (9,811,158 rows)
    tx_nodes_pq = str(tx_dir / "tx_nodes.parquet")
    tx_parts_pq = str(tx_dir / "tx_parts.parquet")
    exons_pq = str(out_dir / "exons.parquet")

    con.execute(
        f"""
        CREATE TEMP TABLE tx_len_agg AS
        SELECT
            replace(source_id, 'ENSEMBL:', '') AS tid,
            SUM(CASE WHEN r2_track = 'T5_five_prime_utr' THEN coalesce(TRY_CAST("end" AS INT) - TRY_CAST("start" AS INT) + 1, 0) ELSE 0 END)::INT AS utr5_len,
            SUM(CASE WHEN r2_track = 'T5_CDS' THEN coalesce(TRY_CAST("end" AS INT) - TRY_CAST("start" AS INT) + 1, 0) ELSE 0 END)::INT AS cds_len,
            SUM(CASE WHEN r2_track = 'T5_three_prime_utr' THEN coalesce(TRY_CAST("end" AS INT) - TRY_CAST("start" AS INT) + 1, 0) ELSE 0 END)::INT AS utr3_len,
            SUM(CASE WHEN target_id LIKE 'ENSEMBL:ENSE%' THEN 1 ELSE 0 END)::INT AS n_exons
        FROM read_parquet({sql_str(tx_parts_pq)})
        GROUP BY 1
        """
    )

    tx_out_pq = str(out_dir / "transcripts.parquet")
    con.execute(
        f"""
        COPY (
            SELECT
                replace(t.id, 'ENSEMBL:', '') AS tid,
                t.parent_gene_ensg AS ensg,
                coalesce(t.transcript_biotype, t.rna_type) AS biotype,
                (lower(coalesce(t.is_ensembl_canonical, 'false')) = 'true') AS is_canonical,
                CASE
                    WHEN t.tsl_raw IS NOT NULL AND substr(t.tsl_raw, 1, 1) IN ('1','2','3','4','5')
                    THEN CAST(substr(t.tsl_raw, 1, 1) AS SMALLINT)
                    ELSE NULL::SMALLINT
                END AS tsl,
                coalesce(TRY_CAST(t.exon_count AS INT), a.n_exons, 0)::INT AS exon_count,
                TRY_CAST(t.length AS INT) AS mature_len,
                coalesce(a.utr5_len, 0)::INT AS utr5_len,
                coalesce(a.cds_len, 0)::INT AS cds_len,
                coalesce(a.utr3_len, 0)::INT AS utr3_len,
                t.chr AS chr,
                TRY_CAST(t."start" AS INT) AS start_pos,
                TRY_CAST(t."end" AS INT) AS end_pos,
                CASE WHEN t.strand = '+' THEN 1::SMALLINT WHEN t.strand = '-' THEN (-1)::SMALLINT ELSE NULL::SMALLINT END AS strand
            FROM read_parquet({sql_str(tx_nodes_pq)}) t
            LEFT JOIN tx_len_agg a ON a.tid = replace(t.id, 'ENSEMBL:', '')
            ORDER BY ensg, tid
        ) TO {sql_str(tx_out_pq)} (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    tx_cnt = con.execute(f"SELECT COUNT(*) FROM read_parquet({sql_str(tx_out_pq)})").fetchone()[0]
    audit.add_batch(
        batch_id="scale_transcripts",
        stage="scale",
        source_name="Ensembl_116_transcripts",
        source_license="Apache-2.0",
        source_total=int(tx_cnt),
        loaded_count=int(tx_cnt),
        quarantined_count=0,
    )
    log(f"  Wrote transcripts.parquet: {tx_cnt:,} rows")

    # Save clean human genes reference (79,000 rows from MST transcripts/genes.parquet)
    genes_src = tx_dir / "genes.parquet"
    if genes_src.is_file():
        pq.write_table(pq.read_table(genes_src), out_dir / "transcript_genes.parquet", compression="zstd")

    # transcript_parts.parquet: join exons to populate start_pos/end_pos on exon links, and assign sequential rank to CDS/UTR segments
    tp_out_pq = str(out_dir / "transcript_parts.parquet")
    con.execute(
        f"""
        COPY (
            WITH raw_parts AS (
                SELECT
                    replace(p.source_id, 'ENSEMBL:', '') AS tid,
                    CASE
                        WHEN p.target_id LIKE 'ENSEMBL:%' THEN replace(p.target_id, 'ENSEMBL:', '')
                        ELSE p.target_id
                    END AS part_id,
                    CASE
                        WHEN p.target_id LIKE 'ENSEMBL:ENSE%' THEN 'exon'
                        WHEN p.r2_track = 'T5_CDS' THEN 'cds'
                        WHEN p.r2_track = 'T5_five_prime_utr' THEN 'five_prime_utr'
                        WHEN p.r2_track = 'T5_three_prime_utr' THEN 'three_prime_utr'
                        ELSE coalesce(p.r2_track, 'part')
                    END AS part_kind,
                    coalesce(TRY_CAST(p."start" AS INT), e.start_pos, 0)::INT AS start_pos,
                    coalesce(TRY_CAST(p."end" AS INT), e.end_pos, 0)::INT AS end_pos,
                    TRY_CAST(p."rank" AS INT) AS raw_rank
                FROM read_parquet({sql_str(tx_parts_pq)}) p
                LEFT JOIN read_parquet({sql_str(exons_pq)}) e
                  ON p.target_id LIKE 'ENSEMBL:ENSE%' AND e.ense = replace(p.target_id, 'ENSEMBL:', '')
            )
            SELECT
                tid,
                part_id,
                part_kind,
                start_pos,
                end_pos,
                LEAST(32767, coalesce(raw_rank, ROW_NUMBER() OVER (PARTITION BY tid, part_kind ORDER BY start_pos, end_pos, part_id)))::SMALLINT AS rank
            FROM raw_parts
            ORDER BY tid, part_kind, rank
        ) TO {sql_str(tp_out_pq)} (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 500000)
        """
    )
    tp_cnt = con.execute(f"SELECT COUNT(*) FROM read_parquet({sql_str(tp_out_pq)})").fetchone()[0]
    audit.add_batch(
        batch_id="scale_transcript_parts",
        stage="scale",
        source_name="Ensembl_116_transcript_parts",
        source_license="Apache-2.0",
        source_total=int(tp_cnt),
        loaded_count=int(tp_cnt),
        quarantined_count=0,
    )
    log(f"  Wrote transcript_parts.parquet: {tp_cnt:,} rows")

    # 4c. exon_psi.parquet (ALL 1,262,584 measured ENCODE exon-cell PSI rows across 16 cell lines)
    psi_df = pd.read_csv(
        btrack_psi,
        sep="\t",
        usecols=["node_id", "cell", "psi", "n_valid", "tpm_med", "gene"],
    )
    psi_total = len(psi_df)
    psi_df["exon_id"] = psi_df["node_id"].str.replace("ENSEMBL:", "", regex=False)
    psi_df["cell_line_id"] = psi_df["cell"].astype(str)
    psi_df["gene_id"] = psi_df["gene"].astype(str)
    # Clamp floating-point rounding epsilon (e.g. -4.44e-16) cleanly to [0.0, 1.0]
    psi_vals = np.clip(psi_df["psi"].astype(np.float32).values, np.float32(0.0), np.float32(1.0))
    psi_df["psi"] = psi_vals
    psi_df["is_measured_low"] = psi_vals < np.float32(0.1)
    psi_df["n_replicates"] = pd.array(psi_df["n_valid"], dtype="Int16")
    psi_df["tpm_mean"] = psi_df["tpm_med"].astype(np.float32)
    psi_df["source_name"] = "ENCODE"
    psi_df["source_license"] = "CC-BY-4.0"

    psi_cols = [
        "exon_id",
        "cell_line_id",
        "gene_id",
        "psi",
        "is_measured_low",
        "n_replicates",
        "tpm_mean",
        "source_name",
        "source_license",
    ]
    psi_schema = pa.schema(
        [
            ("exon_id", pa.string()),
            ("cell_line_id", pa.string()),
            ("gene_id", pa.string()),
            ("psi", pa.float32()),
            ("is_measured_low", pa.bool_()),
            ("n_replicates", pa.int16()),
            ("tpm_mean", pa.float32()),
            ("source_name", pa.string()),
            ("source_license", pa.string()),
        ]
    )
    psi_df = psi_df.sort_values(["exon_id", "cell_line_id"])
    pq.write_table(
        pa.Table.from_pandas(psi_df[psi_cols], schema=psi_schema, preserve_index=False),
        out_dir / "exon_psi.parquet",
        compression="zstd",
    )
    n_psi_hi = int((~psi_df["is_measured_low"]).sum())
    n_psi_lo = int(psi_df["is_measured_low"].sum())
    audit.add_batch(
        batch_id="scale_exon_psi",
        stage="scale",
        source_name="ENCODE_exon_PSI_16_cell_lines",
        source_license="CC-BY-4.0",
        source_total=psi_total,
        loaded_count=psi_total,
        quarantined_count=0,
        meta={"psi_ge_0_1": n_psi_hi, "psi_lt_0_1_measured_low": n_psi_lo, "n_cell_lines": int(psi_df["cell_line_id"].nunique())},
    )
    log(f"  Wrote exon_psi.parquet: {psi_total:,} rows (PSI>=0.1: {n_psi_hi:,}, measured-low PSI<0.1: {n_psi_lo:,})")

    # 4d. context_similarity.parquet (16x16 pairwise ENCODE cell-line exon PSI Pearson correlation)
    piv = psi_df.pivot_table(index="exon_id", columns="cell_line_id", values="psi", fill_value=0.0)
    corr_full = piv.corr(method="pearson")

    # Also compute variable-inclusion binary Pearson (exons with PSI >= 0.1 in 1..15 cell lines)
    bin_mat = (piv >= 0.1).astype(np.float32)
    n_pres = bin_mat.sum(axis=1)
    corr_var = bin_mat[(n_pres >= 1) & (n_pres <= 15)].corr(method="pearson")

    cs_rows: list[dict[str, Any]] = []
    cells = sorted(corr_full.columns)
    for metric_name, cmat in [("exon_psi_pearson", corr_full), ("exon_psi_variable_pearson", corr_var)]:
        for ca in cells:
            for cb in cells:
                sim = float(np.clip(cmat.loc[ca, cb], -1.0, 1.0))
                dist = float(max(0.0, 1.0 - sim))
                cs_rows.append(
                    {
                        "ctx_a": ca,
                        "ctx_b": cb,
                        "metric": metric_name,
                        "similarity": sim,
                        "distance": dist,
                        "source": "ENCODE_exon_psi",
                    }
                )
    cs_schema = pa.schema(
        [
            ("ctx_a", pa.string()),
            ("ctx_b", pa.string()),
            ("metric", pa.string()),
            ("similarity", pa.float64()),
            ("distance", pa.float64()),
            ("source", pa.string()),
        ]
    )
    pq.write_table(
        pa.Table.from_pylist(cs_rows, schema=cs_schema),
        out_dir / "context_similarity.parquet",
        compression="zstd",
    )

    jurkat_rank = [
        (c.replace("CellLine:", ""), round(float(corr_full.loc["CellLine:Jurkat", c]), 4))
        for c in corr_full["CellLine:Jurkat"].sort_values(ascending=False).index
        if c != "CellLine:Jurkat"
    ]
    log(f"  Wrote context_similarity.parquet: {len(cs_rows)} pairs. Jurkat top-3 neighbors: {jurkat_rank[:3]}")
    assert jurkat_rank[0][0] == "K562" and jurkat_rank[1][0] == "GM12878", (
        f"Expected K562 #1 and GM12878 #2 closest to Jurkat, got {jurkat_rank[:4]}"
    )

    con.close()
    log(f"Stage [scale] finished in {time.time() - t0:.1f}s.")
    return {
        "exons": len(exon_df),
        "transcripts": int(tx_cnt),
        "transcript_parts": int(tp_cnt),
        "exon_psi": psi_total,
        "context_similarity": len(cs_rows),
        "jurkat_top3": jurkat_rank[:3],
    }


# ---------------------------------------------------------------------------
# 9. Stage 5: Perturbation (P) Tables & LINCS L1000
# ---------------------------------------------------------------------------


def pull_live_perturb_baselines(dsn: str) -> dict[str, dict[str, Any]]:
    """Read-only fetch of perturb_baseline masks and baseline CPM from PostgreSQL."""
    import psycopg2

    conn = psycopg2.connect(dsn)
    conn.set_session(readonly=True)
    out: dict[str, dict[str, Any]] = {}
    try:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT dataset_id, cell_line_id, n_ctrl, n_ctrl_de, measured, gate_5cpm, ctrl_cpm_mean_de "
                "FROM perturb_baseline"
            )
            for ds, cl, nc, ncd, meas, gate, cpm in cur.fetchall():
                out[ds] = {
                    "cell_line_id": cl,
                    "n_ctrl": int(nc) if nc is not None else None,
                    "n_ctrl_de": int(ncd) if ncd is not None else None,
                    "measured": [bool(x) for x in meas] if meas is not None else None,
                    "gate_5cpm": [bool(x) for x in gate] if gate is not None else None,
                    "ctrl_cpm_mean": [
                        0.0 if (x is None or (isinstance(x, float) and math.isnan(x))) else float(x)
                        for x in cpm
                    ]
                    if cpm is not None
                    else None,
                }
    finally:
        conn.close()
    return out


def pull_live_exact_pvals(dsn: str, tmp_dir: Path) -> Path:
    """Stream exact float64 pval from source DB perturb_edge_evidence WHERE pval IS NOT NULL."""
    import psycopg2

    t0 = time.time()
    out_pq = tmp_dir / "exact_pvals.parquet"
    tmp_csv = tmp_dir / "exact_pvals.csv"
    conn = psycopg2.connect(dsn)
    conn.set_session(readonly=True)
    try:
        with conn.cursor() as cur:
            cur.execute("SET statement_timeout = '30min'")
            with open(tmp_csv, "wb") as fh:
                cur.copy_expert(
                    "COPY (SELECT dataset_id, source_id, target_id, pval "
                    "FROM perturb_edge_evidence WHERE pval IS NOT NULL) "
                    "TO STDOUT WITH (FORMAT csv, HEADER true)",
                    fh,
                )
    finally:
        conn.close()

    ddb = duckdb.connect(":memory:")
    ddb.execute("SET threads = 4")
    ddb.execute(
        f"""
        COPY (
            SELECT dataset_id::VARCHAR AS dataset_id,
                   source_id::VARCHAR AS source_id,
                   target_id::VARCHAR AS target_id,
                   MIN(TRY_CAST(pval AS DOUBLE)) AS pval
            FROM read_csv({sql_str(str(tmp_csv))}, header=true)
            GROUP BY 1, 2, 3
        ) TO {sql_str(str(out_pq))} (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    cnt = ddb.execute(f"SELECT COUNT(*) FROM read_parquet({sql_str(str(out_pq))})").fetchone()[0]
    ddb.close()
    tmp_csv.unlink(missing_ok=True)
    log(f"  Pulled {cnt:,} exact float64 p-values from perturb_edge_evidence in {time.time() - t0:.1f}s")
    return out_pq


def build_perturbation_tables(
    perturb_dir: Path,
    lincs_dir: Path,
    bench_entities: dict[str, set[str]],
    out_dir: Path,
    license_id: str,
    live_pg_dsn: str,
    build_bench_dense: bool,
    audit: AuditLedger,
) -> dict[str, Any]:
    log("Stage [perturbation]: building perturbation_axis, screens, profiles, observations (A6), bench_dense, and LINCS...")
    t0 = time.time()
    tmp_dir = out_dir / ".tmp_pert"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # 5a. perturbation_axis.parquet (0-based gene_idx 0..18532 matching numpy column indices & biokn/backends/base.py)
    ax_df = pd.read_parquet(perturb_dir / "axis.parquet").sort_values("idx").reset_index(drop=True)
    G = len(ax_df)
    assert G == 18533, f"Expected 18,533 axis genes, got {G}"
    ax_out = pd.DataFrame(
        {
            "gene_idx": np.arange(G, dtype=np.int16),
            "gene_id": ax_df["gene_id"].astype(str),
            "symbol": ax_df["symbol"].astype(str),
        }
    )
    gid_to_idx: dict[str, int] = dict(zip(ax_out["gene_id"], ax_out["gene_idx"].astype(int)))
    pq.write_table(
        pa.Table.from_pandas(
            ax_out,
            schema=pa.schema([("gene_idx", pa.int16()), ("gene_id", pa.string()), ("symbol", pa.string())]),
            preserve_index=False,
        ),
        out_dir / "perturbation_axis.parquet",
        compression="zstd",
    )
    log(f"  Wrote perturbation_axis.parquet: {G:,} genes (0-based gene_idx 0..{G - 1})")

    # Fetch live baselines & exact pvals if DSN available
    baselines = pull_live_perturb_baselines(live_pg_dsn) if live_pg_dsn else {}
    exact_pval_pq = pull_live_exact_pvals(live_pg_dsn, tmp_dir) if live_pg_dsn else None
    exact_pval_ddb = duckdb.connect(":memory:") if exact_pval_pq is not None else None

    ds_df = pd.read_parquet(perturb_dir / "datasets.parquet").sort_values("dataset_id").reset_index(drop=True)
    bench_hgncs = bench_entities.get("bench_perturb_hgnc", set())

    screens_rows: list[dict[str, Any]] = []
    profiles_rows: list[dict[str, Any]] = []

    obs_schema = pa.schema(
        [
            ("screen_id", pa.int16()),
            ("profile_id", pa.int32()),
            ("target_idx", pa.int16()),
            ("log2fc", pa.float32()),
            ("padj", pa.float32()),
            ("pval", pa.float64()),
            ("se_est", pa.float32()),
            ("is_artifact", pa.bool_()),
        ]
    )
    obs_writer = pq.ParquetWriter(out_dir / "perturbation_observations.parquet", obs_schema, compression="zstd")

    dense_schema = pa.schema(
        [
            ("screen_id", pa.int16()),
            ("profile_id", pa.int32()),
            ("target_idx", pa.int16()),
            ("log2fc", pa.float32()),
            ("padj", pa.float32()),
            ("is_artifact", pa.bool_()),
        ]
    )
    dense_writer = (
        pq.ParquetWriter(out_dir / "perturbation_bench_dense.parquet", dense_schema, compression="zstd")
        if build_bench_dense and bench_hgncs
        else None
    )

    next_profile_id = 1
    total_obs_rows = 0
    total_exact_pval_matched = 0
    total_dense_rows = 0
    total_profiles_all = 0
    quarantined_orion_profiles = 0
    screens_loaded = 0

    for sid_0, ds_row in ds_df.iterrows():
        ds_id = str(ds_row["dataset_id"])
        idx_pq = perturb_dir / f"{ds_id}.idx.parquet"
        lfc_npy = perturb_dir / f"{ds_id}.lfc.npy"
        padj_npy = perturb_dir / f"{ds_id}.padj.npy"
        if not (idx_pq.is_file() and lfc_npy.is_file() and padj_npy.is_file()):
            continue

        idx_df = pd.read_parquet(idx_pq).sort_values("row").reset_index(drop=True)
        total_profiles_all += len(idx_df)

        # Under commercial CC-BY-SA-4.0 build, exclude CC-BY-NC-SA-4.0 Orion2025 screens
        if license_id == "cc-by-sa-4.0" and ds_id.startswith("Orion2025_"):
            quarantined_orion_profiles += len(idx_df)
            audit.add_quarantine(
                batch_id="perturbation_screens_and_profiles",
                source_id=ds_id,
                source_relation="Orion2025",
                target_id="PerturbationScreen",
                assertion_kind="perturbation_screen",
                reason="CC-BY-NC-SA-4.0 Orion2025 screen excluded under commercial CC-BY-SA-4.0 build",
                routing="excluded_by_license_policy",
                raw_payload={"dataset_id": ds_id, "profiles": len(idx_df)},
            )
            continue

        screen_id = np.int16(screens_loaded + 1)
        screens_loaded += 1
        regime_kind, src_name, doi, src_lic = perturb_screen_metadata(ds_id, str(ds_row["perturbation_type"]))

        lfc_mm = np.load(lfc_npy, mmap_mode="r")
        padj_mm = np.load(padj_npy, mmap_mode="r")
        n_rows = lfc_mm.shape[0]
        assert n_rows == len(idx_df), f"Shape mismatch in {ds_id}: {n_rows} vs {len(idx_df)}"

        bl = baselines.get(ds_id)
        cell_line_id = (
            bl["cell_line_id"]
            if bl and bl.get("cell_line_id")
            else str(idx_df["cell_line_id"].iloc[0])
        )
        n_ctrl_de = (
            int(bl["n_ctrl_de"])
            if bl and bl.get("n_ctrl_de") is not None
            else int(idx_df["n_cells_control"].iloc[0])
        )
        n_ctrl = (
            int(bl["n_ctrl"])
            if bl and bl.get("n_ctrl") is not None
            else n_ctrl_de
        )

        # Derive measured_genes and tested_genes_5cpm (0-based SMALLINT lists)
        if bl and bl.get("measured") is not None and bl.get("gate_5cpm") is not None:
            measured_idx = [np.int16(j) for j, v in enumerate(bl["measured"]) if v]
            tested_idx = [np.int16(j) for j, v in enumerate(bl["gate_5cpm"]) if v]
            ctrl_cpm = np.asarray(bl["ctrl_cpm_mean"], dtype=np.float32)
        else:
            # Infer from sample of rows when live baseline is not attached
            samp = min(n_rows, 200)
            meas_mask = np.isfinite(lfc_mm[:samp]).any(axis=0)
            test_mask = np.isfinite(padj_mm[:samp]).any(axis=0)
            measured_idx = [np.int16(j) for j in np.flatnonzero(meas_mask)]
            tested_idx = [np.int16(j) for j in np.flatnonzero(test_mask)]
            ctrl_cpm = np.zeros(G, dtype=np.float32)

        # Load exact float64 pvals for this screen (if present in perturb_edge_evidence)
        exact_map: dict[tuple[str, int], float] = {}
        if exact_pval_ddb is not None and exact_pval_pq is not None:
            erows = exact_pval_ddb.execute(
                f"SELECT source_id, target_id, pval FROM read_parquet({sql_str(str(exact_pval_pq))}) "
                f"WHERE dataset_id = {sql_str(ds_id)}"
            ).fetchall()
            for sg, tg, pv in erows:
                tidx = gid_to_idx.get(tg)
                if tidx is not None and pv is not None:
                    exact_map[(sg, tidx)] = float(pv)

        # Expression decile assignment for emp_se_scale calibration
        tested_arr = np.asarray(tested_idx, dtype=np.int32)
        if len(tested_arr) > 0 and np.any(ctrl_cpm[tested_arr] > 0):
            dec_edges = np.quantile(ctrl_cpm[tested_arr], np.linspace(0.0, 1.0, 11))
            gene_decile = np.clip(np.searchsorted(dec_edges[1:-1], ctrl_cpm, side="right"), 0, 9)
        else:
            gene_decile = np.zeros(G, dtype=np.int32)
        decile_sigmas: list[list[float]] = [[] for _ in range(10)]

        # Chunked vectorized processing of all profiles in this screen
        obs_buf_sid: list[np.ndarray] = []
        obs_buf_pid: list[np.ndarray] = []
        obs_buf_tidx: list[np.ndarray] = []
        obs_buf_lfc: list[np.ndarray] = []
        obs_buf_padj: list[np.ndarray] = []
        obs_buf_pval: list[np.ndarray] = []
        obs_buf_se: list[np.ndarray] = []
        obs_buf_art: list[np.ndarray] = []
        obs_buf_rows = 0

        dense_buf_sid: list[np.ndarray] = []
        dense_buf_pid: list[np.ndarray] = []
        dense_buf_tidx: list[np.ndarray] = []
        dense_buf_lfc: list[np.ndarray] = []
        dense_buf_padj: list[np.ndarray] = []
        dense_buf_art: list[np.ndarray] = []
        dense_buf_rows = 0

        def flush_obs() -> None:
            nonlocal obs_buf_rows
            if obs_buf_rows == 0:
                return
            se_cat = np.concatenate(obs_buf_se)
            tbl = pa.table(
                {
                    "screen_id": pa.array(np.concatenate(obs_buf_sid), type=pa.int16()),
                    "profile_id": pa.array(np.concatenate(obs_buf_pid), type=pa.int32()),
                    "target_idx": pa.array(np.concatenate(obs_buf_tidx), type=pa.int16()),
                    "log2fc": pa.array(np.concatenate(obs_buf_lfc), type=pa.float32()),
                    "padj": pa.array(np.concatenate(obs_buf_padj), type=pa.float32()),
                    "pval": pa.array(np.concatenate(obs_buf_pval), type=pa.float64()),
                    "se_est": pa.array(se_cat, type=pa.float32(), mask=np.isnan(se_cat)),
                    "is_artifact": pa.array(np.concatenate(obs_buf_art), type=pa.bool_()),
                },
                schema=obs_schema,
            )
            obs_writer.write_table(tbl)
            obs_buf_sid.clear(); obs_buf_pid.clear(); obs_buf_tidx.clear()
            obs_buf_lfc.clear(); obs_buf_padj.clear(); obs_buf_pval.clear()
            obs_buf_se.clear(); obs_buf_art.clear()
            obs_buf_rows = 0

        def flush_dense() -> None:
            nonlocal dense_buf_rows
            if dense_writer is None or dense_buf_rows == 0:
                return
            tbl = pa.table(
                {
                    "screen_id": pa.array(np.concatenate(dense_buf_sid), type=pa.int16()),
                    "profile_id": pa.array(np.concatenate(dense_buf_pid), type=pa.int32()),
                    "target_idx": pa.array(np.concatenate(dense_buf_tidx), type=pa.int16()),
                    "log2fc": pa.array(np.concatenate(dense_buf_lfc), type=pa.float32()),
                    "padj": pa.array(np.concatenate(dense_buf_padj), type=pa.float32()),
                    "is_artifact": pa.array(np.concatenate(dense_buf_art), type=pa.bool_()),
                },
                schema=dense_schema,
            )
            dense_writer.write_table(tbl)
            dense_buf_sid.clear(); dense_buf_pid.clear(); dense_buf_tidx.clear()
            dense_buf_lfc.clear(); dense_buf_padj.clear(); dense_buf_art.clear()
            dense_buf_rows = 0

        # Pre-read arrays per chunk of 500 rows for high throughput
        CHUNK = 500
        for start_r in range(0, n_rows, CHUNK):
            end_r = min(n_rows, start_r + CHUNK)
            lfc_blk = np.asarray(lfc_mm[start_r:end_r], dtype=np.float32)
            padj_blk = np.asarray(padj_mm[start_r:end_r], dtype=np.float32)

            for loc_i in range(end_r - start_r):
                row_i = start_r + loc_i
                prow = idx_df.iloc[row_i]
                pid = np.int32(next_profile_id)
                next_profile_id += 1

                gid = str(prow["gene_id"])
                sym = str(prow["symbol"]) if pd.notna(prow["symbol"]) and str(prow["symbol"]).strip() else gid
                ncp = int(prow["n_cells_perturbed"]) if pd.notna(prow["n_cells_perturbed"]) else 0
                ncc = int(prow["n_cells_control"]) if pd.notna(prow["n_cells_control"]) else n_ctrl_de
                ncp_de = min(ncp, 400) if ncp > 0 else 0
                ncc_de = min(ncc, n_ctrl_de) if ncc > 0 else n_ctrl_de
                kd = float(prow["kd_depth"]) if pd.notna(prow["kd_depth"]) else None
                nsig_val = int(prow["n_sig"]) if pd.notna(prow["n_sig"]) else None

                lfc_v = lfc_blk[loc_i]
                padj_v = padj_blk[loc_i]

                fin_mask = np.isfinite(lfc_v) & np.isfinite(padj_v)
                M_tested = int(fin_mask.sum())

                # Benchmark dense table (ALL finite tested genes for the 783 benchmark genes!)
                if dense_writer is not None and gid in bench_hgncs and M_tested > 0:
                    f_idx = np.flatnonzero(fin_mask).astype(np.int16)
                    f_lfc = lfc_v[f_idx]
                    f_padj = padj_v[f_idx]
                    f_art = np.abs(f_lfc) >= 8.0
                    dense_buf_sid.append(np.full(len(f_idx), screen_id, dtype=np.int16))
                    dense_buf_pid.append(np.full(len(f_idx), pid, dtype=np.int32))
                    dense_buf_tidx.append(f_idx)
                    dense_buf_lfc.append(f_lfc)
                    dense_buf_padj.append(f_padj)
                    dense_buf_art.append(f_art)
                    dense_buf_rows += len(f_idx)
                    total_dense_rows += len(f_idx)
                    if dense_buf_rows >= 1_000_000:
                        flush_dense()

                # A6 selection: padj < 0.05 U top-100 by padj, restricted to |log2fc| < 8.0
                valid_mask = fin_mask & (np.abs(lfc_v) < 8.0)
                valid_idx = np.flatnonzero(valid_mask)
                n_valid = len(valid_idx)
                if n_valid == 0:
                    profiles_rows.append(
                        {
                            "profile_id": int(pid),
                            "screen_id": int(screen_id),
                            "perturbed_gene_id": gid,
                            "symbol": sym,
                            "n_cells_pert": ncp,
                            "n_cells_ctrl": n_ctrl,
                            "n_cells_pert_de": ncp_de,
                            "n_cells_ctrl_de": ncc_de,
                            "kd_depth": kd,
                            "n_sig": 0 if nsig_val is None else nsig_val,
                            "row_mask_override": None,
                        }
                    )
                    continue

                vp = padj_v[valid_idx]
                sig_cnt = int((vp < 0.05).sum())
                k_keep = min(n_valid, max(sig_cnt, 100))

                # Sort ascending by padj (breaking ties by |log2fc| descending) for exact BH rank k
                vl = lfc_v[valid_idx]
                if k_keep < n_valid:
                    part = np.argpartition(vp, k_keep - 1)[:k_keep]
                    order_sub = np.lexsort((-np.abs(vl[part]), vp[part]))
                    chosen_local = part[order_sub]
                else:
                    chosen_local = np.lexsort((-np.abs(vl), vp))

                sel_tidx = valid_idx[chosen_local].astype(np.int16)
                sel_lfc = lfc_v[sel_tidx].astype(np.float32)
                sel_padj = padj_v[sel_tidx].astype(np.float32)

                # BH-inverted pval_est: p_(k) = padj_(k) * k / M_tested (1-based rank k)
                ranks_k = np.arange(1, k_keep + 1, dtype=np.float64)
                denom_M = float(max(M_tested, k_keep, 1))
                pval_est = np.clip(sel_padj.astype(np.float64) * ranks_k / denom_M, 1e-300, 1.0)

                # Override with exact float64 pval from perturb_edge_evidence when available
                if exact_map:
                    for pos_k, tidx_val in enumerate(sel_tidx):
                        epv = exact_map.get((gid, int(tidx_val)))
                        if epv is not None and epv > 0.0:
                            pval_est[pos_k] = min(max(epv, 1e-300), 1.0)
                            total_exact_pval_matched += 1

                # Compute se_est = |log2fc| / Phi^{-1}(1 - pval/2) using norm.isf(pval/2)
                se_arr = np.full(k_keep, np.nan, dtype=np.float32)
                good_p = (pval_est > 0.0) & (pval_est < 0.999999) & (np.abs(sel_lfc) > 1e-7)
                if np.any(good_p):
                    z_vals = norm.isf(pval_est[good_p] * 0.5)
                    valid_z = z_vals > 1e-6
                    idx_gp = np.flatnonzero(good_p)[valid_z]
                    se_vals = (np.abs(sel_lfc[idx_gp].astype(np.float64)) / z_vals[valid_z]).astype(np.float32)
                    se_arr[idx_gp] = se_vals

                    # Sample into empirical SE calibration bins (cap per bin for memory efficiency)
                    if ncp_de > 0 and ncc_de > 0:
                        inv_n_sqrt = math.sqrt(1.0 / ncp_de + 1.0 / ncc_de)
                        for t_j, sv in zip(sel_tidx[idx_gp], se_vals):
                            if np.isfinite(sv) and sv > 0:
                                b_dec = int(gene_decile[int(t_j)])
                                if len(decile_sigmas[b_dec]) < 20000:
                                    decile_sigmas[b_dec].append(float(sv) / inv_n_sqrt)

                obs_buf_sid.append(np.full(k_keep, screen_id, dtype=np.int16))
                obs_buf_pid.append(np.full(k_keep, pid, dtype=np.int32))
                obs_buf_tidx.append(sel_tidx)
                obs_buf_lfc.append(sel_lfc)
                obs_buf_padj.append(sel_padj)
                obs_buf_pval.append(pval_est)
                obs_buf_se.append(se_arr)
                obs_buf_art.append(np.zeros(k_keep, dtype=bool))
                obs_buf_rows += k_keep
                total_obs_rows += k_keep

                if obs_buf_rows >= 1_000_000:
                    flush_obs()

                profiles_rows.append(
                    {
                        "profile_id": int(pid),
                        "screen_id": int(screen_id),
                        "perturbed_gene_id": gid,
                        "symbol": sym,
                        "n_cells_pert": ncp,
                        "n_cells_ctrl": n_ctrl,
                        "n_cells_pert_de": ncp_de,
                        "n_cells_ctrl_de": ncc_de,
                        "kd_depth": kd,
                        "n_sig": sig_cnt if nsig_val is None else nsig_val,
                        "row_mask_override": None,
                    }
                )

        flush_obs()
        flush_dense()

        # Finalize 10-decile empirical SE scale
        all_sigmas = [v for lst in decile_sigmas for v in lst]
        global_med = float(np.median(all_sigmas)) if all_sigmas else 1.0
        emp_se_scale = [
            float(np.median(lst)) if len(lst) >= 5 else global_med
            for lst in decile_sigmas
        ]

        screens_rows.append(
            {
                "screen_id": int(screen_id),
                "dataset_id": ds_id,
                "cell_line_id": cell_line_id,
                "regime_kind": regime_kind,
                "n_ctrl": n_ctrl,
                "n_ctrl_de": n_ctrl_de,
                "measured_genes": measured_idx,
                "tested_genes_5cpm": tested_idx,
                "ctrl_cpm_mean": ctrl_cpm.tolist(),
                "emp_se_scale": emp_se_scale,
                "source_name": src_name,
                "doi": doi,
                "source_license": src_lic,
            }
        )
        if screens_loaded % 15 == 0 or ds_id.startswith(("Replogle", "Orion", "Zhu", "Nadig")):
            log(
                f"  [screen {screens_loaded:2d}] {ds_id}: profiles={n_rows:,}, "
                f"tested={len(tested_idx):,}, cum_A6={total_obs_rows:,}, cum_dense={total_dense_rows:,}"
            )

    obs_writer.close()
    if dense_writer is not None:
        dense_writer.close()
    if exact_pval_ddb is not None:
        exact_pval_ddb.close()
    shutil.rmtree(tmp_dir, ignore_errors=True)

    # Write perturbation_screens.parquet and perturbation_profiles.parquet
    scr_schema = pa.schema(
        [
            ("screen_id", pa.int16()),
            ("dataset_id", pa.string()),
            ("cell_line_id", pa.string()),
            ("regime_kind", pa.string()),
            ("n_ctrl", pa.int32()),
            ("n_ctrl_de", pa.int32()),
            ("measured_genes", pa.list_(pa.int16())),
            ("tested_genes_5cpm", pa.list_(pa.int16())),
            ("ctrl_cpm_mean", pa.list_(pa.float32())),
            ("emp_se_scale", pa.list_(pa.float32())),
            ("source_name", pa.string()),
            ("doi", pa.string()),
            ("source_license", pa.string()),
        ]
    )
    pq.write_table(
        pa.Table.from_pylist(screens_rows, schema=scr_schema),
        out_dir / "perturbation_screens.parquet",
        compression="zstd",
    )

    prof_schema = pa.schema(
        [
            ("profile_id", pa.int32()),
            ("screen_id", pa.int16()),
            ("perturbed_gene_id", pa.string()),
            ("symbol", pa.string()),
            ("n_cells_pert", pa.int32()),
            ("n_cells_ctrl", pa.int32()),
            ("n_cells_pert_de", pa.int32()),
            ("n_cells_ctrl_de", pa.int32()),
            ("kd_depth", pa.float32()),
            ("n_sig", pa.int32()),
            ("row_mask_override", pa.string()),
        ]
    )
    pq.write_table(
        pa.Table.from_pylist(profiles_rows, schema=prof_schema),
        out_dir / "perturbation_profiles.parquet",
        compression="zstd",
    )

    audit.add_batch(
        batch_id="perturbation_screens_and_profiles",
        stage="perturbation",
        source_name="Perturb-seq_79_screens",
        source_license=license_id,
        source_total=total_profiles_all,
        loaded_count=len(profiles_rows),
        quarantined_count=quarantined_orion_profiles,
        meta={
            "screens_loaded": screens_loaded,
            "a6_observations": total_obs_rows,
            "exact_float64_pvals_matched": total_exact_pval_matched,
            "bench_dense_observations": total_dense_rows,
        },
    )
    log(
        f"  Wrote Perturb-seq tables: screens={screens_loaded}, profiles={len(profiles_rows):,}, "
        f"A6_obs={total_obs_rows:,} (exact_pvals={total_exact_pval_matched:,}), bench_dense={total_dense_rows:,}"
    )

    # 5b. LINCS L1000 tables (lincs_compounds, lincs_lm_genes, lincs_signatures)
    lincs_counts: dict[str, int] = {"lincs_compounds": 0, "lincs_lm_genes": 0, "lincs_signatures": 0}
    if lincs_dir.is_dir():
        lm_df = pd.read_parquet(lincs_dir / "lm_genes.parquet").reset_index(drop=True)
        lm_out = pd.DataFrame(
            {
                "lm_idx": np.arange(len(lm_df), dtype=np.int16),
                "gene_id": lm_df["gene_id"].astype(str),
                "symbol": lm_df["symbol"].astype(str),
            }
        )
        pq.write_table(
            pa.Table.from_pandas(
                lm_out,
                schema=pa.schema([("lm_idx", pa.int16()), ("gene_id", pa.string()), ("symbol", pa.string())]),
                preserve_index=False,
            ),
            out_dir / "lincs_lm_genes.parquet",
            compression="zstd",
        )
        lincs_counts["lincs_lm_genes"] = len(lm_out)

        # Deduplicate compounds on PK pert_id (aggregating multi-target/moa/alias rows)
        cmp_raw = pd.read_parquet(lincs_dir / "compounds.parquet")
        cmp_total = len(cmp_raw)

        def agg_pipe(s: pd.Series) -> str | None:
            vals = sorted({str(v).strip() for v in s.dropna() if str(v).strip() and str(v).strip() != "nan"})
            return "|".join(vals) if vals else None

        def agg_aliases(s: pd.Series) -> list[str]:
            out: set[str] = set()
            for v in s.dropna():
                for tok in str(v).split("|"):
                    t = tok.strip()
                    if t and t != "nan":
                        out.add(t)
            return sorted(out)

        cmp_grp = (
            cmp_raw.groupby("pert_id", sort=True, as_index=False)
            .agg(
                cmap_name=("cmap_name", "first"),
                inchi_key=("inchi_key", "first"),
                ik14=("ik14", "first"),
                canonical_smiles=("canonical_smiles", "first"),
                moa=("moa", agg_pipe),
                target=("target", agg_pipe),
                aliases=("compound_aliases", agg_aliases),
            )
        )
        cmp_grp["source_license"] = "Academic-NC"
        cmp_schema = pa.schema(
            [
                ("pert_id", pa.string()),
                ("cmap_name", pa.string()),
                ("inchi_key", pa.string()),
                ("ik14", pa.string()),
                ("canonical_smiles", pa.string()),
                ("moa", pa.string()),
                ("target", pa.string()),
                ("aliases", pa.list_(pa.string())),
                ("source_license", pa.string()),
            ]
        )
        pq.write_table(
            pa.Table.from_pandas(cmp_grp, schema=cmp_schema, preserve_index=False),
            out_dir / "lincs_compounds.parquet",
            compression="zstd",
        )
        lincs_counts["lincs_compounds"] = len(cmp_grp)
        audit.add_batch(
            batch_id="perturbation_lincs_compounds",
            stage="perturbation",
            source_name="LINCS_2020_compoundinfo",
            source_license="Academic-NC" if license_id == "cc-by-nc-sa-4.0" else "metadata_only",
            source_total=cmp_total,
            loaded_count=len(cmp_grp),
            quarantined_count=cmp_total - len(cmp_grp),
            meta={"merged_multi_target_rows": cmp_total - len(cmp_grp)},
        )
        if cmp_total - len(cmp_grp) > 0:
            audit.add_quarantine(
                batch_id="perturbation_lincs_compounds",
                source_id="*",
                source_relation="LINCS_MULTI_TARGET_MERGE",
                target_id="lincs_compounds",
                assertion_kind="compound_row",
                reason="Duplicate pert_id target rows merged into canonical pert_id primary key",
                routing="merged_into_canonical",
                raw_payload={"count": cmp_total - len(cmp_grp)},
            )

        # Quantize 720,216 x 978 float16 z-scores -> int16 round(z * 1000) (clamped to [-32767, 32767])
        sigs_df = pd.read_parquet(lincs_dir / "sigs.parquet").sort_values("row").reset_index(drop=True)
        sigs_total = len(sigs_df)
        if license_id == "cc-by-nc-sa-4.0":
            lm_z = np.load(lincs_dir / "lm_z.npy", mmap_mode="r")
            assert lm_z.shape == (sigs_total, 978), f"Unexpected lm_z shape: {lm_z.shape}"
            sig_schema = pa.schema(
                [
                    ("sig_id_int", pa.int32()),
                    ("sig_id", pa.string()),
                    ("pert_id", pa.string()),
                    ("cell_iname", pa.string()),
                    ("dose_um", pa.float32()),
                    ("dose_unit", pa.string()),
                    ("time_h", pa.float32()),
                    ("qc_pass", pa.bool_()),
                    ("tas", pa.float32()),
                    ("n_lm_z2", pa.int16()),
                    ("lm_z_i16", pa.list_(pa.int16(), 978)),
                    ("source_license", pa.string()),
                ]
            )
            sig_writer = pq.ParquetWriter(out_dir / "lincs_signatures.parquet", sig_schema, compression="zstd")
            B = 20000
            for k in range(0, sigs_total, B):
                sub = sigs_df.iloc[k : k + B]
                z_blk = np.asarray(lm_z[k : k + B], dtype=np.float32)
                z_blk = np.nan_to_num(z_blk, nan=0.0, posinf=32.767, neginf=-32.767)
                z_i16 = np.clip(np.rint(z_blk * 1000.0), -32767, 32767).astype(np.int16)
                flat_arr = pa.array(z_i16.reshape(-1), type=pa.int16())
                list_arr = pa.FixedSizeListArray.from_arrays(flat_arr, 978)

                dose_arr = sub["pert_dose"].to_numpy(dtype=np.float32)
                time_arr = sub["pert_time"].to_numpy(dtype=np.float32)
                tas_arr = sub["tas"].to_numpy(dtype=np.float32)
                tbl = pa.table(
                    {
                        "sig_id_int": pa.array(np.arange(k + 1, k + len(sub) + 1, dtype=np.int32), type=pa.int32()),
                        "sig_id": pa.array(sub["sig_id"].astype(str), type=pa.string()),
                        "pert_id": pa.array(sub["pert_id"].astype(str), type=pa.string()),
                        "cell_iname": pa.array(sub["cell_iname"].astype(str), type=pa.string()),
                        "dose_um": pa.array(dose_arr, type=pa.float32(), mask=np.isnan(dose_arr)),
                        "dose_unit": pa.array(sub["pert_dose_unit"].where(sub["pert_dose_unit"].notna(), None), type=pa.string()),
                        "time_h": pa.array(time_arr, type=pa.float32(), mask=np.isnan(time_arr)),
                        "qc_pass": pa.array(sub["qc_pass"].astype(str) == "1", type=pa.bool_()),
                        "tas": pa.array(tas_arr, type=pa.float32(), mask=np.isnan(tas_arr)),
                        "n_lm_z2": pa.array(sub["n_lm_z2"].astype(np.int16), type=pa.int16()),
                        "lm_z_i16": list_arr,
                        "source_license": pa.array(["Academic-NC"] * len(sub), type=pa.string()),
                    },
                    schema=sig_schema,
                )
                sig_writer.write_table(tbl)
            sig_writer.close()
            lincs_counts["lincs_signatures"] = sigs_total
            audit.add_batch(
                batch_id="perturbation_lincs_signatures",
                stage="perturbation",
                source_name="LINCS_2020_trt_cp_level5_978_landmarks",
                source_license="Academic-NC",
                source_total=sigs_total,
                loaded_count=sigs_total,
                quarantined_count=0,
                meta={"quantization": "round(z * 1000) int16[978]"},
            )
            log(f"  Wrote lincs_signatures.parquet: {sigs_total:,} signatures (int16[978])")
        else:
            audit.add_batch(
                batch_id="perturbation_lincs_signatures",
                stage="perturbation",
                source_name="LINCS_2020_trt_cp_level5_978_landmarks",
                source_license="Academic-NC",
                source_total=sigs_total,
                loaded_count=0,
                quarantined_count=sigs_total,
                meta={"note": "Excluded under commercial CC-BY-SA-4.0 build"},
            )

    log(f"Stage [perturbation] finished in {time.time() - t0:.1f}s.")
    return {
        "perturbation_axis": G,
        "perturbation_screens": screens_loaded,
        "perturbation_profiles": len(profiles_rows),
        "perturbation_observations": total_obs_rows,
        "perturbation_bench_dense": total_dense_rows,
        "exact_pvals_matched": total_exact_pval_matched,
        **lincs_counts,
    }


# ---------------------------------------------------------------------------
# 10. Independent Verification & MANIFEST.json
# ---------------------------------------------------------------------------


def verify_release(out_dir: Path, scope: str, license_id: str) -> dict[str, Any]:
    log("Stage [verify]: running independent zero-restricted-source, closure, and integrity audit...")
    con = duckdb.connect(":memory:")
    con.execute("SET threads = 4")

    checks: dict[str, Any] = {}

    # 1. Batch closure check
    bad_batches, total_batches = con.execute(
        f"""
        SELECT COUNT(*) FILTER (WHERE loaded_count + quarantined_count <> source_total),
               COUNT(*)
        FROM read_parquet({sql_str(str(out_dir / 'ingestion_batches.parquet'))})
        """
    ).fetchone()
    checks["batch_closure_passed"] = (bad_batches == 0 and total_batches > 0)
    checks["total_audited_batches"] = int(total_batches)
    checks["bad_closure_batches"] = int(bad_batches)

    # 2. Zero restricted sources & zero nested props leaks in nodes/
    nodes_glob = str(out_dir / "nodes" / "*.parquet")
    nested_leak_re = (
        r"(?i)(/mnt/|/home/|/Users/|dorothea_nonacademic|infores:drugbank|"
        r"xrefdrugbank|elm_evidence|elm:elmi|infores:genecards|infores:alzdata|"
        r"infores:alzgps|niagads|infores:primekg|infores:alzkb|hetionet|tflink_1_0)"
    )
    bad_nodes = con.execute(
        f"""
        SELECT COUNT(*) FROM read_parquet({sql_str(nodes_glob)})
        WHERE id LIKE 'DrugBank:%' OR id LIKE 'HMDB:%' OR id LIKE 'ATC:%'
           OR id LIKE 'miRTarBase:%' OR id LIKE 'KGProt:SLIM_%'
           OR lower(coalesce(provided_by, '')) IN {sql_in(HARD_EXCLUDED_NODE_PROVIDERS)}
           OR source_license IS NULL
        """
    ).fetchone()[0]
    bad_node_props = con.execute(
        f"""
        SELECT COUNT(*) FROM read_parquet({sql_str(nodes_glob)})
        WHERE regexp_matches(coalesce(props, ''), {sql_str(nested_leak_re)})
        """
    ).fetchone()[0]
    checks["restricted_or_unlicensed_nodes"] = int(bad_nodes)
    checks["nested_props_leak_nodes"] = int(bad_node_props)

    # 3. Zero restricted sources, zero dangling edges & zero nested props leaks in edges/
    edges_glob = str(out_dir / "edges" / "*.parquet")
    bad_edges = con.execute(
        f"""
        SELECT COUNT(*) FROM read_parquet({sql_str(edges_glob)})
        WHERE lower(coalesce(primary_knowledge_source, '')) IN {sql_in(HARD_EXCLUDED_EDGE_PKS)}
           OR lower(coalesce(provided_by, '')) IN {sql_in(HARD_EXCLUDED_EDGE_PROVIDERS)}
           OR (lower(coalesce(primary_knowledge_source, '')) = 'infores:complexportal'
               AND lower(coalesce(knowledge_level, '')) = 'prediction')
           OR source_id LIKE 'DrugBank:%' OR target_id LIKE 'DrugBank:%'
           OR source_id LIKE 'HMDB:%' OR target_id LIKE 'HMDB:%'
           OR source_id LIKE 'ATC:%' OR target_id LIKE 'ATC:%'
           OR source_id LIKE 'KGProt:SLIM_%' OR target_id LIKE 'KGProt:SLIM_%'
           OR source_license IS NULL
        """
    ).fetchone()[0]
    bad_edge_props = con.execute(
        f"""
        SELECT COUNT(*) FROM read_parquet({sql_str(edges_glob)})
        WHERE regexp_matches(coalesce(props, ''), {sql_str(nested_leak_re)})
        """
    ).fetchone()[0]
    dangling_edges = con.execute(
        f"""
        SELECT COUNT(*) FROM read_parquet({sql_str(edges_glob)}) e
        LEFT JOIN read_parquet({sql_str(nodes_glob)}) ns ON ns.id = e.source_id
        LEFT JOIN read_parquet({sql_str(nodes_glob)}) nt ON nt.id = e.target_id
        WHERE ns.id IS NULL OR nt.id IS NULL
        """
    ).fetchone()[0]
    checks["restricted_or_unlicensed_edges"] = int(bad_edges)
    checks["nested_props_leak_edges"] = int(bad_edge_props)
    checks["dangling_edges"] = int(dangling_edges)

    # 4. Zero ELM / non-allowlisted / NULL source in protein_features and LINCS license completeness
    bad_pf = con.execute(
        f"""
        SELECT COUNT(*) FROM read_parquet({sql_str(str(out_dir / 'protein_features.parquet'))})
        WHERE source IS NULL
           OR source NOT IN ('UniProt', 'BioLiP2', 'MEROPS', 'DisProt', 'M-CSA', 'MobiDB-lite')
           OR source_license IS NULL
        """
    ).fetchone()[0]
    checks["restricted_or_null_protein_features"] = int(bad_pf)

    bad_lincs_lic = 0
    for lfn in ("lincs_compounds.parquet", "lincs_signatures.parquet"):
        lp = out_dir / lfn
        if lp.is_file():
            bad_lincs_lic += int(
                con.execute(
                    f"SELECT COUNT(*) FROM read_parquet({sql_str(str(lp))}) WHERE source_license IS NULL OR source_license = ''"
                ).fetchone()[0]
            )
    checks["unlicensed_lincs_rows"] = bad_lincs_lic

    # 5. Rescued UniProt edges & Live GOA check
    rescued_edges = con.execute(
        f"""
        SELECT COUNT(*) FROM read_parquet({sql_str(edges_glob)})
        WHERE provided_by IN {sql_in(RESCUED_UNIPROT_PROVIDERS)}
          AND primary_knowledge_source = 'infores:uniprot'
          AND source_license = 'CC-BY-4.0'
        """
    ).fetchone()[0]
    goa_edges = con.execute(
        f"""
        SELECT COUNT(*) FROM read_parquet({sql_str(edges_glob)})
        WHERE primary_knowledge_source = 'infores:goa'
        """
    ).fetchone()[0]
    checks["rescued_uniprot_edges"] = int(rescued_edges)
    checks["live_goa_edges"] = int(goa_edges)

    # 6. Protein taxon backfill check
    null_prot_taxon = con.execute(
        f"""
        SELECT COUNT(*) FROM read_parquet({sql_str(str(out_dir / 'nodes' / 'nodes_protein.parquet'))})
        WHERE in_taxon_v IS NULL AND json_extract_string(props, '$.in_taxon') IS NOT NULL
        """
    ).fetchone()[0]
    checks["unbackfilled_protein_taxon"] = int(null_prot_taxon)

    # 7. Exon PSI check & Jurkat correlation check
    bad_psi = con.execute(
        f"""
        SELECT COUNT(*) FROM read_parquet({sql_str(str(out_dir / 'exon_psi.parquet'))})
        WHERE psi < 0.0 OR psi > 1.0 OR is_measured_low <> (psi < 0.1)
        """
    ).fetchone()[0]
    checks["invalid_exon_psi_rows"] = int(bad_psi)

    jurkat_top2 = con.execute(
        f"""
        SELECT ctx_b, round(similarity, 4)
        FROM read_parquet({sql_str(str(out_dir / 'context_similarity.parquet'))})
        WHERE metric = 'exon_psi_pearson' AND ctx_a = 'CellLine:Jurkat' AND ctx_b <> 'CellLine:Jurkat'
        ORDER BY similarity DESC LIMIT 2
        """
    ).fetchall()
    checks["jurkat_top2_neighbors"] = jurkat_top2
    checks["jurkat_blood_top2_passed"] = (
        len(jurkat_top2) == 2
        and jurkat_top2[0][0] == "CellLine:K562"
        and jurkat_top2[1][0] == "CellLine:GM12878"
    )

    # 8. Collect exact table row counts and file sizes
    tables_inventory: dict[str, dict[str, Any]] = {}
    total_bytes = 0

    for entry in sorted(out_dir.iterdir()):
        if entry.name == "MANIFEST.json":
            continue
        if entry.is_file() and entry.suffix == ".parquet":
            sz = entry.stat().st_size
            total_bytes += sz
            cnt = con.execute(f"SELECT COUNT(*) FROM read_parquet({sql_str(str(entry))})").fetchone()[0]
            tables_inventory[entry.stem] = {
                "path": entry.name,
                "rows": int(cnt),
                "bytes": int(sz),
                "size_mb": round(sz / (1024 ** 2), 2),
            }
        elif entry.is_dir():
            pqs = sorted(entry.glob("*.parquet"))
            if not pqs:
                continue
            sz = sum(p.stat().st_size for p in pqs)
            total_bytes += sz
            cnt = con.execute(f"SELECT COUNT(*) FROM read_parquet({sql_str(str(entry / '*.parquet'))})").fetchone()[0]
            tables_inventory[entry.name] = {
                "path": f"{entry.name}/*.parquet",
                "n_files": len(pqs),
                "rows": int(cnt),
                "bytes": int(sz),
                "size_mb": round(sz / (1024 ** 2), 2),
            }

    all_passed = (
        checks["batch_closure_passed"]
        and checks["restricted_or_unlicensed_nodes"] == 0
        and checks["nested_props_leak_nodes"] == 0
        and checks["restricted_or_unlicensed_edges"] == 0
        and checks["nested_props_leak_edges"] == 0
        and checks["dangling_edges"] == 0
        and checks["restricted_or_null_protein_features"] == 0
        and checks["unlicensed_lincs_rows"] == 0
        and checks["unbackfilled_protein_taxon"] == 0
        and checks["invalid_exon_psi_rows"] == 0
        and checks["jurkat_blood_top2_passed"]
    )
    checks["all_checks_passed"] = bool(all_passed)

    manifest = {
        "release": f"3M-BioKN-v1.0-{scope}-{license_id}",
        "scope": scope,
        "license": license_id,
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_bytes": int(total_bytes),
        "total_gb": round(total_bytes / (1024 ** 3), 3),
        "verification": checks,
        "tables": tables_inventory,
    }
    (out_dir / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    con.close()

    log(f"Verification complete: all_checks_passed={all_passed}, total_size={manifest['total_gb']} GiB")
    if not all_passed:
        raise RuntimeError(f"Release verification FAILED: {json.dumps(checks, indent=2)}")
    return manifest


# ---------------------------------------------------------------------------
# 11. CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the 3M-BioKN public release Parquet dataset (A3 / A2 scope)."
    )
    parser.add_argument("--snapshot-dir", type=Path, required=True, help="KGX frozen snapshot directory (nodes/, edges/).")
    parser.add_argument("--mst-dir", type=Path, required=True, help="MST frozen directory (residues/, transcripts/).")
    parser.add_argument("--perturb-dir", type=Path, required=True, help="Frozen Perturb-seq screens directory.")
    parser.add_argument("--lincs-dir", type=Path, required=True, help="Frozen LINCS L1000 directory.")
    parser.add_argument("--exons-dir", type=Path, required=True, help="Frozen S3 exons directory (containing exons.sqlite).")
    parser.add_argument("--btrack-psi", type=Path, required=True, help="Full ENCODE measured exon PSI TSV(.gz) file.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for canonical Parquet release.")
    parser.add_argument("--scope", choices=["a3", "a2"], default="a3", help="Subgraph scope (default: a3).")
    parser.add_argument(
        "--license",
        choices=["cc-by-nc-sa-4.0", "cc-by-sa-4.0"],
        default="cc-by-nc-sa-4.0",
        help="Target release license (default: cc-by-nc-sa-4.0).",
    )
    parser.add_argument("--hgnc-file", type=Path, default=None, help="Optional HGNC complete set TSV for ranked gene aliases.")
    parser.add_argument("--benchmarks-dir", type=Path, default=None, help="Optional benchmarks directory for seed & bench_dense discovery.")
    parser.add_argument(
        "--live-pg-dsn",
        type=str,
        default=os.environ.get("BIOKN_SOURCE_PG_DSN", ""),
        help="Optional read-only PostgreSQL DSN for live GOA, STRING v12, RNA 2D, perturb_baseline, and exact pval.",
    )
    parser.add_argument("--skip-string-v12", action="store_true", help="Skip pulling live STRING v12 edges.")
    parser.add_argument("--skip-bench-dense", action="store_true", help="Skip building perturbation_bench_dense.parquet.")
    parser.add_argument("--resume-edges", action="store_true", help="Reuse existing streamed snapshot edges/*.parquet in out-dir.")
    parser.add_argument("--threads", type=int, default=8, help="DuckDB worker threads (default: 8).")
    parser.add_argument("--memory-limit", type=str, default="24GB", help="DuckDB memory limit (default: 24GB).")
    parser.add_argument(
        "--stages",
        type=str,
        default="all",
        help="Comma-separated stages to run: meta,backbone,modality,scale,perturbation,verify (default: all).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stages = (
        {"meta", "backbone", "modality", "scale", "perturbation", "verify"}
        if args.stages == "all"
        else {s.strip().lower() for s in args.stages.split(",") if s.strip()}
    )

    t_start = time.time()
    audit = AuditLedger(args.out_dir)
    bench_entities = collect_benchmark_entities(args.benchmarks_dir)
    tmp_smiles_path: Path | None = None
    bb_tmp_dir: Path | None = None

    if "meta" in stages:
        build_meta_tables(args.out_dir, args.scope, args.license)

    if "backbone" in stages:
        bb_res = build_backbone(
            snapshot_dir=args.snapshot_dir,
            mst_dir=args.mst_dir,
            lincs_dir=args.lincs_dir,
            hgnc_file=args.hgnc_file,
            bench_entities=bench_entities,
            out_dir=args.out_dir,
            scope=args.scope,
            license_id=args.license,
            live_pg_dsn=args.live_pg_dsn,
            include_string_v12=not args.skip_string_v12,
            threads=args.threads,
            memory_limit=args.memory_limit,
            audit=audit,
            resume_edges=args.resume_edges,
        )
        if bb_res.get("tmp_smiles_path"):
            tmp_smiles_path = Path(bb_res["tmp_smiles_path"])
        if bb_res.get("tmp_dir"):
            bb_tmp_dir = Path(bb_res["tmp_dir"])

    if "modality" in stages:
        build_modality_tables(
            mst_dir=args.mst_dir,
            out_dir=args.out_dir,
            license_id=args.license,
            live_pg_dsn=args.live_pg_dsn,
            smiles_parquet=tmp_smiles_path,
            audit=audit,
        )
    if bb_tmp_dir is not None:
        shutil.rmtree(bb_tmp_dir, ignore_errors=True)

    if "scale" in stages:
        build_scale_tables(
            mst_dir=args.mst_dir,
            exons_dir=args.exons_dir,
            btrack_psi=args.btrack_psi,
            out_dir=args.out_dir,
            threads=args.threads,
            audit=audit,
        )

    if "perturbation" in stages:
        build_perturbation_tables(
            perturb_dir=args.perturb_dir,
            lincs_dir=args.lincs_dir,
            bench_entities=bench_entities,
            out_dir=args.out_dir,
            license_id=args.license,
            live_pg_dsn=args.live_pg_dsn,
            build_bench_dense=not args.skip_bench_dense,
            audit=audit,
        )

    if audit.batches:
        audit.write()

    if "verify" in stages:
        manifest = verify_release(args.out_dir, args.scope, args.license)
        log(f"Finished entire 3M-BioKN {args.scope.upper()} build in {time.time() - t_start:.1f}s.")
        log(f"Total dataset size: {manifest['total_gb']} GiB across {len(manifest['tables'])} tables.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
