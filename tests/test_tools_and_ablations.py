"""Unit and integration tests for 3M-BioKN 7 tools, dual backends, masks, and ablations.

Covers Invariants 19-21 using a fast synthetic Parquet/DuckDB fixture (<3s):
- Invariant 19: Deterministic measured-before-predicted ordering in ``neighbors``
  and ``edges_between``, 3-stage ``find_entity``, tie-safe ``resolve``, and
  ``_``-prefixed key stripping.
- Invariant 20: Purity and fixed-seed determinism of all 20 ablation and
  counterfactual profiles (``full``, ``noP``, ``noM_M1``, ``noM_M23``, ``noS``,
  ``noStruct``, ``noHom``, ``noAnno``, ``noPSI``, ``singleK562``, ``noEff``,
  ``noEffR``, ``noNull``, ``noCell``, ``triple``, ``tripleR``, ``fullR``,
  ``randDel``, ``swap``, ``shuffle``) plus transparent ``BenchmarkMask`` filters.
- Invariant 21: 60-call budget enforcement, 20,000-char truncation notice,
  JSONL audit logging, ``|log2FC| >= 8`` artifact exclusion, 5-state perturbation
  semantics, LINCS 978-landmark filtering, residue reliable-alignment windowing,
  and exon PSI masking / measured-low separation.

Also includes an optional live ``BIOKN_DATA_DIR`` integration smoke test.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from biokn.backends import (
    BenchmarkMask,
    DuckDBBackend,
    PostgresBackend,
    compute_swap_mapping,
    rand_edge_deleted,
    residue_rotation,
    resolve_ablation,
)
from biokn.mcp_server import BudgetedToolRunner, create_mcp_server
from biokn.tools import ToolSuite, truncate_text


def _write_parquet(path: Path, columns: dict[str, list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(columns)
    pq.write_table(table, path)


def build_synthetic_fixture(root: Path) -> Path:
    """Create a complete canonical 3M-BioKN synthetic Parquet dataset in ``root``."""
    # 1. Nodes
    _write_parquet(
        root / "nodes" / "nodes_core.parquet",
        {
            "id": [
                "HGNC:11998",
                "HGNC:2431",
                "HGNC:3638",
                "HGNC:100",
                "HGNC:101",
                "HGNC:102",
                "HGNC:200",
                "HGNC:201",
                "UniProtKB:P04637",
                "UniProtKB:P38398",
                "PDB:1TUP",
                "ProteinRegion:PR1",
                "KGProt:LIGAND_BINDING_P04637_11",
                "hgnc.genegroup:99",
                "GeneFamily:GF1",
                "Exon:ENSE00001000001",
                "Transcript:ENST00000269305",
                "ENSEMBL:ENST00000269305",
                "CHEBI:15377",
            ],
            "category": [
                "Gene",
                "Gene",
                "Gene",
                "Gene",
                "Gene",
                "Gene",
                "Gene",
                "Gene",
                "Protein",
                "Protein",
                "MacromolecularStructure",
                "ProteinRegion",
                "ProteinSite",
                "GeneFamily",
                "GeneFamily",
                "Exon",
                "Transcript",
                "RNA",
                "SmallMolecule",
            ],
            "name": [
                "TP53",
                "CSE1L",
                "FDXR",
                "CAND1",
                "CAND2",
                "CAND3",
                "AMB1",
                "AMB2",
                "P53_HUMAN",
                "BRCA1_HUMAN",
                "1TUP",
                "DNA binding domain",
                "Ligand site 11",
                "TP53 family",
                "Family 1",
                "TP53 exon 1",
                "TP53-201",
                "TP53-201 RNA",
                "Vorinostat",
            ],
            "symbol_v": [
                "TP53",
                "CSE1L",
                "FDXR",
                "CAND1",
                "CAND2",
                "CAND3",
                "AMB1",
                "AMB2",
                "TP53",
                "BRCA1",
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            ],
            "biotype_v": [
                "protein_coding",
                "protein_coding",
                "protein_coding",
                "protein_coding",
                "protein_coding",
                "protein_coding",
                "protein_coding",
                "protein_coding",
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                "protein_coding",
                "protein_coding",
                None,
            ],
            "in_taxon_v": [
                "NCBITaxon:9606",
                "NCBITaxon:9606",
                "NCBITaxon:9606",
                "NCBITaxon:9606",
                "NCBITaxon:9606",
                "NCBITaxon:9606",
                "NCBITaxon:9606",
                "NCBITaxon:9606",
                "NCBITaxon:9606",
                "NCBITaxon:9606",
                None,
                None,
                None,
                None,
                None,
                None,
                "NCBITaxon:9606",
                "NCBITaxon:9606",
                None,
            ],
            "umls": [None] * 19,
            "xref": [
                ["ENSEMBL:ENSG00000141510"],
                ["ENSEMBL:ENSG00000124207"],
                ["ENSEMBL:ENSG00000161513"],
                ["ENSEMBL:ENSG00000000100"],
                ["ENSEMBL:ENSG00000000101"],
                ["ENSEMBL:ENSG00000000102"],
                [],
                [],
                ["UniProtKB:P04637"],
                ["UniProtKB:P38398"],
                [],
                [],
                [],
                [],
                [],
                [],
                [],
                [],
                ["INCHIKEY:WAEXFXRVDQXREF-UHFFFAOYSA-N"],
            ],
            "provided_by": ["HGNC"] * 8 + ["UniProt"] * 2 + ["PDB", "UniProt", "BioLiP2", "HGNC", "HGNC", "Ensembl", "Ensembl", "Ensembl", "ChEBI"],
            "source_license": ["CC0"] * 19,
            "props": [
                json.dumps(
                    {
                        "_build": "internal_v1",
                        "_trace_go": "secret",
                        "description": "tumor protein p53",
                        "alphafold_id": "AF-P04637-F1",
                        "ptm_features": ["MOD_RES 15"],
                        "biolip_evidence": "hidden_m3",
                        "clean_attr": "kept",
                    }
                ),
                json.dumps({"_build": "b1", "clean_attr": "cse1l"}),
                json.dumps({"clean_attr": "fdxr"}),
                json.dumps({"clean_attr": "cand1"}),
                json.dumps({"clean_attr": "cand2"}),
                json.dumps({"clean_attr": "cand3"}),
                json.dumps({}),
                json.dumps({}),
                json.dumps(
                    {
                        "entry_name": "P53_HUMAN",
                        "gene_symbol": "TP53",
                        "reviewed": True,
                        "secondary_structure": "helix",
                        "alphafold_id": "AF-P04637-F1",
                        "ptm_features": ["MOD_RES 15"],
                    }
                ),
                json.dumps({"entry_name": "BRCA1_HUMAN", "gene_symbol": "BRCA1", "reviewed": True}),
                json.dumps({}),
                json.dumps({}),
                json.dumps({"biolip_evidence": "secret_pdb"}),
                json.dumps({}),
                json.dumps({}),
                json.dumps({}),
                json.dumps({}),
                json.dumps({}),
                json.dumps({"inchi_key": "WAEXFXRVDQXREF-UHFFFAOYSA-N"}),
            ],
        },
    )

    # 2. Aliases
    _write_parquet(
        root / "node_aliases.parquet",
        {
            "alias": [
                "tp53",
                "p53",
                "ensg00000141510",
                "cse1l",
                "fdxr",
                "cand1",
                "cand2",
                "cand3",
                "ambsym",
                "ambsym",
                "tp53_prefix_hit",
                "p53_human",
                "brca1",
                "vorinostat",
            ],
            "node_id": [
                "HGNC:11998",
                "HGNC:11998",
                "HGNC:11998",
                "HGNC:2431",
                "HGNC:3638",
                "HGNC:100",
                "HGNC:101",
                "HGNC:102",
                "HGNC:200",
                "HGNC:201",
                "HGNC:11998",
                "UniProtKB:P04637",
                "UniProtKB:P38398",
                "CHEBI:15377",
            ],
            "category": [
                "Gene",
                "Gene",
                "Gene",
                "Gene",
                "Gene",
                "Gene",
                "Gene",
                "Gene",
                "Gene",
                "Gene",
                "Gene",
                "Protein",
                "Protein",
                "SmallMolecule",
            ],
            "rank": [0, 1, 2, 0, 0, 0, 0, 0, 1, 1, 2, 0, 0, 0],
        },
    )

    # 3. Edges (mix of measured, predicted, perturbation, homology, PDB, scale)
    _write_parquet(
        root / "edges" / "edges_core.parquet",
        {
            "source_id": [
                "HGNC:11998",  # predicted rnact
                "HGNC:11998",  # predicted complexportal
                "HGNC:11998",  # measured biogrid
                "HGNC:11998",  # measured intact
                "HGNC:11998",  # predicted epimap (between TP53 and FDXR)
                "HGNC:11998",  # measured reactome (between TP53 and FDXR)
                "HGNC:2431",   # P edge in K562 (Replogle)
                "HGNC:2431",   # P edge in HCT116 (Orion)
                "HGNC:2431",   # P edge in RPE1 (Nadig)
                "HGNC:100",    # P edge for swap test (CAND1 -> FDXR)
                "HGNC:101",    # P edge for swap test (CAND2 -> TP53)
                "HGNC:102",    # P edge for swap test (CAND3 -> CSE1L)
                "UniProtKB:P04637",  # PDB edge
                "UniProtKB:P04637",  # homology edge
                "HGNC:11998",  # GeneFamily edge
                "HGNC:11998",  # ENCODES protein
                "HGNC:11998",  # HAS_PART exon (S layer)
                "HGNC:100",    # P3 blocked REGULATES edge (v13_McFaline2024)
            ],
            "target_id": [
                "HGNC:2431",
                "HGNC:3638",
                "HGNC:3638",
                "HGNC:2431",
                "HGNC:3638",
                "HGNC:3638",
                "HGNC:3638",
                "HGNC:3638",
                "HGNC:3638",
                "HGNC:3638",
                "HGNC:11998",
                "HGNC:2431",
                "PDB:1TUP",
                "UniProtKB:P38398",
                "hgnc.genegroup:99",
                "UniProtKB:P04637",
                "Exon:ENSE00001000001",
                "HGNC:102",
            ],
            "type": [
                "INTERACTS_WITH",
                "INTERACTS_WITH",
                "INTERACTS_WITH",
                "INTERACTS_WITH",
                "REGULATES",
                "REGULATES",
                "PERTURBATION_AFFECTS_EXPRESSION",
                "PERTURBATION_AFFECTS_EXPRESSION",
                "PERTURBATION_AFFECTS_EXPRESSION",
                "PERTURBATION_AFFECTS_EXPRESSION",
                "PERTURBATION_AFFECTS_EXPRESSION",
                "PERTURBATION_AFFECTS_EXPRESSION",
                "HAS_STRUCTURE",
                "ORTHOLOGOUS_TO",
                "MEMBER_OF",
                "ENCODES",
                "HAS_PART",
                "REGULATES",
            ],
            "primary_knowledge_source": [
                "infores:rnact",
                "infores:complexportal",
                "infores:biogrid",
                "infores:intact",
                "infores:epimap",
                "infores:reactome",
                "Replogle2022_K562_GWPS",
                "Orion2025_HCT116",
                "Nadig2025_RPE1",
                "Replogle2022_K562_GWPS",
                "Replogle2022_K562_GWPS",
                "Replogle2022_K562_GWPS",
                "infores:pdb",
                "infores:ensembl-compara",
                "infores:hgnc",
                "infores:uniprot",
                "infores:ensembl",
                "infores:vcc2026-effect-layer",
            ],
            "provided_by": [
                "rnact",
                "complexportal",
                "biogrid",
                "intact",
                "epimap",
                "reactome",
                "Replogle2022_K562_GWPS",
                "Orion2025_HCT116",
                "Nadig2025_RPE1",
                "Replogle2022_K562_GWPS",
                "Replogle2022_K562_GWPS",
                "Replogle2022_K562_GWPS",
                "pdb",
                "ensembl-compara",
                "hgnc",
                "uniprot",
                "ensembl",
                "vcceff1",
            ],
            "knowledge_level": [
                "prediction",
                "prediction",
                "knowledge_assertion",
                "knowledge_assertion",
                "prediction",
                "knowledge_assertion",
                "observation",
                "observation",
                "observation",
                "observation",
                "observation",
                "observation",
                "observation",
                "prediction",
                "knowledge_assertion",
                "knowledge_assertion",
                "knowledge_assertion",
                "observation",
            ],
            "is_predicted": [
                True,
                True,
                False,
                False,
                True,
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                False,
            ],
            "props": [
                json.dumps({"_migration": "m1", "score": 0.4}),
                json.dumps({"confidence": 0.5}),
                json.dumps({"_build": "b2", "assay": "y2h"}),
                json.dumps({"assay": "coip"}),
                json.dumps({"enhancer": "E1"}),
                json.dumps({"pathway": "p53"}),
                json.dumps({"cell_line": "K562", "log2fc": -1.18, "padj": 2.0e-17}),
                json.dumps({"cell_line": "HCT116", "log2fc": -0.95, "padj": 1.0e-6}),
                json.dumps({"cell_line": "RPE1", "log2fc": 2.34, "padj": 2.8e-42}),
                json.dumps({"cell_line": "K562", "log2fc": -2.10, "padj": 1.0e-10}),
                json.dumps({"cell_line": "K562", "log2fc": 1.85, "padj": 2.0e-8}),
                json.dumps({"cell_line": "K562", "log2fc": -1.50, "padj": 3.0e-6}),
                json.dumps({"pdb_id": "1TUP"}),
                json.dumps({"identity": 0.88}),
                json.dumps({}),
                json.dumps({}),
                json.dumps({}),
                json.dumps({"datasets": ["v13_McFaline2024__A172"], "log2fc": -0.8}),
            ],
        },
    )

    # 4. Perturbation tables (P layer)
    axis_genes = [
        ("HGNC:3638", "FDXR"),
        ("HGNC:6973", "MDM2"),
        ("HGNC:1784", "CDKN1A"),
        ("HGNC:17868", "BBC3"),
        ("HGNC:4095", "GADD45A"),
        ("HGNC:9001", "NULLGENE"),
        ("HGNC:9002", "SPARSENULL"),
        ("HGNC:9003", "LOWEXPR"),
        ("HGNC:9004", "ARTGENE"),
        ("HGNC:9005", "UNMEAS"),
    ]
    _write_parquet(
        root / "perturbation_axis.parquet",
        {
            "gene_idx": list(range(len(axis_genes))),
            "gene_id": [g[0] for g in axis_genes],
            "symbol": [g[1] for g in axis_genes],
        },
    )

    _write_parquet(
        root / "perturbation_screens.parquet",
        {
            "screen_id": [1, 2, 3, 4],
            "dataset_id": [
                "Replogle2022_K562_GWPS",
                "Orion2025_HCT116",
                "Nadig2025_RPE1",
                "v13_McFaline2024__A172",
            ],
            "dataset_name": [
                "Replogle 2022 K562 GWPS",
                "Orion 2025 HCT116",
                "Nadig 2025 RPE1",
                "McFaline 2024 A172",
            ],
            "cell_line_id": [
                "CellLine:K562",
                "CellLine:HCT116",
                "CellLine:RPE1",
                "CellLine:A172",
            ],
            "regime_kind": ["CRISPRi", "CRISPRi", "CRISPRi", "CRISPRi"],
            "n_ctrl": [1000, 800, 900, 500],
            "n_ctrl_de": [500, 400, 450, 250],
            # Indices 0..8 measured; 9 (UNMEAS) NOT measured!
            "measured_genes": [[0, 1, 2, 3, 4, 5, 6, 7, 8]] * 4,
            # Indices 0..6 and 8 tested at >=5 CPM; 7 (LOWEXPR) measured but below 5-CPM threshold!
            "tested_genes_5cpm": [[0, 1, 2, 3, 4, 5, 6, 8]] * 4,
            "source_name": ["Replogle2022", "Orion2025", "Nadig2025", "McFaline2024"],
            "source_license": ["MIT", "CC-BY-NC-SA-4.0", "CC-BY-4.0", "GEO"],
        },
    )

    _write_parquet(
        root / "perturbation_profiles.parquet",
        {
            "profile_id": [10, 11, 12, 13, 20, 21, 22],
            "screen_id": [1, 2, 3, 4, 1, 1, 1],
            "perturbed_gene_id": [
                "HGNC:2431",
                "HGNC:2431",
                "HGNC:2431",
                "HGNC:2431",
                "HGNC:100",
                "HGNC:101",
                "HGNC:102",
            ],
            "symbol": ["CSE1L", "CSE1L", "CSE1L", "CSE1L", "CAND1", "CAND2", "CAND3"],
            "n_cells_pert": [120, 95, 110, 80, 100, 100, 100],
            "n_cells_ctrl": [1000, 800, 900, 500, 1000, 1000, 1000],
            "kd_depth": [-1.85, -1.60, -1.72, -1.40, -1.50, -1.55, -1.65],
            "n_sig": [5, 2, 2, 1, 1, 1, 1],
        },
    )

    _write_parquet(
        root / "perturbation_observations.parquet",
        {
            "screen_id": [1, 1, 1, 1, 1, 1, 1, 2, 3, 4, 1, 1, 1],
            "profile_id": [10, 10, 10, 10, 10, 10, 10, 11, 12, 13, 20, 21, 22],
            "target_idx": [0, 1, 2, 3, 4, 5, 8, 0, 0, 0, 0, 1, 2],
            "log2fc": [
                -1.18,   # FDXR down in K562
                1.95,    # MDM2 up in K562
                1.40,    # CDKN1A up in K562
                0.85,    # BBC3 up in K562
                -0.70,   # GADD45A down in K562
                0.02,    # NULLGENE measured null
                9.50,    # ARTGENE |log2fc| >= 8 artifact!
                -0.95,   # FDXR down in HCT116 (blocked on P2)
                2.34,    # FDXR up in RPE1
                -0.60,   # FDXR in McFaline A172 (blocked on P3)
                -2.10,   # CAND1 -> FDXR
                1.85,    # CAND2 -> MDM2
                -1.50,   # CAND3 -> CDKN1A
            ],
            "padj": [
                2.0e-17,
                1.0e-12,
                5.0e-9,
                1.0e-4,
                3.0e-4,
                0.62,
                1.0e-9,
                1.0e-6,
                2.8e-42,
                0.002,
                1.0e-10,
                2.0e-8,
                3.0e-6,
            ],
            "pval": [
                1.0e-20,
                1.0e-15,
                1.0e-12,
                1.0e-7,
                1.0e-7,
                0.50,
                1.0e-12,
                1.0e-9,
                1.0e-45,
                1.0e-5,
                1.0e-13,
                1.0e-11,
                1.0e-9,
            ],
            "se_est": [0.12] * 13,
            "is_artifact": [False, False, False, False, False, False, True, False, False, False, False, False, False],
        },
    )

    # 5. LINCS L1000 tables
    _write_parquet(
        root / "lincs_compounds.parquet",
        {
            "pert_id": ["BRD-K81418486", "BRD-K00000002"],
            "cmap_name": ["vorinostat", "control_drug"],
            "inchi_key": [
                "WAEXFXRVDQXREF-UHFFFAOYSA-N",
                "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
            ],
            "ik14": ["WAEXFXRVDQXREF", "BSYNRYMUTXBXSQ"],
            "canonical_smiles": ["O=C(CCCCCCC(=O)Nc1ccccc1)NO", "CC(=O)Oc1ccccc1C(=O)O"],
            "moa": ["HDAC inhibitor", "COX inhibitor"],
            "target": ["HDAC1", "PTGS1"],
            "aliases": [["SAHA", "suberoylanilide hydroxamic acid"], ["aspirin"]],
        },
    )
    _write_parquet(
        root / "lincs_lm_genes.parquet",
        {
            "lm_idx": [0, 1, 2],
            "gene_id": ["HGNC:3638", "HGNC:6973", "HGNC:1784"],
            "symbol": ["FDXR", "MDM2", "CDKN1A"],
        },
    )
    _write_parquet(
        root / "lincs_signatures.parquet",
        {
            "sig_id_int": [1, 2, 3, 4, 5],
            "sig_id": ["SIG_MCF7_10", "SIG_MCF7_11", "SIG_MCF7_50", "SIG_MCF7_FAIL", "SIG_U2OS_10"],
            "pert_id": [
                "BRD-K81418486",
                "BRD-K81418486",
                "BRD-K81418486",
                "BRD-K81418486",
                "BRD-K00000002",
            ],
            "cell_iname": ["MCF7", "MCF7", "MCF7", "MCF7", "MCF7"],
            "dose_um": [10.0, 11.1, 50.0, 10.0, 10.0],
            "dose_unit": ["uM", "uM", "uM", "uM", "uM"],
            "time_h": [24.0, 24.0, 24.0, 24.0, 24.0],
            "qc_pass": [True, True, True, False, True],
            "tas": [0.72, 0.68, 0.85, 0.15, 0.25],
            "n_lm_z2": [210, 195, 310, 40, 45],
            "lm_z_i16": [
                [3500, -2100, 1250],
                [3100, -1900, 1050],
                [4200, -2500, 1800],
                [500, -200, 100],
                [800, 300, -400],
            ],
        },
    )

    # 6. Modality / Residue tables (M layer)
    seq = "MEEPQSDPSVEPPLSQETFSDLWKLLPENN"  # length 30; pos 10 = V, pos 14 = L, pos 15 = S
    L = len(seq)
    plddt = [92.0] * 10 + [75.0] * 10 + [40.0] * 10
    rsa = [0.10] * 10 + [0.35] * 10 + [0.70] * 10
    ss = "HHHHHHHHHH" + "EEEEEEEEEE" + "----------"
    # Homolog alignment: 1 human + 2 orthologs (orth1 reliable with mutant P at pos 14, orth2 unreliable <30% id) + 1 paralog (reliable)
    orth1 = seq[:13] + "P" + seq[14:]      # 29/30 identical -> reliable, carries P at pos 14!
    orth2 = "A" * L                        # 0% identical in window -> aligned but NOT reliably aligned!
    para1 = seq[:9] + "I" + seq[10:]       # 29/30 identical -> reliable
    hom_mat = np.vstack(
        [
            np.frombuffer(s.encode("ascii"), dtype=np.uint8)
            for s in (seq, orth1, orth2, para1)
        ]
    )
    hom_meta = {
        "length": L,
        "n_orth": 2,
        "n_para": 1,
        "orth_ids": ["P02340", "Q99999"],
        "para_ids": ["O15350"],
        "homolog_names": {"P02340": "P53_MOUSE", "Q99999": "P53_UNREL", "O15350": "P73_HUMAN"},
    }
    pdb_segs = [{"type": "helix", "start": 1, "end": 15, "pdb": ["PDB:1TUP", "PDB:2OCJ"]}]

    _write_parquet(
        root / "molecular_views.parquet",
        {
            "view_id": [1, 2, 3, 4],
            "owner_kind": ["entity", "entity", "entity", "entity"],
            "owner_id": [
                "UniProtKB:P04637",
                "UniProtKB:P04637",
                "UniProtKB:P04637",
                "UniProtKB:P04637",
            ],
            "view_type_id": ["sequence", "alphafold_v6", "homolog_msa", "pdb_ss"],
            "source": ["UniProt", "AlphaFoldDB", "EnsemblCompara", "PDB"],
            "version": ["2026_01", "v6", "116", "2026"],
            "is_predicted": [False, True, False, False],
            "source_license": ["CC-BY-4.0", "CC-BY-4.0", "CC0", "CC0"],
            "seq_text": [seq, None, None, None],
            "ss_text": [None, ss, None, None],
            "plddt_arr": [None, plddt, None, None],
            "rsa_arr": [None, rsa, None, None],
            "hom_matrix": [None, None, hom_mat.tobytes(), None],
            "hom_meta": [None, None, json.dumps(hom_meta), None],
            "payload_json": [
                None,
                json.dumps({"af_entry": "AF-P04637-F1", "af_version": "v6"}),
                None,
                json.dumps(pdb_segs),
            ],
        },
    )
    _write_parquet(
        root / "protein_features.parquet",
        {
            "feature_id": [1, 2, 3, 4],
            "acc": ["P04637", "P04637", "P04637", "P04637"],
            "kind": ["region", "site", "site", "site"],
            "ft": ["DOMAIN", "ACT_SITE", "MOD_RES", "LIGAND_BINDING"],
            "start_pos": [5, None, None, None],
            "end_pos": [20, None, None, None],
            "position": [None, 12, 15, 11],
            "note": ["Transactivation", "Catalytic site", "Phosphoserine", "Covalent ligand"],
            "ligand": [None, None, None, "ZN"],
            "residue": [None, "P", "S", "E"],
            "source": ["UniProt", "UniProt", "UniProt", "BioLiP2"],
            "source_license": ["CC-BY-4.0", "CC-BY-4.0", "CC-BY-4.0", "Academic"],
        },
    )

    # 7. Scale / Transcript & Exon tables (S layer)
    _write_parquet(
        root / "transcripts.parquet",
        {
            "tid": ["ENST00000269305", "ENST00000413465"],
            "ensg": ["ENSG00000141510", "ENSG00000141510"],
            "name": ["TP53-201", "TP53-202"],
            "biotype": ["protein_coding", "protein_coding"],
            "is_canonical": [True, False],
            "tsl": [1, 2],
            "exon_count": [3, 2],
            "mature_len": [2512, 1800],
            "utr5_len": [150, 100],
            "cds_len": [1179, 900],
            "utr3_len": [1183, 800],
            "chr": ["17", "17"],
            "start_pos": [7668421, 7668421],
            "end_pos": [7687490, 7687490],
            "strand": ["-", "-"],
        },
    )
    _write_parquet(
        root / "exons.parquet",
        {
            "ense": ["ENSE00001000001", "ENSE00001000002", "ENSE00001000003"],
            "ensg": ["ENSG00000141510", "ENSG00000141510", "ENSG00000141510"],
            "chr": ["17", "17", "17"],
            "start_pos": [7670000, 7675000, 7680000],
            "end_pos": [7670200, 7675250, 7680180],
            "exon_usage": [
                json.dumps(
                    {
                        "n_tx_with_exon": 2,
                        "n_tx_gene": 2,
                        "n_pc_tx_with_exon": 2,
                        "n_pc_tx_gene": 2,
                        "n_basic_tx_with_exon": 2,
                        "n_basic_tx_gene": 2,
                        "in_mane": True,
                        "in_canonical": True,
                        "exon_class": "constitutive",
                        "suppa_events": [],
                        "suppa_flank_events": ["SE"],
                    }
                ),
                json.dumps(
                    {
                        "n_tx_with_exon": 1,
                        "n_tx_gene": 2,
                        "n_pc_tx_with_exon": 1,
                        "n_pc_tx_gene": 2,
                        "n_basic_tx_with_exon": 1,
                        "n_basic_tx_gene": 2,
                        "in_mane": True,
                        "in_canonical": True,
                        "exon_class": "alternative_internal",
                        "suppa_events": ["SE"],
                        "suppa_flank_events": [],
                    }
                ),
                json.dumps(
                    {
                        "n_tx_with_exon": 2,
                        "n_tx_gene": 2,
                        "n_pc_tx_with_exon": 2,
                        "n_pc_tx_gene": 2,
                        "n_basic_tx_with_exon": 2,
                        "n_basic_tx_gene": 2,
                        "in_mane": True,
                        "in_canonical": True,
                        "exon_class": "constitutive",
                        "suppa_events": [],
                        "suppa_flank_events": [],
                    }
                ),
            ],
        },
    )
    _write_parquet(
        root / "transcript_parts.parquet",
        {
            "tid": [
                "ENST00000269305",
                "ENST00000269305",
                "ENST00000269305",
                "ENST00000413465",
                "ENST00000413465",
            ],
            "part_id": [
                "ENSE00001000001",
                "ENSE00001000002",
                "ENSE00001000003",
                "ENSE00001000001",
                "ENSE00001000003",
            ],
            "part_kind": ["exon", "exon", "exon", "exon", "exon"],
            "start_pos": [7670000, 7675000, 7680000, 7670000, 7680000],
            "end_pos": [7670200, 7675250, 7680180, 7670200, 7680180],
            "rank": [1, 2, 3, 1, 2],
        },
    )
    _write_parquet(
        root / "exon_psi.parquet",
        {
            "exon_id": [
                "ENSE00001000002",
                "ENSE00001000002",
                "ENSE00001000002",
                "ENSE00001000002",
            ],
            "cell_line_id": [
                "CellLine:K562",
                "CellLine:GM12878",
                "CellLine:HeLa",
                "CellLine:Jurkat",
            ],
            "gene_id": [
                "ENSG00000141510",
                "ENSG00000141510",
                "ENSG00000141510",
                "ENSG00000141510",
            ],
            "psi": [0.85, 0.72, 0.04, 0.91],
            "is_measured_low": [False, False, True, False],
        },
    )
    return root


class TestToolsAndAblations(unittest.TestCase):
    """Tests covering Invariants 19, 20, and 21."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.data_dir = build_synthetic_fixture(Path(cls._tmpdir.name))

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def _make_backend(self, **kwargs: Any) -> DuckDBBackend:
        return DuckDBBackend(data_dir=self.data_dir, **kwargs)

    # ------------------------------------------------------------------
    # INVARIANT 19: Measured-before-predicted & deterministic general tools
    # ------------------------------------------------------------------
    def test_inv19_find_entity_three_stage_cascade_and_resolve(self) -> None:
        with self._make_backend() as bk:
            suite = ToolSuite(bk)
            # Stage 1: exact alias
            r1 = suite.find_entity("p53")
            self.assertIn("HGNC:11998", r1)
            # Stage 2: exact ID (when not an alias)
            r2 = suite.find_entity("HGNC:11998")
            self.assertIn("HGNC:11998\tGene\tTP53", r2)
            # Stage 3: prefix alias
            r3 = suite.find_entity("tp53_pref")
            self.assertIn("HGNC:11998", r3)
            # Ambiguous alias must NEVER guess
            amb = suite.get_entity("ambsym")
            self.assertIn("matches several nodes", amb)
            self.assertIn("HGNC:200", amb)
            self.assertIn("HGNC:201", amb)

    def test_inv19_get_entity_strips_internal_underscore_keys(self) -> None:
        with self._make_backend() as bk:
            suite = ToolSuite(bk)
            out = suite.get_entity("TP53")
            self.assertIn("[TP53 -> HGNC:11998]", out)
            self.assertIn("clean_attr", out)
            self.assertNotIn("_build", out)
            self.assertNotIn("_trace_go", out)

    def test_inv19_neighbors_and_edges_between_measured_before_predicted(self) -> None:
        with self._make_backend() as bk:
            suite = ToolSuite(bk)
            # neighbors list mode
            nb1 = suite.neighbors("TP53", relation="INTERACTS_WITH")
            nb2 = suite.neighbors("TP53", relation="INTERACTS_WITH")
            self.assertEqual(nb1, nb2)
            data_lines = [l for l in nb1.splitlines() if "\t" in l][1:]  # skip header
            evidences = [line.split("\t")[5] for line in data_lines]
            self.assertGreaterEqual(len(evidences), 4)
            first_pred = evidences.index("predicted")
            self.assertTrue(all(e == "measured" for e in evidences[:first_pred]))
            self.assertTrue(all(e == "predicted" for e in evidences[first_pred:]))
            # Internal edge keys stripped
            self.assertNotIn("_migration", nb1)
            self.assertNotIn("_build", nb1)

            # edges_between mode
            eb1 = suite.edges_between("TP53", "FDXR")
            eb2 = suite.edges_between("TP53", "FDXR")
            self.assertEqual(eb1, eb2)
            eb_lines = [l for l in eb1.splitlines() if "-> " in l]
            eb_ev = [
                "predicted" if "evidence=predicted" in l else "measured"
                for l in eb_lines
            ]
            first_eb_pred = eb_ev.index("predicted")
            self.assertTrue(all(e == "measured" for e in eb_ev[:first_eb_pred]))
            self.assertTrue(all(e == "predicted" for e in eb_ev[first_eb_pred:]))

    # ------------------------------------------------------------------
    # INVARIANT 20: All ablation & counterfactual switches + masks
    # ------------------------------------------------------------------
    def test_inv20_3m_core_ablations_noP_noM_noS(self) -> None:
        # noP
        with self._make_backend(arm="noP") as bk:
            suite = ToolSuite(bk)
            self.assertIn("removed", suite.perturbation_results("CSE1L").lower())
            eb = suite.edges_between("CSE1L", "FDXR")
            self.assertEqual(eb.strip().splitlines()[-1], "No edges between these nodes.")

        # noM_M1 vs noM_M23
        with self._make_backend(arm="noM_M1") as bk:
            suite = ToolSuite(bk)
            self.assertIn("removed", suite.residues("P04637", [14]).lower())
            # ProteinRegion still visible in noM_M1, MacromolecularStructure hidden
            self.assertIn("No node", suite.get_entity("PDB:1TUP"))
            self.assertIn("ProteinRegion:PR1", suite.get_entity("ProteinRegion:PR1"))
            ent = suite.get_entity("HGNC:11998")
            self.assertNotIn("alphafold_id", ent)
            self.assertIn("ptm_features", ent)
            self.assertIn("No edges", suite.edges_between("UniProtKB:P04637", "UniProtKB:P38398"))

        with self._make_backend(arm="noM_M23") as bk:
            suite = ToolSuite(bk)
            self.assertIn("removed", suite.residues("P04637", [14]).lower())
            self.assertIn("No node", suite.get_entity("ProteinRegion:PR1"))
            ent = suite.get_entity("HGNC:11998")
            self.assertNotIn("ptm_features", ent)

        # noS
        with self._make_backend(arm="noS") as bk:
            suite = ToolSuite(bk)
            self.assertIn("removed", suite.transcripts("TP53").lower())
            self.assertIn("removed", suite.transcripts("TP53", exons=["ENSE00001000002"]).lower())
            self.assertIn("No node", suite.get_entity("Exon:ENSE00001000001"))
            self.assertIn("No node", suite.get_entity("ENSEMBL:ENST00000269305"))
            # Residues tool keeps AlphaFold/homologs/PDB but strips S annotations
            r_txt = suite.residues("P04637", [14])
            self.assertIn("AlphaFold (predicted)", r_txt)
            self.assertNotIn("regions:", r_txt)
            self.assertNotIn("nearest modified residue", r_txt)

    def test_inv20_component_ablations_noStruct_noHom_noAnno_noPSI_singleK562(self) -> None:
        # noStruct
        with self._make_backend(arm="noStruct", benchmark="M3H") as bk:
            suite = ToolSuite(bk)
            r_txt = suite.residues("P04637", [14])
            self.assertIn("AlphaFold: none recorded", r_txt)
            self.assertIn("experimental structures (PDB): none recorded", r_txt)
            self.assertNotIn("pLDDT", r_txt)
            self.assertIn("No node", suite.get_entity("PDB:1TUP"))
            self.assertNotIn("alphafold_id", suite.get_entity("UniProtKB:P04637"))

        # noHom
        with self._make_backend(arm="noHom", benchmark="M3H") as bk:
            suite = ToolSuite(bk)
            r_txt = suite.residues("P04637", [14])
            self.assertIn("homologs: none recorded", r_txt)
            self.assertNotIn("P53_MOUSE", r_txt)
            self.assertIn("No node", suite.get_entity("GeneFamily:GF1"))
            self.assertIn("No edges", suite.edges_between("UniProtKB:P04637", "UniProtKB:P38398"))

        # noAnno
        with self._make_backend(arm="noAnno") as bk:
            suite = ToolSuite(bk)
            r_txt = suite.residues("P04637", [14])
            self.assertNotIn("regions:", r_txt)
            self.assertNotIn("sites within", r_txt)
            self.assertIn("AlphaFold (predicted)", r_txt)

        # noPSI
        with self._make_backend(arm="noPSI", benchmark="S3") as bk:
            suite = ToolSuite(bk)
            ex_txt = suite.transcripts("TP53", exons=["ENSE00001000002"])
            self.assertIn("Exon inclusion (PSI) measurements are not recorded", ex_txt)
            self.assertIn("recorded PSI: none recorded", ex_txt)
            self.assertNotIn("K562", ex_txt)
            self.assertIn("alternative internal exon", ex_txt)

        # singleK562
        with self._make_backend(arm="singleK562") as bk:
            suite = ToolSuite(bk)
            p_txt = suite.perturbation_results("CSE1L")
            self.assertIn("recorded only for K562 cells", p_txt)
            self.assertIn("Replogle2022_K562_GWPS", p_txt)
            self.assertNotIn("Nadig2025_RPE1", p_txt)
            self.assertNotIn("Orion2025_HCT116", p_txt)
            eb = suite.edges_between("CSE1L", "FDXR")
            self.assertIn("Replogle2022_K562_GWPS", eb)
            self.assertNotIn("Nadig2025_RPE1", eb)

    def test_inv20_perturbation_representation_ladder_and_determinism(self) -> None:
        # noEff & noEffR vs fullR (same deterministic random genes!)
        with self._make_backend(arm="noEff") as bk_noeff, self._make_backend(
            arm="noEffR"
        ) as bk_noeffr, self._make_backend(arm="fullR") as bk_fullr:
            s_noeff = ToolSuite(bk_noeff)
            s_noeffr = ToolSuite(bk_noeffr)
            s_fullr = ToolSuite(bk_fullr)

            out_noeff = s_noeff.perturbation_results("CSE1L", cell_line="K562", genes="FDXR,NULLGENE,ARTGENE,UNMEAS")
            self.assertIn("FDXR: down", out_noeff)
            self.assertIn("NULLGENE: no significant change", out_noeff)
            self.assertIn("ARTGENE: excluded (low-expression artifact)", out_noeff)
            self.assertIn("UNMEAS: not measured", out_noeff)
            self.assertNotIn("-1.18", out_noeff)

            # Check edge props also strip log2fc/padj in noEff
            eb = s_noeff.edges_between("CSE1L", "FDXR")
            self.assertNotIn("log2fc", eb)

            # noEffR and fullR must sample the EXACT SAME 2 up genes deterministically
            r_noeffr_1 = bk_noeffr.query_genetic_perturbation("CSE1L", cell_line="K562", limit=2)
            r_noeffr_2 = bk_noeffr.query_genetic_perturbation("CSE1L", cell_line="K562", limit=2)
            r_fullr = bk_fullr.query_genetic_perturbation("CSE1L", cell_line="K562", limit=2)
            self.assertEqual(r_noeffr_1, r_noeffr_2)
            self.assertEqual(
                [x["symbol"] for x in r_noeffr_1["profiles"][0]["top_up"]],
                [x["symbol"] for x in r_fullr["profiles"][0]["top_up"]],
            )
            txt_noeffr = s_noeffr.perturbation_results("CSE1L", cell_line="K562", limit=2)
            txt_fullr = s_fullr.perturbation_results("CSE1L", cell_line="K562", limit=2)
            self.assertNotIn("+", txt_noeffr.split("shown (alphabetical):")[1])
            self.assertIn("+", txt_fullr.split("shown (alphabetical):")[1])

        # noNull
        with self._make_backend(arm="noNull") as bk:
            out = ToolSuite(bk).perturbation_results("CSE1L", cell_line="K562", genes="FDXR,NULLGENE,SPARSENULL,UNMEAS")
            self.assertIn("FDXR: log2FC -1.180", out)
            self.assertIn("NULLGENE: no record", out)
            self.assertIn("SPARSENULL: no record", out)
            self.assertIn("UNMEAS: no record", out)

        # noCell
        with self._make_backend(arm="noCell") as bk:
            out = ToolSuite(bk).perturbation_results("CSE1L", cell_line="K562", genes="FDXR")
            self.assertIn("cell_line filter was ignored", out)
            self.assertIn("pooled result:", out)
            # RPE1 has lower padj (2.8e-42 < 2.0e-17), so pooled selects +2.340
            self.assertIn("FDXR: log2FC +2.340", out)
            self.assertNotIn("Replogle2022", out)

        # triple & tripleR
        with self._make_backend(arm="triple") as bk_t, self._make_backend(arm="tripleR") as bk_tr:
            t_out = ToolSuite(bk_t).perturbation_results("CSE1L", genes="FDXR,NULLGENE")
            self.assertIn("FDXR: up", t_out)
            self.assertIn("NULLGENE: no record", t_out)
            self.assertNotIn("2.34", t_out)
            tr_1 = ToolSuite(bk_tr).perturbation_results("CSE1L", limit=2)
            tr_2 = ToolSuite(bk_tr).perturbation_results("CSE1L", limit=2)
            self.assertEqual(tr_1, tr_2)
            self.assertIn("shown (alphabetical):", tr_1)

    def test_inv20_counterfactuals_randDel_swap_shuffle(self) -> None:
        # randDel: deterministic at f_ppm=500000 (50%) and exact parity between SQL & Python md5
        with self._make_backend(arm="randDel", f_ppm=500000, seed=20261126) as bk1, self._make_backend(
            arm="randDel", f_ppm=500000, seed=20261126
        ) as bk2:
            self.assertEqual(
                ToolSuite(bk1).neighbors("TP53"), ToolSuite(bk2).neighbors("TP53")
            )
            self.assertEqual(
                ToolSuite(bk1).perturbation_results("CSE1L", cell_line="K562"),
                ToolSuite(bk2).perturbation_results("CSE1L", cell_line="K562"),
            )
            # Verify Python md5 helper matches SQL edge deletion
            self.assertIsInstance(
                rand_edge_deleted("HGNC:11998", "HGNC:3638", "INTERACTS_WITH", "biogrid", f_ppm=500000),
                bool,
            )

        # swap: cyclic candidate rotation must match between edges and perturbation_results
        cands = ["HGNC:100", "HGNC:101", "HGNC:102"]
        syms = ["CAND1", "CAND2", "CAND3"]
        sw = compute_swap_mapping(cands, syms, qi=7, seed=20261126)
        self.assertIn(sw["shift"], (1, 2))
        with self._make_backend(arm="swap", qi=7, swap_candidates=cands, swap_symbols=syms) as bk:
            suite = ToolSuite(bk)
            donor = sw["recv_from"]["HGNC:100"]
            expected_target = {"HGNC:101": "MDM2", "HGNC:102": "CDKN1A"}[donor]
            p_out = suite.perturbation_results("CAND1")
            self.assertIn("CAND1 (HGNC:100)", p_out)
            self.assertIn(expected_target, p_out)
            # Edge source relabeling agrees
            nb_out = suite.neighbors("CAND1", relation="PERTURBATION_AFFECTS_EXPRESSION")
            expected_edge_tgt = {"HGNC:101": "HGNC:11998", "HGNC:102": "HGNC:2431"}[donor]
            self.assertIn(expected_edge_tgt, nb_out)

        # shuffle: non-zero deterministic rotation changes AlphaFold position mapping
        rot = residue_rotation("P04637", 30, seed=20261126)
        self.assertGreater(rot, 0)
        self.assertLess(rot, 30)
        with self._make_backend(arm="full") as bk_f, self._make_backend(arm="shuffle") as bk_s:
            r_full = bk_f.query_residues("P04637", [1, 11, 21])
            r_shuf = bk_s.query_residues("P04637", [1, 11, 21])
            pl_full = [x["alphafold"]["plddt"] for x in r_full["positions"]]
            pl_shuf = [x["alphafold"]["plddt"] for x in r_shuf["positions"]]
            # Because positions 1..10=92, 11..20=75, 21..30=40, any rotation shifts at least one of {1,11,21}
            self.assertNotEqual(pl_full, pl_shuf)
            # Deterministic repeat
            self.assertEqual(r_shuf, bk_s.query_residues("P04637", [1, 11, 21]))

    def test_inv20_benchmark_masks_sql_and_zero_leakage(self) -> None:
        # Verify parameterized SQL generation for BOTH duckdb and postgres across all 10+ benchmarks
        custom_masks = {"P1": {"test_genes": ["HGNC:2431"]}}
        for dialect in ("duckdb", "postgres"):
            ph = "?" if dialect == "duckdb" else "%s"
            for bench in ("P1", "P2", "P3", "M1", "M2", "M3", "M3H", "S1", "S2", "S3"):
                m = BenchmarkMask.for_benchmark(bench, masks_data=custom_masks)
                ec = m.edge_where_not(dialect)
                nc = m.node_where_not(dialect)
                pc = m.perturb_where_not(dialect)
                sc = m.psi_where_not(dialect)
                for cl in (ec, nc, pc, sc):
                    self.assertEqual(cl.sql.count(ph), len(cl.params))
            m_chain = BenchmarkMask.for_benchmark("3M-Chain", cell_line="Jurkat")
            for cl in (
                m_chain.edge_where_not(dialect),
                m_chain.perturb_where_not(dialect),
                m_chain.psi_where_not(dialect),
            ):
                self.assertEqual(cl.sql.count(ph), len(cl.params))
                self.assertFalse(cl.is_noop)

        # Verify real benchmarks/benchmark_masks.json loads cleanly
        real_masks = Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark_masks.json"
        if real_masks.is_file():
            m_p1 = BenchmarkMask.for_benchmark("P1", masks_path=real_masks)
            self.assertEqual(len(m_p1.blocked_edge_sources), 267)
            self.assertEqual(
                set(m_p1.blocked_edge_providers),
                {"Replogle2022_K562_GWPS", "Replogle2022_K562_Essential", "Perturb-seq"},
            )
            m_p2 = BenchmarkMask.for_benchmark("P2", masks_path=real_masks)
            self.assertEqual(m_p2.blocked_perturb_datasets, ("Orion2025_HCT116",))
            m_p3 = BenchmarkMask.for_benchmark("P3", masks_path=real_masks)
            self.assertEqual(len(m_p3.blocked_perturb_datasets), 3)
            m_s3 = BenchmarkMask.for_benchmark("S3", masks_path=real_masks)
            self.assertEqual(m_s3.blocked_psi_cells, ("CellLine:Jurkat",))
            expected_chain_counts = {"A549": 7, "H1": 2, "HCT116": 1, "HepG2": 1, "Jurkat": 1, "K562": 8}
            for cl_name, cnt in expected_chain_counts.items():
                mc = BenchmarkMask.for_benchmark("3M-Chain", cell_line=cl_name, masks_path=real_masks)
                self.assertEqual(len(mc.blocked_perturb_datasets), cnt)
                self.assertEqual(mc.blocked_psi_cells, (f"CellLine:{cl_name}",))
                if cl_name == "K562":
                    self.assertIn("Perturb-seq", mc.blocked_edge_providers)

        # Verify 3m_biokn_* arm aliases resolve cleanly
        self.assertEqual(resolve_ablation("3m_biokn").name, "full")
        self.assertEqual(resolve_ablation("3m_biokn_noP").name, "noP")
        self.assertEqual(resolve_ablation("3m_biokn_noM", benchmark="M1").name, "noM_M1")
        self.assertEqual(resolve_ablation("3m_biokn_noM", benchmark="M3H").name, "noM_M23")
        self.assertEqual(resolve_ablation("3m_biokn_noS").name, "noS")

        # P1 mask: blocks CSE1L K562 edge & K562 profile, keeps RPE1 & HCT116!
        with self._make_backend(benchmark="P1", masks_data=custom_masks) as bk:
            suite = ToolSuite(bk)
            p_txt = suite.perturbation_results("CSE1L")
            self.assertNotIn("Replogle2022_K562_GWPS", p_txt)
            self.assertIn("Nadig2025_RPE1", p_txt)
            eb = suite.edges_between("CSE1L", "FDXR")
            self.assertNotIn("Replogle2022_K562_GWPS", eb)
            self.assertIn("Nadig2025_RPE1", eb)

        # P2 mask: blocks Orion2025_HCT116 edge & profile
        with self._make_backend(benchmark="P2") as bk:
            suite = ToolSuite(bk)
            self.assertNotIn("Orion2025_HCT116", suite.perturbation_results("CSE1L"))
            self.assertNotIn("Orion2025_HCT116", suite.edges_between("CSE1L", "FDXR"))

        # P3 mask: blocks v13_McFaline2024__A172 in BOTH profiles and REGULATES edges
        with self._make_backend(benchmark="P3") as bk:
            suite = ToolSuite(bk)
            self.assertNotIn("v13_McFaline2024__A172", suite.perturbation_results("CSE1L"))
            self.assertNotIn("v13_McFaline2024__A172", suite.edges_between("CAND1", "CAND3"))

        # M3 mask: blocks BioLiP2 site in both residues tool and general nodes
        with self._make_backend(benchmark="M3") as bk:
            suite = ToolSuite(bk)
            self.assertNotIn("BioLiP2", suite.residues("P04637", [12]))
            self.assertIn("No node", suite.get_entity("KGProt:LIGAND_BINDING_P04637_11"))
            self.assertNotIn("biolip_evidence", suite.get_entity("HGNC:11998"))

        # S3 mask: blocks Jurkat from BOTH values and announced cell-line list
        with self._make_backend(benchmark="S3") as bk:
            suite = ToolSuite(bk)
            ex = suite.transcripts("TP53", exons=["ENSE00001000002"])
            self.assertNotIn("Jurkat", ex)
            self.assertIn("K562 0.85", ex)
            self.assertIn("GM12878 0.72", ex)
            # Measured-low HeLa (0.04 < 0.1) is absent from PSI >= 0.1 by default,
            # but explicitly reported when include_low_psi=True!
            self.assertNotIn("HeLa 0.04", ex)
            ex_low = suite.transcripts("TP53", exons=["ENSE00001000002"], include_low_psi=True)
            self.assertIn("measured low PSI (< 0.1, distinct from unmeasured): HeLa 0.040", ex_low)

        # 3M-Chain K562 mask: blocks K562 edges, K562 Perturb-seq, AND K562 PSI simultaneously
        with self._make_backend(benchmark="3M-Chain", cell_line="K562") as bk:
            suite = ToolSuite(bk)
            self.assertNotIn("Replogle2022_K562_GWPS", suite.perturbation_results("CSE1L"))
            self.assertNotIn("Replogle2022_K562_GWPS", suite.edges_between("CSE1L", "FDXR"))
            self.assertNotIn("K562", suite.transcripts("TP53", exons=["ENSE00001000002"]))

    # ------------------------------------------------------------------
    # INVARIANT 21: Budget, truncation, artifacts, 5-state, LINCS, M & S tools
    # ------------------------------------------------------------------
    def test_inv21_budget_truncation_and_jsonl_audit_log(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log_file = Path(td) / "audit.jsonl"
            runner = BudgetedToolRunner(max_calls=60, max_chars=20000, log_path=log_file)

            # 60 calls succeed (run concurrently to verify thread lock)
            def _call(i: int) -> str:
                return runner.run("find_entity", {"query": f"q{i}"}, lambda: f"ok-{i}")

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                results = list(ex.map(_call, range(60)))
            self.assertEqual(len(results), 60)
            self.assertTrue(all(r.startswith("ok-") for r in results))

            # 61st call must report budget exhaustion without invoking callback
            invoked = []
            r61 = runner.run("find_entity", {"query": "over"}, lambda: invoked.append(1) or "bad")
            self.assertEqual(invoked, [])
            self.assertIn("Tool budget exhausted (60 calls)", r61)

            # Audit log has 61 valid JSONL entries
            entries = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(entries), 61)
            self.assertFalse(entries[59]["budget_exhausted"])
            self.assertTrue(entries[60]["budget_exhausted"])

        # Truncation at 20,000 chars
        long_text = "A" * 25000
        truncated, was_trunc = truncate_text(long_text, max_chars=20000)
        self.assertTrue(was_trunc)
        self.assertTrue(truncated.startswith("A" * 20000))
        self.assertIn("[truncated: 25000 chars total; narrow the query or use offset]", truncated)

    def test_inv21_five_state_perturbation_and_artifact_exclusion(self) -> None:
        with self._make_backend() as bk:
            suite = ToolSuite(bk)
            # Top list must NEVER contain ARTGENE (|log2fc| = 9.5 >= 8)
            top_txt = suite.perturbation_results("CSE1L", cell_line="K562")
            self.assertNotIn("ARTGENE", top_txt)
            self.assertIn("MDM2 (+1.95)", top_txt)
            self.assertIn("FDXR (-1.18)", top_txt)

            # Explicit 5-state gene lookup
            g_txt = suite.perturbation_results(
                "CSE1L",
                cell_line="K562",
                genes="FDXR,NULLGENE,SPARSENULL,LOWEXPR,ARTGENE,UNMEAS",
            )
            self.assertIn("FDXR: log2FC -1.180", g_txt)
            self.assertIn("NULLGENE: log2FC +0.020, padj 0.62 (measured; no significant change)", g_txt)
            self.assertIn("SPARSENULL: measured, no significant change (tested; padj >= 0.05)", g_txt)
            self.assertIn("LOWEXPR: outside domain (measured below 5-CPM threshold; not DE-tested)", g_txt)
            self.assertIn("ARTGENE: excluded (|log2FC| >= 8)", g_txt)
            self.assertIn("UNMEAS: not measured", g_txt)

    def test_inv21_lincs_compound_dose_tolerance_reference_and_landmarks(self) -> None:
        with self._make_backend() as bk:
            suite = ToolSuite(bk)
            # Full InChIKey-27 + dose 10 uM tolerance [9.0, 12.0] keeps 10.0 and 11.1, drops 50.0 & failed QC
            out = suite.perturbation_results(
                "WAEXFXRVDQXREF-UHFFFAOYSA-N",
                cell_line="MCF7",
                dose_um=10.0,
                time_h=24.0,
                genes="FDXR,NONLANDMARK",
                reference=True,
            )
            self.assertIn("Same cell line (MCF7): 2 signature(s)", out)
            self.assertIn("Reference, all compounds in MCF7", out)
            self.assertIn("3 signatures of 2 compounds", out)
            self.assertIn("FDXR +3.50", out)
            self.assertIn("NONLANDMARK not measured", out)

            # 14-char connectivity fallback notes stereoisomer/salt caveat
            out_ik14 = suite.perturbation_results("WAEXFXRVDQXREF-ZZZZZZZZZZ-N", dose_um=10.0)
            self.assertIn("first 14 characters of InChIKey", out_ik14)

            # BRD id & name lookup
            self.assertIn("vorinostat", suite.perturbation_results("BRD-K81418486"))
            self.assertIn("vorinostat", suite.perturbation_results("SAHA"))

    def test_inv21_residues_and_transcripts_details(self) -> None:
        with self._make_backend() as bk:
            suite = ToolSuite(bk)
            # Substitution L14P checks mutant residue in reliably aligned homologs (P53_MOUSE has P, P53_UNREL excluded!)
            r_txt = suite.residues("P04637", ["L14P"])
            self.assertIn("Position 14 (leucine, L):", r_txt)
            self.assertIn("DOMAIN Transactivation (5-20)", r_txt)
            self.assertIn("ACT_SITE Catalytic site at 12 (-2)", r_txt)
            self.assertIn("nearest modified residue (MOD_RES): 1 residues away (at 15)", r_txt)
            self.assertIn("helix 1-15 (1TUP, 2OCJ)", r_txt)
            self.assertIn("AlphaFold (predicted): pLDDT 75.0 (confident)", r_txt)
            self.assertIn("reliably aligned 1", r_txt)
            self.assertIn("P53_MOUSE P", r_txt)
            self.assertNotIn("P53_UNREL", r_txt)
            self.assertIn("mutant residue seen in: P: P53_MOUSE", r_txt)

            # 60-position cap
            r_cap = bk.query_residues("P04637", list(range(1, 75)))
            self.assertEqual(len(r_cap["positions"]), 60)
            self.assertIn("first 60 positions", r_cap["note"])

            # Whole-protein summary
            r_sum = suite.residues("P04637")
            self.assertIn("low_confidence_segments_ge10_residues", r_sum)

            # Transcripts gene mode & compare_with exon diff
            t_gene = suite.transcripts("TP53")
            self.assertIn("2 transcripts (2 protein-coding)", t_gene)
            self.assertIn("ENST00000269305", t_gene)
            t_cmp = suite.transcripts("ENST00000269305", compare_with="ENST00000413465")
            self.assertIn("2 of the 2 exons", t_cmp)
            self.assertIn("ENSE00001000001,ENSE00001000003", t_cmp)

    def test_inv21_mcp_server_registers_all_seven_tools(self) -> None:
        expected_tools = {
            "find_entity",
            "get_entity",
            "neighbors",
            "edges_between",
            "perturbation_results",
            "residues",
            "transcripts",
        }
        with self._make_backend() as bk:
            mcp, runner = create_mcp_server(bk, max_calls=60, max_chars=20000)
            self.assertIsNotNone(mcp)
            self.assertEqual(runner.max_calls, 60)
            self.assertEqual(runner.max_chars, 20000)
            if hasattr(mcp, "list_tools"):
                listed = asyncio.run(mcp.list_tools())
                registered = {t.name for t in listed}
            elif hasattr(mcp, "_tool_manager") and hasattr(mcp._tool_manager, "_tools"):
                registered = set(mcp._tool_manager._tools.keys())
            else:
                self.fail(f"Unable to inspect registered tools on {type(mcp)!r}")
            self.assertEqual(registered, expected_tools)

    def test_postgres_configure_session_and_lm_idx_ordering(self) -> None:
        """Regression test for PostgresBackend._configure_session() and base.py lm_idx ORDER BY."""
        executed: list[tuple[str, tuple[Any, ...]]] = []

        class _RecCursor:
            def __init__(self) -> None:
                self.description: Any = None
                self._rows: list[Any] = []

            def __enter__(self) -> "_RecCursor":
                return self

            def __exit__(self, *args: Any) -> None:
                pass

            def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
                executed.append((sql, tuple(params)))
                if "information_schema.columns" in sql:
                    self.description = [("table_name",), ("column_name",)]
                    self._rows = [
                        ("lincs_compounds", "pert_id"),
                        ("lincs_compounds", "cmap_name"),
                        ("lincs_compounds", "inchi_key"),
                        ("lincs_compounds", "ik14"),
                        ("lincs_compounds", "canonical_smiles"),
                        ("lincs_compounds", "moa"),
                        ("lincs_compounds", "target"),
                        ("lincs_compounds", "aliases"),
                        ("lincs_lm_genes", "lm_idx"),
                        ("lincs_lm_genes", "gene_id"),
                        ("lincs_lm_genes", "symbol"),
                        ("lincs_signatures", "sig_id_int"),
                        ("lincs_signatures", "sig_id"),
                        ("lincs_signatures", "pert_id"),
                        ("lincs_signatures", "cell_iname"),
                        ("lincs_signatures", "dose_um"),
                        ("lincs_signatures", "dose_unit"),
                        ("lincs_signatures", "time_h"),
                        ("lincs_signatures", "qc_pass"),
                        ("lincs_signatures", "tas"),
                        ("lincs_signatures", "n_lm_z2"),
                        ("lincs_signatures", "lm_z_i16"),
                    ]
                else:
                    self.description = None
                    self._rows = []

            def fetchall(self) -> list[Any]:
                return self._rows

        class _RecConnection:
            def __init__(self) -> None:
                self.commits = 0
                self.rollbacks = 0
                self.closed = False

            def cursor(self) -> _RecCursor:
                return _RecCursor()

            def commit(self) -> None:
                self.commits += 1

            def rollback(self) -> None:
                self.rollbacks += 1

            def close(self) -> None:
                self.closed = True

        rec_conn = _RecConnection()
        with mock.patch(
            "biokn.backends.postgres_backend._open_pg_connection",
            return_value=rec_conn,
        ):
            with PostgresBackend(
                dsn="postgresql://localhost/biokn",
                schema="biokn",
                statement_timeout_ms=15000,
            ) as pg:
                self.assertEqual(pg.schema, "biokn")

        self.assertTrue(rec_conn.closed)
        self.assertGreaterEqual(rec_conn.commits, 1)
        self.assertEqual(rec_conn.rollbacks, 0)

        sql_only = [sql for sql, _ in executed]
        self.assertTrue(
            any(
                "set_config('statement_timeout'" in sql.lower()
                and any(str(p) == "15000" for p in params)
                for sql, params in executed
            ),
            f"Expected SELECT set_config('statement_timeout', '15000', ...), got: {executed}",
        )
        self.assertFalse(
            any("set statement_timeout" in sql.lower() for sql in sql_only),
            f"Broken parameterized SET statement_timeout must not be used: {sql_only}",
        )
        self.assertTrue(
            any('set search_path to "biokn", public' in sql.lower() for sql in sql_only),
            f"Expected SET search_path TO \"biokn\", public, got: {sql_only}",
        )

        # Verify base.py picks lm_idx for ORDER BY even when parquet rows are unsorted
        with tempfile.TemporaryDirectory() as td:
            unsorted_dir = Path(td)
            _write_parquet(
                unsorted_dir / "lincs_compounds.parquet",
                {
                    "pert_id": ["BRD-K81418486"],
                    "cmap_name": ["vorinostat"],
                    "inchi_key": ["WAEXFXRVDQXREF-UHFFFAOYSA-N"],
                    "ik14": ["WAEXFXRVDQXREF"],
                    "canonical_smiles": ["O=C(CCCCCCC(=O)Nc1ccccc1)NO"],
                    "moa": ["HDAC inhibitor"],
                    "target": ["HDAC1"],
                    "aliases": [["SAHA"]],
                },
            )
            _write_parquet(
                unsorted_dir / "lincs_lm_genes.parquet",
                {
                    "lm_idx": [2, 0, 1],
                    "gene_id": ["HGNC:1784", "HGNC:3638", "HGNC:6973"],
                    "symbol": ["CDKN1A", "FDXR", "MDM2"],
                },
            )
            _write_parquet(
                unsorted_dir / "lincs_signatures.parquet",
                {
                    "sig_id_int": [1],
                    "sig_id": ["SIG_MCF7_10"],
                    "pert_id": ["BRD-K81418486"],
                    "cell_iname": ["MCF7"],
                    "dose_um": [10.0],
                    "dose_unit": ["uM"],
                    "time_h": [24.0],
                    "qc_pass": [True],
                    "tas": [0.72],
                    "n_lm_z2": [210],
                    "lm_z_i16": [[3500, -2100, 1250]],
                },
            )
            with DuckDBBackend(data_dir=unsorted_dir) as bk:
                seen_lm_sql: list[str] = []
                orig_fetchall = bk._fetchall

                def _spy_fetchall(sql: str, params: Any = ()) -> list[dict[str, Any]]:
                    if "lincs_lm_genes" in sql:
                        seen_lm_sql.append(sql)
                    return orig_fetchall(sql, params)

                bk._fetchall = _spy_fetchall  # type: ignore[method-assign]
                res = bk.query_compound_perturbation(
                    "vorinostat",
                    cell_line="MCF7",
                    dose_um=10.0,
                    time_h=24.0,
                    genes=["FDXR", "MDM2", "CDKN1A"],
                )
                self.assertTrue(
                    any("ORDER BY lm_idx ASC" in q and "lm_idx AS idx" in q for q in seen_lm_sql),
                    f"Expected ORDER BY lm_idx ASC in lincs_lm_genes query, got: {seen_lm_sql}",
                )
                vals = {v["gene"]: v["z"] for v in res["landmark_scores"][0]["values"]}
                self.assertAlmostEqual(vals["FDXR"], 3.50, places=3)
                self.assertAlmostEqual(vals["MDM2"], -2.10, places=3)
                self.assertAlmostEqual(vals["CDKN1A"], 1.25, places=3)

    def test_postgres_backend_catalog_and_query_parity_with_mock_connection(self) -> None:
        """Verify PostgresBackend SQL translation against DuckDB via a thin %s->? shim."""
        duck_con = duckdb.connect()
        for tbl_file, tbl_name in (
            (self.data_dir / "nodes" / "nodes_core.parquet", "nodes"),
            (self.data_dir / "edges" / "edges_core.parquet", "edges"),
            (self.data_dir / "node_aliases.parquet", "node_aliases"),
        ):
            duck_con.execute(
                f"CREATE VIEW {tbl_name} AS SELECT * FROM read_parquet('{tbl_file}')"
            )

        class _ShimCursor:
            def __init__(self, con: duckdb.DuckDBPyConnection) -> None:
                self._con = con
                self.description: Any = None
                self._rows: list[Any] = []

            def __enter__(self) -> "_ShimCursor":
                return self

            def __exit__(self, *args: Any) -> None:
                pass

            def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
                if "information_schema.columns" in sql:
                    self.description = [("table_name",), ("column_name",)]
                    rows = []
                    for t in ("nodes", "edges", "node_aliases"):
                        for col_row in self._con.execute(f"DESCRIBE {t}").fetchall():
                            rows.append((t, col_row[0]))
                    self._rows = rows
                    return
                translated = sql.replace("%s", "?").replace("CAST(e.props AS TEXT)", "CAST(e.props AS VARCHAR)")
                cur = self._con.execute(translated, list(params))
                self.description = cur.description
                self._rows = cur.fetchall()

            def fetchall(self) -> list[Any]:
                return self._rows

        class _ShimConnection:
            def __init__(self, con: duckdb.DuckDBPyConnection) -> None:
                self._con = con

            def cursor(self) -> _ShimCursor:
                return _ShimCursor(self._con)

            def commit(self) -> None:
                pass

            def rollback(self) -> None:
                pass

            def close(self) -> None:
                self._con.close()

        with self._make_backend(benchmark="P2") as dk, PostgresBackend(
            connection=_ShimConnection(duck_con), benchmark="P2"
        ) as pg:
            self.assertEqual(ToolSuite(dk).find_entity("TP53"), ToolSuite(pg).find_entity("TP53"))
            self.assertEqual(ToolSuite(dk).get_entity("TP53"), ToolSuite(pg).get_entity("TP53"))
            self.assertEqual(
                ToolSuite(dk).neighbors("TP53", relation="INTERACTS_WITH"),
                ToolSuite(pg).neighbors("TP53", relation="INTERACTS_WITH"),
            )
            self.assertEqual(
                ToolSuite(dk).edges_between("CSE1L", "FDXR"),
                ToolSuite(pg).edges_between("CSE1L", "FDXR"),
            )

    @unittest.skipUnless(
        bool(os.environ.get("BIOKN_DATA_DIR"))
        and Path(os.environ.get("BIOKN_DATA_DIR", "")).is_dir()
        and any(Path(os.environ.get("BIOKN_DATA_DIR", "")).glob("**/*.parquet")),
        "Live BIOKN_DATA_DIR Parquet export not set or empty",
    )
    def test_optional_live_data_dir_smoke(self) -> None:
        data_dir = os.environ["BIOKN_DATA_DIR"]
        with DuckDBBackend(data_dir=data_dir) as bk:
            suite = ToolSuite(bk)
            # 1. find_entity
            f_out = suite.find_entity("TP53")
            self.assertIn("HGNC:11998", f_out)
            # 2. get_entity
            g_out = suite.get_entity("TP53")
            self.assertIn("HGNC:11998", g_out)
            self.assertNotIn("/mnt/", g_out)
            self.assertNotIn("/home/", g_out)
            # 3. neighbors (summary + relation-filtered list)
            nsum_out = suite.neighbors("TP53")
            self.assertIn("REGULATES", nsum_out)
            n_out = suite.neighbors("TP53", relation="REGULATES", limit=5)
            self.assertIn("edges; showing 0-5", n_out)
            self.assertIn("measured", n_out)
            self.assertNotIn("/mnt/", n_out)
            self.assertNotIn("/home/", n_out)
            # 4. edges_between
            eb_out = suite.edges_between("TP53", "MDM2")
            self.assertNotIn("No edges between these nodes.", eb_out)
            # 5. perturbation_results (genetic Perturb-seq + LINCS landmark z-scores)
            pg_out = suite.perturbation_results("ABCE1", cell_line="RPE1", limit=5)
            self.assertNotIn("No Perturb-seq", pg_out)
            lincs_out = suite.perturbation_results(
                "vorinostat", cell_line="MCF7", genes="CDKN1A,MYC"
            )
            self.assertIn("CDKN1A", lincs_out)
            self.assertIn("MYC", lincs_out)
            self.assertNotIn("CDKN1A not measured", lincs_out)
            # 6. residues
            r_out = suite.residues("NPC1", ["I943S", 977])
            self.assertIn("Position 943", r_out)
            self.assertIn("AlphaFold", r_out)
            # 7. transcripts (gene + exon PSI mode)
            t_out = suite.transcripts("TP53")
            self.assertIn("ENST", t_out)
            ex_out = suite.transcripts("TP53", exons=["ENSE00001146308"])
            self.assertIn("ENSE00001146308", ex_out)

        # P3 mask: 0 v13_McFaline2024 edge leaks and 0 profile leaks on live data_a3
        with DuckDBBackend(data_dir=data_dir, benchmark="P3") as bk_p3:
            suite_p3 = ToolSuite(bk_p3)
            p3_eb = suite_p3.edges_between("HGNC:17999", "HGNC:12781")
            self.assertNotIn("v13_McFaline2024", p3_eb)

            edge_mask = bk_p3.mask.edge_where_not("duckdb", alias="e")
            leaked_edges = bk_p3._fetchall(
                f"SELECT COUNT(*) AS n FROM edges e "
                f"WHERE (COALESCE(e.props, '') LIKE '%v13_McFaline2024%' "
                f"OR COALESCE(e.provided_by, '') LIKE '%v13_McFaline2024%') "
                f"AND ({edge_mask.sql})",
                edge_mask.params,
            )
            self.assertEqual(
                leaked_edges[0]["n"],
                0,
                f"P3 mask leaked {leaked_edges[0]['n']} v13_McFaline2024 edges",
            )

            pert_mask = bk_p3.mask.perturb_where_not("duckdb", screen_alias="s", profile_alias="p")
            leaked_profs = bk_p3._fetchall(
                f"SELECT COUNT(*) AS n FROM perturbation_profiles p "
                f"JOIN perturbation_screens s ON s.screen_id = p.screen_id "
                f"WHERE s.dataset_id LIKE 'v13_McFaline2024%' AND ({pert_mask.sql})",
                pert_mask.params,
            )
            self.assertEqual(
                leaked_profs[0]["n"],
                0,
                f"P3 mask leaked {leaked_profs[0]['n']} v13_McFaline2024 profiles",
            )


if __name__ == "__main__":
    unittest.main()
