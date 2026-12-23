-- 3M-BioKN Schema 002: Release metadata, concept-partitioned nodes, inverted
-- alias index, regimes, relation types, relation-partitioned edges, studies,
-- two-layer relation posteriors (Eq. 2), and batch-closure ingestion audit tables.

SET search_path TO biokn, public;

-- ---------------------------------------------------------------------------
-- 1. Release Metadata
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS biokn_release (
    release_id      TEXT PRIMARY KEY,
    scope           TEXT NOT NULL,
    license         TEXT NOT NULL,
    built_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    schema_version  TEXT NOT NULL DEFAULT '1.0.0',
    meta            JSONB NOT NULL DEFAULT '{}'::jsonb
);

-- ---------------------------------------------------------------------------
-- 2. Concept-Partitioned Entities (nodes) + Inverted Alias Index
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS nodes (
    id              TEXT NOT NULL,
    category        TEXT NOT NULL,
    name            TEXT,
    symbol_v        TEXT,
    biotype_v       TEXT,
    in_taxon_v      TEXT,
    xref            TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[],
    provided_by     TEXT,
    source_license  TEXT,
    props           JSONB NOT NULL DEFAULT '{}'::jsonb,
    PRIMARY KEY (category, id)
) PARTITION BY LIST (category);

CREATE INDEX IF NOT EXISTS idx_nodes_id       ON nodes (id);
CREATE INDEX IF NOT EXISTS idx_nodes_symbol   ON nodes (symbol_v);
CREATE INDEX IF NOT EXISTS idx_nodes_name_lwr ON nodes (lower(name));
CREATE INDEX IF NOT EXISTS idx_nodes_taxon    ON nodes (in_taxon_v);

-- 31 core molecular + S/M partitions
CREATE TABLE IF NOT EXISTS nodes_gene                      PARTITION OF nodes FOR VALUES IN ('Gene');
CREATE TABLE IF NOT EXISTS nodes_protein                   PARTITION OF nodes FOR VALUES IN ('Protein');
CREATE TABLE IF NOT EXISTS nodes_proteinisoform            PARTITION OF nodes FOR VALUES IN ('ProteinIsoform');
CREATE TABLE IF NOT EXISTS nodes_proteinsite               PARTITION OF nodes FOR VALUES IN ('ProteinSite');
CREATE TABLE IF NOT EXISTS nodes_proteinregion             PARTITION OF nodes FOR VALUES IN ('ProteinRegion');
CREATE TABLE IF NOT EXISTS nodes_proteinfeature            PARTITION OF nodes FOR VALUES IN ('ProteinFeature');
CREATE TABLE IF NOT EXISTS nodes_ptm                       PARTITION OF nodes FOR VALUES IN ('PosttranslationalModification');
CREATE TABLE IF NOT EXISTS nodes_macromolecularstructure   PARTITION OF nodes FOR VALUES IN ('MacromolecularStructure');
CREATE TABLE IF NOT EXISTS nodes_transcript                PARTITION OF nodes FOR VALUES IN ('Transcript');
CREATE TABLE IF NOT EXISTS nodes_rna                       PARTITION OF nodes FOR VALUES IN ('RNA');
CREATE TABLE IF NOT EXISTS nodes_exon                      PARTITION OF nodes FOR VALUES IN ('Exon');
CREATE TABLE IF NOT EXISTS nodes_intron                    PARTITION OF nodes FOR VALUES IN ('Intron');
CREATE TABLE IF NOT EXISTS nodes_codingsequence            PARTITION OF nodes FOR VALUES IN ('CodingSequence');
CREATE TABLE IF NOT EXISTS nodes_fiveprimeutr              PARTITION OF nodes FOR VALUES IN ('FivePrimeUTR');
CREATE TABLE IF NOT EXISTS nodes_threeprimeutr             PARTITION OF nodes FOR VALUES IN ('ThreePrimeUTR');
CREATE TABLE IF NOT EXISTS nodes_uorf                      PARTITION OF nodes FOR VALUES IN ('UORF');
CREATE TABLE IF NOT EXISTS nodes_splicesite                PARTITION OF nodes FOR VALUES IN ('SpliceSite');
CREATE TABLE IF NOT EXISTS nodes_smallmolecule             PARTITION OF nodes FOR VALUES IN ('SmallMolecule');
CREATE TABLE IF NOT EXISTS nodes_drug                      PARTITION OF nodes FOR VALUES IN ('Drug');
CREATE TABLE IF NOT EXISTS nodes_molecularentity           PARTITION OF nodes FOR VALUES IN ('MolecularEntity');
CREATE TABLE IF NOT EXISTS nodes_peptide                   PARTITION OF nodes FOR VALUES IN ('Peptide');
CREATE TABLE IF NOT EXISTS nodes_complex                   PARTITION OF nodes FOR VALUES IN ('Complex');
CREATE TABLE IF NOT EXISTS nodes_pathway                   PARTITION OF nodes FOR VALUES IN ('Pathway');
CREATE TABLE IF NOT EXISTS nodes_biologicalprocess         PARTITION OF nodes FOR VALUES IN ('BiologicalProcess');
CREATE TABLE IF NOT EXISTS nodes_molecularfunction         PARTITION OF nodes FOR VALUES IN ('MolecularFunction');
CREATE TABLE IF NOT EXISTS nodes_molecularactivity         PARTITION OF nodes FOR VALUES IN ('MolecularActivity');
CREATE TABLE IF NOT EXISTS nodes_cellularcomponent         PARTITION OF nodes FOR VALUES IN ('CellularComponent');
CREATE TABLE IF NOT EXISTS nodes_cellline                  PARTITION OF nodes FOR VALUES IN ('CellLine');
CREATE TABLE IF NOT EXISTS nodes_celltype                  PARTITION OF nodes FOR VALUES IN ('CellType');
CREATE TABLE IF NOT EXISTS nodes_regulatoryregion          PARTITION OF nodes FOR VALUES IN ('biolink:RegulatoryRegion');
CREATE TABLE IF NOT EXISTS nodes_transcriptionfactor       PARTITION OF nodes FOR VALUES IN ('TranscriptionFactor');
CREATE TABLE IF NOT EXISTS nodes_other                     PARTITION OF nodes DEFAULT;

-- Materialized inverted alias lookup table (eliminates array scans on nodes.xref).
CREATE TABLE IF NOT EXISTS node_aliases (
    alias       TEXT NOT NULL,
    node_id     TEXT NOT NULL,
    category    TEXT NOT NULL,
    rank        SMALLINT NOT NULL DEFAULT 0 CHECK (rank >= 0),
    PRIMARY KEY (alias, node_id, category)
);

CREATE INDEX IF NOT EXISTS idx_node_aliases_lower   ON node_aliases (lower(alias));
CREATE INDEX IF NOT EXISTS idx_node_aliases_node_id ON node_aliases (node_id);

-- ---------------------------------------------------------------------------
-- 3. Regimes (Observational vs Interventional)
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS regimes (
    regime_id       TEXT PRIMARY KEY,
    kind            regime_kind_enum NOT NULL,
    intervention_op TEXT,
    reference_op    TEXT,
    dose_value      DOUBLE PRECISION,
    dose_unit       TEXT,
    duration_hours  DOUBLE PRECISION,
    protocol_meta   JSONB NOT NULL DEFAULT '{}'::jsonb,
    CONSTRAINT chk_regime_obs_int CHECK (
        (kind = 'obs' AND intervention_op IS NULL)
        OR
        (kind <> 'obs' AND intervention_op IS NOT NULL)
    )
);

INSERT INTO regimes (regime_id, kind, intervention_op, reference_op) VALUES
    ('obs',            'obs',             NULL,               NULL),
    ('crispri_kd',     'crispri_kd',      'CRISPRi_guide',    'non_targeting_control'),
    ('crisprko_ko',    'crisprko_ko',     'CRISPRko_sgRNA',   'non_targeting_control'),
    ('shrna_kd',       'shrna_kd',        'shRNA_hairpin',    'scramble_control'),
    ('overexpression', 'overexpression',  'ORF_overexpress',  'empty_vector_control'),
    ('compound_trt',   'compound_trt',    'small_molecule',   'DMSO_vehicle')
ON CONFLICT (regime_id) DO NOTHING;

-- ---------------------------------------------------------------------------
-- 4. Relation Types Vocabulary (with delta_threshold, priors, symmetry)
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS relation_types (
    rel_type         TEXT PRIMARY KEY,
    src_concept      TEXT REFERENCES concepts(concept_id),
    tgt_concept      TEXT REFERENCES concepts(concept_id),
    semantic_kind    semantic_kind_enum NOT NULL DEFAULT 'descriptive',
    is_symmetric     BOOLEAN NOT NULL DEFAULT FALSE,
    output_type      TEXT NOT NULL DEFAULT 'boolean',
    output_unit      TEXT,
    delta_threshold  DOUBLE PRECISION,
    default_prior_pi DOUBLE PRECISION NOT NULL DEFAULT 0.1
                     CHECK (default_prior_pi > 0.0 AND default_prior_pi < 1.0),
    default_prior_w  DOUBLE PRECISION NOT NULL DEFAULT 0.25
                     CHECK (default_prior_w > 0.0),
    domain_spec      JSONB NOT NULL DEFAULT '{}'::jsonb,
    h_definition     TEXT NOT NULL DEFAULT ''
);

INSERT INTO relation_types (
    rel_type, src_concept, tgt_concept, semantic_kind, is_symmetric,
    output_type, output_unit, delta_threshold, default_prior_pi, default_prior_w, h_definition
) VALUES
    ('PERTURBATION_AFFECTS_EXPRESSION', 'Gene', 'Gene', 'interventional', FALSE,
     'real', 'log2fc', 0.25, 0.05, 0.25, '|log2FC| >= delta under perturbation regime'),
    ('PERTURB_UPREGULATES', 'Gene', 'Gene', 'interventional', FALSE,
     'real', 'log2fc', 0.25, 0.05, 0.25, 'log2FC >= delta under perturbation regime'),
    ('PERTURB_DOWNREGULATES', 'Gene', 'Gene', 'interventional', FALSE,
     'real', 'log2fc', 0.25, 0.05, 0.25, 'log2FC <= -delta under perturbation regime'),
    ('CHEMICALINCREASESEXPRESSION', 'SmallMolecule', 'Gene', 'interventional', FALSE,
     'real', 'z_score', 2.0, 0.05, 1.0, 'Compound treatment increases target expression'),
    ('CHEMICALDECREASESEXPRESSION', 'SmallMolecule', 'Gene', 'interventional', FALSE,
     'real', 'z_score', 2.0, 0.05, 1.0, 'Compound treatment decreases target expression'),
    ('REGULATES', 'Gene', 'Gene', 'descriptive', FALSE,
     'real', 'log2fc', 0.25, 0.10, 0.25, 'Source regulates target expression or activity'),
    ('DIRECTLY_PHYSICALLY_INTERACTS_WITH', 'Protein', 'Protein', 'structural', TRUE,
     'boolean', NULL, NULL, 0.05, 0.25, 'Direct physical binding between macromolecules'),
    ('PHYSICALLY_INTERACTS_WITH', 'Protein', 'Protein', 'structural', TRUE,
     'boolean', NULL, NULL, 0.05, 0.25, 'Physical interaction between macromolecules'),
    ('INTERACTS_WITH', 'Gene', 'Gene', 'descriptive', TRUE,
     'boolean', NULL, NULL, 0.05, 0.25, 'Molecular interaction between entities'),
    ('GENETICALLY_INTERACTS_WITH', 'Gene', 'Gene', 'interventional', TRUE,
     'real', 'epistasis_score', 0.1, 0.05, 0.25, 'Non-additive genetic interaction'),
    ('FUNCTIONALLY_ASSOCIATES_WITH', 'Protein', 'Protein', 'predictive', TRUE,
     'real', 'confidence_score', 0.4, 0.10, 0.25, 'Functional association score'),
    ('COESSENTIAL_WITH', 'Gene', 'Gene', 'descriptive', TRUE,
     'real', 'pearson_r', 0.2, 0.05, 0.25, 'Co-essentiality correlation across screens'),
    ('AFFECTS', 'SmallMolecule', 'Protein', 'interventional', FALSE,
     'real', 'pchembl', 5.0, 0.05, 0.5, 'Compound modulates protein target'),
    ('BINDS_TO', 'SmallMolecule', 'Protein', 'structural', FALSE,
     'real', 'pchembl', 5.0, 0.05, 0.5, 'Molecular binding affinity'),
    ('PHOSPHORYLATES', 'Protein', 'Protein', 'interventional', FALSE,
     'boolean', NULL, NULL, 0.05, 0.25, 'Kinase phosphorylates substrate'),
    ('HAS_PART', NULL, NULL, 'structural', FALSE,
     'boolean', NULL, NULL, 0.50, 0.25, 'Part-whole structural containment'),
    ('PART_OF', NULL, NULL, 'structural', FALSE,
     'boolean', NULL, NULL, 0.50, 0.25, 'Inverse part-whole containment'),
    ('LOCATED_IN', NULL, NULL, 'structural', FALSE,
     'boolean', NULL, NULL, 0.20, 0.25, 'Spatial or genomic localization'),
    ('TRANSCRIBED_FROM', 'Transcript', 'Gene', 'structural', FALSE,
     'boolean', NULL, NULL, 0.50, 0.25, 'Transcript transcribed from genomic gene locus'),
    ('TRANSLATES_TO', 'Transcript', 'Protein', 'structural', FALSE,
     'boolean', NULL, NULL, 0.50, 0.25, 'Transcript translates to encoded protein'),
    ('EXPRESSED_IN', 'Gene', 'CellLine', 'descriptive', FALSE,
     'real', 'tpm', 1.0, 0.20, 0.25, 'Expression observed in biological context'),
    ('PARTICIPATES_IN', 'Gene', 'Pathway', 'structural', FALSE,
     'boolean', NULL, NULL, 0.10, 0.25, 'Entity participates in pathway or process'),
    ('IN_COMPLEX_WITH', 'Protein', 'Complex', 'structural', FALSE,
     'boolean', NULL, NULL, 0.10, 0.25, 'Protein is subunit of complex'),
    ('ORTHOLOGOUS_TO', 'Gene', 'Gene', 'structural', TRUE,
     'boolean', NULL, NULL, 0.10, 0.25, 'Cross-species orthology relation'),
    ('PARALOGOUS_TO', 'Gene', 'Gene', 'structural', TRUE,
     'boolean', NULL, NULL, 0.10, 0.25, 'Within-species paralogy relation')
ON CONFLICT (rel_type) DO NOTHING;

-- ---------------------------------------------------------------------------
-- 5. Relation-Partitioned Edges
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS edges (
    edge_id                  BIGINT GENERATED ALWAYS AS IDENTITY,
    source_id                TEXT NOT NULL,
    target_id                TEXT NOT NULL,
    type                     TEXT NOT NULL,
    predicate                TEXT,
    primary_knowledge_source TEXT,
    provided_by              TEXT,
    publications             TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[],
    knowledge_level          TEXT,
    knowledge_mode           TEXT,
    is_predicted             BOOLEAN NOT NULL DEFAULT FALSE,
    is_cross_scale           BOOLEAN NOT NULL DEFAULT FALSE,
    source_license           TEXT,
    has_numeric_evidence     BOOLEAN NOT NULL DEFAULT FALSE,
    props                    JSONB NOT NULL DEFAULT '{}'::jsonb,
    PRIMARY KEY (type, edge_id)
) PARTITION BY LIST (type);

CREATE INDEX IF NOT EXISTS idx_edges_src_pred     ON edges (source_id, is_predicted);
CREATE INDEX IF NOT EXISTS idx_edges_tgt_pred     ON edges (target_id, is_predicted);
CREATE INDEX IF NOT EXISTS idx_edges_src_tgt_pred ON edges (source_id, target_id, is_predicted);
CREATE INDEX IF NOT EXISTS idx_edges_provided_by  ON edges (provided_by);
CREATE INDEX IF NOT EXISTS idx_edges_pks          ON edges (primary_knowledge_source);

CREATE TABLE IF NOT EXISTS edges_perturbation_affects_expression PARTITION OF edges FOR VALUES IN ('PERTURBATION_AFFECTS_EXPRESSION');
CREATE TABLE IF NOT EXISTS edges_perturb_upregulates             PARTITION OF edges FOR VALUES IN ('PERTURB_UPREGULATES');
CREATE TABLE IF NOT EXISTS edges_perturb_downregulates           PARTITION OF edges FOR VALUES IN ('PERTURB_DOWNREGULATES');
CREATE TABLE IF NOT EXISTS edges_chemicalincreasesexpression     PARTITION OF edges FOR VALUES IN ('CHEMICALINCREASESEXPRESSION');
CREATE TABLE IF NOT EXISTS edges_chemicaldecreasesexpression     PARTITION OF edges FOR VALUES IN ('CHEMICALDECREASESEXPRESSION');
CREATE TABLE IF NOT EXISTS edges_regulates                       PARTITION OF edges FOR VALUES IN ('REGULATES');
CREATE TABLE IF NOT EXISTS edges_directly_physically_interacts   PARTITION OF edges FOR VALUES IN ('DIRECTLY_PHYSICALLY_INTERACTS_WITH');
CREATE TABLE IF NOT EXISTS edges_physically_interacts            PARTITION OF edges FOR VALUES IN ('PHYSICALLY_INTERACTS_WITH');
CREATE TABLE IF NOT EXISTS edges_interacts_with                  PARTITION OF edges FOR VALUES IN ('INTERACTS_WITH');
CREATE TABLE IF NOT EXISTS edges_genetically_interacts           PARTITION OF edges FOR VALUES IN ('GENETICALLY_INTERACTS_WITH');
CREATE TABLE IF NOT EXISTS edges_functionally_associates         PARTITION OF edges FOR VALUES IN ('FUNCTIONALLY_ASSOCIATES_WITH');
CREATE TABLE IF NOT EXISTS edges_coessential_with                PARTITION OF edges FOR VALUES IN ('COESSENTIAL_WITH');
CREATE TABLE IF NOT EXISTS edges_affects                         PARTITION OF edges FOR VALUES IN ('AFFECTS');
CREATE TABLE IF NOT EXISTS edges_binds_to                        PARTITION OF edges FOR VALUES IN ('BINDS_TO');
CREATE TABLE IF NOT EXISTS edges_phosphorylates                  PARTITION OF edges FOR VALUES IN ('PHOSPHORYLATES');
CREATE TABLE IF NOT EXISTS edges_has_part                        PARTITION OF edges FOR VALUES IN ('HAS_PART');
CREATE TABLE IF NOT EXISTS edges_part_of                         PARTITION OF edges FOR VALUES IN ('PART_OF');
CREATE TABLE IF NOT EXISTS edges_located_in                      PARTITION OF edges FOR VALUES IN ('LOCATED_IN');
CREATE TABLE IF NOT EXISTS edges_overlaps                        PARTITION OF edges FOR VALUES IN ('OVERLAPS');
CREATE TABLE IF NOT EXISTS edges_transcribed_from                PARTITION OF edges FOR VALUES IN ('TRANSCRIBED_FROM');
CREATE TABLE IF NOT EXISTS edges_translates_to                   PARTITION OF edges FOR VALUES IN ('TRANSLATES_TO');
CREATE TABLE IF NOT EXISTS edges_isoform_of                      PARTITION OF edges FOR VALUES IN ('ISOFORM_OF');
CREATE TABLE IF NOT EXISTS edges_orthologous_to                  PARTITION OF edges FOR VALUES IN ('ORTHOLOGOUS_TO');
CREATE TABLE IF NOT EXISTS edges_paralogous_to                   PARTITION OF edges FOR VALUES IN ('PARALOGOUS_TO');
CREATE TABLE IF NOT EXISTS edges_in_complex_with                 PARTITION OF edges FOR VALUES IN ('IN_COMPLEX_WITH');
CREATE TABLE IF NOT EXISTS edges_in_family                       PARTITION OF edges FOR VALUES IN ('IN_FAMILY');
CREATE TABLE IF NOT EXISTS edges_has_member                      PARTITION OF edges FOR VALUES IN ('HAS_MEMBER');
CREATE TABLE IF NOT EXISTS edges_has_participant                 PARTITION OF edges FOR VALUES IN ('HAS_PARTICIPANT');
CREATE TABLE IF NOT EXISTS edges_participates_in                 PARTITION OF edges FOR VALUES IN ('PARTICIPATES_IN');
CREATE TABLE IF NOT EXISTS edges_actively_involved_in            PARTITION OF edges FOR VALUES IN ('ACTIVELY_INVOLVED_IN');
CREATE TABLE IF NOT EXISTS edges_enables                         PARTITION OF edges FOR VALUES IN ('ENABLES');
CREATE TABLE IF NOT EXISTS edges_expressed_in                    PARTITION OF edges FOR VALUES IN ('EXPRESSED_IN');
CREATE TABLE IF NOT EXISTS edges_subclass_of                     PARTITION OF edges FOR VALUES IN ('SUBCLASS_OF');
CREATE TABLE IF NOT EXISTS edges_is_a                            PARTITION OF edges FOR VALUES IN ('IS_A');
CREATE TABLE IF NOT EXISTS edges_subpathway_of                   PARTITION OF edges FOR VALUES IN ('SUBPATHWAY_OF');
CREATE TABLE IF NOT EXISTS edges_has_input                       PARTITION OF edges FOR VALUES IN ('HAS_INPUT');
CREATE TABLE IF NOT EXISTS edges_has_output                      PARTITION OF edges FOR VALUES IN ('HAS_OUTPUT');
CREATE TABLE IF NOT EXISTS edges_has_substrate                   PARTITION OF edges FOR VALUES IN ('HAS_SUBSTRATE');
CREATE TABLE IF NOT EXISTS edges_occurs_in                       PARTITION OF edges FOR VALUES IN ('OCCURS_IN');
CREATE TABLE IF NOT EXISTS edges_precedes                        PARTITION OF edges FOR VALUES IN ('PRECEDES');
CREATE TABLE IF NOT EXISTS edges_associated_with                 PARTITION OF edges FOR VALUES IN ('ASSOCIATED_WITH');
CREATE TABLE IF NOT EXISTS edges_associates_with                 PARTITION OF edges FOR VALUES IN ('ASSOCIATES_WITH');
CREATE TABLE IF NOT EXISTS edges_correlated_with                 PARTITION OF edges FOR VALUES IN ('CORRELATED_WITH');
CREATE TABLE IF NOT EXISTS edges_chemically_similar_to           PARTITION OF edges FOR VALUES IN ('CHEMICALLY_SIMILAR_TO');
CREATE TABLE IF NOT EXISTS edges_has_sequence_location           PARTITION OF edges FOR VALUES IN ('HAS_SEQUENCE_LOCATION');
CREATE TABLE IF NOT EXISTS edges_related_to_at_instance_level    PARTITION OF edges FOR VALUES IN ('RELATED_TO_AT_INSTANCE_LEVEL');
CREATE TABLE IF NOT EXISTS edges_other                           PARTITION OF edges DEFAULT;

-- ---------------------------------------------------------------------------
-- 6. Studies (Proposition 2 Provenance and Deduplication Identity)
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS studies (
    study_id             TEXT PRIMARY KEY,
    experiment_id        TEXT NOT NULL,
    shared_control_group TEXT NOT NULL DEFAULT 'none',
    primary_source       TEXT NOT NULL,
    publication_id       TEXT,
    evidence_regime      regime_kind_enum NOT NULL DEFAULT 'obs',
    reliability_alpha    DOUBLE PRECISION
                         CHECK (reliability_alpha IS NULL OR (reliability_alpha > 0.0 AND reliability_alpha < 1.0)),
    reliability_beta     DOUBLE PRECISION
                         CHECK (reliability_beta IS NULL OR (reliability_beta > 0.0 AND reliability_beta < 1.0)),
    is_predicted         BOOLEAN NOT NULL DEFAULT FALSE,
    source_license       TEXT,
    meta                 JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS idx_studies_dedup_key ON studies (study_id, experiment_id, shared_control_group);

-- ---------------------------------------------------------------------------
-- 7. Two-Layer Relation Posteriors (Eq. 2: Q_r = (1 - p_r) delta_dagger + p_r Q_r^+)
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS relation_posteriors (
    relation_id           TEXT PRIMARY KEY,
    src_id                TEXT NOT NULL,
    tgt_id                TEXT NOT NULL,
    rel_type              TEXT NOT NULL REFERENCES relation_types(rel_type),
    context_id            TEXT NOT NULL DEFAULT 'global',
    regime_id             TEXT NOT NULL REFERENCES regimes(regime_id),
    p_r                   DOUBLE PRECISION,
    p_r_lower             DOUBLE PRECISION,
    p_r_upper             DOUBLE PRECISION,
    prior_pi              DOUBLE PRECISION NOT NULL DEFAULT 0.1
                          CHECK (prior_pi > 0.0 AND prior_pi < 1.0),
    prior_w               DOUBLE PRECISION NOT NULL DEFAULT 0.25
                          CHECK (prior_w > 0.0),
    q_plus_family         TEXT NOT NULL,
    q_plus_params         JSONB NOT NULL DEFAULT '{}'::jsonb,
    domain_spec           JSONB NOT NULL DEFAULT '{}'::jsonb,
    state                 relation_state_enum NOT NULL DEFAULT 'not_yet_estimated',
    n_independent_studies INT NOT NULL DEFAULT 0 CHECK (n_independent_studies >= 0),
    updated_at            TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT chk_posterior_unestimated CHECK (
        (p_r IS NULL AND q_plus_family = 'unestimated')
        OR
        (p_r IS NOT NULL AND p_r BETWEEN 0.0 AND 1.0 AND q_plus_family <> 'unestimated')
    ),
    CONSTRAINT chk_posterior_interval CHECK (
        (p_r_lower IS NULL OR (p_r_lower BETWEEN 0.0 AND 1.0))
        AND (p_r_upper IS NULL OR (p_r_upper BETWEEN 0.0 AND 1.0))
        AND (p_r_lower IS NULL OR p_r_upper IS NULL OR p_r_lower <= p_r_upper)
    )
);

CREATE INDEX IF NOT EXISTS idx_rel_post_lookup ON relation_posteriors (src_id, rel_type, tgt_id, context_id, regime_id);
CREATE INDEX IF NOT EXISTS idx_rel_post_state  ON relation_posteriors (state);

-- ---------------------------------------------------------------------------
-- 8. Transparent Construction Audit and Quarantine Tables
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS ingestion_batches (
    batch_id          TEXT PRIMARY KEY,
    stage             TEXT NOT NULL,
    source_name       TEXT NOT NULL,
    source_license    TEXT NOT NULL,
    source_total      BIGINT NOT NULL CHECK (source_total >= 0),
    loaded_count      BIGINT NOT NULL CHECK (loaded_count >= 0),
    quarantined_count BIGINT NOT NULL CHECK (quarantined_count >= 0),
    verified_by       TEXT,
    verified_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    meta              JSONB NOT NULL DEFAULT '{}'::jsonb,
    CONSTRAINT chk_batch_closure CHECK (loaded_count + quarantined_count = source_total)
);

CREATE TABLE IF NOT EXISTS ingestion_quarantine (
    quarantine_id   BIGSERIAL PRIMARY KEY,
    batch_id        TEXT NOT NULL REFERENCES ingestion_batches(batch_id) ON DELETE CASCADE,
    source_id       TEXT,
    source_relation TEXT,
    target_id       TEXT,
    assertion_kind  TEXT NOT NULL,
    reason          TEXT NOT NULL,
    routing         TEXT NOT NULL DEFAULT 'hold_for_review',
    raw_payload     JSONB
);

CREATE INDEX IF NOT EXISTS idx_quarantine_batch ON ingestion_quarantine (batch_id);
