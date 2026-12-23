-- 3M-BioKN Schema 003: Summary attributes (including measured exon PSI),
-- versioned multi-modal views (M), transcript/exon structures (S),
-- normalized perturbation screens/observations and LINCS L1000 (P),
-- and unsupervised context similarity.

SET search_path TO biokn, public;

-- ---------------------------------------------------------------------------
-- 1. Summary Attributes A (a_bar_e^{(h)}(c) = T_h(P(a_e | c)))
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS entity_attribute_summaries (
    summary_id   BIGSERIAL PRIMARY KEY,
    entity_id    TEXT NOT NULL,
    attr_name    TEXT NOT NULL,
    context_id   TEXT NOT NULL DEFAULT 'global',
    regime_id    TEXT NOT NULL REFERENCES regimes(regime_id),
    agg_level    agg_level_enum NOT NULL,
    summary_op   summary_op_enum NOT NULL,
    value_num    DOUBLE PRECISION,
    value_se     DOUBLE PRECISION,
    value_json   JSONB,
    unit         TEXT,
    n_units      INT CHECK (n_units IS NULL OR n_units >= 0),
    study_id     TEXT REFERENCES studies(study_id),
    is_observed  BOOLEAN NOT NULL DEFAULT TRUE,
    CONSTRAINT uq_entity_attr_summary UNIQUE NULLS NOT DISTINCT (
        entity_id, attr_name, context_id, regime_id, agg_level, summary_op, study_id
    )
);

CREATE INDEX IF NOT EXISTS idx_attr_sum_entity_ctx ON entity_attribute_summaries (entity_id, attr_name, context_id);
CREATE INDEX IF NOT EXISTS idx_attr_sum_agg        ON entity_attribute_summaries (entity_id, agg_level);

-- Measured exon Percent Spliced In (PSI) across ENCODE cell lines.
-- Preserves measured low-inclusion states (PSI < 0.1) distinct from unmeasured exons.
CREATE TABLE IF NOT EXISTS exon_psi (
    exon_id          TEXT NOT NULL,
    cell_line_id     TEXT NOT NULL,
    gene_id          TEXT,
    psi              REAL NOT NULL CHECK (psi >= 0.0 AND psi <= 1.0),
    is_measured_low  BOOLEAN NOT NULL DEFAULT FALSE,
    n_replicates     SMALLINT,
    tpm_mean         REAL,
    source_name      TEXT NOT NULL DEFAULT 'ENCODE',
    source_license   TEXT NOT NULL DEFAULT 'CC BY 4.0',
    PRIMARY KEY (exon_id, cell_line_id),
    CONSTRAINT chk_exon_psi_measured_low CHECK (is_measured_low = (psi < 0.1))
);

CREATE INDEX IF NOT EXISTS idx_exon_psi_cell_line ON exon_psi (cell_line_id, exon_id);
CREATE INDEX IF NOT EXISTS idx_exon_psi_gene      ON exon_psi (gene_id, cell_line_id);

-- ---------------------------------------------------------------------------
-- 2. Versioned Multi-Modal Views (M Layer: V_{x,k}, m: V -> M)
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS view_types (
    view_type_id         TEXT PRIMARY KEY,
    modality             modality_enum NOT NULL,
    representation_space TEXT NOT NULL,
    derivation_map       TEXT,
    description          TEXT NOT NULL DEFAULT ''
);

INSERT INTO view_types (view_type_id, modality, representation_space, derivation_map, description) VALUES
    ('name',                    'text',         'utf8_string',              NULL,                    'Canonical symbol or name view'),
    ('text_summary',            'text',         'utf8_prose',               NULL,                    'Curated functional description view'),
    ('protein_sequence',        'sequence',     'aa_fasta_20',              NULL,                    'Reviewed amino-acid sequence'),
    ('transcript_sequence',     'sequence',     'nt_fasta_4',               NULL,                    'Ensembl transcript cDNA sequence'),
    ('rna_secondary_structure', 'structure_2d', 'dot_bracket_rna',          NULL,                    'RNAcentral 2D dot-bracket secondary structure'),
    ('structure_3d',            'structure_3d', 'residue_plddt_rsa_dssp',   'dssp_surface_exposure', '3D structural view (experimental PDB or predicted AlphaFold)'),
    ('pdb_secondary_structure', 'structure_3d', 'pdb_dssp_segments',        'sifts_pdb_mapping',     'Experimental PDB secondary structure segments'),
    ('homolog_alignment',       'alignment',    'msa_conservation_matrix',  'ortholog_paralog_msa',  'Cross-species homologous alignment profile'),
    ('smiles',                  'chemical',     'canonical_smiles',         NULL,                    'Canonical SMILES chemical line notation')
ON CONFLICT (view_type_id) DO NOTHING;

CREATE TABLE IF NOT EXISTS molecular_views (
    view_id         BIGSERIAL PRIMARY KEY,
    owner_kind      owner_kind_enum NOT NULL DEFAULT 'entity',
    owner_id        TEXT NOT NULL,
    view_type_id    TEXT NOT NULL REFERENCES view_types(view_type_id),
    source          TEXT NOT NULL,
    version         TEXT NOT NULL,
    is_predicted    BOOLEAN NOT NULL DEFAULT FALSE,
    source_license  TEXT,
    seq_text        TEXT,
    ss_text         TEXT,
    plddt_arr       REAL[],
    rsa_arr         REAL[],
    hom_matrix      BYTEA,
    hom_meta        JSONB,
    payload_json    JSONB,
    CONSTRAINT uq_molecular_views_version UNIQUE (owner_kind, owner_id, view_type_id, source, version)
);

CREATE INDEX IF NOT EXISTS idx_mol_views_owner ON molecular_views (owner_kind, owner_id, view_type_id);
CREATE INDEX IF NOT EXISTS idx_mol_views_type  ON molecular_views (view_type_id, owner_id);

CREATE TABLE IF NOT EXISTS protein_features (
    feature_id      BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
    acc             TEXT NOT NULL,
    kind            TEXT NOT NULL,
    ft              TEXT NOT NULL,
    start_pos       INT,
    end_pos         INT,
    position        INT,
    note            TEXT,
    ligand          TEXT,
    residue         TEXT,
    source          TEXT NOT NULL,
    source_license  TEXT
);

CREATE INDEX IF NOT EXISTS idx_protein_features_acc ON protein_features (acc, start_pos, end_pos);
CREATE INDEX IF NOT EXISTS idx_protein_features_pos ON protein_features (acc, position);

-- ---------------------------------------------------------------------------
-- 3. Transcript and Exon Architecture (S Layer)
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS transcripts (
    tid          TEXT PRIMARY KEY,
    ensg         TEXT NOT NULL,
    biotype      TEXT,
    is_canonical BOOLEAN NOT NULL DEFAULT FALSE,
    tsl          SMALLINT,
    exon_count   INT,
    mature_len   INT,
    utr5_len     INT,
    cds_len      INT,
    utr3_len     INT,
    chr          TEXT,
    start_pos    INT,
    end_pos      INT,
    strand       SMALLINT
);

CREATE INDEX IF NOT EXISTS idx_transcripts_ensg ON transcripts (ensg);

CREATE TABLE IF NOT EXISTS exons (
    ense        TEXT PRIMARY KEY,
    ensg        TEXT NOT NULL,
    chr         TEXT,
    start_pos   INT,
    end_pos     INT,
    exon_usage  JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS idx_exons_ensg ON exons (ensg);

CREATE TABLE IF NOT EXISTS transcript_parts (
    part_row_id BIGSERIAL PRIMARY KEY,
    tid         TEXT NOT NULL REFERENCES transcripts(tid),
    part_id     TEXT NOT NULL,
    part_kind   TEXT NOT NULL,
    start_pos   INT NOT NULL,
    end_pos     INT NOT NULL,
    rank        SMALLINT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_transcript_parts_tid  ON transcript_parts (tid, part_kind, rank);
CREATE INDEX IF NOT EXISTS idx_transcript_parts_part ON transcript_parts (part_id);

-- ---------------------------------------------------------------------------
-- 4. Normalized Perturbation Tables (P Layer) and LINCS L1000
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS perturbation_axis (
    gene_idx SMALLINT PRIMARY KEY,
    gene_id  TEXT NOT NULL UNIQUE,
    symbol   TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_pert_axis_symbol ON perturbation_axis (symbol);

CREATE TABLE IF NOT EXISTS perturbation_screens (
    screen_id         SMALLINT PRIMARY KEY,
    dataset_id        TEXT NOT NULL UNIQUE,
    cell_line_id      TEXT NOT NULL,
    regime_kind       regime_kind_enum NOT NULL,
    n_ctrl            INT,
    n_ctrl_de         INT,
    measured_genes    SMALLINT[] NOT NULL DEFAULT ARRAY[]::SMALLINT[],
    tested_genes_5cpm SMALLINT[] NOT NULL DEFAULT ARRAY[]::SMALLINT[],
    ctrl_cpm_mean     REAL[] NOT NULL DEFAULT ARRAY[]::REAL[],
    emp_se_scale      REAL[] NOT NULL DEFAULT ARRAY[]::REAL[],
    source_name       TEXT,
    doi               TEXT,
    source_license    TEXT
);

CREATE INDEX IF NOT EXISTS idx_pert_screens_cell ON perturbation_screens (cell_line_id);

CREATE TABLE IF NOT EXISTS perturbation_profiles (
    profile_id         INT PRIMARY KEY,
    screen_id          SMALLINT NOT NULL REFERENCES perturbation_screens(screen_id),
    perturbed_gene_id  TEXT NOT NULL,
    symbol             TEXT NOT NULL,
    n_cells_pert       INT,
    n_cells_ctrl       INT,
    n_cells_pert_de    INT,
    n_cells_ctrl_de    INT,
    kd_depth           REAL,
    n_sig              INT,
    row_mask_override  JSONB
);

CREATE INDEX IF NOT EXISTS idx_pert_profiles_gene   ON perturbation_profiles (perturbed_gene_id, screen_id);
CREATE INDEX IF NOT EXISTS idx_pert_profiles_symbol ON perturbation_profiles (symbol, screen_id);
CREATE INDEX IF NOT EXISTS idx_pert_profiles_screen ON perturbation_profiles (screen_id, perturbed_gene_id);

-- Compact 8-column int-FK perturbation observations table.
CREATE TABLE IF NOT EXISTS perturbation_observations (
    screen_id   SMALLINT NOT NULL REFERENCES perturbation_screens(screen_id),
    profile_id  INT NOT NULL REFERENCES perturbation_profiles(profile_id),
    target_idx  SMALLINT NOT NULL REFERENCES perturbation_axis(gene_idx),
    log2fc      REAL NOT NULL,
    padj        REAL,
    pval        DOUBLE PRECISION,
    se_est      REAL,
    is_artifact BOOLEAN NOT NULL DEFAULT FALSE,
    PRIMARY KEY (screen_id, profile_id, target_idx)
);

CREATE INDEX IF NOT EXISTS idx_pert_obs_target       ON perturbation_observations (target_idx, screen_id, profile_id);
CREATE INDEX IF NOT EXISTS idx_pert_obs_profile_padj ON perturbation_observations (profile_id, padj);

-- Dense perturbation benchmark matrix preserving 5-state measured-null parity with DuckDB.
CREATE TABLE IF NOT EXISTS perturbation_bench_dense (
    screen_id   SMALLINT NOT NULL REFERENCES perturbation_screens(screen_id),
    profile_id  INTEGER NOT NULL REFERENCES perturbation_profiles(profile_id),
    target_idx  SMALLINT NOT NULL REFERENCES perturbation_axis(gene_idx),
    log2fc      REAL,
    padj        REAL,
    is_artifact BOOLEAN DEFAULT FALSE,
    PRIMARY KEY (screen_id, profile_id, target_idx)
);

CREATE INDEX IF NOT EXISTS idx_pert_dense_profile_target ON perturbation_bench_dense (profile_id, target_idx);
CREATE INDEX IF NOT EXISTS idx_pert_dense_target_screen  ON perturbation_bench_dense (target_idx, screen_id, profile_id);

-- LINCS L1000 compound metadata and 978-landmark quantized signatures (z * 1000).
CREATE TABLE IF NOT EXISTS lincs_compounds (
    pert_id          TEXT PRIMARY KEY,
    cmap_name        TEXT,
    inchi_key        TEXT,
    ik14             TEXT,
    canonical_smiles TEXT,
    moa              TEXT,
    target           TEXT,
    aliases          TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[],
    source_license   TEXT DEFAULT 'Academic-NC'
);

CREATE INDEX IF NOT EXISTS idx_lincs_compounds_cmap ON lincs_compounds (lower(cmap_name));
CREATE INDEX IF NOT EXISTS idx_lincs_compounds_ik14 ON lincs_compounds (ik14);

CREATE TABLE IF NOT EXISTS lincs_signatures (
    sig_id_int     INT PRIMARY KEY,
    sig_id         TEXT NOT NULL UNIQUE,
    pert_id        TEXT NOT NULL REFERENCES lincs_compounds(pert_id),
    cell_iname     TEXT NOT NULL,
    dose_um        REAL,
    dose_unit      TEXT,
    time_h         REAL,
    qc_pass        BOOLEAN NOT NULL DEFAULT TRUE,
    tas            REAL,
    n_lm_z2        SMALLINT,
    lm_z_i16       SMALLINT[] NOT NULL,
    source_license TEXT DEFAULT 'Academic-NC',
    CONSTRAINT chk_lincs_lm_len CHECK (cardinality(lm_z_i16) = 978)
);

CREATE INDEX IF NOT EXISTS idx_lincs_sigs_pert_cell ON lincs_signatures (pert_id, cell_iname);

-- LINCS L1000 978 landmark gene index mapping (lm_idx 0..977 matching lm_z_i16 positions).
CREATE TABLE IF NOT EXISTS lincs_lm_genes (
    lm_idx  SMALLINT PRIMARY KEY,
    gene_id TEXT,
    symbol  TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_lincs_lm_genes_symbol ON lincs_lm_genes (upper(symbol));

-- ---------------------------------------------------------------------------
-- 5. Unsupervised Biological Context Similarity
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS context_similarity (
    ctx_a       TEXT NOT NULL,
    ctx_b       TEXT NOT NULL,
    metric      TEXT NOT NULL,
    similarity  DOUBLE PRECISION NOT NULL,
    distance    DOUBLE PRECISION NOT NULL CHECK (distance >= 0.0),
    source      TEXT NOT NULL DEFAULT 'ENCODE_exon_psi',
    PRIMARY KEY (ctx_a, ctx_b, metric)
);

CREATE INDEX IF NOT EXISTS idx_ctx_sim_a ON context_similarity (ctx_a, metric, distance);
