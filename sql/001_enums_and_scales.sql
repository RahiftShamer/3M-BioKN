-- 3M-BioKN Schema 001: Core ENUM types, 12-level scale partial order (S, <=),
-- cycle-prevention trigger, transitive closure view, and 78 canonical concepts.
-- Corresponds to Paper Section 3.1 (Eq. 1-3) and Section 3.2 (12 scale levels).

CREATE SCHEMA IF NOT EXISTS biokn;
SET search_path TO biokn, public;

-- ---------------------------------------------------------------------------
-- 1. Core ENUM Types (8 types)
-- ---------------------------------------------------------------------------

-- Eq. (3) five distinguished status/non-active states plus 'holds' for active holding relations.
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_type t
        JOIN pg_namespace n ON n.oid = t.typnamespace
        WHERE t.typname = 'relation_state_enum' AND n.nspname = current_schema()
    ) THEN
        CREATE TYPE relation_state_enum AS ENUM (
            'holds',
            'does_not_hold',
            'holds_no_effect',
            'outside_domain',
            'not_yet_estimated',
            'unknown'
        );
    END IF;
END
$$;

-- Proposition 3 projection policy for registered relations with unestimated posteriors.
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_type t
        JOIN pg_namespace n ON n.oid = t.typnamespace
        WHERE t.typname = 'unestimated_policy_enum' AND n.nspname = current_schema()
    ) THEN
        CREATE TYPE unestimated_policy_enum AS ENUM (
            'keep',
            'drop',
            'use_prior'
        );
    END IF;
END
$$;

-- Observational vs interventional regime kinds (Dawid 2021 regime index).
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_type t
        JOIN pg_namespace n ON n.oid = t.typnamespace
        WHERE t.typname = 'regime_kind_enum' AND n.nspname = current_schema()
    ) THEN
        CREATE TYPE regime_kind_enum AS ENUM (
            'obs',
            'crispri_kd',
            'crisprko_ko',
            'shrna_kd',
            'overexpression',
            'compound_trt',
            'genetic_variant',
            'environmental'
        );
    END IF;
END
$$;

-- Relation semantic declaration (separated from evidence source regime).
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_type t
        JOIN pg_namespace n ON n.oid = t.typnamespace
        WHERE t.typname = 'semantic_kind_enum' AND n.nspname = current_schema()
    ) THEN
        CREATE TYPE semantic_kind_enum AS ENUM (
            'structural',
            'descriptive',
            'predictive',
            'interventional'
        );
    END IF;
END
$$;

-- Measurement aggregation hierarchy h for summary attributes a_bar^{(h)}(c).
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_type t
        JOIN pg_namespace n ON n.oid = t.typnamespace
        WHERE t.typname = 'agg_level_enum' AND n.nspname = current_schema()
    ) THEN
        CREATE TYPE agg_level_enum AS ENUM (
            'single_cell',
            'sample',
            'cell_line',
            'tissue',
            'organ',
            'individual',
            'population'
        );
    END IF;
END
$$;

-- Summary functional T_h applied to single-unit attribute distribution P(a_e | c).
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_type t
        JOIN pg_namespace n ON n.oid = t.typnamespace
        WHERE t.typname = 'summary_op_enum' AND n.nspname = current_schema()
    ) THEN
        CREATE TYPE summary_op_enum AS ENUM (
            'constant',
            'mean',
            'median',
            'positive_fraction',
            'quantile',
            'sd',
            'iqr',
            'count'
        );
    END IF;
END
$$;

-- Modality codomain M for the view-type map m: V -> M.
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_type t
        JOIN pg_namespace n ON n.oid = t.typnamespace
        WHERE t.typname = 'modality_enum' AND n.nspname = current_schema()
    ) THEN
        CREATE TYPE modality_enum AS ENUM (
            'text',
            'sequence',
            'structure_2d',
            'structure_3d',
            'chemical',
            'alignment',
            'image',
            'tabular'
        );
    END IF;
END
$$;

-- Owner domain x in E U I U C for attached views V_{x,k}.
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_type t
        JOIN pg_namespace n ON n.oid = t.typnamespace
        WHERE t.typname = 'owner_kind_enum' AND n.nspname = current_schema()
    ) THEN
        CREATE TYPE owner_kind_enum AS ENUM (
            'entity',
            'relation',
            'concept'
        );
    END IF;
END
$$;

-- ---------------------------------------------------------------------------
-- 2. 12-Level Scale Partial Order (S, <=)
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS scale_levels (
    level_id    TEXT PRIMARY KEY,
    rank_hint   SMALLINT NOT NULL,
    name        TEXT NOT NULL,
    description TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS scale_order (
    lower_level TEXT NOT NULL REFERENCES scale_levels(level_id),
    upper_level TEXT NOT NULL REFERENCES scale_levels(level_id),
    PRIMARY KEY (lower_level, upper_level),
    CONSTRAINT chk_scale_order_irreflexive CHECK (lower_level <> upper_level)
);

-- Enforce acyclicity of the scale partial order (antisymmetry + transitivity).
CREATE OR REPLACE FUNCTION biokn.fn_scale_order_no_cycle()
RETURNS TRIGGER
LANGUAGE plpgsql
SET search_path = biokn, public
AS $$
DECLARE
    has_path BOOLEAN;
BEGIN
    IF NEW.lower_level = NEW.upper_level THEN
        RAISE EXCEPTION 'Self-loop rejected in scale_order: % -> %', NEW.lower_level, NEW.upper_level
            USING ERRCODE = '23514';
    END IF;

    WITH RECURSIVE reach(node) AS (
        SELECT NEW.upper_level
        UNION
        SELECT so.upper_level
        FROM scale_order so
        JOIN reach r ON so.lower_level = r.node
    )
    SELECT EXISTS (SELECT 1 FROM reach WHERE node = NEW.lower_level)
      INTO has_path;

    IF has_path THEN
        RAISE EXCEPTION 'Cycle detected in scale_order: adding % -> % would violate partial order antisymmetry',
            NEW.lower_level, NEW.upper_level
            USING ERRCODE = '23514';
    END IF;

    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS trg_scale_order_no_cycle ON scale_order;
CREATE TRIGGER trg_scale_order_no_cycle
BEFORE INSERT OR UPDATE ON scale_order
FOR EACH ROW
EXECUTE FUNCTION biokn.fn_scale_order_no_cycle();

-- Populate all 12 biological scale levels (Paper Section 3.2).
INSERT INTO scale_levels (level_id, rank_hint, name, description) VALUES
    ('L1_chemical_group',          1,  'Chemical group and scaffold',
     'Chemical substructures, functional groups, and Murcko molecular scaffolds'),
    ('L2_small_molecule_residue',  2,  'Small molecule, nucleotide, and residue',
     'Small molecules, drugs, peptides, nucleotides, and individual amino-acid residues'),
    ('L3_molecular_site_region',   3,  'Molecular site and region',
     'Sub-molecular sites and regions including exons, introns, UTRs, CDS, uORFs, splice sites, variants, and protein domains/sites'),
    ('L4_macromolecule',           4,  'Transcript and protein',
     'Full-length transcripts, RNAs, proteins, protein isoforms, macromolecular structures, antibodies, and transcription factors'),
    ('L5_gene_genomic_region',     5,  'Gene and genomic region',
     'Genes, gene families, regulatory regions, chromosomes, cytobands, TAD boundaries, LADs, CpG islands, repeats, and conserved regions'),
    ('L6_complex_pathway',         6,  'Complex and pathway',
     'Macromolecular complexes, biological pathways, biological processes, molecular functions, activities, and gene sets'),
    ('L7_cellular_component',      7,  'Cellular component',
     'Subcellular compartments, organelles, and macromolecular cellular structures'),
    ('L8_cell',                    8,  'Cell',
     'Cell types, cell lines, cell subtypes, cell states, cell groups, and cell classes'),
    ('L9_tissue_organ',            9,  'Tissue and organ',
     'Anatomical tissues, organs, biological samples, and developmental stages'),
    ('L10_individual',             10, 'Individual',
     'Individual organisms/cases, diseases, phenotypes, symptoms, side effects, treatments, clinical measurements, and observations'),
    ('L11_population_cohort',      11, 'Population and cohort',
     'Human populations, clinical studies, and epidemiological cohorts'),
    ('L12_environment',            12, 'Environmental exposure',
     'Exogenous chemical, physical, dietary, and ecological exposures')
ON CONFLICT (level_id) DO NOTHING;

-- Hasse diagram cover edges.
-- Crucially, L5_gene_genomic_region and L6_complex_pathway are parallel branches
-- between L4_macromolecule and L7_cellular_component, making Pathway and Chromosome
-- formally INCOMPARABLE (Paper Section 3.1).
INSERT INTO scale_order (lower_level, upper_level) VALUES
    ('L1_chemical_group',         'L2_small_molecule_residue'),
    ('L2_small_molecule_residue', 'L3_molecular_site_region'),
    ('L3_molecular_site_region',  'L4_macromolecule'),
    ('L4_macromolecule',          'L5_gene_genomic_region'),
    ('L4_macromolecule',          'L6_complex_pathway'),
    ('L5_gene_genomic_region',    'L7_cellular_component'),
    ('L6_complex_pathway',        'L7_cellular_component'),
    ('L7_cellular_component',     'L8_cell'),
    ('L8_cell',                   'L9_tissue_organ'),
    ('L9_tissue_organ',           'L10_individual'),
    ('L10_individual',            'L11_population_cohort'),
    ('L11_population_cohort',     'L12_environment')
ON CONFLICT (lower_level, upper_level) DO NOTHING;

-- Strict transitive closure view (<) over scale_order.
CREATE OR REPLACE VIEW scale_order_tc AS
WITH RECURSIVE tc(lower_level, upper_level, depth) AS (
    SELECT lower_level, upper_level, 1
    FROM scale_order
    UNION
    SELECT tc.lower_level, so.upper_level, tc.depth + 1
    FROM tc
    JOIN scale_order so ON tc.upper_level = so.lower_level
    WHERE tc.depth < 32
)
SELECT lower_level, upper_level, MIN(depth) AS min_depth
FROM tc
GROUP BY lower_level, upper_level;

-- ---------------------------------------------------------------------------
-- 3. Concept Registry (78 Concepts: 53 Molecular Domain + 25 Broader Domain)
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS concepts (
    concept_id          TEXT PRIMARY KEY,
    name                TEXT NOT NULL,
    scale_level_id      TEXT NOT NULL REFERENCES scale_levels(level_id),
    is_molecular_domain BOOLEAN NOT NULL DEFAULT FALSE,
    attr_schema         JSONB NOT NULL DEFAULT '{}'::jsonb
);

INSERT INTO concepts (concept_id, name, scale_level_id, is_molecular_domain) VALUES
    -- 53 Molecular-Domain Concepts
    -- L1 (1)
    ('biolink:ChemicalEntity',                  'Scaffold',                      'L1_chemical_group',         TRUE),
    -- L2 (6)
    ('SmallMolecule',                           'SmallMolecule',                 'L2_small_molecule_residue', TRUE),
    ('Drug',                                    'Drug',                          'L2_small_molecule_residue', TRUE),
    ('DrugClass',                               'DrugClass',                     'L2_small_molecule_residue', TRUE),
    ('PharmacologicClass',                      'PharmacologicClass',            'L2_small_molecule_residue', TRUE),
    ('Peptide',                                 'Peptide',                       'L2_small_molecule_residue', TRUE),
    ('MolecularEntity',                         'MolecularEntity',               'L2_small_molecule_residue', TRUE),
    -- L3 (22)
    ('Exon',                                    'Exon',                          'L3_molecular_site_region',  TRUE),
    ('Intron',                                  'Intron',                        'L3_molecular_site_region',  TRUE),
    ('CodingSequence',                          'CodingSequence',                'L3_molecular_site_region',  TRUE),
    ('FivePrimeUTR',                            'FivePrimeUTR',                  'L3_molecular_site_region',  TRUE),
    ('ThreePrimeUTR',                           'ThreePrimeUTR',                 'L3_molecular_site_region',  TRUE),
    ('UORF',                                    'UORF',                          'L3_molecular_site_region',  TRUE),
    ('IRES',                                    'IRES',                          'L3_molecular_site_region',  TRUE),
    ('StartCodon',                              'StartCodon',                    'L3_molecular_site_region',  TRUE),
    ('StopCodon',                               'StopCodon',                     'L3_molecular_site_region',  TRUE),
    ('SpliceSite',                              'SpliceSite',                    'L3_molecular_site_region',  TRUE),
    ('BranchSite',                              'BranchSite',                    'L3_molecular_site_region',  TRUE),
    ('PolyASiteCluster',                        'PolyASiteCluster',              'L3_molecular_site_region',  TRUE),
    ('biolink:TranscriptionStartSite',          'TranscriptionStartSite',        'L3_molecular_site_region',  TRUE),
    ('biolink:TranscriptionTerminationSite',    'TranscriptionTerminationSite',  'L3_molecular_site_region',  TRUE),
    ('RnaEditingSite',                          'RnaEditingSite',                'L3_molecular_site_region',  TRUE),
    ('RnaModificationSite',                     'RnaModificationSite',           'L3_molecular_site_region',  TRUE),
    ('ProteinSite',                             'ProteinSite',                   'L3_molecular_site_region',  TRUE),
    ('ProteinRegion',                           'ProteinRegion',                 'L3_molecular_site_region',  TRUE),
    ('ProteinFeature',                          'ProteinFeature',                'L3_molecular_site_region',  TRUE),
    ('PosttranslationalModification',           'PosttranslationalModification', 'L3_molecular_site_region',  TRUE),
    ('biolink:TranscriptionFactorBindingSite',  'TranscriptionFactorBindingSite','L3_molecular_site_region',  TRUE),
    ('UTRElement',                              'UTRElement',                    'L3_molecular_site_region',  TRUE),
    -- L4 (8)
    ('Transcript',                              'Transcript',                    'L4_macromolecule',          TRUE),
    ('RNA',                                     'RNA',                           'L4_macromolecule',          TRUE),
    ('Protein',                                 'Protein',                       'L4_macromolecule',          TRUE),
    ('ProteinIsoform',                          'ProteinIsoform',                'L4_macromolecule',          TRUE),
    ('MacromolecularStructure',                 'MacromolecularStructure',       'L4_macromolecule',          TRUE),
    ('Antibody',                                'Antibody',                      'L4_macromolecule',          TRUE),
    ('TranscriptionFactor',                     'TranscriptionFactor',           'L4_macromolecule',          TRUE),
    ('ProteinFamily',                           'ProteinFamily',                 'L4_macromolecule',          TRUE),
    -- L5 molecular (3)
    ('Gene',                                    'Gene',                          'L5_gene_genomic_region',    TRUE),
    ('GeneFamily',                              'GeneFamily',                    'L5_gene_genomic_region',    TRUE),
    ('biolink:RegulatoryRegion',                'RegulatoryRegion',              'L5_gene_genomic_region',    TRUE),
    -- L6 (6)
    ('Complex',                                 'Complex',                       'L6_complex_pathway',        TRUE),
    ('Pathway',                                 'Pathway',                       'L6_complex_pathway',        TRUE),
    ('BiologicalProcess',                       'BiologicalProcess',             'L6_complex_pathway',        TRUE),
    ('MolecularFunction',                       'MolecularFunction',             'L6_complex_pathway',        TRUE),
    ('MolecularActivity',                       'MolecularActivity',             'L6_complex_pathway',        TRUE),
    ('GeneSet',                                 'GeneSet',                       'L6_complex_pathway',        TRUE),
    -- L7 (1)
    ('CellularComponent',                       'CellularComponent',             'L7_cellular_component',     TRUE),
    -- L8 (6)
    ('CellType',                                'CellType',                      'L8_cell',                   TRUE),
    ('CellLine',                                'CellLine',                      'L8_cell',                   TRUE),
    ('CellSubtype',                             'CellSubtype',                   'L8_cell',                   TRUE),
    ('CellState',                               'CellState',                     'L8_cell',                   TRUE),
    ('CellGroup',                               'CellGroup',                     'L8_cell',                   TRUE),
    ('CellClass',                               'CellClass',                     'L8_cell',                   TRUE),

    -- 25 Broader-Domain Concepts (registered in scale ontology; excluded from public molecular release rows)
    -- L3 broader (1)
    ('Variant',                                 'Variant',                       'L3_molecular_site_region',  FALSE),
    -- L5 broader (12)
    ('Chromosome',                              'Chromosome',                    'L5_gene_genomic_region',    FALSE),
    ('biolink:Cytoband',                        'Cytoband',                      'L5_gene_genomic_region',    FALSE),
    ('Assembly',                                'Assembly',                      'L5_gene_genomic_region',    FALSE),
    ('TADBoundary',                             'TADBoundary',                   'L5_gene_genomic_region',    FALSE),
    ('LaminaAssociatedDomain',                  'LaminaAssociatedDomain',        'L5_gene_genomic_region',    FALSE),
    ('CpGIsland',                               'CpGIsland',                     'L5_gene_genomic_region',    FALSE),
    ('ConservedRegion',                         'ConservedRegion',               'L5_gene_genomic_region',    FALSE),
    ('RepeatRegion',                            'RepeatRegion',                  'L5_gene_genomic_region',    FALSE),
    ('TandemRepeat',                            'TandemRepeat',                  'L5_gene_genomic_region',    FALSE),
    ('RepeatName',                              'RepeatName',                    'L5_gene_genomic_region',    FALSE),
    ('RepeatFamily',                            'RepeatFamily',                  'L5_gene_genomic_region',    FALSE),
    ('RepeatClass',                             'RepeatClass',                   'L5_gene_genomic_region',    FALSE),
    -- L9 broader (3)
    ('Anatomy',                                 'Anatomy',                       'L9_tissue_organ',           FALSE),
    ('Sample',                                  'Sample',                        'L9_tissue_organ',           FALSE),
    ('DevelopmentalStage',                      'DevelopmentalStage',            'L9_tissue_organ',           FALSE),
    -- L10 broader (8)
    ('Case',                                    'Case',                          'L10_individual',            FALSE),
    ('Disease',                                 'Disease',                       'L10_individual',            FALSE),
    ('Phenotype',                               'Phenotype',                     'L10_individual',            FALSE),
    ('Symptom',                                 'Symptom',                       'L10_individual',            FALSE),
    ('SideEffect',                              'SideEffect',                    'L10_individual',            FALSE),
    ('Treatment',                               'Treatment',                     'L10_individual',            FALSE),
    ('Measurement',                             'Measurement',                   'L10_individual',            FALSE),
    ('LiteratureObservation',                   'LiteratureObservation',         'L10_individual',            FALSE),
    -- L11 broader (1)
    ('Cohort',                                  'Cohort',                        'L11_population_cohort',     FALSE)
ON CONFLICT (concept_id) DO NOTHING;

-- ---------------------------------------------------------------------------
-- 4. Scale Comparison and Cross-Scale Functions
-- ---------------------------------------------------------------------------

CREATE OR REPLACE FUNCTION biokn.resolve_scale_level(identifier TEXT)
RETURNS TEXT
LANGUAGE plpgsql
STABLE
SET search_path = biokn, public
AS $$
DECLARE
    lvl TEXT;
BEGIN
    SELECT level_id INTO lvl
    FROM scale_levels
    WHERE level_id = identifier;
    IF FOUND THEN
        RETURN lvl;
    END IF;

    SELECT scale_level_id INTO lvl
    FROM concepts
    WHERE concept_id = identifier
       OR name = identifier
       OR concept_id = 'biolink:' || identifier
    LIMIT 1;
    IF FOUND THEN
        RETURN lvl;
    END IF;

    RAISE EXCEPTION 'Unknown concept or scale level: %', identifier
        USING ERRCODE = '22023';
END;
$$;

CREATE OR REPLACE FUNCTION biokn.scale_compare(c1 TEXT, c2 TEXT)
RETURNS TEXT
LANGUAGE plpgsql
STABLE
SET search_path = biokn, public
AS $$
DECLARE
    l1 TEXT;
    l2 TEXT;
BEGIN
    l1 := biokn.resolve_scale_level(c1);
    l2 := biokn.resolve_scale_level(c2);

    IF l1 = l2 THEN
        RETURN 'EQUAL';
    END IF;

    IF EXISTS (
        SELECT 1 FROM scale_order_tc
        WHERE lower_level = l1 AND upper_level = l2
    ) THEN
        RETURN 'LT';
    END IF;

    IF EXISTS (
        SELECT 1 FROM scale_order_tc
        WHERE lower_level = l2 AND upper_level = l1
    ) THEN
        RETURN 'GT';
    END IF;

    RETURN 'INCOMPARABLE';
END;
$$;

CREATE OR REPLACE FUNCTION biokn.is_cross_scale(c1 TEXT, c2 TEXT)
RETURNS BOOLEAN
LANGUAGE plpgsql
STABLE
SET search_path = biokn, public
AS $$
BEGIN
    RETURN biokn.resolve_scale_level(c1) <> biokn.resolve_scale_level(c2);
END;
$$;
