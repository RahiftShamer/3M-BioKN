"""12-level biological scale partial order (S, <=) and 78-concept scale map s: C -> S."""

from __future__ import annotations

from collections import deque
from enum import Enum

from pydantic import BaseModel

from biokn.schema.entities import Concept


class ScaleRelation(str, Enum):
    """Result of comparing two levels or concepts in the partial order (S, <=)."""

    LT = "LT"
    GT = "GT"
    EQUAL = "EQUAL"
    INCOMPARABLE = "INCOMPARABLE"


class ScaleLevel(BaseModel):
    """One biological scale level in the 12-level poset S."""

    level_id: str
    rank_hint: int
    name: str
    description: str


DEFAULT_SCALE_LEVELS: tuple[ScaleLevel, ...] = (
    ScaleLevel(
        level_id="L1_chemical_group",
        rank_hint=1,
        name="Chemical group and scaffold",
        description="Chemical substructures, functional groups, and molecular scaffolds",
    ),
    ScaleLevel(
        level_id="L2_small_molecule_residue",
        rank_hint=2,
        name="Small molecule, nucleotide, and residue",
        description="Small molecules, drugs, peptides, nucleotides, and individual residues",
    ),
    ScaleLevel(
        level_id="L3_molecular_site_region",
        rank_hint=3,
        name="Molecular site and region",
        description="Sub-molecular sites and regions including exons, UTRs, CDS, uORFs, splice sites, variants, and protein sites/domains",
    ),
    ScaleLevel(
        level_id="L4_macromolecule",
        rank_hint=4,
        name="Transcript and protein",
        description="Full-length transcripts, RNAs, proteins, isoforms, macromolecular structures, antibodies, and transcription factors",
    ),
    ScaleLevel(
        level_id="L5_gene_genomic_region",
        rank_hint=5,
        name="Gene and genomic region",
        description="Genes, gene families, regulatory regions, chromosomes, cytobands, TADs, LADs, CpG islands, repeats, and conserved regions",
    ),
    ScaleLevel(
        level_id="L6_complex_pathway",
        rank_hint=6,
        name="Complex and pathway",
        description="Macromolecular complexes, biological pathways, processes, molecular functions, activities, and gene sets",
    ),
    ScaleLevel(
        level_id="L7_cellular_component",
        rank_hint=7,
        name="Cellular component",
        description="Subcellular compartments and organelles",
    ),
    ScaleLevel(
        level_id="L8_cell",
        rank_hint=8,
        name="Cell",
        description="Cell types, cell lines, subtypes, states, groups, and classes",
    ),
    ScaleLevel(
        level_id="L9_tissue_organ",
        rank_hint=9,
        name="Tissue and organ",
        description="Anatomical tissues, organs, biological samples, and developmental stages",
    ),
    ScaleLevel(
        level_id="L10_individual",
        rank_hint=10,
        name="Individual",
        description="Individuals, cases, diseases, phenotypes, symptoms, side effects, treatments, and measurements",
    ),
    ScaleLevel(
        level_id="L11_population_cohort",
        rank_hint=11,
        name="Population and cohort",
        description="Human populations and epidemiological cohorts",
    ),
    ScaleLevel(
        level_id="L12_environment",
        rank_hint=12,
        name="Environmental exposure",
        description="Exogenous chemical, physical, dietary, and ecological exposures",
    ),
)

# Hasse cover edges: L5_gene_genomic_region and L6_complex_pathway are parallel
# incomparable branches between L4_macromolecule and L7_cellular_component.
DEFAULT_SCALE_COVER_EDGES: tuple[tuple[str, str], ...] = (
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
)

_RAW_CONCEPTS: tuple[tuple[str, str, str, bool], ...] = (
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
    # 25 Broader-Domain Concepts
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
)

DEFAULT_CONCEPTS: tuple[Concept, ...] = tuple(
    Concept(
        concept_id=cid,
        name=cname,
        scale_level_id=lvl,
        is_molecular_domain=is_mol,
    )
    for cid, cname, lvl, is_mol in _RAW_CONCEPTS
)


class ScalePoset:
    """DAG-backed partial order (S, <=) with cycle rejection and concept scale map s."""

    def __init__(
        self,
        levels: tuple[ScaleLevel, ...] = DEFAULT_SCALE_LEVELS,
        cover_edges: tuple[tuple[str, str], ...] = DEFAULT_SCALE_COVER_EDGES,
        concepts: tuple[Concept, ...] = DEFAULT_CONCEPTS,
    ) -> None:
        self.levels: dict[str, ScaleLevel] = {lv.level_id: lv for lv in levels}
        self._adj: dict[str, set[str]] = {lid: set() for lid in self.levels}
        self._tc: dict[str, set[str]] = {lid: set() for lid in self.levels}
        self.concepts: dict[str, Concept] = {}
        self._name_index: dict[str, str] = {}

        for lo, hi in cover_edges:
            self.add_edge(lo, hi)
        for concept in concepts:
            self.register_concept(concept)

    def add_edge(self, lower_level: str, upper_level: str) -> None:
        """Add directed order edge lower_level < upper_level, rejecting any cycle."""
        if lower_level not in self.levels or upper_level not in self.levels:
            raise KeyError(f"Unknown scale level in edge ({lower_level}, {upper_level})")
        if lower_level == upper_level:
            raise ValueError(f"Self-loop rejected in scale poset: {lower_level}")
        if self._is_reachable(upper_level, lower_level):
            raise ValueError(
                f"Cycle detected in scale poset: adding {lower_level} -> {upper_level} "
                "violates antisymmetry"
            )
        self._adj[lower_level].add(upper_level)
        self._recompute_tc()

    def register_concept(self, concept: Concept) -> None:
        if concept.scale_level_id not in self.levels:
            raise KeyError(f"Unknown scale level: {concept.scale_level_id}")
        self.concepts[concept.concept_id] = concept
        self._name_index[concept.name] = concept.concept_id
        if concept.concept_id.startswith("biolink:"):
            self._name_index[concept.concept_id.split(":", 1)[1]] = concept.concept_id

    def _is_reachable(self, start: str, target: str) -> bool:
        visited: set[str] = set()
        queue: deque[str] = deque([start])
        while queue:
            cur = queue.popleft()
            if cur == target:
                return True
            if cur in visited:
                continue
            visited.add(cur)
            queue.extend(self._adj[cur])
        return False

    def _recompute_tc(self) -> None:
        for start in self.levels:
            reachable: set[str] = set()
            queue: deque[str] = deque(self._adj[start])
            while queue:
                nxt = queue.popleft()
                if nxt not in reachable:
                    reachable.add(nxt)
                    queue.extend(self._adj[nxt])
            self._tc[start] = reachable

    def resolve_level(self, identifier: str) -> str:
        """Resolve a level_id, concept_id, or concept name to its canonical scale level_id."""
        if identifier in self.levels:
            return identifier
        if identifier in self.concepts:
            return self.concepts[identifier].scale_level_id
        if identifier in self._name_index:
            return self.concepts[self._name_index[identifier]].scale_level_id
        prefixed = f"biolink:{identifier}"
        if prefixed in self.concepts:
            return self.concepts[prefixed].scale_level_id
        raise KeyError(f"Unknown concept or scale level: {identifier}")

    def compare_levels(self, l1: str, l2: str) -> ScaleRelation:
        """Compare two scale level IDs in (S, <=)."""
        if l1 not in self.levels or l2 not in self.levels:
            raise KeyError(f"Unknown scale levels: {l1}, {l2}")
        if l1 == l2:
            return ScaleRelation.EQUAL
        if l2 in self._tc[l1]:
            return ScaleRelation.LT
        if l1 in self._tc[l2]:
            return ScaleRelation.GT
        return ScaleRelation.INCOMPARABLE

    def compare(self, c1: str, c2: str) -> ScaleRelation:
        """Compare two concepts or scale levels in (S, <=)."""
        return self.compare_levels(self.resolve_level(c1), self.resolve_level(c2))

    def is_cross_scale(self, c1: str, c2: str) -> bool:
        """Return True iff s(c1) != s(c2) (even if incomparable)."""
        return self.resolve_level(c1) != self.resolve_level(c2)

    def verify_poset_axioms(self) -> bool:
        """Verify reflexivity, antisymmetry, and transitivity across all levels."""
        lids = list(self.levels.keys())
        # Reflexivity
        for a in lids:
            if self.compare_levels(a, a) != ScaleRelation.EQUAL:
                return False
        # Antisymmetry
        for a in lids:
            for b in lids:
                if a != b and (b in self._tc[a]) and (a in self._tc[b]):
                    return False
        # Transitivity
        for a in lids:
            for b in self._tc[a]:
                for c in self._tc[b]:
                    if c not in self._tc[a]:
                        return False
        return True


_DEFAULT_POSET = ScalePoset()


def default_scale_poset() -> ScalePoset:
    """Return a fresh copy of the canonical 12-level, 78-concept 3M-BioKN scale poset."""
    return ScalePoset()


def scale_compare(c1: str, c2: str) -> ScaleRelation:
    """Compare two concepts or scale levels using the canonical 3M-BioKN scale poset."""
    return _DEFAULT_POSET.compare(c1, c2)


def is_cross_scale(c1: str, c2: str) -> bool:
    """Check whether two concepts lie on different biological scales."""
    return _DEFAULT_POSET.is_cross_scale(c1, c2)
