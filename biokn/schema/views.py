"""Versioned multi-modal views V_{x,k} and modality map m: V -> M."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from biokn.schema.posterior import RelationState


class Modality(str, Enum):
    """Modality codomain M."""

    TEXT = "text"
    SEQUENCE = "sequence"
    STRUCTURE_2D = "structure_2d"
    STRUCTURE_3D = "structure_3d"
    CHEMICAL = "chemical"
    ALIGNMENT = "alignment"
    IMAGE = "image"
    TABULAR = "tabular"


class OwnerKind(str, Enum):
    """Owner kind x in E U I U C."""

    ENTITY = "entity"
    RELATION = "relation"
    CONCEPT = "concept"


class ViewType(BaseModel):
    """View type k in V with modality mapping m(k) in M."""

    view_type_id: str
    modality: Modality
    representation_space: str
    derivation_map: str | None = None
    description: str = ""


class ViewRecord(BaseModel):
    """Single versioned view record v = (content, source, version) in V_{x,k}."""

    owner_kind: OwnerKind = OwnerKind.ENTITY
    owner_id: str
    view_type_id: str
    source: str
    version: str
    is_predicted: bool = False
    source_license: str | None = None
    content: Any = None
    meta: dict[str, Any] = Field(default_factory=dict)


DEFAULT_VIEW_TYPES: tuple[ViewType, ...] = (
    ViewType(
        view_type_id="name",
        modality=Modality.TEXT,
        representation_space="utf8_string",
        description="Canonical name or symbol view",
    ),
    ViewType(
        view_type_id="text_summary",
        modality=Modality.TEXT,
        representation_space="utf8_prose",
        description="Curated functional summary view",
    ),
    ViewType(
        view_type_id="protein_sequence",
        modality=Modality.SEQUENCE,
        representation_space="aa_fasta_20",
        description="Reviewed amino-acid sequence",
    ),
    ViewType(
        view_type_id="transcript_sequence",
        modality=Modality.SEQUENCE,
        representation_space="nt_fasta_4",
        description="Transcript nucleotide sequence",
    ),
    ViewType(
        view_type_id="rna_secondary_structure",
        modality=Modality.STRUCTURE_2D,
        representation_space="dot_bracket_rna",
        description="RNA secondary structure view",
    ),
    ViewType(
        view_type_id="structure_3d",
        modality=Modality.STRUCTURE_3D,
        representation_space="residue_plddt_rsa_dssp",
        derivation_map="dssp_surface_exposure",
        description="3D protein structural view (experimental PDB or AlphaFold)",
    ),
    ViewType(
        view_type_id="homolog_alignment",
        modality=Modality.ALIGNMENT,
        representation_space="msa_conservation_matrix",
        derivation_map="ortholog_paralog_msa",
        description="Cross-species homologous alignment profile",
    ),
    ViewType(
        view_type_id="smiles",
        modality=Modality.CHEMICAL,
        representation_space="canonical_smiles",
        description="Canonical SMILES representation",
    ),
)


class ViewRegistry:
    """Stores view types m: V -> M and multi-version view sets V_{x,k}.

    Querying an unrecorded (owner, view_type) returns an empty list [] with
    state RelationState.UNKNOWN — never RelationState.DOES_NOT_HOLD (dagger).
    """

    def __init__(self, view_types: tuple[ViewType, ...] = DEFAULT_VIEW_TYPES) -> None:
        self.view_types: dict[str, ViewType] = {vt.view_type_id: vt for vt in view_types}
        self._records: dict[tuple[OwnerKind, str, str], list[ViewRecord]] = {}

    def register_view_type(self, view_type: ViewType) -> None:
        self.view_types[view_type.view_type_id] = view_type

    def modality_of(self, view_type_id: str) -> Modality:
        """Evaluate m(k) in M for view type k."""
        if view_type_id not in self.view_types:
            raise KeyError(f"Unknown view_type_id: {view_type_id}")
        return self.view_types[view_type_id].modality

    def add_view(self, record: ViewRecord) -> None:
        """Add a versioned record to V_{x,k}, preserving multiple versions per (x, k)."""
        if record.view_type_id not in self.view_types:
            raise KeyError(f"Unregistered view_type_id: {record.view_type_id}")
        key = (record.owner_kind, record.owner_id, record.view_type_id)
        bucket = self._records.setdefault(key, [])
        for existing in bucket:
            if existing.source == record.source and existing.version == record.version:
                raise ValueError(
                    f"Duplicate view version for {key}: ({record.source}, {record.version})"
                )
        bucket.append(record)

    def get_views(
        self,
        owner_id: str,
        view_type_id: str,
        owner_kind: OwnerKind = OwnerKind.ENTITY,
    ) -> list[ViewRecord]:
        """Return V_{x,k} as a list of versioned records; returns [] if absent."""
        return list(self._records.get((owner_kind, owner_id, view_type_id), []))

    def get_views_with_state(
        self,
        owner_id: str,
        view_type_id: str,
        owner_kind: OwnerKind = OwnerKind.ENTITY,
    ) -> tuple[list[ViewRecord], RelationState]:
        """Return (V_{x,k}, state) where empty views map to UNKNOWN (never DOES_NOT_HOLD)."""
        records = self.get_views(owner_id, view_type_id, owner_kind=owner_kind)
        if not records:
            return [], RelationState.UNKNOWN
        return records, RelationState.HOLDS
