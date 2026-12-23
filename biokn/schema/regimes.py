"""Observational and interventional regime definitions (Dawid 2021 regime index)."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, model_validator


class RegimeKind(str, Enum):
    """Regime kind partition Gamma = {obs} U Gamma_int."""

    OBS = "obs"
    CRISPRI_KD = "crispri_kd"
    CRISPRKO_KO = "crisprko_ko"
    SHRNA_KD = "shrna_kd"
    OVEREXPRESSION = "overexpression"
    COMPOUND_TRT = "compound_trt"
    GENETIC_VARIANT = "genetic_variant"
    ENVIRONMENTAL = "environmental"

    @property
    def is_observational(self) -> bool:
        return self == RegimeKind.OBS

    @property
    def is_interventional(self) -> bool:
        return self != RegimeKind.OBS


class Regime(BaseModel):
    """A declared regime sigma in Gamma with strict obs vs intervention_op constraint."""

    regime_id: str
    kind: RegimeKind
    intervention_op: str | None = None
    reference_op: str | None = None
    dose_value: float | None = None
    dose_unit: str | None = None
    duration_hours: float | None = None
    protocol_meta: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_obs_vs_int(self) -> "Regime":
        if self.kind == RegimeKind.OBS and self.intervention_op is not None:
            raise ValueError(
                "Observational regime (kind='obs') must not specify an intervention_op"
            )
        if self.kind != RegimeKind.OBS and not self.intervention_op:
            raise ValueError(
                f"Interventional regime (kind='{self.kind.value}') must specify a non-empty intervention_op"
            )
        return self


def interventional_effect(m_int_treatment: float, m_int_reference: float) -> float:
    """Compute interventional contrast Delta_r(c; a, a0) = E^{sigma_a}[Y|c] - E^{sigma_{a0}}[Y|c]."""
    return float(m_int_treatment) - float(m_int_reference)


REGIME_OBS = Regime(regime_id="obs", kind=RegimeKind.OBS)
REGIME_CRISPRI = Regime(
    regime_id="crispri_kd",
    kind=RegimeKind.CRISPRI_KD,
    intervention_op="CRISPRi_guide",
    reference_op="non_targeting_control",
)
REGIME_CRISPRKO = Regime(
    regime_id="crisprko_ko",
    kind=RegimeKind.CRISPRKO_KO,
    intervention_op="CRISPRko_sgRNA",
    reference_op="non_targeting_control",
)
REGIME_COMPOUND = Regime(
    regime_id="compound_trt",
    kind=RegimeKind.COMPOUND_TRT,
    intervention_op="small_molecule",
    reference_op="DMSO_vehicle",
)
