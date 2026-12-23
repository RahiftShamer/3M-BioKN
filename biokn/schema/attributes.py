"""Unit-level and summary-level attribute models A: a_bar_e^{(h)}(c) = T_h(P(a_e | c))."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, model_validator


class AggLevel(str, Enum):
    """Aggregation level h for summary attributes."""

    SINGLE_CELL = "single_cell"
    SAMPLE = "sample"
    CELL_LINE = "cell_line"
    TISSUE = "tissue"
    ORGAN = "organ"
    INDIVIDUAL = "individual"
    POPULATION = "population"


class SummaryOp(str, Enum):
    """Declared summary functional T_h applied to P(a_e | c)."""

    CONSTANT = "constant"
    MEAN = "mean"
    MEDIAN = "median"
    POSITIVE_FRACTION = "positive_fraction"
    QUANTILE = "quantile"
    SD = "sd"
    IQR = "iqr"
    COUNT = "count"


class AttributeSummary(BaseModel):
    """A summary attribute record distinguishing context, regime, and aggregation level h."""

    entity_id: str
    attr_name: str
    context_id: str = "global"
    regime_id: str = "obs"
    agg_level: AggLevel = AggLevel.SAMPLE
    summary_op: SummaryOp = SummaryOp.MEAN
    value_num: float | None = None
    value_se: float | None = Field(default=None, ge=0.0)
    value_json: Any = None
    unit: str | None = None
    n_units: int | None = Field(default=None, ge=0)
    study_id: str | None = None
    is_observed: bool = True

    def key(self) -> tuple[str, str, str, str, AggLevel, SummaryOp, str | None]:
        return (
            self.entity_id,
            self.attr_name,
            self.context_id,
            self.regime_id,
            self.agg_level,
            self.summary_op,
            self.study_id,
        )


class AttributeStore:
    """In-memory collection of summary attributes preserving distinct aggregation levels."""

    def __init__(self) -> None:
        self._records: dict[
            tuple[str, str, str, str, AggLevel, SummaryOp, str | None],
            AttributeSummary,
        ] = {}

    def add(self, summary: AttributeSummary) -> None:
        self._records[summary.key()] = summary

    def query(
        self,
        entity_id: str,
        attr_name: str | None = None,
        context_id: str | None = None,
        agg_level: AggLevel | None = None,
        regime_id: str | None = None,
    ) -> list[AttributeSummary]:
        results = []
        for rec in self._records.values():
            if rec.entity_id != entity_id:
                continue
            if attr_name is not None and rec.attr_name != attr_name:
                continue
            if context_id is not None and rec.context_id != context_id:
                continue
            if agg_level is not None and rec.agg_level != agg_level:
                continue
            if regime_id is not None and rec.regime_id != regime_id:
                continue
            results.append(rec)
        return results

    def all_records(self) -> list[AttributeSummary]:
        return list(self._records.values())


class ExonPSI(BaseModel):
    """Measured exon Percent Spliced In (PSI), explicitly distinguishing PSI < 0.1 from unmeasured."""

    exon_id: str
    cell_line_id: str
    gene_id: str | None = None
    psi: float = Field(ge=0.0, le=1.0)
    is_measured_low: bool | None = None
    n_replicates: int | None = Field(default=None, ge=0)
    tpm_mean: float | None = Field(default=None, ge=0.0)
    source_name: str = "ENCODE"
    source_license: str = "CC BY 4.0"

    @model_validator(mode="after")
    def _sync_measured_low(self) -> "ExonPSI":
        expected = self.psi < 0.1
        if self.is_measured_low is None:
            self.is_measured_low = expected
        elif self.is_measured_low != expected:
            raise ValueError(
                f"is_measured_low ({self.is_measured_low}) must equal (psi < 0.1) for psi={self.psi}"
            )
        return self
