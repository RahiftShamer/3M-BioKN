"""Executable Eq. (4) Bayesian reasoning engine: combine, borrow, and chain."""

from biokn.reasoning.borrow import borrow_estimate
from biokn.reasoning.chain import chain_estimate, check_chain_compatibility
from biokn.reasoning.combine import (
    combine_studies,
    frechet_binary_bounds,
    invert_bh_se,
    null_effect_variance,
    wakefield_abf,
    wakefield_log_abf,
)
from biokn.reasoning.query import QueryAnswer, SymbolicQuery
from biokn.reasoning.types import (
    BorrowResult,
    ChainHop,
    ChainResult,
    CombineResult,
    CompatibilityReport,
    DirectEvidence,
    NeighborEvidence,
    StudyEvidence,
)

__all__ = [
    "StudyEvidence",
    "CombineResult",
    "NeighborEvidence",
    "DirectEvidence",
    "BorrowResult",
    "ChainHop",
    "CompatibilityReport",
    "ChainResult",
    "SymbolicQuery",
    "QueryAnswer",
    "wakefield_log_abf",
    "wakefield_abf",
    "invert_bh_se",
    "null_effect_variance",
    "frechet_binary_bounds",
    "combine_studies",
    "borrow_estimate",
    "check_chain_compatibility",
    "chain_estimate",
]
