"""Community research extensions for lab-ask-why (L6 epistemic co-scientist).

Modules:
- crux_tournament: Elo Hypothesis Tournament & EVSI Crux-Experiment Synthesizer (Idea #01).
- precursor_ghost_guard: Analytical Precursor Ghost-Peak Deconvolver (Idea #02).
"""

from __future__ import annotations

from .crux_tournament import (
    CandidatePerturbation,
    CruxSelectionResult,
    EvidenceSnippet,
    MechanisticHypothesis,
    compute_perturbation_evsi,
    elo_to_prior,
    run_elo_hypothesis_tournament,
    select_naive_bm25_experiment,
    synthesize_crux_experiment,
)
from .crux_tournament import (
    run_benchmark as run_crux_tournament_benchmark,
)
from .precursor_ghost_guard import (
    GhostDeconvolutionResult,
    deconvolve_precursor_ghosts,
    naive_peak_match_claim,
    nnls_solve,
)
from .precursor_ghost_guard import (
    run_benchmark as run_precursor_ghost_benchmark,
)
from .formal_law_discovery import (
    AsymptoticGateSpec,
    BuckinghamPiBasis,
    Dim7,
    LawDiscoveryReport,
    PhysicalVariable,
    PiGroupSpec,
    SymbolicDimExpr,
    check_expr_dim,
    compute_buckingham_pi_basis,
    datum_refutes_law_scaled,
    design_crux_experiment,
    dim_div,
    dim_mul,
    dim_pow,
    discover_physical_law,
    is_dimensionless,
    run_try_again_elimination_scaled,
)

__all__ = [
    "AsymptoticGateSpec",
    "BuckinghamPiBasis",
    "CandidatePerturbation",
    "CruxSelectionResult",
    "Dim7",
    "EvidenceSnippet",
    "GhostDeconvolutionResult",
    "LawDiscoveryReport",
    "MechanisticHypothesis",
    "PhysicalVariable",
    "PiGroupSpec",
    "SymbolicDimExpr",
    "check_expr_dim",
    "compute_buckingham_pi_basis",
    "compute_perturbation_evsi",
    "datum_refutes_law_scaled",
    "deconvolve_precursor_ghosts",
    "design_crux_experiment",
    "dim_div",
    "dim_mul",
    "dim_pow",
    "discover_physical_law",
    "elo_to_prior",
    "is_dimensionless",
    "naive_peak_match_claim",
    "nnls_solve",
    "run_crux_tournament_benchmark",
    "run_elo_hypothesis_tournament",
    "run_precursor_ghost_benchmark",
    "run_try_again_elimination_scaled",
    "select_naive_bm25_experiment",
    "synthesize_crux_experiment",
]
