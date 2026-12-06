"""Unit, Lean-parity, CruxDOE, CLI, and >=200x benchmark tests for `formal_law_discovery`."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from community_extensions.formal_law_discovery import (  # noqa: E402
    DIM_ZERO,
    SI_BOLTZMANN_KB,
    SI_ENERGY_MOLAR,
    SI_FIRST_ORDER_RATE,
    SI_GAS_CONST_R,
    SI_LENGTH,
    SI_MOLAR_CONC,
    SI_MOLAR_RATE,
    SI_PLANCK_H,
    SI_PRESSURE,
    SI_TEMP,
    AsymptoticGateSpec,
    Dim7,
    PhysicalVariable,
    SymbolicDimExpr,
    check_expr_dim,
    compute_buckingham_pi_basis,
    datum_refutes_law_scaled,
    dim_div,
    dim_mul,
    dim_pow,
    discover_physical_law,
    estimate_raw_symbolic_grammar_size,
    is_dimensionless,
    passes_asymptotic_gate,
    run_try_again_elimination_scaled,
)


def _load_bench_module():
    bench_path = REPO_ROOT / "benchmarks" / "formal_law_discovery_bench.py"
    spec = importlib.util.spec_from_file_location("formal_law_discovery_bench", bench_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["formal_law_discovery_bench"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_dim7_algebra_abelian_invariants_and_type_guards() -> None:
    d_a = SI_ENERGY_MOLAR
    d_b = SI_GAS_CONST_R
    d_c = SI_TEMP

    # Abelian group invariants matching LabAskWhyLean theorems
    assert dim_mul(d_a, d_b) == dim_mul(d_b, d_a)
    assert dim_mul(dim_mul(d_a, d_b), d_c) == dim_mul(d_a, dim_mul(d_b, d_c))
    assert is_dimensionless(dim_div(d_a, d_a)) is True
    assert is_dimensionless(dim_pow(d_a, 0)) is True
    assert dim_pow(dim_mul(d_a, d_b), -2) == dim_mul(dim_pow(d_a, -2), dim_pow(d_b, -2))
    assert is_dimensionless(d_a) is False

    with pytest.raises(TypeError):
        Dim7(m=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        dim_pow(d_a, True)  # type: ignore[arg-type]


def test_check_expr_dim_rejects_transcendental_dimensional_args_and_inhomogeneous_sums() -> None:
    # Valid Arrhenius exponent: -Ea / (R * T) -> dimensionless -> exp(...) is dimensionless
    arrhenius_arg = SymbolicDimExpr(
        "div",
        left=SymbolicDimExpr("var", 0, SI_ENERGY_MOLAR),
        right=SymbolicDimExpr(
            "mul",
            left=SymbolicDimExpr("var", 1, SI_GAS_CONST_R),
            right=SymbolicDimExpr("var", 2, SI_TEMP),
        ),
    )
    assert check_expr_dim(arrhenius_arg) == DIM_ZERO
    assert check_expr_dim(SymbolicDimExpr("exp", left=arrhenius_arg)) == DIM_ZERO

    # Transcendental arguments with non-zero SI dimensions must be rejected (`None`)
    for bad_op, bad_dim in (
        ("exp", SI_TEMP),
        ("log", SI_MOLAR_CONC),
        ("sin", SI_LENGTH),
        ("cos", SI_PRESSURE),
    ):
        assert check_expr_dim(SymbolicDimExpr(bad_op, left=SymbolicDimExpr("var", 0, bad_dim))) is None

    # Inhomogeneous addition / subtraction must be rejected (`inhomogeneous_sum_denied`)
    assert (
        check_expr_dim(
            SymbolicDimExpr(
                "add",
                left=SymbolicDimExpr("var", 0, SI_ENERGY_MOLAR),
                right=SymbolicDimExpr("var", 1, SI_TEMP),
            )
        )
        is None
    )
    assert (
        check_expr_dim(
            SymbolicDimExpr(
                "sub",
                left=SymbolicDimExpr("var", 0, SI_MOLAR_RATE),
                right=SymbolicDimExpr("var", 1, SI_MOLAR_CONC),
            )
        )
        is None
    )

    # Homogeneous addition S + K_m preserves SI_MOLAR_CONC
    assert (
        check_expr_dim(
            SymbolicDimExpr(
                "add",
                left=SymbolicDimExpr("var", 0, SI_MOLAR_CONC),
                right=SymbolicDimExpr("var", 1, SI_MOLAR_CONC),
            )
        )
        == SI_MOLAR_CONC
    )


def test_buckingham_pi_integer_nullspace_eyring_scale_and_out_of_span_rejection() -> None:
    eyring_vars = (
        PhysicalVariable("h", SI_PLANCK_H, 0.5, 2.0),
        PhysicalVariable("k_B", SI_BOLTZMANN_KB, 0.8, 2.0),
        PhysicalVariable("R", SI_GAS_CONST_R, 8.0, 8.5),
        PhysicalVariable("T", SI_TEMP, 280.0, 420.0),
        PhysicalVariable("DeltaG", SI_ENERGY_MOLAR, 4000.0, 12000.0),
    )
    basis = compute_buckingham_pi_basis(
        eyring_vars,
        "k_rate",
        SI_FIRST_ORDER_RATE,
        pivot_priority_indices=(0, 1, 2, 3),
    )
    assert basis.matrix_rank == 4
    assert basis.nullity == 1
    assert basis.format_y_scale() == "h^-1 * k_B * T"
    assert len(basis.pi_groups) == 1
    assert basis.pi_groups[0].format_monomial() == "(DeltaG) / (R * T)"
    assert estimate_raw_symbolic_grammar_size(5, max_depth=3) > 1_000_000

    # Verify every generated Pi group is strictly dimensionless in Z^7
    for pg in basis.pi_groups:
        acc = DIM_ZERO
        for v_spec, exp_int in zip(eyring_vars, pg.exponents):
            acc = dim_mul(acc, dim_pow(v_spec.dim, exp_int))
        assert is_dimensionless(acc) is True

    # Out-of-span target (luminous intensity / electric current not spanned by concentrations)
    with pytest.raises(ValueError, match="outside the SI dimensional span"):
        compute_buckingham_pi_basis(
            (PhysicalVariable("S", SI_MOLAR_CONC), PhysicalVariable("K_m", SI_MOLAR_CONC)),
            "bad_current",
            Dim7(i=1),
        )


def test_asymptotic_gate_rejects_nonzero_boundary_negativity_and_wrong_monotonicity() -> None:
    mm_vars = (
        PhysicalVariable("V_max", SI_MOLAR_RATE, 0.5, 4.0),
        PhysicalVariable("K_m", SI_MOLAR_CONC, 0.2, 2.0),
        PhysicalVariable("S", SI_MOLAR_CONC, 0.05, 3.0),
    )
    basis = compute_buckingham_pi_basis(mm_vars, "v", SI_MOLAR_RATE, pivot_priority_indices=(0, 1))
    gate = AsymptoticGateSpec(
        zero_limit_vars=("S",),
        require_positive=True,
        monotonicity={"S": "increasing"},
    )

    # Valid Michaelis-Menten passes
    assert passes_asymptotic_gate(basis, lambda X: X[:, 0] * X[:, 2] / (X[:, 1] + X[:, 2]), gate) is True
    # Constant offset violates lim_{S -> 0+} v = 0
    assert passes_asymptotic_gate(basis, lambda X: X[:, 0] * (0.2 + X[:, 2] / X[:, 1]), gate) is False
    # Negative rate violates positivity
    assert passes_asymptotic_gate(basis, lambda X: -X[:, 0] * X[:, 2] / (X[:, 1] + X[:, 2]), gate) is False
    # Decreasing in S violates monotonicity={"S": "increasing"}
    assert passes_asymptotic_gate(basis, lambda X: X[:, 0] * X[:, 2] / (X[:, 1] + X[:, 2] ** 3), gate) is False


def test_monotonic_popperean_falsification_and_active_crux_doe_discrimination() -> None:
    # 1. Direct check of monotonic elimination (`falsified_law_eliminated_monotonically`)
    assert datum_refutes_law_scaled(100, 10, 500, 550) is True
    assert datum_refutes_law_scaled(100, 10, 95, 108) is False

    preds = {
        (1, 0): (96, 104),
        (1, 1): (195, 205),
        (2, 0): (400, 420),  # refuted at round 0!
        (2, 1): (198, 202),  # matches round 1, but MUST stay permanently eliminated!
        (3, 0): (97, 103),
        (3, 1): (50, 60),    # refuted at round 1!
    }
    obs_round0 = [(0, 100, 8)]
    obs_all = [(0, 100, 8), (1, 200, 8)]
    s0 = run_try_again_elimination_scaled([1, 2, 3], obs_round0, preds)
    s1 = run_try_again_elimination_scaled([1, 2, 3], obs_all, preds)
    assert s0 == [1, 3]
    assert s1 == [1]

    # 2. Active `CruxDOE`: sparse low-[S], low-[I] regime leaves Competitive & Non-Competitive
    # inhibition nearly indistinguishable until CruxDOE queries a high-[S], high-[I] design point!
    mm_vars = (
        PhysicalVariable("V_max", SI_MOLAR_RATE, 1.0, 2.0),
        PhysicalVariable("K_m", SI_MOLAR_CONC, 0.8, 1.2),
        PhysicalVariable("K_i", SI_MOLAR_CONC, 0.8, 1.2),
        PhysicalVariable("S", SI_MOLAR_CONC, 0.02, 10.0),
        PhysicalVariable("I", SI_MOLAR_CONC, 0.02, 10.0),
    )
    rng = np.random.default_rng(42)
    # Sparse low-saturation regime where (1 + S/Km + I/Ki) ~ (1 + S/Km)*(1 + I/Ki)
    X_sparse = np.column_stack(
        [
            np.full(14, 2.0),
            np.full(14, 1.0),
            np.full(14, 1.0),
            rng.uniform(0.03, 0.14, 14),
            rng.uniform(0.03, 0.14, 14),
        ]
    )
    true_fn = lambda X: X[:, 0] * X[:, 3] / (X[:, 1] * (1.0 + X[:, 4] / X[:, 2]) + X[:, 3])
    y_sparse = true_fn(X_sparse)

    X_pool = np.column_stack(
        [
            np.full(16, 2.0),
            np.full(16, 1.0),
            np.full(16, 1.0),
            np.linspace(0.1, 8.0, 16),
            np.linspace(0.1, 8.0, 16),
        ]
    )
    rep = discover_physical_law(
        mm_vars,
        "v_rxn",
        SI_MOLAR_RATE,
        X_sparse,
        y_sparse,
        sigma_obs=0.05,
        asymptotic_gate=AsymptoticGateSpec(
            zero_limit_vars=("S",),
            require_positive=True,
            monotonicity={"S": "increasing", "I": "decreasing"},
        ),
        pivot_priority_indices=(0, 1, 2),
        X_design_pool=X_pool,
        crux_oracle=lambda X_q: (true_fn(X_q), 0.005),
    )
    assert rep.crux_doe_triggered is True
    assert rep.crux_selected_index is not None
    assert rep.crux_variance_score > 0.0
    assert "competitive_inhibition" in rep.selected_law_name


def test_cli_and_four_law_200x_benchmark_and_10x_ood_extrapolation() -> None:
    cli_proc = subprocess.run(
        [sys.executable, "-m", "community_extensions.formal_law_discovery", "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    cli_payload = json.loads(cli_proc.stdout)
    assert cli_payload["n_pi_groups"] >= 2
    assert cli_payload["ood_10x_r2"] > 0.999

    bench_mod = _load_bench_module()
    summary = bench_mod.run_formal_law_benchmark()
    assert summary["n_physical_laws"] == 4
    assert summary["candidate_evaluation_speedup_x"] >= 200.0
    assert summary["wall_clock_speedup_x"] >= 200.0
    assert summary["min_formal_ood_10x_r2"] > 0.999
    for task_res in summary["tasks"]:
        assert task_res["formal_ood_10x_r2"] > 0.999, f"OOD R^2 < 0.999 on {task_res['task_id']}"
