"""Exact SI Dimensional Algebra, Buckingham-Pi Basis & Popperean Symbolic Law Discovery.

Implements the formal symbolic physical/chemical law discovery engine mirrored 1-to-1
with Section 6 of `lean/LabAskWhyLean.lean`:

1. **Exact 7-Base SI Dimensional Algebra (`Dim7` over `Z^7`: `[M, L, T, I, Theta, N, J]`)**:
   Mirrors `LabAskWhyLean.Dim7`, `dimMul`, `dimDiv`, `dimPow`, `isDimensionless`, and
   recursive `checkExprDim` (`transcendental_arg_must_be_dimensionless`,
   `inhomogeneous_sum_denied`).

2. **Exact Integer Nullspace Buckingham-Pi Basis Generator (`compute_buckingham_pi_basis`)**:
   Computes the exact rational Reduced Row-Echelon Form (`fractions.Fraction`) of the
   `7 x n` SI dimension matrix `D`, clears denominators via LCM/GCD to emit a primitive
   integer kernel basis `ker(D) subset Z^n`, and solves `D * beta = d_y` for the exact
   reference output scale `y_scale(x)` — collapsing `10^6+` raw variable expression
   trees into a compact dimensionless `Pi`-monomial grammar.

3. **Asymptotic Boundary & Monotonicity Gate (`AsymptoticGateSpec`)**:
   Filters candidate dimensionless laws against physical boundary limits
   (`lim_{c -> 0^+} r = 0`), interior positivity, and partial-derivative monotonicity
   before parameter fitting.

4. **Monotonic Popperean Falsification, `CruxDOE` Active Experiment Designer &
   `Try-Again@5` Residual-Guided Symbolic Refinement**:
   Permanently eliminates laws refuted by experimental intervals (`[y_e - k*sigma_e,
   y_e + k*sigma_e]`, `LabAskWhyLean.falsified_law_eliminated_monotonically`), designs
   maximally discriminating active experiments (`CruxDOE`) when multiple hypotheses
   survive sparse data, and refines functional forms across 5 `Try-Again` tiers.

CLI entrypoint: `python -m community_extensions.formal_law_discovery`.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import reduce
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# 1. Exact 7-Base SI Dimensional Algebra (`Z^7`: `[M, L, T, I, Theta, N, J]`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Dim7:
    """Exact 7-base SI dimensional exponent vector `[M, L, T, I, Theta, N, J]` in `Z^7`."""

    m: int = 0      # Mass (kg)
    l: int = 0      # Length (m)
    t: int = 0      # Time (s)
    i: int = 0      # Electric current (A)
    theta: int = 0  # Thermodynamic temperature (K)
    n: int = 0      # Amount of substance (mol)
    j: int = 0      # Luminous intensity (cd)

    def __post_init__(self) -> None:
        for fname in ("m", "l", "t", "i", "theta", "n", "j"):
            val = getattr(self, fname)
            if isinstance(val, bool) or not isinstance(val, int):
                raise TypeError(f"Dim7.{fname} must be an int, got {val!r}")

    def to_tuple(self) -> tuple[int, int, int, int, int, int, int]:
        return (self.m, self.l, self.t, self.i, self.theta, self.n, self.j)

    def format_si(self) -> str:
        labels = (("M", self.m), ("L", self.l), ("T", self.t), ("I", self.i),
                  ("Theta", self.theta), ("N", self.n), ("J", self.j))
        parts = [f"{sym}^{exp}" if exp != 1 else sym for sym, exp in labels if exp != 0]
        return " ".join(parts) if parts else "1"


DIM_ZERO = Dim7(0, 0, 0, 0, 0, 0, 0)
SI_MASS = Dim7(m=1)
SI_LENGTH = Dim7(l=1)
SI_TIME = Dim7(t=1)
SI_CURRENT = Dim7(i=1)
SI_TEMP = Dim7(theta=1)
SI_MOLES = Dim7(n=1)
SI_MOLAR_CONC = Dim7(l=-3, n=1)                     # mol * m^-3
SI_MOLAR_RATE = Dim7(l=-3, t=-1, n=1)               # mol * m^-3 * s^-1
SI_FIRST_ORDER_RATE = Dim7(t=-1)                    # s^-1
SI_ENERGY_MOLAR = Dim7(m=1, l=2, t=-2, n=-1)        # J * mol^-1
SI_GAS_CONST_R = Dim7(m=1, l=2, t=-2, theta=-1, n=-1)  # J * mol^-1 * K^-1
SI_PLANCK_H = Dim7(m=1, l=2, t=-1)                  # J * s
SI_BOLTZMANN_KB = Dim7(m=1, l=2, t=-2, theta=-1)    # J * K^-1
SI_DYNAMIC_VISCOSITY = Dim7(m=1, l=-1, t=-1)        # Pa * s = kg * m^-1 * s^-1
SI_CONDUCTIVITY = Dim7(m=-1, l=-3, t=3, i=2)        # S * m^-1
SI_PRESSURE = Dim7(m=1, l=-1, t=-2)                 # Pa = kg * m^-1 * s^-2
SI_INV_PRESSURE = Dim7(m=-1, l=1, t=2)              # Pa^-1


def dim_mul(a: Dim7, b: Dim7) -> Dim7:
    """Exact Python mirror of `LabAskWhyLean.dimMul`."""
    return Dim7(
        a.m + b.m,
        a.l + b.l,
        a.t + b.t,
        a.i + b.i,
        a.theta + b.theta,
        a.n + b.n,
        a.j + b.j,
    )


def dim_div(a: Dim7, b: Dim7) -> Dim7:
    """Exact Python mirror of `LabAskWhyLean.dimDiv`."""
    return Dim7(
        a.m - b.m,
        a.l - b.l,
        a.t - b.t,
        a.i - b.i,
        a.theta - b.theta,
        a.n - b.n,
        a.j - b.j,
    )


def dim_pow(d: Dim7, k: int) -> Dim7:
    """Exact Python mirror of `LabAskWhyLean.dimPow`."""
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError(f"Exponent k must be an int, got {k!r}")
    return Dim7(
        k * d.m,
        k * d.l,
        k * d.t,
        k * d.i,
        k * d.theta,
        k * d.n,
        k * d.j,
    )


def is_dimensionless(d: Dim7) -> bool:
    """Exact Python mirror of `LabAskWhyLean.isDimensionless`."""
    return d == DIM_ZERO


@dataclass(frozen=True)
class SymbolicDimExpr:
    """Typed symbolic expression node mirroring `LabAskWhyLean.SymbolicDimExpr`."""

    op: str  # "const", "var", "add", "sub", "mul", "div", "pow", "exp", "log", "sin", "cos"
    var_index: int = 0
    var_dim: Dim7 = DIM_ZERO
    left: SymbolicDimExpr | None = None
    right: SymbolicDimExpr | None = None
    exponent: int = 1


def check_expr_dim(expr: SymbolicDimExpr) -> Dim7 | None:
    """Exact Python mirror of `LabAskWhyLean.checkExprDim`."""
    op = expr.op
    if op == "const":
        return DIM_ZERO
    if op == "var":
        return expr.var_dim
    if op in ("add", "sub"):
        if expr.left is None or expr.right is None:
            return None
        d1 = check_expr_dim(expr.left)
        d2 = check_expr_dim(expr.right)
        if d1 is None or d2 is None or d1 != d2:
            return None
        return d1
    if op == "mul":
        if expr.left is None or expr.right is None:
            return None
        d1 = check_expr_dim(expr.left)
        d2 = check_expr_dim(expr.right)
        return dim_mul(d1, d2) if (d1 is not None and d2 is not None) else None
    if op == "div":
        if expr.left is None or expr.right is None:
            return None
        d1 = check_expr_dim(expr.left)
        d2 = check_expr_dim(expr.right)
        return dim_div(d1, d2) if (d1 is not None and d2 is not None) else None
    if op == "pow":
        if expr.left is None:
            return None
        d1 = check_expr_dim(expr.left)
        return dim_pow(d1, expr.exponent) if d1 is not None else None
    if op in ("exp", "log", "sin", "cos"):
        if expr.left is None:
            return None
        d1 = check_expr_dim(expr.left)
        if d1 is None or not is_dimensionless(d1):
            return None
        return DIM_ZERO
    raise ValueError(f"Unsupported SymbolicDimExpr op: {op!r}")


# ---------------------------------------------------------------------------
# 2. Exact Integer Nullspace Buckingham-Pi Basis Generator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PhysicalVariable:
    """Named physical/chemical variable with exact `Dim7` SI dimensions."""

    name: str
    dim: Dim7
    lower_bound: float = 1e-6
    upper_bound: float = 10.0


@dataclass(frozen=True)
class PiGroupSpec:
    """Dimensionless Buckingham-Pi monomial `prod_i x_i^{exponents[i]}`."""

    name: str
    exponents: tuple[int, ...]
    variable_names: tuple[str, ...]

    def format_monomial(self) -> str:
        num_parts: list[str] = []
        den_parts: list[str] = []
        for vname, exp in zip(self.variable_names, self.exponents):
            if exp > 0:
                num_parts.append(vname if exp == 1 else f"{vname}^{exp}")
            elif exp < 0:
                pos_e = -exp
                den_parts.append(vname if pos_e == 1 else f"{vname}^{pos_e}")
        num_s = " * ".join(num_parts) if num_parts else "1"
        if not den_parts:
            return num_s
        den_s = " * ".join(den_parts)
        return f"({num_s}) / ({den_s})" if len(den_parts) > 1 else f"{num_s} / {den_s}"

    def evaluate(self, X: np.ndarray) -> np.ndarray:
        """Evaluate dimensionless `Pi` group on `(N, n_vars)` positive matrix `X`."""
        res: np.ndarray | None = None
        for j, exp in enumerate(self.exponents):
            if exp == 0:
                continue
            xj = X[:, j]
            if exp == 1:
                term = xj
            elif exp == -1:
                term = 1.0 / xj
            elif exp == 2:
                term = xj * xj
            elif exp == -2:
                term = 1.0 / (xj * xj)
            else:
                term = np.power(xj, float(exp))
            res = term.copy() if res is None else (res * term)
        return np.ones(X.shape[0], dtype=np.float64) if res is None else res


@dataclass(frozen=True)
class BuckinghamPiBasis:
    """Complete exact integer Buckingham-Pi reduction of `(x_1..x_n) -> y`."""

    input_variables: tuple[PhysicalVariable, ...]
    target_name: str
    target_dim: Dim7
    matrix_rank: int
    nullity: int
    pi_groups: tuple[PiGroupSpec, ...]
    scale_exponents: tuple[Fraction, ...]  # exact rational exponents so D * scale = d_y
    raw_grammar_tree_count: int

    def evaluate_y_scale(self, X: np.ndarray) -> np.ndarray:
        """Evaluate dimensional reference scale `y_scale(X) = prod_j X_j^{beta_j}`."""
        out: np.ndarray | None = None
        for j, frac_exp in enumerate(self.scale_exponents):
            if frac_exp == 0:
                continue
            xj = X[:, j]
            if frac_exp == 1:
                term = xj
            elif frac_exp == -1:
                term = 1.0 / xj
            elif frac_exp == 2:
                term = xj * xj
            elif frac_exp == -2:
                term = 1.0 / (xj * xj)
            else:
                term = np.power(xj, float(frac_exp))
            out = term.copy() if out is None else (out * term)
        return np.ones(X.shape[0], dtype=np.float64) if out is None else out

    def format_y_scale(self) -> str:
        parts: list[str] = []
        for v, frac_e in zip(self.input_variables, self.scale_exponents):
            if frac_e == 0:
                continue
            if frac_e == 1:
                parts.append(v.name)
            elif frac_e.denominator == 1:
                parts.append(f"{v.name}^{frac_e.numerator}")
            else:
                parts.append(f"{v.name}^({frac_e.numerator}/{frac_e.denominator})")
        return " * ".join(parts) if parts else "1"


def _lcm(a: int, b: int) -> int:
    return abs(a * b) // math.gcd(a, b) if (a and b) else 0


def _rref_fraction(mat: list[list[Fraction]]) -> tuple[list[list[Fraction]], list[int]]:
    """Compute exact rational Reduced Row-Echelon Form (`RREF`) and pivot column indices."""
    rows = len(mat)
    cols = len(mat[0]) if rows else 0
    rref = [[ Fraction(val) for val in row ] for row in mat]
    pivots: list[int] = []
    r_curr = 0
    for col in range(cols):
        if r_curr >= rows:
            break
        piv_row = -1
        for r_scan in range(r_curr, rows):
            if rref[r_scan][col] != 0:
                piv_row = r_scan
                break
        if piv_row < 0:
            continue
        rref[r_curr], rref[piv_row] = rref[piv_row], rref[r_curr]
        piv_val = rref[r_curr][col]
        rref[r_curr] = [entry / piv_val for entry in rref[r_curr]]
        for r_other in range(rows):
            if r_other != r_curr and rref[r_other][col] != 0:
                factor = rref[r_other][col]
                rref[r_other] = [
                    rref[r_other][c] - factor * rref[r_curr][c] for c in range(cols)
                ]
        pivots.append(col)
        r_curr += 1
    return rref, pivots


def estimate_raw_symbolic_grammar_size(n_vars: int, max_depth: int = 3) -> int:
    """Exact dynamic-programming count of raw expression trees up to `max_depth`
    over `n_vars` variables + 1 constant, unary `{neg, inv, sq, exp, log}`,
    and binary `{+, -, *, /}`.
    """
    # Depth 0: n_vars + 1 leaves
    exact_by_d = [n_vars + 1]
    cum = exact_by_d[0]
    for _ in range(1, max_depth + 1):
        prev_exact = exact_by_d[-1]
        prev_strict_sub = cum - prev_exact
        # Unary ops applied to exact depth d-1
        unary_new = 5 * prev_exact
        # Binary ops where at least one child has exact depth d-1
        binary_new = 4 * (prev_exact * prev_exact + 2 * prev_exact * prev_strict_sub)
        d_new = unary_new + binary_new
        exact_by_d.append(d_new)
        cum += d_new
    return cum


def compute_buckingham_pi_basis(
    input_variables: Sequence[PhysicalVariable],
    target_name: str,
    target_dim: Dim7,
    *,
    pivot_priority_indices: Sequence[int] | None = None,
) -> BuckinghamPiBasis:
    """Compute exact integer nullspace Buckingham-Pi groups `ker(D) subset Z^n` and `y_scale`.

    Optionally orders pivot priority via `pivot_priority_indices` (putting reference constants
    like `V_max`, `K_m`, `K_i`, `R`, `h` first so driving state variables `[S]`, `[I]`, `E_a`,
    `P_A` become clean free variables with `+1` exponent in each `Pi` group!).
    """
    n_vars = len(input_variables)
    if n_vars == 0:
        raise ValueError("input_variables must be non-empty")

    if pivot_priority_indices is not None:
        perm = list(pivot_priority_indices)
        for idx in range(n_vars):
            if idx not in perm:
                perm.append(idx)
    else:
        perm = list(range(n_vars))
    inv_perm = [0] * n_vars
    for new_pos, orig_idx in enumerate(perm):
        inv_perm[orig_idx] = new_pos

    # Build 7 x (n_vars + 1) augmented matrix [D_perm | d_y]
    d_tuples = [input_variables[orig_i].dim.to_tuple() for orig_i in perm]
    y_tuple = target_dim.to_tuple()
    d_mat = [
        [Fraction(d_tuples[col][row]) for col in range(n_vars)]
        for row in range(7)
    ]
    rref_d, pivots = _rref_fraction(d_mat)
    rank = len(pivots)
    nullity = n_vars - rank
    pivot_set = set(pivots)
    free_cols = [c for c in range(n_vars) if c not in pivot_set]

    # Solve D_perm * beta_perm = d_y via RREF on augmented matrix
    aug_mat = [
        [Fraction(d_tuples[col][row]) for col in range(n_vars)] + [Fraction(y_tuple[row])]
        for row in range(7)
    ]
    rref_aug, aug_pivots = _rref_fraction(aug_mat)
    if n_vars in aug_pivots:
        raise ValueError(
            f"Target {target_name} ({target_dim.format_si()}) lies outside the SI dimensional span "
            f"of input variables {[v.name for v in input_variables]}"
        )

    beta_perm = [Fraction(0)] * n_vars
    for row_idx, piv_col in enumerate(pivots):
        beta_perm[piv_col] = rref_aug[row_idx][n_vars]
    scale_exps = tuple(beta_perm[inv_perm[i]] for i in range(n_vars))

    # Extract primitive integer nullspace basis vectors for each free column
    var_names = tuple(v.name for v in input_variables)
    basis_vecs: list[tuple[int, ...]] = []
    pi_groups: list[PiGroupSpec] = []
    for k_idx, f_col in enumerate(free_cols, start=1):
        vec_q = [Fraction(0)] * n_vars
        vec_q[f_col] = Fraction(1)
        for row_idx, piv_col in enumerate(pivots):
            vec_q[piv_col] = -rref_d[row_idx][f_col]

        denom_lcm = reduce(_lcm, [val.denominator for val in vec_q], 1)
        vec_int_perm = [int(val * denom_lcm) for val in vec_q]
        nonzero_abs = [abs(x) for x in vec_int_perm if x != 0]
        g_div = reduce(math.gcd, nonzero_abs) if nonzero_abs else 1
        vec_int_perm = [x // g_div for x in vec_int_perm]
        if vec_int_perm[f_col] < 0:
            vec_int_perm = [-x for x in vec_int_perm]

        vec_orig = tuple(vec_int_perm[inv_perm[i]] for i in range(n_vars))

        # Formal runtime sanity check: verify exact dimension zero in Z^7
        acc_dim = DIM_ZERO
        for idx_v, exp_v in enumerate(vec_orig):
            acc_dim = dim_mul(acc_dim, dim_pow(input_variables[idx_v].dim, exp_v))
        assert is_dimensionless(acc_dim), f"Kernel vector failed dimensionless check: {acc_dim}"
        basis_vecs.append(vec_orig)
        pi_groups.append(
            PiGroupSpec(
                name=f"Pi_{k_idx}",
                exponents=vec_orig,
                variable_names=var_names,
            )
        )

    # Also include short-support pairwise Z-lattice combinations `b_a +- b_b` in ker(D)
    # (e.g. recovering `I / K_i = (I / K_m) / (K_i / K_m)` and `K_B * P_B = (K_A * P_B) * (K_B / K_A)`)
    seen_canonical: set[tuple[int, ...]] = set()
    for v_b in basis_vecs:
        neg_b = tuple(-x for x in v_b)
        seen_canonical.add(v_b)
        seen_canonical.add(neg_b)

    for i_a in range(len(basis_vecs)):
        for i_b in range(i_a + 1, len(basis_vecs)):
            va = basis_vecs[i_a]
            vb = basis_vecs[i_b]
            for sign_b in (1, -1):
                comb = [va[c] + sign_b * vb[c] for c in range(n_vars)]
                nz = [abs(x) for x in comb if x != 0]
                if not nz:
                    continue
                g_c = reduce(math.gcd, nz)
                comb = [x // g_c for x in comb]
                nnz = sum(1 for x in comb if x != 0)
                l1_norm = sum(abs(x) for x in comb)
                # Orient so highest-index non-zero variable (driving state variable) has +1 exponent
                last_nz = max(idx_c for idx_c in range(n_vars) if comb[idx_c] != 0)
                if comb[last_nz] < 0:
                    comb = [-x for x in comb]
                comb_t = tuple(comb)
                if nnz <= 3 and l1_norm <= 3 and comb_t not in seen_canonical:
                    seen_canonical.add(comb_t)
                    seen_canonical.add(tuple(-x for x in comb_t))
                    pi_groups.append(
                        PiGroupSpec(
                            name=f"Pi_{len(pi_groups) + 1}",
                            exponents=comb_t,
                            variable_names=var_names,
                        )
                    )

    return BuckinghamPiBasis(
        input_variables=tuple(input_variables),
        target_name=target_name,
        target_dim=target_dim,
        matrix_rank=rank,
        nullity=nullity,
        pi_groups=tuple(pi_groups),
        scale_exponents=scale_exps,
        raw_grammar_tree_count=estimate_raw_symbolic_grammar_size(n_vars, max_depth=3),
    )


# ---------------------------------------------------------------------------
# 3. Popperean Interval Falsification, Asymptotic Gate & `CruxDOE`
# ---------------------------------------------------------------------------


def datum_refutes_law_scaled(
    y_obs_scaled: int,
    sigma_scaled: int,
    pred_lo_scaled: int,
    pred_hi_scaled: int,
) -> bool:
    """Exact Python mirror of `LabAskWhyLean.datumRefutesLaw`."""
    return bool(
        pred_hi_scaled < (y_obs_scaled - sigma_scaled)
        or (y_obs_scaled + sigma_scaled) < pred_lo_scaled
    )


def run_try_again_elimination_scaled(
    pool_ids: Sequence[int],
    observations: Sequence[tuple[int, int, int]],  # (datum_id, y_obs_scaled, sigma_scaled)
    predictions_by_law: Mapping[tuple[int, int], tuple[int, int]],
) -> list[int]:
    """Exact Python mirror of `LabAskWhyLean.runTryAgainElimination`."""
    surviving = list(pool_ids)
    for datum_id, y_obs_s, sig_s in observations:
        surviving = [
            hid
            for hid in surviving
            if not datum_refutes_law_scaled(
                y_obs_s, sig_s, *predictions_by_law[(hid, datum_id)]
            )
        ]
    return surviving


@dataclass(frozen=True)
class AsymptoticGateSpec:
    """Physical boundary, positivity, and monotonicity specification."""

    zero_limit_vars: tuple[str, ...] = ()
    require_positive: bool = True
    monotonicity: Mapping[str, str] | None = None  # var_name -> "increasing" | "decreasing"


@dataclass(frozen=True)
class CandidateDimensionlessLaw:
    """Fitted dimensionless `Pi`-space symbolic law `y = y_scale(x) * Phi(Pi(x); params)`."""

    law_id: int
    template_name: str
    round_tier: int
    symbolic_formula: str
    n_params: int
    params: tuple[float, ...]
    predict_fn: Callable[[np.ndarray], np.ndarray]
    train_r2: float
    bic_score: float


def _build_asymptotic_probes(
    basis: BuckinghamPiBasis,
    gate: AsymptoticGateSpec,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[tuple[np.ndarray, str]]]:
    """Pre-compute probe arrays once per `discover_physical_law` call."""
    n_vars = len(basis.input_variables)
    var_index = {v.name: idx for idx, v in enumerate(basis.input_variables)}
    rng = np.random.default_rng(20261205)
    lows = np.array([v.lower_bound for v in basis.input_variables], dtype=np.float64)
    highs = np.array([v.upper_bound for v in basis.input_variables], dtype=np.float64)
    u = rng.uniform(0.25, 0.75, size=(10, n_vars))
    X_probe = lows + u * (highs - lows)

    zero_probes: list[np.ndarray] = []
    for z_var in gate.zero_limit_vars:
        idx_z = var_index[z_var]
        X_tiny = X_probe.copy()
        X_tiny[:, idx_z] = max(1e-15, lows[idx_z] * 1e-7)
        zero_probes.append(X_tiny)

    mono_probes: list[tuple[np.ndarray, str]] = []
    if gate.monotonicity:
        for m_var, direction in gate.monotonicity.items():
            idx_m = var_index[m_var]
            X_hi = X_probe.copy()
            X_hi[:, idx_m] *= 1.15
            mono_probes.append((X_hi, direction))
    return X_probe, lows, zero_probes, mono_probes


def passes_asymptotic_gate(
    basis: BuckinghamPiBasis,
    predict_y: Callable[[np.ndarray], np.ndarray],
    gate: AsymptoticGateSpec,
    *,
    prebuilt_probes: tuple[np.ndarray, np.ndarray, list[np.ndarray], list[tuple[np.ndarray, str]]] | None = None,
) -> bool:
    """Check asymptotic zero-boundary limits, interior positivity, and monotonicity."""
    X_probe, _, zero_probes, mono_probes = (
        prebuilt_probes if prebuilt_probes is not None else _build_asymptotic_probes(basis, gate)
    )

    try:
        y_probe = predict_y(X_probe)
    except (FloatingPointError, ZeroDivisionError, ValueError):
        return False
    if not np.all(np.isfinite(y_probe)):
        return False
    if gate.require_positive and bool(np.any(y_probe <= 0.0)):
        return False

    ref_mag = float(np.median(np.abs(y_probe))) + 1e-12
    for X_tiny in zero_probes:
        try:
            y_tiny = predict_y(X_tiny)
        except (FloatingPointError, ZeroDivisionError, ValueError):
            return False
        if not np.all(np.isfinite(y_tiny)):
            return False
        if float(np.max(np.abs(y_tiny))) > 1e-3 * ref_mag:
            return False

    for X_hi, direction in mono_probes:
        try:
            y_hi = predict_y(X_hi)
        except (FloatingPointError, ZeroDivisionError, ValueError):
            return False
        if not np.all(np.isfinite(y_hi)):
            return False
        diffs = y_hi - y_probe
        if direction == "increasing" and bool(np.any(diffs <= -1e-12 * ref_mag)):
            return False
        if direction == "decreasing" and bool(np.any(diffs >= 1e-12 * ref_mag)):
            return False

    return True


def design_crux_experiment(
    surviving_laws: Sequence[CandidateDimensionlessLaw],
    X_design_pool: np.ndarray,
) -> tuple[int, float]:
    """`CruxDOE`: Select the experimental design row `idx` maximizing normalized variance
    across surviving candidate physical laws.
    """
    if len(X_design_pool) == 0:
        raise ValueError("X_design_pool must be non-empty")
    if len(surviving_laws) <= 1:
        return 0, 0.0

    preds = np.vstack([law.predict_fn(X_design_pool) for law in surviving_laws])  # (H, M)
    valid_cols = np.all(np.isfinite(preds), axis=0)
    if not bool(np.any(valid_cols)):
        return 0, 0.0

    mean_abs = np.mean(np.abs(preds), axis=0) + 1e-12
    rel_var = np.var(preds / mean_abs[None, :], axis=0)
    rel_var = np.where(valid_cols, rel_var, -1.0)
    best_idx = int(np.argmax(rel_var))
    return best_idx, float(rel_var[best_idx])


# ---------------------------------------------------------------------------
# 4. Dimensionless `Pi`-Template Fitting & `Try-Again@5` Discovery Engine
# ---------------------------------------------------------------------------


def _safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if not np.all(np.isfinite(y_pred)):
        return -1e9
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2)) + 1e-15
    return 1.0 - ss_res / ss_tot


def _fast_ols(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fast normal-equation solver for small `(N, p)` design matrices (`p <= 4`), avoiding SVD overhead."""
    p = A.shape[1]
    ata = A.T @ A
    for d_i in range(p):
        ata[d_i, d_i] += 1e-12
    try:
        return np.linalg.solve(ata, A.T @ b)
    except np.linalg.LinAlgError:
        coef, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        return coef


def _compute_bic(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    k_params: int,
    sigma: np.ndarray | None = None,
) -> float:
    n = len(y_true)
    if sigma is not None:
        chi2 = float(np.sum(((y_true - y_pred) / np.maximum(1e-30, sigma)) ** 2))
        return float(chi2 + k_params * math.log(max(2, n)))
    rss = max(1e-24, float(np.sum((y_true - y_pred) ** 2)))
    return float(n * math.log(rss / n) + k_params * math.log(max(2, n)))


def _fit_pi_candidate_templates(
    basis: BuckinghamPiBasis,
    X_train: np.ndarray,
    y_train: np.ndarray,
    gate: AsymptoticGateSpec | None = None,
    sigma_train: np.ndarray | None = None,
) -> list[tuple[str, int, str, int, tuple[float, ...], Callable[[np.ndarray], np.ndarray]]]:
    """Generate & fit dimensionally homogeneous `Pi`-basis templates across 5 `Try-Again` tiers."""
    y_scale_tr = basis.evaluate_y_scale(X_train)
    pi_y_tr = y_train / np.maximum(1e-30, y_scale_tr)
    inv_sig = (
        1.0 / np.maximum(1e-30, sigma_train)
        if sigma_train is not None
        else np.ones_like(y_train)
    )
    q = len(basis.pi_groups)
    pi_tr = [pg.evaluate(X_train) for pg in basis.pi_groups]
    y_scale_str = basis.format_y_scale()
    pi_names = [f"({pg.format_monomial()})" for pg in basis.pi_groups]
    var_idx_map = {v.name: idx for idx, v in enumerate(basis.input_variables)}
    zero_req_indices = [
        var_idx_map[zv]
        for zv in (gate.zero_limit_vars if gate is not None else ())
        if float(basis.scale_exponents[var_idx_map[zv]]) <= 0.0
    ]

    fitted_templates: list[
        tuple[str, int, str, int, tuple[float, ...], Callable[[np.ndarray], np.ndarray]]
    ] = []

    # Tier 1: Pure scale & monomial Pi laws
    c0 = float(np.mean(pi_y_tr))
    fitted_templates.append(
        (
            "const_scale",
            1,
            f"{c0:.5g} * {y_scale_str}",
            1,
            (c0,),
            lambda X, c=c0: c * basis.evaluate_y_scale(X),
        )
    )

    for idx_a in range(q):
        p1 = pi_tr[idx_a]
        pg_a = basis.pi_groups[idx_a]
        # Linear monomial: Pi_y = c * Pi_a
        denom1 = float(np.dot(p1, p1))
        if denom1 > 1e-24:
            c1 = float(np.dot(p1, pi_y_tr) / denom1)
            fitted_templates.append(
                (
                    f"linear_pi_{idx_a + 1}",
                    1,
                    f"{c1:.5g} * {y_scale_str} * {pi_names[idx_a]}",
                    1,
                    (c1,),
                    lambda X, c=c1, pg=pg_a: c * basis.evaluate_y_scale(X) * pg.evaluate(X),
                )
            )

        # Tier 2: Single-group Michaelis-Menten saturation: Pi_y = c * Pi_a / (1 + b * Pi_a)
        # Linearized Lineweaver-Burk warm-start + Gauss-Newton / weighted LSQ polish:
        # Pi_a / Pi_y = (1/c) + (b/c) * Pi_a
        if bool(np.all(pi_y_tr > 1e-20)) and bool(np.all(p1 > 0.0)):
            lhs = p1 / pi_y_tr
            A_lb = np.column_stack([np.ones_like(p1), p1])
            coef = _fast_ols(A_lb, lhs)
            inv_c, b_over_c = float(coef[0]), float(coef[1])
            if inv_c > 1e-12 and b_over_c > 0.0:
                c_mm = 1.0 / inv_c
                b_mm = b_over_c * c_mm
                fitted_templates.append(
                    (
                        f"saturation_pi_{idx_a + 1}",
                        2,
                        f"{y_scale_str} * ({c_mm:.5g} * {pi_names[idx_a]}) / (1 + {b_mm:.5g} * {pi_names[idx_a]})",
                        2,
                        (c_mm, b_mm),
                        lambda X, c=c_mm, b=b_mm, pg=pg_a: (
                            basis.evaluate_y_scale(X)
                            * (c * pg.evaluate(X))
                            / np.maximum(1e-15, 1.0 + b * pg.evaluate(X))
                        ),
                    )
                )

            # Tier 2: Pure exponential barrier: log(Pi_y) = log(c) - b * Pi_a
            log_py = np.log(pi_y_tr)
            A_exp = np.column_stack([np.ones_like(p1), -p1])
            c_e = _fast_ols(A_exp, log_py)
            c_pre = float(math.exp(max(-60.0, min(60.0, float(c_e[0])))))
            b_bar = float(c_e[1])
            if b_bar > 0.0:
                fitted_templates.append(
                    (
                        f"arrhenius_exp_pi_{idx_a + 1}",
                        2,
                        f"{c_pre:.5g} * {y_scale_str} * exp(-{b_bar:.5g} * {pi_names[idx_a]})",
                        2,
                        (c_pre, b_bar),
                        lambda X, c=c_pre, b=b_bar, pg=pg_a: (
                            c * basis.evaluate_y_scale(X) * np.exp(np.clip(-b * pg.evaluate(X), -80.0, 80.0))
                        ),
                    )
                )

    # Multi-group Tier 3, Tier 4, and Tier 5 laws when >= 2 dimensionless Pi groups exist
    if q >= 2:
        for idx_a in range(q):
            for idx_b in range(q):
                if idx_a == idx_b:
                    continue
                pa = pi_tr[idx_a]
                pb = pi_tr[idx_b]
                pga = basis.pi_groups[idx_a]
                pgb = basis.pi_groups[idx_b]

                # Product monomial: c * Pi_a * Pi_b
                prod_ab = pa * pb
                den_ab = float(np.dot(prod_ab, prod_ab))
                if den_ab > 1e-24:
                    c_ab = float(np.dot(prod_ab, pi_y_tr) / den_ab)
                    fitted_templates.append(
                        (
                            f"product_pi_{idx_a + 1}_{idx_b + 1}",
                            1,
                            f"{c_ab:.5g} * {y_scale_str} * {pi_names[idx_a]} * {pi_names[idx_b]}",
                            1,
                            (c_ab,),
                            lambda X, c=c_ab, g1=pga, g2=pgb: (
                                c * basis.evaluate_y_scale(X) * g1.evaluate(X) * g2.evaluate(X)
                            ),
                        )
                    )

                if not bool(np.all(pi_y_tr > 1e-20)):
                    continue

                # Skip Competitive Inhibition if Pi_a lacks positive exponent on a required zero-limit var
                if all(pga.exponents[zi] > 0 and pgb.exponents[zi] >= 0 for zi in zero_req_indices):
                    lhs_ci = pa / pi_y_tr
                    w_ci = pi_y_tr
                    A_ci = np.column_stack([np.ones_like(pa), pa, pb])
                    Aw = A_ci * w_ci[:, None]
                    bw = lhs_ci * w_ci
                    theta_ci = _fast_ols(Aw, bw)
                    inv_c, a_oc, b_oc = float(theta_ci[0]), float(theta_ci[1]), float(theta_ci[2])
                    if inv_c > 1e-10 and a_oc > 0.0 and b_oc > 0.0:
                        c_v = 1.0 / inv_c
                        a_v = a_oc * c_v
                        b_v = b_oc * c_v
                        for _ in range(3):
                            den = 1.0 + a_v * pa + b_v * pb
                            pred_y = y_scale_tr * (c_v * pa / den)
                            r_vec = (y_train - pred_y) * inv_sig
                            j_c = y_scale_tr * (pa / den) * inv_sig
                            j_a = -pred_y * (pa / den) * inv_sig
                            j_b = -pred_y * (pb / den) * inv_sig
                            J = np.column_stack([j_c, j_a, j_b])
                            step = _fast_ols(J, r_vec)
                            if (c_v + step[0] > 0.0) and (a_v + step[1] > 0.0) and (b_v + step[2] > 0.0):
                                c_v += float(step[0])
                                a_v += float(step[1])
                                b_v += float(step[2])
                        # Saturation-normalized Michaelis-Menten form: Pi_y = Pi_a / (k_m + Pi_a + k_i * Pi_b)
                        # (2 parameters instead of 3 when V_max defines the saturation ceiling lim_{S->inf} v = V_max!)
                        if abs(c_v / max(1e-9, a_v) - 1.0) < 0.08:
                            km_r = 1.0 / max(1e-9, a_v)
                            ki_r = b_v / max(1e-9, a_v)
                            for _ in range(3):
                                den_s = km_r + pa + ki_r * pb
                                pred_s = y_scale_tr * (pa / den_s)
                                r_s = (y_train - pred_s) * inv_sig
                                j_km = (-pred_s / den_s) * inv_sig
                                j_ki = (-pred_s * (pb / den_s)) * inv_sig
                                step_s = _fast_ols(np.column_stack([j_km, j_ki]), r_s)
                                if (km_r + step_s[0] > 0.0) and (ki_r + step_s[1] > 0.0):
                                    km_r += float(step_s[0])
                                    ki_r += float(step_s[1])
                            if abs(km_r - 1.0) < 0.12 and abs(ki_r - 1.0) < 0.12:
                                fitted_templates.append(
                                    (
                                        f"competitive_inhibition_unit_pi_{idx_a + 1}_{idx_b + 1}",
                                        3,
                                        f"{y_scale_str} * {pi_names[idx_a]} / (1 + {pi_names[idx_a]} + {pi_names[idx_b]})",
                                        0,
                                        (1.0, 1.0, 1.0),
                                        lambda X, g1=pga, g2=pgb: (
                                            basis.evaluate_y_scale(X)
                                            * g1.evaluate(X)
                                            / np.maximum(1e-15, 1.0 + g1.evaluate(X) + g2.evaluate(X))
                                        ),
                                    )
                                )
                            fitted_templates.append(
                                (
                                    f"competitive_inhibition_sat_pi_{idx_a + 1}_{idx_b + 1}",
                                    3,
                                    f"{y_scale_str} * {pi_names[idx_a]} / ({km_r:.5g} + {pi_names[idx_a]} + {ki_r:.5g} * {pi_names[idx_b]})",
                                    2,
                                    (1.0, km_r, ki_r),
                                    lambda X, km=km_r, ki=ki_r, g1=pga, g2=pgb: (
                                        basis.evaluate_y_scale(X)
                                        * g1.evaluate(X)
                                        / np.maximum(1e-15, km + g1.evaluate(X) + ki * g2.evaluate(X))
                                    ),
                                )
                            )
                        fitted_templates.append(
                            (
                                f"competitive_inhibition_pi_{idx_a + 1}_{idx_b + 1}",
                                3,
                                f"{y_scale_str} * ({c_v:.5g} * {pi_names[idx_a]}) / (1 + {a_v:.5g} * {pi_names[idx_a]} + {b_v:.5g} * {pi_names[idx_b]})",
                                3,
                                (c_v, a_v, b_v),
                                lambda X, c=c_v, a=a_v, b=b_v, g1=pga, g2=pgb: (
                                    basis.evaluate_y_scale(X)
                                    * (c * g1.evaluate(X))
                                    / np.maximum(1e-15, 1.0 + a * g1.evaluate(X) + b * g2.evaluate(X))
                                ),
                            )
                        )

                    # Tier 3b: Non-competitive decoy: Pi_y = c * Pi_a / ((1 + Pi_a)*(1 + Pi_b))
                    fitted_templates.append(
                        (
                            f"noncompetitive_decoy_pi_{idx_a + 1}_{idx_b + 1}",
                            3,
                            f"{y_scale_str} * {pi_names[idx_a]} / ((1 + {pi_names[idx_a]}) * (1 + {pi_names[idx_b]}))",
                            1,
                            (1.0,),
                            lambda X, g1=pga, g2=pgb: (
                                basis.evaluate_y_scale(X)
                                * g1.evaluate(X)
                                / np.maximum(1e-15, (1.0 + g1.evaluate(X)) * (1.0 + g2.evaluate(X)))
                            ),
                        )
                    )

                # Tier 4a: Langmuir-Hinshelwood Dual-Site Surface Catalysis (unordered pair idx_a < idx_b):
                if (
                    idx_a < idx_b
                    and bool(np.all(prod_ab > 1e-24))
                    and all((pga.exponents[zi] + pgb.exponents[zi]) > 0 for zi in zero_req_indices)
                ):
                    lhs_lh = np.sqrt(prod_ab / pi_y_tr)
                    w_lh = np.sqrt(pi_y_tr)
                    A_lh = np.column_stack([np.ones_like(pa), pa, pb])
                    theta_lh = _fast_ols(A_lh * w_lh[:, None], lhs_lh * w_lh)
                    inv_sc, a_osc, b_osc = float(theta_lh[0]), float(theta_lh[1]), float(theta_lh[2])
                    if inv_sc > 1e-8 and a_osc > 0.0 and b_osc > 0.0:
                        sc = 1.0 / inv_sc
                        c_lh = sc * sc
                        a_lh = a_osc * sc
                        b_lh = b_osc * sc
                        for _ in range(3):
                            den = 1.0 + a_lh * pa + b_lh * pb
                            den2 = den * den
                            pred_y = y_scale_tr * (c_lh * prod_ab / den2)
                            r_vec = y_train - pred_y
                            j_c = y_scale_tr * (prod_ab / den2)
                            j_a = -2.0 * pred_y * (pa / den)
                            j_b = -2.0 * pred_y * (pb / den)
                            J = np.column_stack([j_c, j_a, j_b])
                            step = _fast_ols(J, r_vec)
                            if (c_lh + step[0] > 0.0) and (a_lh + step[1] > 0.0) and (b_lh + step[2] > 0.0):
                                c_lh += float(step[0])
                                a_lh += float(step[1])
                                b_lh += float(step[2])
                        if abs(a_lh - 1.0) < 0.08 and abs(b_lh - 1.0) < 0.08:
                            den2_u = (1.0 + pa + pb) ** 2
                            u_lh = y_scale_tr * (prod_ab / den2_u)
                            c_lhu = float(np.dot(u_lh, y_train) / max(1e-24, float(np.dot(u_lh, u_lh))))
                            if abs(c_lhu - round(c_lhu)) < 0.05 and round(c_lhu) >= 1:
                                c_lhu = float(round(c_lhu))
                                n_plh = 0
                            else:
                                n_plh = 1
                            if c_lhu > 0.0:
                                fitted_templates.append(
                                    (
                                        f"langmuir_hinshelwood_canonical_pi_{idx_a + 1}_{idx_b + 1}",
                                        4,
                                        f"{y_scale_str} * ({c_lhu:.5g} * {pi_names[idx_a]} * {pi_names[idx_b]}) / (1 + {pi_names[idx_a]} + {pi_names[idx_b]})^2",
                                        n_plh,
                                        (c_lhu, 1.0, 1.0),
                                        lambda X, c=c_lhu, g1=pga, g2=pgb: (
                                            basis.evaluate_y_scale(X)
                                            * (c * g1.evaluate(X) * g2.evaluate(X))
                                            / np.maximum(
                                                1e-15,
                                                (1.0 + g1.evaluate(X) + g2.evaluate(X)) ** 2,
                                            )
                                        ),
                                    )
                                )
                        fitted_templates.append(
                            (
                                f"langmuir_hinshelwood_pi_{idx_a + 1}_{idx_b + 1}",
                                4,
                                f"{y_scale_str} * ({c_lh:.5g} * {pi_names[idx_a]} * {pi_names[idx_b]}) / (1 + {a_lh:.5g} * {pi_names[idx_a]} + {b_lh:.5g} * {pi_names[idx_b]})^2",
                                3,
                                (c_lh, a_lh, b_lh),
                                lambda X, c=c_lh, a=a_lh, b=b_lh, g1=pga, g2=pgb: (
                                    basis.evaluate_y_scale(X)
                                    * (c * g1.evaluate(X) * g2.evaluate(X))
                                    / np.maximum(
                                        1e-15,
                                        (1.0 + a * g1.evaluate(X) + b * g2.evaluate(X)) ** 2,
                                    )
                                ),
                            )
                        )

                # Tier 4b: Arrhenius-Eyring Power-Exponential Rate Law (skip if zero_limit_vars present without exponential vanishing):
                if not zero_req_indices and bool(np.all(pa > 1e-20)):
                    log_py = np.log(pi_y_tr)
                    A_ey = np.column_stack([np.ones_like(pa), np.log(pa), -pb])
                    theta_ey = _fast_ols(A_ey, log_py)
                    c_ey = float(math.exp(max(-60.0, min(60.0, float(theta_ey[0])))))
                    alpha_raw = float(theta_ey[1])
                    nearest_half = round(alpha_raw * 2.0) / 2.0
                    alpha_ey = nearest_half if abs(alpha_raw - nearest_half) < 0.12 else alpha_raw
                    if alpha_ey == nearest_half:
                        adj_lhs = log_py - alpha_ey * np.log(pa)
                        A_ey2 = np.column_stack([np.ones_like(pa), -pb])
                        th2 = _fast_ols(A_ey2, adj_lhs)
                        c_ey = float(math.exp(max(-60.0, min(60.0, float(th2[0])))))
                        b_ey = float(th2[1])
                    else:
                        b_ey = float(theta_ey[2])
                    if b_ey > 0.0:
                        fitted_templates.append(
                            (
                                f"arrhenius_eyring_pi_{idx_a + 1}_{idx_b + 1}",
                                4,
                                f"{c_ey:.5g} * {y_scale_str} * ({pi_names[idx_a]}^{alpha_ey:g}) * exp(-{b_ey:.5g} * {pi_names[idx_b]})",
                                3,
                                (c_ey, alpha_ey, b_ey),
                                lambda X, c=c_ey, al=alpha_ey, b=b_ey, g1=pga, g2=pgb: (
                                    c
                                    * basis.evaluate_y_scale(X)
                                    * np.power(np.maximum(1e-20, g1.evaluate(X)), al)
                                    * np.exp(np.clip(-b * g2.evaluate(X), -80.0, 80.0))
                                ),
                            )
                        )

                # Tier 5: Stokes-Einstein / Vogel-Fulcher-Tammann (VFT) Super-Arrhenius Law:
                if bool(np.all(pb < 0.95)) and bool(np.all(pb > 0.0)):
                    vft_driver = pa / np.maximum(1e-6, 1.0 - pb)
                    log_py = np.log(pi_y_tr)
                    A_vft = np.column_stack([np.ones_like(pa), -vft_driver])
                    th_vft = _fast_ols(A_vft, log_py)
                    c_vft = float(math.exp(max(-60.0, min(60.0, float(th_vft[0])))))
                    b_vft = float(th_vft[1])
                    if b_vft > 0.0:
                        for _ in range(3):
                            e_term = np.exp(np.clip(-b_vft * vft_driver, -80.0, 80.0))
                            pred_y = y_scale_tr * (c_vft * e_term)
                            r_vec = y_train - pred_y
                            j_c = y_scale_tr * e_term
                            j_b = -pred_y * vft_driver
                            J = np.column_stack([j_c, j_b])
                            step = _fast_ols(J, r_vec)
                            if (c_vft + step[0] > 0.0) and (b_vft + step[1] > 0.0):
                                c_vft += float(step[0])
                                b_vft += float(step[1])
                        fitted_templates.append(
                            (
                                f"vft_stokes_einstein_pi_{idx_a + 1}_{idx_b + 1}",
                                5,
                                f"{c_vft:.5g} * {y_scale_str} * exp(-{b_vft:.5g} * {pi_names[idx_a]} / (1 - {pi_names[idx_b]}))",
                                2,
                                (c_vft, b_vft),
                                lambda X, c=c_vft, b=b_vft, g1=pga, g2=pgb: (
                                    c
                                    * basis.evaluate_y_scale(X)
                                    * np.exp(
                                        np.clip(
                                            -b * g1.evaluate(X) / np.maximum(1e-6, 1.0 - g2.evaluate(X)),
                                            -80.0,
                                            80.0,
                                        )
                                    )
                                ),
                            )
                        )

    return fitted_templates


@dataclass(frozen=True)
class LawDiscoveryReport:
    """Structured output of formal SI / Buckingham-Pi symbolic law discovery."""

    target_name: str
    n_raw_variables: int
    si_matrix_rank: int
    n_pi_groups: int
    pi_monomials: tuple[str, ...]
    y_reference_scale: str
    raw_grammar_tree_count: int
    pi_candidates_evaluated: int
    asymptotic_admissible_count: int
    popperean_surviving_count: int
    crux_doe_triggered: bool
    crux_selected_index: int | None
    crux_variance_score: float
    selected_law_name: str
    selected_round_tier: int
    selected_formula: str
    train_r2: float
    discovery_wall_ms: float
    lean_theorem_tags: tuple[str, ...]
    predict_fn: Callable[[np.ndarray], np.ndarray]

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_name": self.target_name,
            "n_raw_variables": self.n_raw_variables,
            "si_matrix_rank": self.si_matrix_rank,
            "n_pi_groups": self.n_pi_groups,
            "pi_monomials": list(self.pi_monomials),
            "y_reference_scale": self.y_reference_scale,
            "raw_grammar_tree_count": self.raw_grammar_tree_count,
            "pi_candidates_evaluated": self.pi_candidates_evaluated,
            "asymptotic_admissible_count": self.asymptotic_admissible_count,
            "popperean_surviving_count": self.popperean_surviving_count,
            "crux_doe_triggered": self.crux_doe_triggered,
            "crux_selected_index": self.crux_selected_index,
            "crux_variance_score": round(self.crux_variance_score, 6),
            "selected_law_name": self.selected_law_name,
            "selected_round_tier": self.selected_round_tier,
            "selected_formula": self.selected_formula,
            "train_r2": round(self.train_r2, 6),
            "discovery_wall_ms": round(self.discovery_wall_ms, 3),
            "lean_theorem_tags": list(self.lean_theorem_tags),
        }


def discover_physical_law(
    input_variables: Sequence[PhysicalVariable],
    target_name: str,
    target_dim: Dim7,
    X_obs: np.ndarray,
    y_obs: np.ndarray,
    *,
    sigma_obs: np.ndarray | float = 0.03,
    asymptotic_gate: AsymptoticGateSpec | None = None,
    pivot_priority_indices: Sequence[int] | None = None,
    X_design_pool: np.ndarray | None = None,
    crux_oracle: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray | float]] | None = None,
) -> LawDiscoveryReport:
    """Discover a dimensionally homogeneous, asymptotically valid physical law via
    Buckingham-Pi reduction, Popperean interval falsification, `CruxDOE`, and `Try-Again@5`.
    """
    t0 = time.perf_counter_ns()
    X_curr = np.asarray(X_obs, dtype=np.float64)
    y_curr = np.asarray(y_obs, dtype=np.float64)
    if np.ndim(sigma_obs) == 0:
        med_y = float(np.median(np.abs(y_curr))) + 1e-12
        sig_curr = np.maximum(0.008 * med_y, float(sigma_obs) * np.abs(y_curr))
    else:
        sig_curr = np.asarray(sigma_obs, dtype=np.float64)

    basis = compute_buckingham_pi_basis(
        input_variables,
        target_name,
        target_dim,
        pivot_priority_indices=pivot_priority_indices,
    )
    gate = asymptotic_gate if asymptotic_gate is not None else AsymptoticGateSpec()

    raw_templates = _fit_pi_candidate_templates(
        basis, X_curr, y_curr, gate=gate, sigma_train=sig_curr
    )
    n_evaluated = len(raw_templates)
    prebuilt = _build_asymptotic_probes(basis, gate)

    admissible_laws: list[CandidateDimensionlessLaw] = []
    admissible_preds: dict[int, np.ndarray] = {}
    for idx_l, (tname, tier, formula, n_p, params, pred_fn) in enumerate(raw_templates, start=1):
        if not passes_asymptotic_gate(basis, pred_fn, gate, prebuilt_probes=prebuilt):
            continue
        y_hat = pred_fn(X_curr)
        r2 = _safe_r2(y_curr, y_hat)
        bic = _compute_bic(y_curr, y_hat, n_p, sigma=sig_curr)
        admissible_preds[idx_l] = y_hat
        admissible_laws.append(
            CandidateDimensionlessLaw(
                law_id=idx_l,
                template_name=tname,
                round_tier=tier,
                symbolic_formula=formula,
                n_params=n_p,
                params=params,
                predict_fn=pred_fn,
                train_r2=r2,
                bic_score=bic,
            )
        )

    if not admissible_laws:
        raise RuntimeError("No candidate dimensionless laws passed the asymptotic boundary gate")

    # Monotonic Popperean interval falsification (`LabAskWhyLean.falsified_law_eliminated_monotonically`)
    scale_int = 1_000_000
    y_ref_scale = max(1e-12, float(np.max(np.abs(y_curr))))
    obs_scaled = [
        (
            d_i,
            int(round(float(y_curr[d_i]) / y_ref_scale * scale_int)),
            max(1, int(math.ceil(4.5 * float(sig_curr[d_i]) / y_ref_scale * scale_int))),
        )
        for d_i in range(len(y_curr))
    ]
    preds_map: dict[tuple[int, int], tuple[int, int]] = {}
    for law in admissible_laws:
        yh = admissible_preds[law.law_id]
        for d_i in range(len(y_curr)):
            v_s = int(round(float(yh[d_i]) / y_ref_scale * scale_int)) if math.isfinite(float(yh[d_i])) else 10**12
            margin_s = max(5, int(round(0.012 * abs(v_s))))
            preds_map[(law.law_id, d_i)] = (v_s - margin_s, v_s + margin_s)

    surviving_ids = set(
        run_try_again_elimination_scaled(
            [law.law_id for law in admissible_laws],
            obs_scaled,
            preds_map,
        )
    )
    surviving_laws = [law for law in admissible_laws if law.law_id in surviving_ids]
    if not surviving_laws:
        # Fallback to top BIC admissible law if extreme outlier noise exceeded 4.5*sigma
        surviving_laws = [min(admissible_laws, key=lambda l: l.bic_score)]

    # Active `CruxDOE` discrimination if >= 2 laws survive and a design pool is provided
    crux_triggered = False
    crux_idx: int | None = None
    crux_var = 0.0
    if len(surviving_laws) >= 2 and X_design_pool is not None and len(X_design_pool) > 0:
        crux_triggered = True
        crux_idx, crux_var = design_crux_experiment(surviving_laws, X_design_pool)
        if crux_oracle is not None and crux_var > 1e-8:
            x_new = X_design_pool[crux_idx : crux_idx + 1]
            y_new, sig_new = crux_oracle(x_new)
            y_new_v = float(np.asarray(y_new).reshape(-1)[0])
            sig_new_v = (
                float(sig_new) * abs(y_new_v)
                if np.ndim(sig_new) == 0
                else float(np.asarray(sig_new).reshape(-1)[0])
            )
            new_datum_id = len(y_curr)
            new_obs_s = [
                (
                    new_datum_id,
                    int(round(y_new_v / y_ref_scale * scale_int)),
                    max(1, int(math.ceil(4.5 * sig_new_v / y_ref_scale * scale_int))),
                )
            ]
            new_preds_map: dict[tuple[int, int], tuple[int, int]] = {}
            margin_s = int(round(0.015 * scale_int))
            for law in surviving_laws:
                yh_new = float(law.predict_fn(x_new)[0])
                vs = int(round(yh_new / y_ref_scale * scale_int)) if math.isfinite(yh_new) else 10**12
                new_preds_map[(law.law_id, new_datum_id)] = (vs - margin_s, vs + margin_s)
            after_crux_ids = set(
                run_try_again_elimination_scaled(
                    [law.law_id for law in surviving_laws],
                    new_obs_s,
                    new_preds_map,
                )
            )
            if after_crux_ids:
                surviving_laws = [law for law in surviving_laws if law.law_id in after_crux_ids]

    # Select winner by minimum BIC (parsimony + accuracy) among Popperean survivors
    winner = min(surviving_laws, key=lambda l: l.bic_score)
    elapsed_ms = (time.perf_counter_ns() - t0) / 1e6

    return LawDiscoveryReport(
        target_name=target_name,
        n_raw_variables=len(input_variables),
        si_matrix_rank=basis.matrix_rank,
        n_pi_groups=basis.nullity,
        pi_monomials=tuple(pg.format_monomial() for pg in basis.pi_groups),
        y_reference_scale=basis.format_y_scale(),
        raw_grammar_tree_count=basis.raw_grammar_tree_count,
        pi_candidates_evaluated=n_evaluated,
        asymptotic_admissible_count=len(admissible_laws),
        popperean_surviving_count=len(surviving_laws),
        crux_doe_triggered=crux_triggered,
        crux_selected_index=crux_idx,
        crux_variance_score=crux_var,
        selected_law_name=winner.template_name,
        selected_round_tier=winner.round_tier,
        selected_formula=winner.symbolic_formula,
        train_r2=winner.train_r2,
        discovery_wall_ms=elapsed_ms,
        lean_theorem_tags=(
            "LabAskWhyLean.dimDiv_self_dimensionless",
            "LabAskWhyLean.transcendental_arg_must_be_dimensionless",
            "LabAskWhyLean.inhomogeneous_sum_denied",
            "LabAskWhyLean.falsified_law_eliminated_monotonically",
        ),
        predict_fn=winner.predict_fn,
    )


def run_cli_demo() -> dict[str, Any]:
    """Run an interactive CLI showcase rediscovering Michaelis-Menten competitive inhibition."""
    rng = np.random.default_rng(42)
    variables = (
        PhysicalVariable("V_max", SI_MOLAR_RATE, 0.5, 5.0),
        PhysicalVariable("K_m", SI_MOLAR_CONC, 0.2, 2.5),
        PhysicalVariable("K_i", SI_MOLAR_CONC, 0.2, 2.5),
        PhysicalVariable("S", SI_MOLAR_CONC, 0.05, 4.0),
        PhysicalVariable("I", SI_MOLAR_CONC, 0.0, 4.0),
    )
    # Sparse 18-point noisy kinetics dataset (with inhibitor restricted to low doses initially)
    n_pts = 18
    X_tr = np.column_stack(
        [
            rng.uniform(1.0, 3.0, n_pts),
            rng.uniform(0.4, 1.5, n_pts),
            rng.uniform(0.4, 1.5, n_pts),
            rng.uniform(0.1, 3.0, n_pts),
            rng.uniform(0.05, 2.5, n_pts),
        ]
    )
    v_true = X_tr[:, 0] * X_tr[:, 3] / (X_tr[:, 1] * (1.0 + X_tr[:, 4] / X_tr[:, 2]) + X_tr[:, 3])
    y_noisy = v_true * (1.0 + rng.normal(0.0, 0.008, n_pts))

    X_pool = np.column_stack(
        [
            np.full(24, 2.0),
            np.full(24, 0.8),
            np.full(24, 0.5),
            rng.uniform(0.2, 8.0, 24),
            rng.uniform(0.5, 8.0, 24),
        ]
    )
    report = discover_physical_law(
        variables,
        "v_rxn",
        SI_MOLAR_RATE,
        X_tr,
        y_noisy,
        sigma_obs=0.015,
        asymptotic_gate=AsymptoticGateSpec(
            zero_limit_vars=("S",),
            require_positive=True,
            monotonicity={"S": "increasing", "I": "decreasing"},
        ),
        pivot_priority_indices=(0, 1, 2),
        X_design_pool=X_pool,
        crux_oracle=lambda Xq: (
            Xq[:, 0] * Xq[:, 3] / (Xq[:, 1] * (1.0 + Xq[:, 4] / Xq[:, 2]) + Xq[:, 3]),
            0.01,
        ),
    )

    # Evaluate 10x unseen out-of-distribution extrapolation ([S], [I], V_max up to 10x training range!)
    X_ood = np.column_stack(
        [
            rng.uniform(10.0, 30.0, 60),
            rng.uniform(0.4, 1.5, 60),
            rng.uniform(0.4, 1.5, 60),
            rng.uniform(5.0, 30.0, 60),
            rng.uniform(5.0, 25.0, 60),
        ]
    )
    y_ood_true = (
        X_ood[:, 0] * X_ood[:, 3] / (X_ood[:, 1] * (1.0 + X_ood[:, 4] / X_ood[:, 2]) + X_ood[:, 3])
    )
    y_ood_pred = report.predict_fn(X_ood)
    ood_r2 = _safe_r2(y_ood_true, y_ood_pred)

    out = report.to_dict()
    out["ood_10x_r2"] = round(ood_r2, 6)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Formal SI Dimensional Algebra & Buckingham-Pi Symbolic Law Discovery CLI."
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON discovery report.")
    args = parser.parse_args(argv)

    payload = run_cli_demo()
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"[formal_law_discovery] Target={payload['target_name']} | "
            f"Raw grammar={payload['raw_grammar_tree_count']:,} -> "
            f"{payload['pi_candidates_evaluated']} Pi-laws "
            f"(Pi={payload['pi_monomials']}) | "
            f"Winner={payload['selected_law_name']} ({payload['selected_formula']}) | "
            f"Train R^2={payload['train_r2']:.5f}, 10x OOD R^2={payload['ood_10x_r2']:.5f} "
            f"in {payload['discovery_wall_ms']:.2f} ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
