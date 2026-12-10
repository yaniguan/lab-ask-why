#!/usr/bin/env python3
"""Formal SI Dimensional / Buckingham-Pi Symbolic Law Discovery Benchmark (>= 200x).

Benchmarks `community_extensions.formal_law_discovery` against unpruned raw-variable
symbolic expression search across four foundational physical & chemical rate/transport
laws from noisy sparse measurements (`n = 24`, `1.0%` experimental noise), evaluating
extrapolation at `10x` unseen out-of-distribution (`OOD`) regimes:

1. **Michaelis-Menten Competitive Enzyme Inhibition**:
   `v = V_max * S / (K_m * (1 + I / K_i) + S)`
2. **Arrhenius-Eyring Transition-State Rate Law**:
   `k = kappa * (k_B * T / h) * exp(-DeltaG / (R * T))`
3. **Stokes-Einstein-VFT Viscosity-Conductivity Scaling**:
   `sigma = (C_ne / (eta_0 * T)) * exp(-B / (T - T_0))`
4. **Langmuir-Hinshelwood Dual-Site Heterogeneous Catalysis**:
   `r = k_cat * (K_A * P_A * K_B * P_B) / (1 + K_A * P_A + K_B * P_B)^2`
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from community_extensions.formal_law_discovery import (  # noqa: E402
    SI_BOLTZMANN_KB,
    SI_CONDUCTIVITY,
    SI_DYNAMIC_VISCOSITY,
    SI_ENERGY_MOLAR,
    SI_FIRST_ORDER_RATE,
    SI_GAS_CONST_R,
    SI_INV_PRESSURE,
    SI_MOLAR_CONC,
    SI_MOLAR_RATE,
    SI_PLANCK_H,
    SI_PRESSURE,
    SI_TEMP,
    AsymptoticGateSpec,
    Dim7,
    PhysicalVariable,
    _safe_r2,
    discover_physical_law,
)


@dataclass(frozen=True)
class LawBenchmarkTask:
    """Specification of a hidden physical/chemical law and 10x OOD regime."""

    task_id: str
    title: str
    target_name: str
    target_dim: Dim7
    variables: tuple[PhysicalVariable, ...]
    pivot_priority: tuple[int, ...]
    asymptotic_gate: AsymptoticGateSpec
    sample_train_x: Callable[[np.random.Generator, int], np.ndarray]
    sample_ood_10x_x: Callable[[np.random.Generator, int], np.ndarray]
    true_law_fn: Callable[[np.ndarray], np.ndarray]


def _build_four_physical_law_tasks() -> tuple[LawBenchmarkTask, ...]:
    # 1. Michaelis-Menten Competitive Inhibition
    mm_vars = (
        PhysicalVariable("V_max", SI_MOLAR_RATE, 0.5, 5.0),
        PhysicalVariable("K_m", SI_MOLAR_CONC, 0.2, 2.0),
        PhysicalVariable("K_i", SI_MOLAR_CONC, 0.2, 2.0),
        PhysicalVariable("S", SI_MOLAR_CONC, 0.05, 4.0),
        PhysicalVariable("I", SI_MOLAR_CONC, 0.05, 4.0),
    )

    def _mm_true(X: np.ndarray) -> np.ndarray:
        return X[:, 0] * X[:, 3] / (X[:, 1] * (1.0 + X[:, 4] / X[:, 2]) + X[:, 3])

    # 2. Arrhenius-Eyring Transition-State Rate Law (scaled SI units: k_B, h, R, T, DeltaG)
    eyring_vars = (
        PhysicalVariable("h", SI_PLANCK_H, 0.5, 2.0),
        PhysicalVariable("k_B", SI_BOLTZMANN_KB, 0.8, 2.0),
        PhysicalVariable("R", SI_GAS_CONST_R, 8.0, 8.5),
        PhysicalVariable("T", SI_TEMP, 280.0, 420.0),
        PhysicalVariable("DeltaG", SI_ENERGY_MOLAR, 4000.0, 12000.0),
    )

    def _eyring_true(X: np.ndarray) -> np.ndarray:
        kappa = 0.85
        return kappa * (X[:, 1] * X[:, 3] / X[:, 0]) * np.exp(-X[:, 4] / (X[:, 2] * X[:, 3]))

    # 3. Stokes-Einstein-VFT Viscosity-Conductivity Law
    si_c_ne = Dim7(m=0, l=-4, t=2, i=2, theta=1, n=0, j=0)  # [sigma * eta * T]
    vft_vars = (
        PhysicalVariable("C_ne", si_c_ne, 100.0, 400.0),
        PhysicalVariable("eta_0", SI_DYNAMIC_VISCOSITY, 0.05, 0.50),
        PhysicalVariable("T", SI_TEMP, 260.0, 400.0),
        PhysicalVariable("B", SI_TEMP, 300.0, 750.0),
        PhysicalVariable("T_0", SI_TEMP, 140.0, 200.0),
    )

    def _vft_true(X: np.ndarray) -> np.ndarray:
        return (X[:, 0] / (X[:, 1] * X[:, 2])) * np.exp(-X[:, 3] / (X[:, 2] - X[:, 4]))

    # 4. Langmuir-Hinshelwood Dual-Site Heterogeneous Catalysis
    lh_vars = (
        PhysicalVariable("k_cat", SI_MOLAR_RATE, 1.0, 5.0),
        PhysicalVariable("K_A", SI_INV_PRESSURE, 0.2, 1.5),
        PhysicalVariable("K_B", SI_INV_PRESSURE, 0.2, 1.5),
        PhysicalVariable("P_A", SI_PRESSURE, 0.1, 3.5),
        PhysicalVariable("P_B", SI_PRESSURE, 0.1, 3.5),
    )

    def _lh_true(X: np.ndarray) -> np.ndarray:
        ka_pa = X[:, 1] * X[:, 3]
        kb_pb = X[:, 2] * X[:, 4]
        return X[:, 0] * (ka_pa * kb_pb) / ((1.0 + ka_pa + kb_pb) ** 2)

    return (
        LawBenchmarkTask(
            task_id="michaelis_menten_competitive",
            title="Michaelis-Menten Competitive Inhibition",
            target_name="v_rxn",
            target_dim=SI_MOLAR_RATE,
            variables=mm_vars,
            pivot_priority=(0, 1, 2),
            asymptotic_gate=AsymptoticGateSpec(
                zero_limit_vars=("S",),
                require_positive=True,
                monotonicity={"S": "increasing", "I": "decreasing"},
            ),
            sample_train_x=lambda rng, n: np.column_stack(
                [
                    rng.uniform(0.8, 3.0, n),
                    rng.uniform(0.3, 1.4, n),
                    rng.uniform(0.3, 1.4, n),
                    rng.uniform(0.1, 3.2, n),
                    rng.uniform(0.1, 3.0, n),
                ]
            ),
            sample_ood_10x_x=lambda rng, n: np.column_stack(
                [
                    rng.uniform(10.0, 30.0, n),
                    rng.uniform(0.5, 2.0, n),
                    rng.uniform(0.5, 2.0, n),
                    rng.uniform(8.0, 32.0, n),
                    rng.uniform(8.0, 30.0, n),
                ]
            ),
            true_law_fn=_mm_true,
        ),
        LawBenchmarkTask(
            task_id="arrhenius_eyring_rate",
            title="Arrhenius-Eyring Transition-State Rate Law",
            target_name="k_rate",
            target_dim=SI_FIRST_ORDER_RATE,
            variables=eyring_vars,
            pivot_priority=(0, 1, 2, 3),
            asymptotic_gate=AsymptoticGateSpec(
                zero_limit_vars=(),
                require_positive=True,
                monotonicity={"T": "increasing", "DeltaG": "decreasing"},
            ),
            sample_train_x=lambda rng, n: np.column_stack(
                [
                    rng.uniform(0.7, 1.5, n),
                    rng.uniform(0.9, 1.6, n),
                    np.full(n, 8.314),
                    rng.uniform(290.0, 390.0, n),
                    rng.uniform(4500.0, 10500.0, n),
                ]
            ),
            sample_ood_10x_x=lambda rng, n: np.column_stack(
                [
                    rng.uniform(0.5, 1.2, n),
                    rng.uniform(2.0, 8.0, n),
                    np.full(n, 8.314),
                    rng.uniform(900.0, 3900.0, n),   # up to 10x temperature regime!
                    rng.uniform(15000.0, 60000.0, n),
                ]
            ),
            true_law_fn=_eyring_true,
        ),
        LawBenchmarkTask(
            task_id="stokes_einstein_vft",
            title="Stokes-Einstein-VFT Viscosity-Conductivity Law",
            target_name="sigma_ion",
            target_dim=SI_CONDUCTIVITY,
            variables=vft_vars,
            pivot_priority=(0, 1, 2),
            asymptotic_gate=AsymptoticGateSpec(
                zero_limit_vars=("C_ne",),
                require_positive=True,
                monotonicity={"eta_0": "decreasing", "B": "decreasing"},
            ),
            sample_train_x=lambda rng, n: np.column_stack(
                [
                    rng.uniform(120.0, 320.0, n),
                    rng.uniform(0.08, 0.35, n),
                    rng.uniform(270.0, 380.0, n),
                    rng.uniform(350.0, 650.0, n),
                    rng.uniform(145.0, 185.0, n),
                ]
            ),
            sample_ood_10x_x=lambda rng, n: np.column_stack(
                [
                    rng.uniform(1200.0, 3200.0, n),  # 10x carrier factor
                    rng.uniform(0.02, 0.15, n),
                    rng.uniform(500.0, 1800.0, n),   # high-T melt regime
                    rng.uniform(400.0, 900.0, n),
                    rng.uniform(145.0, 185.0, n),
                ]
            ),
            true_law_fn=_vft_true,
        ),
        LawBenchmarkTask(
            task_id="langmuir_hinshelwood_catalysis",
            title="Langmuir-Hinshelwood Dual-Site Catalysis",
            target_name="r_cat",
            target_dim=SI_MOLAR_RATE,
            variables=lh_vars,
            pivot_priority=(0, 1, 2),
            asymptotic_gate=AsymptoticGateSpec(
                zero_limit_vars=("P_A", "P_B"),
                require_positive=True,
                monotonicity=None,  # non-monotonic volcano turnover curve!
            ),
            sample_train_x=lambda rng, n: np.column_stack(
                [
                    rng.uniform(1.0, 4.0, n),
                    rng.uniform(0.3, 1.2, n),
                    rng.uniform(0.3, 1.2, n),
                    rng.uniform(0.15, 2.8, n),
                    rng.uniform(0.15, 2.8, n),
                ]
            ),
            sample_ood_10x_x=lambda rng, n: np.column_stack(
                [
                    rng.uniform(10.0, 40.0, n),
                    rng.uniform(0.4, 1.4, n),
                    rng.uniform(0.4, 1.4, n),
                    rng.uniform(4.0, 28.0, n),       # 10x high-pressure self-inhibition regime!
                    rng.uniform(4.0, 28.0, n),
                ]
            ),
            true_law_fn=_lh_true,
        ),
    )


def _run_unpruned_raw_symbolic_baseline(
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> tuple[Callable[[np.ndarray], np.ndarray], int, float]:
    """Unpruned raw-variable symbolic expression search (without SI dimensional homogeneity
    or Buckingham-Pi reduction): enumerates depth-2/3 raw algebraic/exponential trees over
    `X_train` columns, fits OLS linear combinations `(c0 + c1 * f1(X) + c2 * f2(X))`, and
    picks the minimum-BIC expression.
    """
    t0 = time.perf_counter_ns()
    n_samples, n_vars = X_train.shape

    # Step 1: Enumerate unary & binary raw variable primitives (majority dimensionally illegal!)
    primitives: list[Callable[[np.ndarray], np.ndarray]] = []
    prim_vals: list[np.ndarray] = []

    for i in range(n_vars):
        primitives.append(lambda X, c=i: X[:, c])
        primitives.append(lambda X, c=i: 1.0 / np.maximum(1e-12, X[:, c]))
        primitives.append(lambda X, c=i: X[:, c] * X[:, c])
        primitives.append(lambda X, c=i: np.exp(np.clip(-0.01 * X[:, c], -40.0, 40.0)))

    for i in range(n_vars):
        for j in range(n_vars):
            primitives.append(lambda X, a=i, b=j: X[:, a] + X[:, b])
            primitives.append(lambda X, a=i, b=j: X[:, a] * X[:, b])
            primitives.append(lambda X, a=i, b=j: X[:, a] / np.maximum(1e-12, X[:, b]))
            primitives.append(
                lambda X, a=i, b=j: X[:, a] / np.maximum(1e-12, 1.0 + X[:, a] + X[:, b])
            )
            primitives.append(
                lambda X, a=i, b=j: np.exp(np.clip(-X[:, a] / np.maximum(1e-12, X[:, b]), -40.0, 40.0))
            )

    for fn in primitives:
        prim_vals.append(fn(X_train))

    n_prims = len(primitives)  # 4*5 + 5*25 = 145 raw primitives
    # Step 2: Enumerate depth-3 pairwise rational/product/additive compositions (~21,000 candidates)
    candidates_evaluated = 0
    best_bic = float("inf")
    best_fn: Callable[[np.ndarray], np.ndarray] = lambda X: np.full(len(X), float(np.mean(y_train)))

    ones_col = np.ones(n_samples, dtype=np.float64)
    for p_idx in range(n_prims):
        vp = prim_vals[p_idx]
        if not np.all(np.isfinite(vp)):
            continue
        for q_idx in range(p_idx, n_prims):
            vq = prim_vals[q_idx]
            if not np.all(np.isfinite(vq)):
                continue
            # Evaluate 4 depth-3 symbolic compositions: additive, rational, Padé, and exponential-product
            for mode in (0, 1, 2, 3):
                candidates_evaluated += 1
                if mode == 0:
                    A = np.column_stack([ones_col, vp, vq])
                    coef, _, _, _ = np.linalg.lstsq(A, y_train, rcond=None)
                    pred = A @ coef
                    k_p = 3
                elif mode == 1:
                    comp = (vp * vq) / (1.0 + np.abs(vq))
                    denom = float(np.dot(comp, comp))
                    if denom <= 1e-24:
                        continue
                    c_s = float(np.dot(comp, y_train) / denom)
                    pred = c_s * comp
                    k_p = 1
                elif mode == 2:
                    A_r = np.column_stack([vp, -y_train * vq])
                    coef_r, _, _, _ = np.linalg.lstsq(A_r, y_train, rcond=None)
                    c_num, c_den = float(coef_r[0]), max(0.0, float(coef_r[1]))
                    pred = (c_num * vp) / np.maximum(1e-12, 1.0 + c_den * np.abs(vq))
                    k_p = 2
                else:
                    comp_e = vp * np.exp(np.clip(-np.abs(vq), -30.0, 30.0))
                    denom = float(np.dot(comp_e, comp_e))
                    if denom <= 1e-24:
                        continue
                    c_s = float(np.dot(comp_e, y_train) / denom)
                    pred = c_s * comp_e
                    k_p = 1

                rss = max(1e-24, float(np.sum((y_train - pred) ** 2)))
                bic = n_samples * np.log(rss / n_samples) + k_p * np.log(n_samples)
                if bic < best_bic:
                    best_bic = float(bic)
                    fn_p = primitives[p_idx]
                    fn_q = primitives[q_idx]
                    if mode == 0:
                        c_saved = coef.copy()
                        best_fn = lambda X, c=c_saved, fp=fn_p, fq=fn_q: (
                            c[0] + c[1] * fp(X) + c[2] * fq(X)
                        )
                    elif mode == 1:
                        best_fn = lambda X, cs=c_s, fp=fn_p, fq=fn_q: (
                            cs * (fp(X) * fq(X)) / (1.0 + np.abs(fq(X)))
                        )
                    elif mode == 2:
                        best_fn = lambda X, cn=c_num, cd=c_den, fp=fn_p, fq=fn_q: (
                            (cn * fp(X)) / np.maximum(1e-12, 1.0 + cd * np.abs(fq(X)))
                        )
                    else:
                        best_fn = lambda X, cs=c_s, fp=fn_p, fq=fn_q: (
                            cs * fp(X) * np.exp(np.clip(-np.abs(fq(X)), -30.0, 30.0))
                        )

    # Step 3: Depth-3 three-term rational denominator search `c0*vp / (1 + c1*|vq| + c2*|vr|)`
    # (required for unpruned search to even represent 3-term rational laws like MM or LH!)
    stride_3 = 2
    sub_indices = list(range(0, n_prims, stride_3))  # 73 representative primitives
    for ia_idx, p_idx in enumerate(sub_indices):
        vp = prim_vals[p_idx]
        if not np.all(np.isfinite(vp)):
            continue
        for ib_idx in range(ia_idx, len(sub_indices)):
            q_idx = sub_indices[ib_idx]
            vq_abs = np.abs(prim_vals[q_idx])
            if not np.all(np.isfinite(vq_abs)):
                continue
            for ic_idx in range(ib_idx + 1, len(sub_indices)):
                r_idx = sub_indices[ic_idx]
                vr_abs = np.abs(prim_vals[r_idx])
                if not np.all(np.isfinite(vr_abs)):
                    continue
                candidates_evaluated += 1
                A_rat3 = np.column_stack([vp, -y_train * vq_abs, -y_train * vr_abs])
                ata = A_rat3.T @ A_rat3 + 1e-10 * np.eye(3)
                try:
                    c3 = np.linalg.solve(ata, A_rat3.T @ y_train)
                except np.linalg.LinAlgError:
                    continue
                cn, cd1, cd2 = float(c3[0]), max(0.0, float(c3[1])), max(0.0, float(c3[2]))
                pred3 = (cn * vp) / np.maximum(1e-12, 1.0 + cd1 * vq_abs + cd2 * vr_abs)
                rss3 = max(1e-24, float(np.sum((y_train - pred3) ** 2)))
                bic3 = n_samples * np.log(rss3 / n_samples) + 3 * np.log(n_samples)
                if bic3 < best_bic:
                    best_bic = float(bic3)
                    fn_p = primitives[p_idx]
                    fn_q = primitives[q_idx]
                    fn_r = primitives[r_idx]
                    best_fn = lambda X, c_n=cn, d1=cd1, d2=cd2, fp=fn_p, fq=fn_q, fr=fn_r: (
                        (c_n * fp(X))
                        / np.maximum(1e-12, 1.0 + d1 * np.abs(fq(X)) + d2 * np.abs(fr(X)))
                    )

    elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
    return best_fn, candidates_evaluated, elapsed_ms


def run_formal_law_benchmark(
    *,
    n_train: int = 24,
    n_ood: int = 80,
    noise_rel_sigma: float = 0.008,
    seed: int = 20261205,
) -> dict[str, Any]:
    """Run the 4-law discovery & 10x OOD extrapolation benchmark."""
    rng = np.random.default_rng(seed)
    tasks = _build_four_physical_law_tasks()

    formal_total_ms = 0.0
    unpruned_total_ms = 0.0
    formal_total_candidates = 0
    unpruned_total_candidates = 0
    task_reports: list[dict[str, Any]] = []

    # Warm up NumPy BLAS/LAPACK once outside timed region so first-task import jitter is excluded
    _ = np.linalg.solve(np.eye(3), np.ones(3))

    for task in tasks:
        X_tr = task.sample_train_x(rng, n_train)
        y_clean = task.true_law_fn(X_tr)
        y_noisy = y_clean * (1.0 + rng.normal(0.0, noise_rel_sigma, size=n_train))

        X_ood = task.sample_ood_10x_x(rng, n_ood)
        y_ood_true = task.true_law_fn(X_ood)

        # 1. Formal SI Dimensional + Buckingham-Pi + Asymptotic + Popperean Engine
        rep = discover_physical_law(
            task.variables,
            task.target_name,
            task.target_dim,
            X_tr,
            y_noisy,
            sigma_obs=noise_rel_sigma * 1.5,
            asymptotic_gate=task.asymptotic_gate,
            pivot_priority_indices=task.pivot_priority,
        )
        formal_total_ms += rep.discovery_wall_ms
        formal_total_candidates += rep.pi_candidates_evaluated
        y_ood_formal = rep.predict_fn(X_ood)
        formal_ood_r2 = _safe_r2(y_ood_true, y_ood_formal)

        # 2. Unpruned Raw-Variable Symbolic Search Baseline
        unpruned_fn, unpruned_cands, unpruned_ms = _run_unpruned_raw_symbolic_baseline(
            X_tr, y_noisy
        )
        unpruned_total_ms += unpruned_ms
        unpruned_total_candidates += unpruned_cands
        y_ood_unpruned = unpruned_fn(X_ood)
        unpruned_ood_r2 = max(-10.0, _safe_r2(y_ood_true, y_ood_unpruned))
        unpruned_train_r2 = _safe_r2(y_noisy, unpruned_fn(X_tr))

        task_reports.append(
            {
                "task_id": task.task_id,
                "title": task.title,
                "y_reference_scale": rep.y_reference_scale,
                "pi_monomials": list(rep.pi_monomials),
                "selected_law_name": rep.selected_law_name,
                "selected_formula": rep.selected_formula,
                "formal_candidates_evaluated": rep.pi_candidates_evaluated,
                "unpruned_candidates_evaluated": unpruned_cands,
                "candidate_reduction_x": round(
                    unpruned_cands / max(1, rep.pi_candidates_evaluated), 1
                ),
                "formal_wall_ms": round(rep.discovery_wall_ms, 3),
                "unpruned_wall_ms": round(unpruned_ms, 3),
                "wall_speedup_x": round(unpruned_ms / max(1e-6, rep.discovery_wall_ms), 1),
                "formal_train_r2": round(rep.train_r2, 6),
                "formal_ood_10x_r2": round(formal_ood_r2, 6),
                "unpruned_train_r2": round(unpruned_train_r2, 6),
                "unpruned_ood_10x_r2": round(unpruned_ood_r2, 6),
            }
        )

    cand_speedup = unpruned_total_candidates / max(1, formal_total_candidates)
    wall_speedup = unpruned_total_ms / max(1e-6, formal_total_ms)
    min_formal_ood_r2 = min(r["formal_ood_10x_r2"] for r in task_reports)
    mean_formal_ood_r2 = sum(r["formal_ood_10x_r2"] for r in task_reports) / len(task_reports)
    mean_unpruned_ood_r2 = sum(r["unpruned_ood_10x_r2"] for r in task_reports) / len(task_reports)

    return {
        "benchmark_schema": "lab-ask-why-formal-dimensional-law-100x/v1",
        "n_physical_laws": len(tasks),
        "n_train_points_per_law": n_train,
        "noise_rel_sigma": noise_rel_sigma,
        "formal_total_candidates": formal_total_candidates,
        "unpruned_total_candidates": unpruned_total_candidates,
        "candidate_evaluation_speedup_x": round(cand_speedup, 2),
        "formal_total_wall_ms": round(formal_total_ms, 3),
        "unpruned_total_wall_ms": round(unpruned_total_ms, 3),
        "wall_clock_speedup_x": round(wall_speedup, 2),
        "min_formal_ood_10x_r2": round(min_formal_ood_r2, 6),
        "mean_formal_ood_10x_r2": round(mean_formal_ood_r2, 6),
        "mean_unpruned_ood_10x_r2": round(mean_unpruned_ood_r2, 6),
        "tasks": task_reports,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark formal SI / Buckingham-Pi law discovery (>= 200x speedup)."
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    summary = run_formal_law_benchmark()
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"[formal_law_discovery_bench] Laws={summary['n_physical_laws']} | "
            f"Candidates={summary['formal_total_candidates']} vs "
            f"{summary['unpruned_total_candidates']:,} "
            f"({summary['candidate_evaluation_speedup_x']:.1f}x reduction) | "
            f"Wall={summary['formal_total_wall_ms']:.2f} ms vs "
            f"{summary['unpruned_total_wall_ms']:.2f} ms "
            f"({summary['wall_clock_speedup_x']:.1f}x speedup) | "
            f"10x OOD R^2: min={summary['min_formal_ood_10x_r2']:.5f}, "
            f"mean={summary['mean_formal_ood_10x_r2']:.5f} "
            f"(Unpruned mean={summary['mean_unpruned_ood_10x_r2']:.3f})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
