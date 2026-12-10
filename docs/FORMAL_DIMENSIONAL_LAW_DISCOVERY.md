# Formal SI Dimensional Algebra & Buckingham-Pi Symbolic Law Discovery (`>= 200x`)

`community_extensions/formal_law_discovery.py` and Section 6 of `lean/LabAskWhyLean.lean` extend `lab-ask-why` (`L6` Metacognitive & Epistemic Brain) from literature-grounded Socratic claim probing to **formally verified physical and chemical law discovery** from sparse, noisy experimental measurements.

---

## 1. Motivation: Why Raw Symbolic Regression Collapses Out-of-Distribution

Unconstrained symbolic regression over $n$ dimensional physical variables ($x_1, \dots, x_n$) searches a combinatorially explosive grammar ($> 10^6$ depth-3 trees for $n = 5$) dominated by **dimensionally illegal expressions** such as $[E_a] + [T]$ or $\exp([T])$. On small wet-lab datasets ($n_{\text{obs}} \approx 24$ noisy points), high-degree raw rational/exponential expressions easily achieve high in-domain $R^2$ (`0.72`--`0.98`) by fitting polynomial/Padé Taylor approximations, yet **catastrophically diverge (`R^2 < 0`) at `10x` unseen temperature, concentration, or pressure regimes**.

`formal_law_discovery` enforces four formal mathematical and epistemic filters before selecting a physical law:

1. **Exact 7-Base SI Dimensional Algebra ($\mathbb{Z}^7$: `[M, L, T, I, Theta, N, J]`)**: Every expression is typed in the free abelian group $\mathbb{Z}^7$ over the seven SI base units (`kg`, `m`, `s`, `A`, `K`, `mol`, `cd`), strictly rejecting inhomogeneous sums/differences ($A \pm B$ when $\dim(A) \neq \dim(B)$) and dimensional arguments to transcendental operators ($\exp(x), \log(x), \sin(x), \cos(x)$ when $\dim(x) \neq \mathbf{0}$).
2. **Exact Integer Nullspace Buckingham-$\Pi$ Reduction ($\ker(\mathbf{D}) \subset \mathbb{Z}^n$)**: Exact rational Reduced Row-Echelon Form (`fractions.Fraction` + LCM/GCD primitive integer projection) computes an exact integer basis for $\ker(\mathbf{D})$ and solves $\mathbf{D}\boldsymbol{\beta} = \mathbf{d}_y$ for the canonical reference output scale $y_{\text{scale}}(\mathbf{x}) = \prod_j x_j^{\beta_j}$ (for example automatically deriving the Eyring transition-state prefactor $k_B T / h$ with zero fitting!), collapsing `107,164` raw candidate trees per task down to `3`--`63` dimensionless $\Pi$-laws.
3. **Asymptotic Boundary & Monotonicity Gate (`AsymptoticGateSpec`)**: Rejects candidate dimensionless forms violating physical boundary limits ($\lim_{c \to 0^+} r = 0$), interior positivity ($y > 0$), or partial-derivative sign constraints ($\partial v / \partial [S] > 0$, $\partial v / \partial [I] < 0$).
4. **Monotonic Popperean Interval Falsification, `CruxDOE` & `Try-Again@5`**: Candidate laws whose formal prediction bands are disjoint from experimental confidence intervals $[y_e - k\sigma_e, y_e + k\sigma_e]$ are permanently eliminated across all subsequent discovery tiers (`falsified_law_eliminated_monotonically`). When multiple laws survive sparse observations, **`CruxDOE`** designs the active experiment $\mathbf{x}^* = \arg\max_{\mathbf{x} \in \mathcal{X}} \operatorname{Var}_{h \in \mathcal{H}_{\text{surv}}}(\hat{y}_h(\mathbf{x}) / \bar{y}(\mathbf{x}))$ that maximally separates competing hypotheses.

---

## 2. Lean 4.36.0 Formal Proofs (`lean/LabAskWhyLean.lean`, Section 6)

All `9` new theorems in Section 6 (`30` total theorems in `LabAskWhyLean.lean`) compile under Lean `v4.36.0` with **`0 sorry`**, **`0 warnings`**, and **standard Lean axioms only** (`propext`, `Classical.choice`, `Quot.sound`), verified alongside **`180/180` Python `#eval` differential parity cases** in `scripts/verify_lean_parity.py`:

| Lean 4.36.0 Theorem | Formal Guarantee |
|---|---|
| `dimMul_comm` | Commutativity of physical quantity multiplication in $\mathbb{Z}^7$ (`dimMul a b = dimMul b a`). |
| `dimMul_assoc` | Associativity of physical quantity multiplication in $\mathbb{Z}^7$. |
| `dimDiv_self_dimensionless` | Any self-quotient $Q / Q$ is strictly dimensionless (`isDimensionless (dimDiv d d) = true`). |
| `dimPow_zero_dimensionless` | Raising any physical dimension to power $0$ yields `dimZero`. |
| `dimPow_mul_distrib` | Integer exponentiation distributes over dimensional multiplication (`dimPow (dimMul a b) k = dimMul (dimPow a k) (dimPow b k)`). |
| `transcendental_arg_must_be_dimensionless` | `checkExprDim` returns `none` for `exp(x)`, `log(x)`, `sin(x)`, and `cos(x)` whenever `isDimensionless (dim x) = false`. |
| `inhomogeneous_sum_denied` | `checkExprDim` returns `none` for both `A + B` and `A - B` whenever `dim(A) != dim(B)`. |
| `falsified_law_eliminated_monotonically` | Once experimental datum $d$ refutes law $h$ (`datumRefutesLaw d (evalLaw h d.datumId) = true`), $h \notin \text{runTryAgainElimination}\dots$ across all subsequent `Try-Again` rounds. |
| `surviving_laws_consistent_with_all_data` | Every law surviving `runTryAgainElimination` belongs to the initial hypothesis pool and satisfies `datumRefutesLaw = false` on every observed datum. |

---

## 3. CLI & Benchmark Reproduction (`>= 200x` Speedup + `10x` OOD Extrapolation)

```bash
# Run single-law CLI demo (Michaelis-Menten competitive inhibition + CruxDOE)
python -m community_extensions.formal_law_discovery --json

# Run 4-law discovery & 10x OOD extrapolation benchmark
python benchmarks/formal_law_discovery_bench.py --json

# Verify all 30 Lean 4.36.0 theorems + 180/180 Python differential parity checks
python scripts/verify_lean_parity.py --clean
```

### Measured 4-Law Benchmark (`n = 24` noisy points/law, `0.8%` relative Gaussian noise, `10x` unseen OOD regime)

| Physical / Chemical Law | Exact Derived Scale & $\Pi$-Monomials | Candidates (`Formal` vs `Unpruned`) | Wall Time (`Formal` vs `Unpruned`) | Formal `10x` OOD $R^2$ | Unpruned `10x` OOD $R^2$ |
|---|---|---:|---:|---:|---:|
| **Michaelis--Menten Competitive Inhibition** | $y_{\text{scale}} = V_{\max}$, $\Pi = \{S/K_m, I/K_i, \dots\}$ | `63` vs `107,164` (`1,701.0x`) | `12.07 ms` vs `1,638.00 ms` (`135.8x`) | **`1.000000`** | `-1.272405` |
| **Arrhenius--Eyring Transition-State Rate** | $y_{\text{scale}} = k_B T / h$, $\Pi = \{\Delta G / (R T)\}$ | `3` vs `107,164` (`35,721.3x`) | `0.98 ms` vs `1,613.54 ms` (`1,643.8x`) | **`0.999986`** | `-0.851397` |
| **Stokes--Einstein--VFT Conductivity** | $y_{\text{scale}} = C_{ne} / (\eta_0 T)$, $\Pi = \{B/T, T_0/T, T_0/B\}$ | `28` vs `107,164` (`3,827.3x`) | `3.93 ms` vs `1,620.75 ms` (`413.0x`) | **`0.999977`** | `-2.089757` |
| **Langmuir--Hinshelwood Dual-Site Catalysis** | $y_{\text{scale}} = k_{\text{cat}}$, $\Pi = \{K_A P_A, K_B P_B, \dots\}$ | `49` vs `107,164` (`2,187.0x`) | `3.44 ms` vs `1,648.29 ms` (`479.3x`) | **`1.000000`** | `-0.681634` |
| **Aggregate (`4` Laws)** | Exact $\ker(\mathbf{D}) \subset \mathbb{Z}^n$ + Popperean `Try-Again@5` | **`143` vs `428,656` (`2,997.59x`)** | **`20.41 ms` vs `6,520.57 ms` (`319.47x`)** | **`0.999991` mean (`0.999977` min)** | `-1.223798` mean |
