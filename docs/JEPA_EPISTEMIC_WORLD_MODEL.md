# Epistemic Belief-State JEPA World Model & Discriminating-Experiment Planner (`HypothesisJEPA`)

## Overview

`src/lab_ask_why/world_model_jepa.py` extends `lab-ask-why` from static rationale retrieval and Socratic control-well framing into an **Action-Conditioned Joint-Embedding Predictive Architecture (`HypothesisJEPA`)** for epistemic belief-state dynamics and counterfactual discriminating-experiment design.

Rather than reconstructing raw text tokens (which over-allocates capacity to surface phrasing and boilerplate abstract vocabulary), `HypothesisJEPA` predicts post-intervention belief representations directly on a normalized latent hypersphere $\mathbb{S}^{d-1}$ conditioned on candidate experimental interventions and rival scientific hypotheses ($H_1$ primary claim mechanism vs. $H_2$ literature obstruction / confounder).

## Architectural Components

1. **Train-Only Epistemic Tokenization & Normalization (`fit-only-on-train`)**:
   - Token IDF statistics (`fit_train_only_idf`) and continuous state/action scalers (`state_mu`, `state_sd`, `act_mu`, `act_sd`) are fitted strictly on training mechanism groups (`split_ids == 0`), preventing vocabulary or scale leakage into conformal calibration or held-out test domains.
2. **Dual `Rank + Value` Encoding + `Corpus Batch Metatoken`**:
   - Combines standardized feature magnitudes with within-sample normalized rank positions (`compute_within_sample_ranks_np`) for monotonic scale invariance across heterogeneous biomedical and chemical observables.
   - Injects a learnable `Corpus Batch Metatoken` during training (`SciFact` vs. literature-obstruction vs. minimal-edit negative sources) and zeros it at inference (`inference_zero_metatoken=True`) so downstream belief distances reflect epistemic mechanisms rather than corpus provenance.
3. **Anti-Collapse Regularization (`SIGReg` + `VICReg`) & Momentum EMA Target Encoder**:
   - Uses a stop-gradient Exponential Moving Average (`ema_tau = 0.96`) target encoder for masked belief prediction and multi-hypothesis state transitions.
   - Regularizes pre-normalized embeddings $z_{\text{raw}}$ via **SIGReg** (1D-sorted Sliced-Wasserstein-2 matching to an isotropic Gaussian reference) and **VICReg** (hinge standard-deviation floor plus off-diagonal covariance penalty), maintaining high singular-value effective rank (`effective_rank >= 4.0`).
4. **Hypothesis-Conditioned Action-Belief Dynamics & Exact Split-Conformal Trust Region**:
   - Predicts $(\hat{z}_{t+1}^{(H_1)}, \hat{z}_{t+1}^{(H_2)}, \log \hat{\sigma}^2)$ across five experimental action families:
     - `INERT_BUFFER_SHAM`
     - `SUBSTRATE_DOSE_ESCALATION`
     - `SELECTIVE_QUENCH_OR_MUTAGENESIS`
     - `BUFFER_PH_THERMAL_CLAMP`
     - `ORTHOGONAL_ISOTOPE_OR_ZYGOSITY_STRATIFICATION`
   - Calibrates latent prediction uncertainty on a disjoint calibration mechanism group (`split_ids == 1`) using the exact finite-sample order statistic:
     $$k = \lceil (n_{\text{cal}} + 1)(1 - \alpha) \rceil$$
5. **Epistemic Intent-to-Discriminating-Experiment-Action CEM Planner & Dual Null Controls**:
   - Compiles an `EpistemicIntent` into a concrete experimental action via latent **Cross-Entropy Method (CEM)** optimization warm-started by an inverse-dynamics proposal head.
   - Maximizes counterfactual **Sliced-$W_2$ divergence** between $H_1$ and $H_2$ posterior belief particle clouds while penalizing out-of-trust conformal uncertainty ($\hat{\sigma} > \hat{q}_{1-\alpha}$) and assay budget overruns.
   - Every candidate plan is audited against **Dual Null Controls**:
     1. **Inert Buffer Sham Null** ($W_2^{\text{inert}}$ under `INERT_BUFFER_SHAM`).
     2. **Random Hypothesis-Label Permutation Null** ($W_2^{\text{perm}}$ under random permutation of pooled $H_1 / H_2$ post-experiment belief particles).
   - Certifies `certified_discriminating = True` only when $\text{SNR} = \frac{W_2(a^*)}{\max(W_2^{\text{inert}}, W_2^{\text{perm}})} \ge \text{min\_snr\_over\_null}$ and $\hat{\sigma}(a^*) \le \hat{q}_{1-\alpha}$.

## Honest Sci-ML Evaluation Protocol (`LOAO`)

`evaluate_hypothesis_jepa_loao()` enforces Leave-One-Mechanism-Group-Out (`LOAO`) evaluation across eight disjoint mechanism domains (`gwas_synthetic_association`, `thalassemia_malaria_microcytosis`, `crispr_pam_seed_specificity`, `ester_hydrolysis_ph_buffer`, `enzyme_allosteric_vs_competitive`, `redox_radical_vs_ionic_pathway`, `rna_ribozyme_mg2_thermal_fold`, `transporter_saturable_vs_passive_diffusion`), benchmarking `HypothesisJEPA` against both `dumb_persistence` and `classical_ridge_policy` baselines in pure vectorized NumPy (with optional PyTorch support when installed):

| Arm (`seed=42`, Held-Out `ester_hydrolysis_ph_buffer`) | Probe MAE | Probe $R^2$ | Effective Rank | Rollout $H_1$ Cosine | Epistemic SNR / Dual Null | Certified Plan Rate |
|---|---:|---:|---:|---:|---:|---:|
| `dumb_persistence` | `0.2976` | `0.0000` | `1.000` | `0.6241` | `1.0000` | `0.0%` |
| `classical_ridge_policy` | `0.3066` | `-0.1663` | `7.576` | `0.8071` | `1.3500` | `0.0%` |
| **`hypothesis_jepa_sigreg_cem`** | **`0.1875`** | **`0.5786`** | **`16.533`** | **`0.8530`** | **`2.6103`** | **`100.0%`** |

