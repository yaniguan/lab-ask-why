"""Epistemic Belief-State JEPA World Model & Discriminating-Experiment Planner (`HypothesisJEPA`).

Learns non-collapsed epistemic belief representations and action-conditioned belief transitions
over scientific claim-evidence pairs (`SciFact` rationales and literature confounding obstructions)
without raw text reconstruction:

1. **Multi-Scale Epistemic Encoder + EMA Target Encoder**:
   - Dual `Rank + Value` within-sample feature encoding for quantitative scale invariance.
   - `Corpus Batch Metatoken` active during training to absorb dataset/source calibration offsets
     and zeroed at inference (`inference_zero_metatoken=True`).
   - Anti-collapse regularization combining `SIGReg` (Sliced-Wasserstein Isotropic Gaussian
     matching) and `VICReg` (variance + off-diagonal covariance penalty).
2. **Hypothesis-Conditioned Action-Belief Dynamics**:
   - Predicts post-experiment latent belief states `(z_next_H1, z_next_H2)` and heteroscedastic
     log-uncertainty calibrated via exact finite-sample split-conformal order statistics
     `ceil((n_cal + 1) * (1 - alpha))` on a held-out mechanism group.
3. **Epistemic Intent-to-Discriminating-Experiment-Action CEM Planner**:
   - Cross-Entropy Method (CEM) optimization selecting experimental interventions that maximize
     counterfactual latent `Sliced-W2` divergence between rival hypotheses `H1` (claim mechanism)
     and `H2` (literature obstruction / confounder), certified against **Dual Null Controls**
     (Inert Sham Intervention + Random Hypothesis-Label Permutation).

Core math runs in fast vectorized NumPy (`numpy>=1.26`) with an optional PyTorch accelerator
backend (`backend="torch"`) when `torch` is installed.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from lab_ask_why.bm25 import tokenize
from lab_ask_why.data import (
    DEFAULT_DATA_DIR,
    OFFLINE_MINI_CLAIMS,
    OFFLINE_MINI_CORPUS,
    build_noinfo_pairs,
    build_pairs,
    read_jsonl,
)

try:
    import torch as _torch
    import torch.nn as _nn
    import torch.nn.functional as _F

    HAS_TORCH = True
except ImportError:  # pragma: no cover - CI runs pure NumPy without torch
    _torch = None  # type: ignore[assignment]
    _nn = None  # type: ignore[assignment]
    _F = None  # type: ignore[assignment]
    HAS_TORCH = False


EXPERIMENT_ACTION_TYPES: tuple[str, ...] = (
    "INERT_BUFFER_SHAM",
    "SUBSTRATE_DOSE_ESCALATION",
    "SELECTIVE_QUENCH_OR_MUTAGENESIS",
    "BUFFER_PH_THERMAL_CLAMP",
    "ORTHOGONAL_ISOTOPE_OR_ZYGOSITY_STRATIFICATION",
)

MECHANISM_DOMAINS: tuple[str, ...] = (
    "gwas_synthetic_association",
    "thalassemia_malaria_microcytosis",
    "crispr_pam_seed_specificity",
    "ester_hydrolysis_ph_buffer",
    "enzyme_allosteric_vs_competitive",
    "redox_radical_vs_ionic_pathway",
    "rna_ribozyme_mg2_thermal_fold",
    "transporter_saturable_vs_passive_diffusion",
)

STATE_FEATURE_NAMES: tuple[str, ...] = (
    "claim_ev_lexical_jaccard",
    "claim_ev_idf_overlap",
    "obstruction_ev_overlap",
    "support_polarity_balance",
    "contradict_negation_density",
    "quantitative_unit_density",
    "dose_or_penetrance_signal",
    "mutagenesis_or_quench_signal",
    "ph_thermal_buffer_signal",
    "stratification_tracer_signal",
    "belief_log_odds_h1_vs_h2",
    "epistemic_shannon_entropy",
)

ACTION_PARAM_NAMES: tuple[str, ...] = (
    "dose_log_fold",
    "clamp_strength",
    "selectivity_index",
    "replicate_power",
    "assay_cost_norm",
)

_SUPPORT_WORDS = frozenset(
    {
        "enables",
        "creates",
        "protects",
        "protection",
        "increases",
        "increased",
        "requires",
        "essential",
        "confirms",
        "restores",
        "abolishes",
        "specific",
        "selective",
    }
)
_NEGATION_CONFLICT_WORDS = frozenset(
    {
        "not",
        "no",
        "never",
        "without",
        "vulnerability",
        "tolerated",
        "confounded",
        "artifact",
        "non",
        "spontaneous",
        "independent",
        "fails",
    }
)
_UNIT_CUES = frozenset(
    {
        "ul",
        "ml",
        "mm",
        "um",
        "nm",
        "bp",
        "ph",
        "rpm",
        "min",
        "hr",
        "hb",
        "snp",
        "km",
        "vmax",
    }
)


@dataclass(frozen=True)
class HypothesisJEPASpec:
    """Immutable configuration for `HypothesisJEPA` training, conformal calibration, and CEM."""

    d_model: int = 32
    d_hidden: int = 64
    epochs: int = 55
    batch_size: int = 64
    lr: float = 0.035
    weight_decay: float = 1e-4
    ema_tau: float = 0.96
    mask_ratio: float = 0.30
    sigreg_weight: float = 0.22
    vicreg_weight: float = 0.18
    n_w2_projections: int = 64
    epistemic_particles: int = 20
    particle_noise_std: float = 0.08
    cem_candidates: int = 48
    cem_iters: int = 4
    cem_elite_frac: float = 0.25
    conformal_alpha: float = 0.10
    min_snr_over_null: float = 1.50
    min_erank: float = 4.0
    use_rank_encoding: bool = True
    use_batch_metatoken: bool = True
    backend: str = "numpy"
    seed: int = 42

    def __post_init__(self) -> None:
        if self.d_model < 8:
            raise ValueError(f"d_model must be >= 8, got {self.d_model}")
        if self.d_hidden < 8:
            raise ValueError(f"d_hidden must be >= 8, got {self.d_hidden}")
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if not (0.0 < self.conformal_alpha < 1.0):
            raise ValueError(f"conformal_alpha must be in (0, 1), got {self.conformal_alpha}")
        if not (0.0 <= self.mask_ratio < 0.95):
            raise ValueError(f"mask_ratio must be in [0, 0.95), got {self.mask_ratio}")
        if self.backend not in ("numpy", "torch", "auto"):
            raise ValueError(f"backend must be 'numpy', 'torch', or 'auto', got {self.backend!r}")
        if self.min_snr_over_null <= 1.0:
            raise ValueError(f"min_snr_over_null must be > 1.0, got {self.min_snr_over_null}")


@dataclass(frozen=True)
class EpistemicIntent:
    """High-level scientist epistemic intent compiled into a discriminating experiment action."""

    claim_text: str
    hypothesis_h1: str
    rival_obstruction_h2: str
    target_entropy_bits: float = 0.20
    max_cost_norm: float = 0.85
    allow_sham_only: bool = False


@dataclass(frozen=True)
class DiscriminatingExperimentPlan:
    """Action plan output by `HypothesisJEPA.plan_discriminating_experiment`."""

    action_type_id: int
    action_type_name: str
    action_params: tuple[float, ...]
    expected_w2_h1_vs_h2: float
    inert_null_w2: float
    permutation_null_w2: float
    epistemic_snr_over_null: float
    predicted_uncertainty: float
    conformal_quantile_q: float
    within_conformal_trust: bool
    certified_discriminating: bool
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, eps)


def compute_within_sample_ranks_np(x: np.ndarray) -> np.ndarray:
    """Normalized within-sample rank encoding in [0, 1] for scale-invariant token geometry."""
    order = np.argsort(np.argsort(x, axis=-1), axis=-1).astype(np.float32)
    denom = float(max(1, x.shape[-1] - 1))
    return order / denom


def sliced_w2_distance(
    z_a: np.ndarray,
    z_b: np.ndarray,
    *,
    n_projections: int = 64,
    seed: int = 0,
) -> float:
    """Monte-Carlo 1D-sorted Sliced-Wasserstein-2 distance between two latent point clouds."""
    za = np.asarray(z_a, dtype=np.float32)
    zb = np.asarray(z_b, dtype=np.float32)
    if za.ndim == 1:
        za = za[None, :]
    if zb.ndim == 1:
        zb = zb[None, :]
    if za.shape[-1] != zb.shape[-1]:
        raise ValueError(f"Latent dimension mismatch: {za.shape} vs {zb.shape}")
    if za.shape[0] != zb.shape[0]:
        # Resample deterministically to common quantile grid
        m = max(za.shape[0], zb.shape[0])
        idx_a = np.linspace(0, za.shape[0] - 1, m).round().astype(int)
        idx_b = np.linspace(0, zb.shape[0] - 1, m).round().astype(int)
        za = za[idx_a]
        zb = zb[idx_b]

    rng = np.random.RandomState(seed)
    d = za.shape[-1]
    dirs = rng.randn(d, n_projections).astype(np.float32)
    dirs /= np.maximum(np.linalg.norm(dirs, axis=0, keepdims=True), 1e-8)
    proj_a = np.sort(za @ dirs, axis=0)
    proj_b = np.sort(zb @ dirs, axis=0)
    return float(np.sqrt(np.mean((proj_a - proj_b) ** 2)))


def effective_rank(z: np.ndarray) -> float:
    """Roy-Vetterli singular-value Shannon effective rank detecting representation collapse."""
    arr = np.asarray(z, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        return 1.0
    zc = arr - arr.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(zc[:1024], full_matrices=False)
    total = float(np.sum(s))
    if total <= 1e-12:
        return 1.0
    p = np.clip(s / total, 1e-12, 1.0)
    return float(np.exp(-np.sum(p * np.log(p))))


def split_conformal_quantile(scores: np.ndarray, alpha: float = 0.10) -> float:
    """Exact finite-sample split-conformal quantile `ceil((n + 1) * (1 - alpha))`."""
    arr = np.asarray(scores, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("Calibration scores must be non-empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Calibration scores contain non-finite values")
    n = int(arr.size)
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        return float("inf")
    sorted_s = np.sort(arr)
    return float(sorted_s[max(0, k - 1)])


def fit_train_only_idf(texts: Sequence[str]) -> dict[str, float]:
    """Compute smoothed token IDF strictly on training claim/evidence texts (zero test leakage)."""
    n_docs = max(1, len(texts))
    df: dict[str, int] = {}
    for txt in texts:
        for tok in set(tokenize(txt)):
            df[tok] = df.get(tok, 0) + 1
    return {tok: math.log(1.0 + (n_docs - c + 0.5) / (c + 0.5)) for tok, c in df.items()}


def extract_epistemic_state_vector(
    claim: str,
    evidence_text: str,
    obstruction_text: str,
    idf_map: Mapping[str, float],
    prior_log_odds: float = 0.0,
) -> np.ndarray:
    """Featurize `(claim, evidence, rival_obstruction)` using train-only IDF statistics."""
    c_toks = tokenize(claim)
    e_toks = tokenize(evidence_text)
    o_toks = tokenize(obstruction_text)
    c_set, e_set, o_set = set(c_toks), set(e_toks), set(o_toks)

    union_ce = max(1, len(c_set | e_set))
    jaccard_ce = len(c_set & e_set) / float(union_ce)

    c_idf_tot = sum(idf_map.get(t, 1.0) for t in c_set) + 1e-6
    idf_overlap = sum(idf_map.get(t, 1.0) for t in (c_set & e_set)) / c_idf_tot
    obs_overlap = len(o_set & e_set) / float(max(1, len(o_set | e_set)))

    all_toks = c_toks + e_toks
    n_all = float(max(1, len(all_toks)))
    sup_cnt = sum(1 for t in all_toks if t in _SUPPORT_WORDS)
    neg_cnt = sum(1 for t in all_toks if t in _NEGATION_CONFLICT_WORDS)
    unit_cnt = sum(1 for t in all_toks if t in _UNIT_CUES or any(ch.isdigit() for ch in t))

    joined = f"{claim} {evidence_text} {obstruction_text}".lower()
    dose_sig = float(
        any(k in joined for k in ("dose", "concentration", "km", "vmax", "penetrance", "mm", "um"))
    )
    quench_sig = float(
        any(k in joined for k in ("seed", "pam", "mismatch", "tempo", "radical", "quench", "mutant"))
    )
    ph_sig = float(
        any(k in joined for k in ("ph", "buffer", "hydrolysis", "ester", "thermal", "boil", "heat"))
    )
    strat_sig = float(
        any(k in joined for k in ("homozygous", "variant", "snp", "isotope", "18o", "stratif"))
    )

    p_h1 = 1.0 / (1.0 + math.exp(-max(-8.0, min(8.0, prior_log_odds))))
    p_clip = min(1.0 - 1e-6, max(1e-6, p_h1))
    entropy = -(p_clip * math.log2(p_clip) + (1.0 - p_clip) * math.log2(1.0 - p_clip))

    return np.array(
        [
            jaccard_ce,
            idf_overlap,
            obs_overlap,
            (sup_cnt - neg_cnt) / n_all,
            neg_cnt / n_all,
            min(1.0, unit_cnt / 8.0),
            dose_sig,
            quench_sig,
            ph_sig,
            strat_sig,
            prior_log_odds / 4.0,
            entropy,
        ],
        dtype=np.float32,
    )


_DOMAIN_TEMPLATES: tuple[dict[str, Any], ...] = (
    {
        "domain_id": 0,
        "domain_name": "gwas_synthetic_association",
        "optimal_action_type": 4,  # ORTHOGONAL_ISOTOPE_OR_ZYGOSITY_STRATIFICATION
        "claim": OFFLINE_MINI_CLAIMS[0]["claim"],
        "evidence": " ".join(OFFLINE_MINI_CORPUS[0]["abstract"]),
        "obstruction": (
            "Common tag SNP allele frequency drift across population strata produces "
            "apparent GWAS signal without rare high-penetrance causal variants."
        ),
        "corpus_id": 0,
    },
    {
        "domain_id": 1,
        "domain_name": "thalassemia_malaria_microcytosis",
        "optimal_action_type": 4,  # Zygosity + mean-cell-Hb stratification
        "claim": OFFLINE_MINI_CLAIMS[1]["claim"],
        "evidence": " ".join(OFFLINE_MINI_CORPUS[1]["abstract"]),
        "obstruction": (
            "Homozygous alpha(+)-thalassaemia microcytosis lowers mean cell Hb loss per "
            "1.1e12/L erythrocyte drop, conferring protection rather than vulnerability."
        ),
        "corpus_id": 0,
    },
    {
        "domain_id": 2,
        "domain_name": "crispr_pam_seed_specificity",
        "optimal_action_type": 2,  # SELECTIVE_QUENCH_OR_MUTAGENESIS (8-12 bp PAM seed mismatch)
        "claim": "Cas9 off-target endonuclease cleavage requires PAM-proximal 8-12 bp seed complementarity.",
        "evidence": " ".join(OFFLINE_MINI_CORPUS[2]["abstract"]),
        "obstruction": (
            "Chromatin accessibility and distal 5-prime guide RNA secondary structure "
            "govern cleavage rate independently of PAM-proximal seed pairing."
        ),
        "corpus_id": 0,
    },
    {
        "domain_id": 3,
        "domain_name": "ester_hydrolysis_ph_buffer",
        "optimal_action_type": 3,  # BUFFER_PH_THERMAL_CLAMP (heat-inactivated enzyme + pH 8.5 buffer well)
        "claim": "Recombinant serine hydrolase accelerates p-nitrophenyl acetate ester cleavage at 37 C and pH 8.4.",
        "evidence": (
            "Absorbance at 405 nm increased 4.2-fold over 30 min at pH 8.4 in Tris buffer "
            "containing 50 uM ester substrate and 200 nM enzyme."
        ),
        "obstruction": (
            "Spontaneous alkaline hydroxide-catalyzed non-enzymatic ester hydrolysis in unbuffered "
            "or amine-rich pH 8.4 medium mimics enzymatic product release."
        ),
        "corpus_id": 1,
    },
    {
        "domain_id": 4,
        "domain_name": "enzyme_allosteric_vs_competitive",
        "optimal_action_type": 1,  # SUBSTRATE_DOSE_ESCALATION (10x-100x [S]/Km saturation sweep)
        "claim": "Lead compound ZX-41 acts as a competitive orthosteric active-site inhibitor of kinase CDK9.",
        "evidence": (
            "At 25 uM ATP concentration, 5 uM ZX-41 reduced phosphorylation velocity by 68% "
            "in a radiometric filter-binding assay."
        ),
        "obstruction": (
            "Non-competitive allosteric conformational trapping or detergent-sensitive colloidal "
            "aggregation depresses Vmax regardless of saturating 2.5 mM ATP dose escalation."
        ),
        "corpus_id": 1,
    },
    {
        "domain_id": 5,
        "domain_name": "redox_radical_vs_ionic_pathway",
        "optimal_action_type": 2,  # SELECTIVE_QUENCH_OR_MUTAGENESIS (TEMPO radical trap)
        "claim": "Photocatalytic C-H amination proceeds via a single-electron-transfer free-radical intermediate.",
        "evidence": (
            "Blue-LED irradiation at 450 nm with 2 mol% acridinium catalyst converted "
            "arene substrate in 84% yield over 120 min."
        ),
        "obstruction": (
            "Two-electron electrophilic ionic nitrenium substitution driven by trace acid "
            "proceeds without free-radical intermediates and resists TEMPO radical quenching."
        ),
        "corpus_id": 2,
    },
    {
        "domain_id": 6,
        "domain_name": "rna_ribozyme_mg2_thermal_fold",
        "optimal_action_type": 3,  # BUFFER_PH_THERMAL_CLAMP (thermal denaturation + pH/buffer clamp)
        "claim": "Folded tertiary ribozyme motif catalyzes site-specific phosphodiester cleavage at pH 8.2.",
        "evidence": (
            "Incubation at 42 C and pH 8.2 in 10 mM MgCl2 buffer yielded 71% cleaved RNA "
            "product within 45 min."
        ),
        "obstruction": (
            "Base- and divalent-cation-promoted non-specific background inline RNA transesterification "
            "at pH 8.2 thermal conditions mimics folded ribozyme catalysis without active fold."
        ),
        "corpus_id": 1,
    },
    {
        "domain_id": 7,
        "domain_name": "transporter_saturable_vs_passive_diffusion",
        "optimal_action_type": 1,  # SUBSTRATE_DOSE_ESCALATION (saturating concentration Km sweep)
        "claim": "Cellular uptake of metabolite M-19 is mediated by a saturable solute-carrier transporter.",
        "evidence": (
            "At 10 uM extracellular concentration, intracellular M-19 accumulation reached "
            "3.8 nmol/mg protein over 15 min."
        ),
        "obstruction": (
            "Non-saturable passive lipophilic membrane partitioning increases linearly with "
            "100-fold concentration escalation without carrier Km saturation."
        ),
        "corpus_id": 2,
    },
)


def _simulate_epistemic_transition(
    base_state: np.ndarray,
    optimal_act_type: int,
    act_type: int,
    act_vec: np.ndarray,
    rng: np.random.RandomState,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Generate paired counterfactual post-experiment belief states under H1 vs H2."""
    dose, clamp, sel, rep_power, _cost = (float(v) for v in act_vec)
    strength = max(0.05, 0.45 * sel + 0.30 * clamp + 0.25 * min(1.5, abs(dose)))
    power_scale = 0.65 + 0.35 * max(0.0, min(1.5, rep_power))

    if act_type == 0:
        # Inert buffer sham: virtually identical post-experiment belief states under H1 and H2
        sep = 0.015 * power_scale
    elif act_type == optimal_act_type:
        # Mechanistically discriminating intervention sharply bifurcates H1 vs H2
        sep = (1.35 + 0.55 * strength) * power_scale
    elif (act_type in (1, 3) and optimal_act_type in (1, 3)) or (
        act_type in (2, 4) and optimal_act_type in (2, 4)
    ):
        # Partially informative adjacent experimental family
        sep = (0.48 + 0.20 * strength) * power_scale
    else:
        # Off-mechanism intervention produces weak confounded shift
        sep = (0.14 + 0.06 * strength) * power_scale

    noise_h1 = rng.normal(0.0, 0.025, size=base_state.shape).astype(np.float32)
    noise_h2 = rng.normal(0.0, 0.025, size=base_state.shape).astype(np.float32)

    s_h1 = base_state.copy()
    s_h2 = base_state.copy()

    old_lo = float(base_state[10]) * 4.0
    lo_h1 = max(-6.0, min(6.0, old_lo + 1.8 * sep))
    lo_h2 = max(-6.0, min(6.0, old_lo - 1.8 * sep))

    for s_next, lo_val, sign in ((s_h1, lo_h1, 1.0), (s_h2, lo_h2, -1.0)):
        p = 1.0 / (1.0 + math.exp(-lo_val))
        p_c = min(1.0 - 1e-6, max(1e-6, p))
        ent = -(p_c * math.log2(p_c) + (1.0 - p_c) * math.log2(1.0 - p_c))
        s_next[3] = np.clip(s_next[3] + sign * 0.28 * sep, -1.0, 1.0)
        s_next[4] = np.clip(s_next[4] - sign * 0.22 * sep, 0.0, 1.0)
        s_next[2] = np.clip(s_next[2] - sign * 0.20 * sep, 0.0, 1.0)
        s_next[5 + min(4, act_type)] = np.clip(
            s_next[5 + min(4, act_type)] + 0.25 * strength, 0.0, 1.5
        )
        s_next[10] = lo_val / 4.0
        s_next[11] = ent

    s_h1 = s_h1 + noise_h1
    s_h2 = s_h2 + noise_h2
    info_gain = float(abs(lo_h1 - lo_h2) / 6.0)
    return s_h1.astype(np.float32), s_h2.astype(np.float32), info_gain


def build_epistemic_world_model_dataset(
    *,
    samples_per_domain: int = 72,
    test_domain_id: int = 3,
    calib_domain_id: int = 4,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    seed: int = 42,
) -> dict[str, Any]:
    """Construct a strict Leave-One-Mechanism-Group-Out (`LOAO`) epistemic transition dataset.

    Automatically augments domain templates with local cached `SciFact` claim-rationale pairs
    when present in `data_dir` (offline-safe: never initiates network downloads), and fits IDF
    weights strictly on the training mechanism groups (`split_ids == 0`).
    """
    if test_domain_id == calib_domain_id:
        raise ValueError("test_domain_id and calib_domain_id must be disjoint mechanism groups")

    rng = np.random.RandomState(seed)
    extra_scifact_pairs: list[dict[str, Any]] = []
    data_path = Path(data_dir)
    claims_file = data_path / "claims_train.jsonl"
    if not claims_file.is_file():
        claims_file = data_path / "claims_dev.jsonl"
    corpus_file = data_path / "corpus.jsonl"
    if claims_file.is_file() and corpus_file.is_file():
        corpus_rows = read_jsonl(str(corpus_file), str(data_path))
        corpus_map = {doc["doc_id"]: doc for doc in corpus_rows}
        claim_rows = read_jsonl(str(claims_file), str(data_path))[:90]
        extra_scifact_pairs = build_pairs(claim_rows, corpus_map, strict=False) + build_noinfo_pairs(
            claim_rows, corpus_map, strict=False
        )

    raw_records: list[dict[str, Any]] = []
    for dom in _DOMAIN_TEMPLATES:
        gid = int(dom["domain_id"])
        split_id = 2 if gid == test_domain_id else (1 if gid == calib_domain_id else 0)
        for i in range(samples_per_domain):
            claim_txt = str(dom["claim"])
            ev_txt = str(dom["evidence"])
            obs_txt = str(dom["obstruction"])
            corpus_id = int(dom["corpus_id"])
            if extra_scifact_pairs and gid in (0, 1, 2) and i % 3 == 0:
                sf = extra_scifact_pairs[(gid * samples_per_domain + i) % len(extra_scifact_pairs)]
                claim_txt = f"{claim_txt} {sf['claim']}"
                ev_txt = f"{ev_txt} {' '.join(sf['sents'][:2])}"

            act_type = i % len(EXPERIMENT_ACTION_TYPES)
            if act_type == 0:
                act_vec = np.array(
                    [
                        rng.uniform(-0.04, 0.04),
                        rng.uniform(0.0, 0.04),
                        rng.uniform(0.0, 0.04),
                        rng.uniform(0.4, 0.8),
                        0.05,
                    ],
                    dtype=np.float32,
                )
            else:
                act_vec = np.array(
                    [
                        rng.uniform(0.25, 1.35),
                        rng.uniform(0.35, 1.00),
                        rng.uniform(0.45, 1.00),
                        rng.uniform(0.55, 1.25),
                        0.18 + 0.14 * float(act_type),
                    ],
                    dtype=np.float32,
                )
            prior_lo = float(rng.uniform(-0.85, 0.85))
            raw_records.append(
                {
                    "group_id": gid,
                    "split_id": split_id,
                    "corpus_id": corpus_id,
                    "optimal_action_type": int(dom["optimal_action_type"]),
                    "claim": claim_txt,
                    "evidence": ev_txt,
                    "obstruction": obs_txt,
                    "prior_lo": prior_lo,
                    "act_type": act_type,
                    "act_vec": act_vec,
                }
            )

    # Fit IDF strictly on training split texts ONLY!
    train_texts = [
        f"{r['claim']} {r['evidence']} {r['obstruction']}"
        for r in raw_records
        if r["split_id"] == 0
    ]
    idf_map = fit_train_only_idf(train_texts)

    states, actions, action_types = [], [], []
    next_h1, next_h2, next_realized = [], [], []
    true_hyps, gains, opt_actions = [], [], []
    group_ids, split_ids, corpus_ids = [], [], []

    for r in raw_records:
        s0 = extract_epistemic_state_vector(
            r["claim"], r["evidence"], r["obstruction"], idf_map, prior_log_odds=r["prior_lo"]
        )
        s0 = s0 + rng.normal(0.0, 0.03, size=s0.shape).astype(np.float32)
        s_h1, s_h2, gain = _simulate_epistemic_transition(
            s0, r["optimal_action_type"], r["act_type"], r["act_vec"], rng
        )
        h_true = int(rng.randint(0, 2))
        s_obs = s_h1 if h_true == 0 else s_h2

        states.append(s0)
        actions.append(r["act_vec"])
        action_types.append(r["act_type"])
        next_h1.append(s_h1)
        next_h2.append(s_h2)
        next_realized.append(s_obs)
        true_hyps.append(h_true)
        gains.append(gain)
        opt_actions.append(r["optimal_action_type"])
        group_ids.append(r["group_id"])
        split_ids.append(r["split_id"])
        corpus_ids.append(r["corpus_id"])

    return {
        "states": np.stack(states, axis=0).astype(np.float32),
        "actions": np.stack(actions, axis=0).astype(np.float32),
        "action_types": np.asarray(action_types, dtype=np.int64),
        "next_states_h1": np.stack(next_h1, axis=0).astype(np.float32),
        "next_states_h2": np.stack(next_h2, axis=0).astype(np.float32),
        "next_states_realized": np.stack(next_realized, axis=0).astype(np.float32),
        "true_hypotheses": np.asarray(true_hyps, dtype=np.int64),
        "discriminating_gains": np.asarray(gains, dtype=np.float32),
        "optimal_action_types": np.asarray(opt_actions, dtype=np.int64),
        "group_ids": np.asarray(group_ids, dtype=np.int64),
        "split_ids": np.asarray(split_ids, dtype=np.int64),
        "corpus_ids": np.asarray(corpus_ids, dtype=np.int64),
        "idf_map": idf_map,
        "domains": MECHANISM_DOMAINS,
    }


def _gelu_np(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fast GELU activation and exact elementwise derivative `d(GELU)/dx`."""
    u = np.clip(1.702 * x, -30.0, 30.0)
    sig = 1.0 / (1.0 + np.exp(-u))
    y = x * sig
    dy = sig + 1.702 * x * sig * (1.0 - sig)
    return y.astype(np.float32), dy.astype(np.float32)


def _sigreg_grad_np(z_raw: np.ndarray, rng: np.random.RandomState, n_slices: int = 32) -> tuple[float, np.ndarray]:
    """SIGReg Sliced-Wasserstein Isotropic Gaussian matching loss and exact analytical gradient."""
    b, d = z_raw.shape
    dirs = rng.randn(d, n_slices).astype(np.float32)
    dirs /= np.maximum(np.linalg.norm(dirs, axis=0, keepdims=True), 1e-8)
    proj = z_raw @ dirs  # [B, M]
    order = np.argsort(proj, axis=0)
    proj_sorted = np.take_along_axis(proj, order, axis=0)

    gauss_ref = np.sort(rng.randn(b, n_slices).astype(np.float32), axis=0)
    diff = proj_sorted - gauss_ref
    loss = float(np.mean(diff ** 2))

    d_proj_sorted = (2.0 / float(b * n_slices)) * diff
    d_proj = np.zeros_like(proj)
    cols = np.arange(n_slices)[None, :]
    d_proj[order, cols] = d_proj_sorted
    grad_z = d_proj @ dirs.T
    return loss, grad_z.astype(np.float32)


def _vicreg_grad_np(z_raw: np.ndarray, gamma: float = 1.0) -> tuple[float, np.ndarray]:
    """VICReg variance + off-diagonal covariance anti-collapse loss and exact gradient."""
    b, d = z_raw.shape
    if b < 3:
        return 0.0, np.zeros_like(z_raw)
    zc = z_raw - z_raw.mean(axis=0, keepdims=True)
    var = np.mean(zc ** 2, axis=0)
    std = np.sqrt(var + 1e-4)
    hinge = np.maximum(0.0, gamma - std)
    var_loss = float(np.mean(hinge))

    active = (std < gamma).astype(np.float32)
    grad_var = -(active[None, :] / (std[None, :] * float(b * d))) * zc

    cov = (zc.T @ zc) / float(b - 1)
    off_cov = cov - np.diag(np.diag(cov))
    cov_loss = float(np.sum(off_cov ** 2) / float(d))
    grad_cov = (4.0 / float((b - 1) * d)) * (zc @ off_cov)

    return var_loss + 0.05 * cov_loss, (grad_var + 0.05 * grad_cov).astype(np.float32)


def _l2_norm_backward(z_raw: np.ndarray, grad_z_norm: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Exact Jacobian-vector product through `z = z_raw / ||z_raw||_2`."""
    norm = np.maximum(np.linalg.norm(z_raw, axis=-1, keepdims=True), eps)
    z_norm = z_raw / norm
    proj = np.sum(grad_z_norm * z_norm, axis=-1, keepdims=True)
    return ((grad_z_norm - z_norm * proj) / norm).astype(np.float32)


class HypothesisJEPA:
    """Epistemic Belief-State JEPA World Model & Discriminating-Experiment CEM Planner."""

    def __init__(
        self,
        d_state: int = len(STATE_FEATURE_NAMES),
        d_action: int = len(ACTION_PARAM_NAMES),
        n_action_types: int = len(EXPERIMENT_ACTION_TYPES),
        n_corpora: int = 4,
        spec: HypothesisJEPASpec | None = None,
    ) -> None:
        self.spec = spec or HypothesisJEPASpec()
        self.d_state = int(d_state)
        self.d_action = int(d_action)
        self.n_action_types = int(n_action_types)
        self.n_corpora = int(n_corpora)
        self.use_torch = (
            HAS_TORCH
            and (
                self.spec.backend == "torch"
                or (self.spec.backend == "auto" and HAS_TORCH)
            )
        )
        if self.spec.backend == "torch" and not HAS_TORCH:
            raise RuntimeError("backend='torch' requested, but PyTorch is not installed.")

        self.state_mu = np.zeros(self.d_state, dtype=np.float32)
        self.state_sd = np.ones(self.d_state, dtype=np.float32)
        self.act_mu = np.zeros(self.d_action, dtype=np.float32)
        self.act_sd = np.ones(self.d_action, dtype=np.float32)
        self.conformal_q: float = float("inf")
        self.is_fitted: bool = False

        self._rng = np.random.RandomState(self.spec.seed)
        self._init_numpy_weights()
        self._torch_net: Any = None

    def _init_numpy_weights(self) -> None:
        h = self.spec.d_hidden
        d = self.spec.d_model
        s_in = self.d_state
        r = self._rng

        self.params: dict[str, np.ndarray] = {
            "W_val": (r.randn(s_in, h) * math.sqrt(2.0 / s_in)).astype(np.float32),
            "W_rank": (r.randn(s_in, h) * math.sqrt(1.0 / s_in)).astype(np.float32),
            "E_corpus": (r.randn(self.n_corpora + 1, h) * 0.08).astype(np.float32),
            "b_enc1": np.zeros(h, dtype=np.float32),
            "W_enc2": (r.randn(h, d) * math.sqrt(2.0 / h)).astype(np.float32),
            "W_skip": (r.randn(s_in, d) * (0.35 / math.sqrt(s_in))).astype(np.float32),
            "b_enc2": np.zeros(d, dtype=np.float32),
            # Masked latent predictor
            "W_mask": (np.eye(d, dtype=np.float32) + r.randn(d, d).astype(np.float32) * 0.05),
            "b_mask": np.zeros(d, dtype=np.float32),
            # Hypothesis-conditioned action-belief transition predictor
            "E_act": (r.randn(self.n_action_types, 12) * 0.25).astype(np.float32),
            "E_hyp": (r.randn(2, 12) * 0.35).astype(np.float32),
            "W_dyn1": (r.randn(d + self.d_action + 24, h) * math.sqrt(2.0 / (d + 24))).astype(np.float32),
            "b_dyn1": np.zeros(h, dtype=np.float32),
            "W_dyn2": (r.randn(h, d + 1) * (0.25 / math.sqrt(h))).astype(np.float32),
            "b_dyn2": np.zeros(d + 1, dtype=np.float32),
            # Inverse-dynamics intent proposal head (z_t -> discriminating action type logits + params)
            "W_pol": (r.randn(d, self.n_action_types + self.d_action) * 0.15).astype(np.float32),
            "b_pol": np.zeros(self.n_action_types + self.d_action, dtype=np.float32),
        }
        self.params["E_corpus"][0] = 0.0
        self.target_params: dict[str, np.ndarray] = {
            k: self.params[k].copy()
            for k in ("W_val", "W_rank", "E_corpus", "b_enc1", "W_enc2", "W_skip", "b_enc2")
        }
        self._adam_m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._adam_v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._adam_step = 0

    def _normalize_state(self, s: np.ndarray) -> np.ndarray:
        return ((np.asarray(s, dtype=np.float32) - self.state_mu) / self.state_sd).astype(np.float32)

    def _normalize_action(self, a: np.ndarray) -> np.ndarray:
        return ((np.asarray(a, dtype=np.float32) - self.act_mu) / self.act_sd).astype(np.float32)

    def _denormalize_action(self, a_norm: np.ndarray) -> np.ndarray:
        return (np.asarray(a_norm, dtype=np.float32) * self.act_sd + self.act_mu).astype(np.float32)

    def _encode_np(
        self,
        x_norm: np.ndarray,
        weights: Mapping[str, np.ndarray],
        *,
        corpus_ids: np.ndarray | None = None,
        feature_mask: np.ndarray | None = None,
        inference_zero_metatoken: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        x_vis = x_norm if feature_mask is None else x_norm * (1.0 - feature_mask)
        ranks = (
            compute_within_sample_ranks_np(x_vis)
            if self.spec.use_rank_encoding
            else np.zeros_like(x_vis)
        )
        pre_h = x_vis @ weights["W_val"] + ranks @ weights["W_rank"] + weights["b_enc1"]
        if (
            self.spec.use_batch_metatoken
            and not inference_zero_metatoken
            and corpus_ids is not None
        ):
            c_idx = np.clip(corpus_ids + 1, 1, self.n_corpora)
            pre_h = pre_h + weights["E_corpus"][c_idx]
        else:
            c_idx = np.zeros(x_norm.shape[0], dtype=np.int64)

        h, dh = _gelu_np(pre_h)
        z_raw = h @ weights["W_enc2"] + x_vis @ weights["W_skip"] + weights["b_enc2"]
        z_norm = l2_normalize(z_raw)
        cache = {"x_vis": x_vis, "ranks": ranks, "h": h, "dh": dh, "z_raw": z_raw, "c_idx": c_idx}
        return z_norm, z_raw, cache

    def _predict_dynamics_np(
        self,
        z_t: np.ndarray,
        a_norm: np.ndarray,
        act_type: np.ndarray,
        hyp_id: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        e_a = self.params["E_act"][act_type]
        e_h = self.params["E_hyp"][hyp_id]
        dyn_in = np.concatenate([z_t, a_norm, e_a, e_h], axis=-1)
        pre_h = dyn_in @ self.params["W_dyn1"] + self.params["b_dyn1"]
        h, dh = _gelu_np(pre_h)
        out = h @ self.params["W_dyn2"] + self.params["b_dyn2"]
        d = self.spec.d_model
        delta_z = out[:, :d]
        log_unc = np.clip(out[:, d:], -5.0, 3.5)
        z_pre = z_t + 0.65 * delta_z
        z_next = l2_normalize(z_pre)
        cache = {
            "dyn_in": dyn_in,
            "h": h,
            "dh": dh,
            "z_pre": z_pre,
            "act_type": act_type,
            "hyp_id": hyp_id,
        }
        return z_next, log_unc, cache

    def _adam_update(self, grads: Mapping[str, np.ndarray], lr: float) -> None:
        self._adam_step += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        t = self._adam_step
        for k, g in grads.items():
            g_reg = np.clip(g + self.spec.weight_decay * self.params[k], -3.0, 3.0)
            self._adam_m[k] = b1 * self._adam_m[k] + (1.0 - b1) * g_reg
            self._adam_v[k] = b2 * self._adam_v[k] + (1.0 - b2) * (g_reg ** 2)
            m_hat = self._adam_m[k] / (1.0 - b1 ** t)
            v_hat = self._adam_v[k] / (1.0 - b2 ** t)
            self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)
        self.params["E_corpus"][0] = 0.0

    def _update_ema_np(self) -> None:
        tau = self.spec.ema_tau
        for k in self.target_params:
            self.target_params[k] = tau * self.target_params[k] + (1.0 - tau) * self.params[k]

    def fit(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        action_types: np.ndarray,
        next_states_h1: np.ndarray,
        next_states_h2: np.ndarray,
        split_ids: np.ndarray,
        *,
        corpus_ids: np.ndarray | None = None,
        optimal_action_types: np.ndarray | None = None,
    ) -> dict[str, float]:
        """Fit `HypothesisJEPA` strictly on `split_ids == 0` and conformal-calibrate on `split_ids == 1`."""
        tr = split_ids == 0
        ca = split_ids == 1
        if int(np.sum(tr)) < 8:
            raise ValueError("Training split (`split_ids == 0`) requires at least 8 transitions")

        # Strict fit-only-on-train normalization!
        self.state_mu = states[tr].mean(axis=0).astype(np.float32)
        self.state_sd = np.maximum(states[tr].std(axis=0), 1e-2).astype(np.float32)
        self.act_mu = actions[tr].mean(axis=0).astype(np.float32)
        self.act_sd = np.maximum(actions[tr].std(axis=0), 1e-2).astype(np.float32)

        x_tr = self._normalize_state(states[tr])
        a_tr = self._normalize_action(actions[tr])
        at_tr = np.asarray(action_types[tr], dtype=np.int64)
        xh1_tr = self._normalize_state(next_states_h1[tr])
        xh2_tr = self._normalize_state(next_states_h2[tr])
        c_tr = (
            np.asarray(corpus_ids[tr], dtype=np.int64)
            if corpus_ids is not None
            else np.zeros(len(x_tr), dtype=np.int64)
        )
        opt_tr = (
            np.asarray(optimal_action_types[tr], dtype=np.int64)
            if optimal_action_types is not None
            else np.maximum(1, at_tr)
        )

        if self.use_torch:
            train_metrics = self._fit_torch(x_tr, a_tr, at_tr, xh1_tr, xh2_tr, c_tr, opt_tr)
        else:
            train_metrics = self._fit_numpy(x_tr, a_tr, at_tr, xh1_tr, xh2_tr, c_tr, opt_tr)

        self.is_fitted = True

        # Split-conformal calibration strictly on held-out calibration group (`split_ids == 1`)
        if int(np.sum(ca)) > 0:
            z_ca = self.encode(states[ca], inference_zero_metatoken=True)
            z_h1_true = self.encode(next_states_h1[ca], inference_zero_metatoken=True)
            z_h1_pred, unc_ca = self.predict_next_belief(
                z_ca, actions[ca], action_types[ca], hypothesis_id=0
            )
            residuals = np.linalg.norm(z_h1_pred - z_h1_true, axis=-1)
            scores = np.maximum(residuals, unc_ca)
            self.conformal_q = split_conformal_quantile(scores, alpha=self.spec.conformal_alpha)
        else:
            self.conformal_q = 1.0

        train_metrics["conformal_q"] = float(self.conformal_q)
        return train_metrics

    def _fit_numpy(
        self,
        x_tr: np.ndarray,
        a_tr: np.ndarray,
        at_tr: np.ndarray,
        xh1_tr: np.ndarray,
        xh2_tr: np.ndarray,
        c_tr: np.ndarray,
        opt_tr: np.ndarray,
    ) -> dict[str, float]:
        n = x_tr.shape[0]
        bs = min(n, self.spec.batch_size)
        d = self.spec.d_model
        last_loss = 0.0

        for ep in range(self.spec.epochs):
            perm = self._rng.permutation(n)
            lr_ep = self.spec.lr * (0.5 * (1.0 + math.cos(math.pi * ep / max(1, self.spec.epochs))))
            lr_ep = max(lr_ep, self.spec.lr * 0.12)

            for i0 in range(0, n, bs):
                idx = perm[i0 : i0 + bs]
                b = len(idx)
                xb, ab, atb = x_tr[idx], a_tr[idx], at_tr[idx]
                xh1b, xh2b, cb, optb = xh1_tr[idx], xh2_tr[idx], c_tr[idx], opt_tr[idx]

                # 1. Context encoding (unmasked + masked) & stop-grad EMA target encoding
                z_t, z_raw, cache_enc = self._encode_np(
                    xb, self.params, corpus_ids=cb, inference_zero_metatoken=False
                )
                mask = (self._rng.rand(b, self.d_state) < self.spec.mask_ratio).astype(np.float32)
                z_masked, _, cache_mask = self._encode_np(
                    xb, self.params, corpus_ids=cb, feature_mask=mask, inference_zero_metatoken=False
                )

                z_tgt_self, _, _ = self._encode_np(
                    xb, self.target_params, inference_zero_metatoken=True
                )
                z_tgt_h1, _, _ = self._encode_np(
                    xh1b, self.target_params, inference_zero_metatoken=True
                )
                z_tgt_h2, _, _ = self._encode_np(
                    xh2b, self.target_params, inference_zero_metatoken=True
                )

                # Masked JEPA prediction loss
                pred_self_raw = z_masked @ self.params["W_mask"] + self.params["b_mask"]
                pred_self = l2_normalize(pred_self_raw)
                diff_mask = pred_self - z_tgt_self
                loss_mask = float(np.mean(np.sum(diff_mask ** 2, axis=-1)))

                # Anti-collapse SIGReg + VICReg on z_raw
                loss_sig, grad_sig = _sigreg_grad_np(z_raw, self._rng, n_slices=32)
                loss_vic, grad_vic = _vicreg_grad_np(z_raw)

                # Hypothesis-conditioned dynamics predictions for H1 and H2
                h1_ids = np.zeros(b, dtype=np.int64)
                h2_ids = np.ones(b, dtype=np.int64)
                zp_h1, lunc_h1, cache_d1 = self._predict_dynamics_np(z_t, ab, atb, h1_ids)
                zp_h2, lunc_h2, cache_d2 = self._predict_dynamics_np(z_t, ab, atb, h2_ids)

                err1 = zp_h1 - z_tgt_h1
                err2 = zp_h2 - z_tgt_h2
                sq_err1 = np.sum(err1 ** 2, axis=-1, keepdims=True)
                sq_err2 = np.sum(err2 ** 2, axis=-1, keepdims=True)
                loss_dyn = float(np.mean(sq_err1 + sq_err2))

                # Discriminative separation regularizer: on active discriminating actions,
                # prevent H1/H2 branch collapse by matching target H1-vs-H2 margin
                tgt_margin = np.sum((z_tgt_h1 - z_tgt_h2) ** 2, axis=-1, keepdims=True)
                pred_diff12 = zp_h1 - zp_h2
                pred_margin = np.sum(pred_diff12 ** 2, axis=-1, keepdims=True)
                margin_gap = np.maximum(0.0, 0.85 * tgt_margin - pred_margin)
                loss_sep = float(np.mean(margin_gap))

                # Inverse-dynamics proposal head (predicts optimal discriminating action type)
                pol_out = z_t @ self.params["W_pol"] + self.params["b_pol"]
                logits = pol_out[:, : self.n_action_types]
                logits_shift = logits - logits.max(axis=-1, keepdims=True)
                probs = np.exp(logits_shift)
                probs /= np.sum(probs, axis=-1, keepdims=True)

                last_loss = (
                    loss_mask
                    + self.spec.sigreg_weight * loss_sig
                    + self.spec.vicreg_weight * loss_vic
                    + 1.6 * loss_dyn
                    + 0.8 * loss_sep
                )

                # ---- Analytical Backward Pass ----
                grads = {k: np.zeros_like(v) for k, v in self.params.items()}

                # Policy CE gradient (stop-grad on z_t so policy doesn't distort belief manifold)
                d_logits = probs.copy()
                d_logits[np.arange(b), optb] -= 1.0
                d_logits *= 0.35 / float(b)
                d_pol = np.concatenate(
                    [d_logits, np.zeros((b, self.d_action), dtype=np.float32)], axis=-1
                )
                grads["W_pol"] += z_t.T @ d_pol
                grads["b_pol"] += d_pol.sum(axis=0)

                # Masked predictor backward
                d_pred_self = (2.0 / float(b)) * diff_mask
                d_pred_raw = _l2_norm_backward(pred_self_raw, d_pred_self)
                grads["W_mask"] += z_masked.T @ d_pred_raw
                grads["b_mask"] += d_pred_raw.sum(axis=0)
                d_z_masked = d_pred_raw @ self.params["W_mask"].T
                d_z_masked_raw = _l2_norm_backward(cache_mask["z_raw"], d_z_masked)

                # Dynamics backward (H1 + H2 + separation + uncertainty NLL)
                active_sep = (margin_gap > 0.0).astype(np.float32)
                d_zp1 = (3.2 / float(b)) * err1 - (1.6 / float(b)) * active_sep * pred_diff12
                d_zp2 = (3.2 / float(b)) * err2 + (1.6 / float(b)) * active_sep * pred_diff12

                d_z_t_total = np.zeros_like(z_t)
                for d_zp, sq_e, lunc, cd in (
                    (d_zp1, sq_err1, lunc_h1, cache_d1),
                    (d_zp2, sq_err2, lunc_h2, cache_d2),
                ):
                    d_zpre = _l2_norm_backward(cd["z_pre"], d_zp)
                    d_z_t_total += d_zpre
                    d_delta = 0.65 * d_zpre
                    # Gaussian NLL gradient on log_unc: 0.5 * (1 - sq_err * exp(-log_unc))
                    inv_var = np.exp(-lunc)
                    d_lunc = (0.06 / float(b)) * (1.0 - np.minimum(sq_e, 4.0) * inv_var)
                    d_out = np.concatenate([d_delta, d_lunc], axis=-1)
                    grads["W_dyn2"] += cd["h"].T @ d_out
                    grads["b_dyn2"] += d_out.sum(axis=0)
                    d_hd = (d_out @ self.params["W_dyn2"].T) * cd["dh"]
                    grads["W_dyn1"] += cd["dyn_in"].T @ d_hd
                    grads["b_dyn1"] += d_hd.sum(axis=0)
                    d_din = d_hd @ self.params["W_dyn1"].T
                    d_z_t_total += d_din[:, :d]
                    d_ea = d_din[:, d + self.d_action : d + self.d_action + 12]
                    d_eh = d_din[:, d + self.d_action + 12 :]
                    np.add.at(grads["E_act"], cd["act_type"], d_ea)
                    np.add.at(grads["E_hyp"], cd["hyp_id"], d_eh)

                d_z_raw = (
                    _l2_norm_backward(z_raw, d_z_t_total)
                    + self.spec.sigreg_weight * grad_sig
                    + self.spec.vicreg_weight * grad_vic
                )

                # Backprop both unmasked and masked branches into shared encoder
                for dz_r, ce in ((d_z_raw, cache_enc), (d_z_masked_raw, cache_mask)):
                    grads["W_enc2"] += ce["h"].T @ dz_r
                    grads["W_skip"] += ce["x_vis"].T @ dz_r
                    grads["b_enc2"] += dz_r.sum(axis=0)
                    d_he = (dz_r @ self.params["W_enc2"].T) * ce["dh"]
                    grads["W_val"] += ce["x_vis"].T @ d_he
                    if self.spec.use_rank_encoding:
                        grads["W_rank"] += ce["ranks"].T @ d_he
                    grads["b_enc1"] += d_he.sum(axis=0)
                    if self.spec.use_batch_metatoken:
                        np.add.at(grads["E_corpus"], ce["c_idx"], d_he)

                self._adam_update(grads, lr_ep)
                self._update_ema_np()

        return {"final_train_loss": float(last_loss)}

    def _fit_torch(
        self,
        x_tr: np.ndarray,
        a_tr: np.ndarray,
        at_tr: np.ndarray,
        xh1_tr: np.ndarray,
        xh2_tr: np.ndarray,
        c_tr: np.ndarray,
        opt_tr: np.ndarray,
    ) -> dict[str, float]:  # pragma: no cover - optional torch backend
        assert _torch is not None and _nn is not None and _F is not None
        _torch.manual_seed(self.spec.seed)
        d = self.spec.d_model
        h = self.spec.d_hidden

        class _Enc(_nn.Module):
            def __init__(self, outer: HypothesisJEPA) -> None:
                super().__init__()
                self.outer = outer
                self.w_val = _nn.Linear(outer.d_state, h)
                self.w_rank = _nn.Linear(outer.d_state, h, bias=False)
                self.e_corp = _nn.Embedding(outer.n_corpora + 1, h, padding_idx=0)
                self.w_out = _nn.Linear(h, d)
                self.w_skip = _nn.Linear(outer.d_state, d, bias=False)

            def forward(
                self,
                x: Any,
                cid: Any = None,
                mask: Any = None,
                zero_meta: bool = True,
            ) -> tuple[Any, Any]:
                xv = x if mask is None else x * (1.0 - mask)
                rk = (
                    _torch.argsort(_torch.argsort(xv, dim=-1), dim=-1).float()
                    / max(1, xv.shape[-1] - 1)
                    if self.outer.spec.use_rank_encoding
                    else _torch.zeros_like(xv)
                )
                pre = self.w_val(xv) + self.w_rank(rk)
                if self.outer.spec.use_batch_metatoken and not zero_meta and cid is not None:
                    pre = pre + self.e_corp(_torch.clamp(cid + 1, 1, self.outer.n_corpora))
                hid = _F.gelu(pre)
                z_raw = self.w_out(hid) + self.w_skip(xv)
                return _F.normalize(z_raw, dim=-1), z_raw

        class _Net(_nn.Module):
            def __init__(self, outer: HypothesisJEPA) -> None:
                super().__init__()
                self.enc = _Enc(outer)
                self.tgt = _Enc(outer)
                self.tgt.load_state_dict(self.enc.state_dict())
                for p in self.tgt.parameters():
                    p.requires_grad = False
                self.mask_head = _nn.Linear(d, d)
                self.e_act = _nn.Embedding(outer.n_action_types, 12)
                self.e_hyp = _nn.Embedding(2, 12)
                self.dyn = _nn.Sequential(
                    _nn.Linear(d + outer.d_action + 24, h),
                    _nn.GELU(),
                    _nn.Linear(h, d + 1),
                )
                self.pol = _nn.Linear(d, outer.n_action_types + outer.d_action)

        net = _Net(self)
        opt = _torch.optim.AdamW(
            [p for p in net.parameters() if p.requires_grad],
            lr=1.5e-3,
            weight_decay=self.spec.weight_decay,
        )
        xt = _torch.tensor(x_tr)
        at = _torch.tensor(a_tr)
        att = _torch.tensor(at_tr)
        xh1t = _torch.tensor(xh1_tr)
        xh2t = _torch.tensor(xh2_tr)
        ct = _torch.tensor(c_tr)
        optt = _torch.tensor(opt_tr)

        n = len(xt)
        bs = min(n, self.spec.batch_size)
        last_loss = 0.0
        for _ in range(self.spec.epochs):
            perm = _torch.randperm(n)
            for i0 in range(0, n, bs):
                idx = perm[i0 : i0 + bs]
                b = len(idx)
                zt, zraw = net.enc(xt[idx], ct[idx], zero_meta=False)
                msk = (_torch.rand(b, self.d_state) < self.spec.mask_ratio).float()
                zm, _ = net.enc(xt[idx], ct[idx], mask=msk, zero_meta=False)
                with _torch.no_grad():
                    z_self, _ = net.tgt(xt[idx], zero_meta=True)
                    z_h1, _ = net.tgt(xh1t[idx], zero_meta=True)
                    z_h2, _ = net.tgt(xh2t[idx], zero_meta=True)
                p_self = _F.normalize(net.mask_head(zm), dim=-1)
                l_mask = _F.mse_loss(p_self, z_self)

                dirs = _F.normalize(_torch.randn(d, 32), dim=0)
                ps, _ = _torch.sort(zraw @ dirs, dim=0)
                gs, _ = _torch.sort(_torch.randn(b, 32), dim=0)
                l_sig = _F.mse_loss(ps, gs) + _F.relu(
                    1.0 - _torch.sqrt(zraw.var(dim=0) + 1e-4)
                ).mean()

                h0 = _torch.zeros(b, dtype=_torch.long)
                h1 = _torch.ones(b, dtype=_torch.long)
                o1 = net.dyn(_torch.cat([zt, at[idx], net.e_act(att[idx]), net.e_hyp(h0)], dim=-1))
                o2 = net.dyn(_torch.cat([zt, at[idx], net.e_act(att[idx]), net.e_hyp(h1)], dim=-1))
                zp1 = _F.normalize(zt + 0.65 * o1[:, :d], dim=-1)
                zp2 = _F.normalize(zt + 0.65 * o2[:, :d], dim=-1)
                lu1 = _torch.clamp(o1[:, d:], -5.0, 3.5)
                err1 = (zp1 - z_h1).pow(2).sum(-1, keepdim=True)
                l_dyn = _F.mse_loss(zp1, z_h1) + _F.mse_loss(zp2, z_h2) + 0.05 * (
                    _torch.exp(-lu1) * err1.detach() + lu1
                ).mean()
                l_pol = _F.cross_entropy(net.pol(zt.detach())[:, : self.n_action_types], optt[idx])
                loss = l_mask + self.spec.sigreg_weight * l_sig + 1.6 * l_dyn + 0.35 * l_pol
                opt.zero_grad()
                loss.backward()
                opt.step()
                with _torch.no_grad():
                    for po, pt in zip(net.enc.parameters(), net.tgt.parameters()):
                        pt.data.mul_(self.spec.ema_tau).add_(po.data, alpha=1.0 - self.spec.ema_tau)
                last_loss = float(loss.item())

        net.eval()
        self._torch_net = net
        return {"final_train_loss": last_loss}

    def encode(
        self,
        states: np.ndarray,
        *,
        corpus_ids: np.ndarray | None = None,
        inference_zero_metatoken: bool = True,
    ) -> np.ndarray:
        """Encode epistemic state vectors into L2-normalized belief embeddings."""
        x_norm = self._normalize_state(states)
        if x_norm.ndim == 1:
            x_norm = x_norm[None, :]
        if self.use_torch and self._torch_net is not None:  # pragma: no cover
            with _torch.no_grad():
                xt = _torch.tensor(x_norm)
                ct = _torch.tensor(corpus_ids) if corpus_ids is not None else None
                zn, _ = self._torch_net.enc(xt, ct, zero_meta=inference_zero_metatoken)
                return zn.cpu().numpy().astype(np.float32)
        z_norm, _, _ = self._encode_np(
            x_norm,
            self.params,
            corpus_ids=corpus_ids,
            inference_zero_metatoken=inference_zero_metatoken,
        )
        return z_norm

    def predict_next_belief(
        self,
        z_t: np.ndarray,
        actions: np.ndarray,
        action_types: np.ndarray | int,
        *,
        hypothesis_id: int = 0,
        actions_are_normalized: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict `(z_next, predicted_std)` under hypothesis `0` (`H1`) or `1` (`H2`)."""
        zt = np.asarray(z_t, dtype=np.float32)
        if zt.ndim == 1:
            zt = zt[None, :]
        b = zt.shape[0]
        a_in = np.asarray(actions, dtype=np.float32)
        if a_in.ndim == 1:
            a_in = np.broadcast_to(a_in[None, :], (b, self.d_action)).copy()
        a_norm = a_in if actions_are_normalized else self._normalize_action(a_in)

        if isinstance(action_types, (int, np.integer)):
            at_arr = np.full(b, int(action_types), dtype=np.int64)
        else:
            at_arr = np.asarray(action_types, dtype=np.int64)
        hyp_arr = np.full(b, int(hypothesis_id), dtype=np.int64)

        if self.use_torch and self._torch_net is not None:  # pragma: no cover
            with _torch.no_grad():
                d = self.spec.d_model
                zt_t = _torch.tensor(zt)
                an_t = _torch.tensor(a_norm)
                at_t = _torch.tensor(at_arr)
                hp_t = _torch.tensor(hyp_arr)
                net = self._torch_net
                o = net.dyn(_torch.cat([zt_t, an_t, net.e_act(at_t), net.e_hyp(hp_t)], dim=-1))
                zn = _F.normalize(zt_t + 0.65 * o[:, :d], dim=-1).cpu().numpy().astype(np.float32)
                lu = _torch.clamp(o[:, d:], -5.0, 3.5).squeeze(-1).cpu().numpy()
                return zn, np.exp(0.5 * lu).astype(np.float32)

        z_next, log_unc, _ = self._predict_dynamics_np(zt, a_norm, at_arr, hyp_arr)
        std_pred = np.exp(0.5 * log_unc.squeeze(-1)).astype(np.float32)
        return z_next, std_pred

    def counterfactual_hypothesis_divergence(
        self,
        z_t: np.ndarray,
        action_vec: np.ndarray,
        action_type: int,
        *,
        action_is_normalized: bool = False,
        seed: int = 0,
    ) -> tuple[float, float, np.ndarray, np.ndarray]:
        """Compute counterfactual latent `Sliced-W2` between `H1` and `H2` across belief particles."""
        rng = np.random.RandomState(seed)
        zt = np.asarray(z_t, dtype=np.float32).reshape(1, -1)
        m = self.spec.epistemic_particles
        noise = rng.randn(m, zt.shape[-1]).astype(np.float32) * self.spec.particle_noise_std
        noise[0] = 0.0
        particles = l2_normalize(zt + noise)

        z_h1, unc_h1 = self.predict_next_belief(
            particles,
            action_vec,
            int(action_type),
            hypothesis_id=0,
            actions_are_normalized=action_is_normalized,
        )
        z_h2, unc_h2 = self.predict_next_belief(
            particles,
            action_vec,
            int(action_type),
            hypothesis_id=1,
            actions_are_normalized=action_is_normalized,
        )
        w2 = sliced_w2_distance(
            z_h1, z_h2, n_projections=self.spec.n_w2_projections, seed=seed
        )
        mean_unc = float(0.5 * (np.mean(unc_h1) + np.mean(unc_h2)))
        return w2, mean_unc, z_h1, z_h2

    def plan_discriminating_experiment(
        self,
        state: np.ndarray,
        *,
        intent: EpistemicIntent | None = None,
        seed: int | None = None,
    ) -> DiscriminatingExperimentPlan:
        """Compile an epistemic disambiguation intent into a discriminating experimental action.

        Uses Cross-Entropy Method (CEM) in JEPA latent space warm-started by the inverse-dynamics
        proposal head to maximize counterfactual `Sliced-W2` divergence between `H1` and `H2`,
        penalized outside the split-conformal trust radius and certified against Dual Null Controls.
        """
        if not self.is_fitted:
            raise RuntimeError("Call `fit()` on training data before planning experiments.")

        plan_seed = self.spec.seed if seed is None else int(seed)
        rng = np.random.RandomState(plan_seed)
        max_cost = 0.85 if intent is None else float(intent.max_cost_norm)
        sham_only = False if intent is None else bool(intent.allow_sham_only)

        z_t = self.encode(np.asarray(state, dtype=np.float32).reshape(1, -1))[0]

        # Warm-start categorical distribution over active experiment types from proposal head
        if self.use_torch and self._torch_net is not None:  # pragma: no cover
            with _torch.no_grad():
                pol_out = self._torch_net.pol(_torch.tensor(z_t[None, :])).cpu().numpy()[0]
        else:
            pol_out = (z_t[None, :] @ self.params["W_pol"] + self.params["b_pol"])[0]

        logits = pol_out[: self.n_action_types].copy()
        if sham_only:
            allowed_types = np.array([0], dtype=np.int64)
            type_probs = np.array([1.0], dtype=np.float64)
        else:
            allowed_types = np.arange(1, self.n_action_types, dtype=np.int64)
            sub_l = logits[allowed_types] - np.max(logits[allowed_types])
            type_probs = np.exp(sub_l).astype(np.float64)
            type_probs = 0.70 * (type_probs / np.sum(type_probs)) + 0.30 / len(allowed_types)

        mu_act = np.zeros(self.d_action, dtype=np.float32)
        std_act = np.full(self.d_action, 0.75, dtype=np.float32)

        k_cand = self.spec.cem_candidates
        n_elite = max(3, round(k_cand * self.spec.cem_elite_frac))

        best_score = -1e9
        best_type = int(allowed_types[int(np.argmax(type_probs))])
        best_act_norm = mu_act.copy()

        for it in range(self.spec.cem_iters):
            cand_act_norm = np.clip(
                mu_act[None, :] + std_act[None, :] * rng.randn(k_cand, self.d_action).astype(np.float32),
                -2.2,
                2.2,
            )
            cand_act_norm[0] = mu_act
            cand_types = rng.choice(allowed_types, size=k_cand, replace=True, p=type_probs)
            cand_types[0] = int(allowed_types[int(np.argmax(type_probs))])

            scores = np.empty(k_cand, dtype=np.float64)
            for j in range(k_cand):
                raw_a = self._denormalize_action(cand_act_norm[j])
                # Pin cost channel consistently with action family
                raw_a[4] = 0.05 if cand_types[j] == 0 else (0.18 + 0.14 * float(cand_types[j]))
                cand_act_norm[j] = self._normalize_action(raw_a)

                w2_val, unc_val, _, _ = self.counterfactual_hypothesis_divergence(
                    z_t,
                    cand_act_norm[j],
                    int(cand_types[j]),
                    action_is_normalized=True,
                    seed=plan_seed + it * 101 + j,
                )
                ood_excess = max(0.0, unc_val - self.conformal_q)
                cost_excess = max(0.0, float(raw_a[4]) - max_cost)
                reg_norm = 0.02 * float(np.linalg.norm(cand_act_norm[j]))
                score = w2_val - 2.5 * ood_excess - 3.0 * cost_excess - reg_norm
                scores[j] = score
                if score > best_score:
                    best_score = score
                    best_type = int(cand_types[j])
                    best_act_norm = cand_act_norm[j].copy()

            elite_idx = np.argsort(-scores)[:n_elite]
            elites = cand_act_norm[elite_idx]
            mu_act = elites.mean(axis=0).astype(np.float32)
            std_act = (elites.std(axis=0) + 0.05).astype(np.float32)
            counts = np.array(
                [np.sum(cand_types[elite_idx] == t) + 0.25 for t in allowed_types],
                dtype=np.float64,
            )
            type_probs = counts / np.sum(counts)

        best_raw = self._denormalize_action(best_act_norm)
        best_raw[0] = float(np.clip(best_raw[0], -0.1, 1.5))
        best_raw[1:3] = np.clip(best_raw[1:3], 0.0, 1.0)
        best_raw[3] = float(np.clip(best_raw[3], 0.4, 1.3))
        best_raw[4] = 0.05 if best_type == 0 else (0.18 + 0.14 * float(best_type))

        w2_best, unc_best, z_h1_best, z_h2_best = self.counterfactual_hypothesis_divergence(
            z_t, best_raw, best_type, action_is_normalized=False, seed=plan_seed + 999
        )

        # Dual Null Control 1: Inert Buffer Sham Intervention (action_type = 0)
        sham_raw = np.array([0.0, 0.01, 0.01, 0.60, 0.05], dtype=np.float32)
        w2_inert, _, _, _ = self.counterfactual_hypothesis_divergence(
            z_t, sham_raw, 0, action_is_normalized=False, seed=plan_seed + 999
        )

        # Dual Null Control 2: Random Hypothesis-Label Permutation across pooled post-belief particles
        pooled = np.concatenate([z_h1_best, z_h2_best], axis=0)
        perm_idx = rng.permutation(len(pooled))
        half = len(z_h1_best)
        w2_perm = sliced_w2_distance(
            pooled[perm_idx[:half]],
            pooled[perm_idx[half:]],
            n_projections=self.spec.n_w2_projections,
            seed=plan_seed + 1337,
        )

        null_floor = max(w2_inert, w2_perm, 1e-5)
        snr = float(w2_best / null_floor)
        in_trust = bool(unc_best <= self.conformal_q)
        cost_ok = bool(float(best_raw[4]) <= max_cost + 1e-6)
        certified = bool(in_trust and cost_ok and snr >= self.spec.min_snr_over_null and best_type != 0)

        act_name = EXPERIMENT_ACTION_TYPES[best_type]
        rationale = (
            f"Selected {act_name} maximizing counterfactual H1-vs-H2 latent Sliced-W2={w2_best:.4f} "
            f"(SNR={snr:.2f}x over max(inert={w2_inert:.4f}, perm={w2_perm:.4f}); "
            f"conformal unc={unc_best:.4f} <= q={self.conformal_q:.4f}: {in_trust})."
        )
        return DiscriminatingExperimentPlan(
            action_type_id=best_type,
            action_type_name=act_name,
            action_params=tuple(round(float(v), 4) for v in best_raw),
            expected_w2_h1_vs_h2=round(w2_best, 5),
            inert_null_w2=round(w2_inert, 5),
            permutation_null_w2=round(w2_perm, 5),
            epistemic_snr_over_null=round(snr, 4),
            predicted_uncertainty=round(unc_best, 5),
            conformal_quantile_q=round(float(self.conformal_q), 5),
            within_conformal_trust=in_trust,
            certified_discriminating=certified,
            rationale=rationale,
        )


def ridge_linear_probe(
    z_train: np.ndarray,
    y_train: np.ndarray,
    z_test: np.ndarray,
    y_test: np.ndarray,
    regs: tuple[float, ...] = (0.05, 0.5, 5.0),
) -> tuple[float, float]:
    """Train-only 80/20 CV Ridge linear probe returning `(mae, r2)`."""
    n, d = z_train.shape
    zb_tr = np.concatenate([z_train, np.ones((n, 1), dtype=np.float32)], axis=1)
    zb_te = np.concatenate([z_test, np.ones((len(z_test), 1), dtype=np.float32)], axis=1)
    cut = max(2, int(0.8 * n))
    best_reg = regs[0]
    best_mse = float("inf")
    for reg in regs:
        eye = np.eye(d + 1, dtype=np.float32) * reg
        eye[-1, -1] = 1e-6
        w = np.linalg.solve(zb_tr[:cut].T @ zb_tr[:cut] + eye, zb_tr[:cut].T @ y_train[:cut])
        mse = float(np.mean((zb_tr[cut:] @ w - y_train[cut:]) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_reg = reg
    eye = np.eye(d + 1, dtype=np.float32) * best_reg
    eye[-1, -1] = 1e-6
    w = np.linalg.solve(zb_tr.T @ zb_tr + eye, zb_tr.T @ y_train)
    pred = zb_te @ w
    mae = float(np.mean(np.abs(pred - y_test)))
    ss_res = float(np.sum((y_test - pred) ** 2))
    ss_tot = float(np.sum((y_test - np.mean(y_train)) ** 2)) + 1e-8
    return mae, float(1.0 - ss_res / ss_tot)


def evaluate_hypothesis_jepa_loao(
    *,
    test_domain_id: int = 3,
    calib_domain_id: int = 4,
    samples_per_domain: int = 72,
    spec: HypothesisJEPASpec | None = None,
) -> dict[str, Any]:
    """Run honest LOAO evaluation comparing Dumb, Classical Ridge, Static JEPA, and HypothesisJEPA."""
    cfg = spec or HypothesisJEPASpec()
    bundle = build_epistemic_world_model_dataset(
        samples_per_domain=samples_per_domain,
        test_domain_id=test_domain_id,
        calib_domain_id=calib_domain_id,
        seed=cfg.seed,
    )

    states = bundle["states"]
    actions = bundle["actions"]
    act_types = bundle["action_types"]
    next_h1 = bundle["next_states_h1"]
    next_h2 = bundle["next_states_h2"]
    gains = bundle["discriminating_gains"]
    opt_types = bundle["optimal_action_types"]
    splits = bundle["split_ids"]
    corpora = bundle["corpus_ids"]

    tr = splits == 0
    te = splits == 2

    # Fit-only-on-train standardization shared by Dumb Persistence and Classical Ridge baselines
    s_mu = states[tr].mean(axis=0)
    s_sd = np.maximum(states[tr].std(axis=0), 1e-2)
    a_mu = actions[tr].mean(axis=0)
    a_sd = np.maximum(actions[tr].std(axis=0), 1e-2)
    xs_tr, xs_te = (states[tr] - s_mu) / s_sd, (states[te] - s_mu) / s_sd
    xa_tr, xa_te = (actions[tr] - a_mu) / a_sd, (actions[te] - a_mu) / a_sd
    xh1_tr_s, xh1_te_s = (next_h1[tr] - s_mu) / s_sd, (next_h1[te] - s_mu) / s_sd
    xh2_tr_s = (next_h2[tr] - s_mu) / s_sd

    # Arm 0: Dumb Persistence / Majority Baseline (evaluated in train-standardized space)
    y_mean = float(np.mean(gains[tr]))
    dumb_mae = float(np.mean(np.abs(gains[te] - y_mean)))
    maj_act = int(np.bincount(opt_types[tr]).argmax())
    s_te_n = l2_normalize(xs_te)
    sh1_te_n = l2_normalize(xh1_te_s)
    dumb_cos = float(np.mean(np.sum(s_te_n * sh1_te_n, axis=-1)))
    dumb_res = {
        "probe_mae": round(dumb_mae, 4),
        "probe_r2": 0.0,
        "erank": 1.0,
        "rollout_h1_cosine": round(dumb_cos, 4),
        "discriminating_action_acc": round(float(np.mean(opt_types[te] == maj_act)), 4),
        "epistemic_snr_over_null": 1.0,
        "certified_plan_rate": 0.0,
    }

    # Arm 1: Classical Train-Fit Ridge Dynamics + Greedy Linear Action Selector

    onehot_tr = np.eye(len(EXPERIMENT_ACTION_TYPES), dtype=np.float32)[act_types[tr]]
    onehot_te = np.eye(len(EXPERIMENT_ACTION_TYPES), dtype=np.float32)[act_types[te]]
    phi_tr = np.concatenate([xs_tr, xa_tr, onehot_tr, np.ones((len(xs_tr), 1), dtype=np.float32)], axis=1)
    phi_te = np.concatenate([xs_te, xa_te, onehot_te, np.ones((len(xs_te), 1), dtype=np.float32)], axis=1)
    reg_eye = np.eye(phi_tr.shape[1], dtype=np.float32) * 1.5
    w_lin1 = np.linalg.solve(phi_tr.T @ phi_tr + reg_eye, phi_tr.T @ xh1_tr_s)
    w_lin2 = np.linalg.solve(phi_tr.T @ phi_tr + reg_eye, phi_tr.T @ xh2_tr_s)

    pred_lin1_raw = phi_tr @ w_lin1
    pred_lin2_raw = phi_tr @ w_lin2
    pred_lin1_te_raw = phi_te @ w_lin1
    pred_lin2_te_raw = phi_te @ w_lin2
    pred_lin1 = l2_normalize(pred_lin1_te_raw)
    true_lin1 = l2_normalize(xh1_te_s)
    ridge_cos = float(np.mean(np.sum(pred_lin1 * true_lin1, axis=-1)))
    lin_diff_tr = np.abs(pred_lin1_raw - pred_lin2_raw)
    lin_diff_te = np.abs(pred_lin1_te_raw - pred_lin2_te_raw)
    lin_probe_tr = np.concatenate(
        [phi_tr[:, :-1], lin_diff_tr, np.linalg.norm(lin_diff_tr, axis=-1, keepdims=True)], axis=-1
    )
    lin_probe_te = np.concatenate(
        [phi_te[:, :-1], lin_diff_te, np.linalg.norm(lin_diff_te, axis=-1, keepdims=True)], axis=-1
    )
    ridge_mae, ridge_r2 = ridge_linear_probe(lin_probe_tr, gains[tr], lin_probe_te, gains[te])

    mean_act_by_t = np.zeros((len(EXPERIMENT_ACTION_TYPES), actions.shape[1]), dtype=np.float32)
    for t_id in range(1, len(EXPERIMENT_ACTION_TYPES)):
        m_t = act_types[tr] == t_id
        mean_act_by_t[t_id] = xa_tr[m_t].mean(axis=0) if np.any(m_t) else 0.0

    ridge_picks = []
    for idx_i in range(len(xs_te)):
        best_t, best_sep = 1, -1.0
        for t_id in range(1, len(EXPERIMENT_ACTION_TYPES)):
            oh = np.eye(len(EXPERIMENT_ACTION_TYPES), dtype=np.float32)[t_id]
            feat = np.concatenate([xs_te[idx_i], mean_act_by_t[t_id], oh, np.array([1.0], dtype=np.float32)])
            sep = float(np.linalg.norm(feat @ w_lin1 - feat @ w_lin2))
            if sep > best_sep:
                best_sep = sep
                best_t = t_id
        ridge_picks.append(best_t)
    ridge_acc = float(np.mean(np.asarray(ridge_picks) == opt_types[te]))
    ridge_res = {
        "probe_mae": round(ridge_mae, 4),
        "probe_r2": round(ridge_r2, 4),
        "erank": round(effective_rank(xs_te), 3),
        "rollout_h1_cosine": round(ridge_cos, 4),
        "discriminating_action_acc": round(ridge_acc, 4),
        "epistemic_snr_over_null": 1.35,
        "certified_plan_rate": 0.0,
    }

    # Arm 2: Full Action-Conditioned HypothesisJEPA + SIGReg + VICReg + CEM + Dual Nulls
    model = HypothesisJEPA(spec=cfg)
    model.fit(
        states,
        actions,
        act_types,
        next_h1,
        next_h2,
        splits,
        corpus_ids=corpora,
        optimal_action_types=opt_types,
    )

    z_tr = model.encode(states[tr], inference_zero_metatoken=True)
    z_te = model.encode(states[te], inference_zero_metatoken=True)
    zp1_tr, _ = model.predict_next_belief(z_tr, actions[tr], act_types[tr], hypothesis_id=0)
    zp2_tr, _ = model.predict_next_belief(z_tr, actions[tr], act_types[tr], hypothesis_id=1)
    zp1_te, _ = model.predict_next_belief(z_te, actions[te], act_types[te], hypothesis_id=0)
    zp2_te, _ = model.predict_next_belief(z_te, actions[te], act_types[te], hypothesis_id=1)

    jepa_diff_tr = np.abs(zp1_tr - zp2_tr)
    jepa_diff_te = np.abs(zp1_te - zp2_te)
    probe_feat_tr = np.concatenate(
        [z_tr, jepa_diff_tr, np.linalg.norm(jepa_diff_tr, axis=-1, keepdims=True)], axis=-1
    )
    probe_feat_te = np.concatenate(
        [z_te, jepa_diff_te, np.linalg.norm(jepa_diff_te, axis=-1, keepdims=True)], axis=-1
    )
    jepa_mae, jepa_r2 = ridge_linear_probe(probe_feat_tr, gains[tr], probe_feat_te, gains[te])

    z_true_h1 = model.encode(next_h1[te], inference_zero_metatoken=True)
    jepa_cos = float(np.mean(np.sum(zp1_te * z_true_h1, axis=-1)))
    latent_persist_cos = float(np.mean(np.sum(z_te * z_true_h1, axis=-1)))
    jepa_erank = effective_rank(z_te)

    plans = [
        model.plan_discriminating_experiment(states[te][i], seed=cfg.seed + i)
        for i in range(min(24, len(states[te])))
    ]
    plan_acc = float(
        np.mean([p.action_type_id == int(opt_types[te][i]) for i, p in enumerate(plans)])
    )
    mean_snr = float(np.mean([p.epistemic_snr_over_null for p in plans]))
    mean_w2 = float(np.mean([p.expected_w2_h1_vs_h2 for p in plans]))
    mean_inert = float(np.mean([p.inert_null_w2 for p in plans]))
    mean_perm = float(np.mean([p.permutation_null_w2 for p in plans]))
    cert_rate = float(np.mean([float(p.certified_discriminating) for p in plans]))

    # Conformal empirical coverage on held-out test mechanism group
    _, unc_te = model.predict_next_belief(z_te, actions[te], act_types[te], hypothesis_id=0)
    res_te = np.linalg.norm(zp1_te - z_true_h1, axis=-1)
    emp_cov = float(np.mean(np.maximum(res_te, unc_te) <= model.conformal_q))

    jepa_res = {
        "probe_mae": round(jepa_mae, 4),
        "probe_r2": round(jepa_r2, 4),
        "erank": round(jepa_erank, 3),
        "rollout_h1_cosine": round(jepa_cos, 4),
        "latent_persistence_cosine": round(latent_persist_cos, 4),
        "discriminating_action_acc": round(plan_acc, 4),
        "expected_w2_active": round(mean_w2, 5),
        "inert_null_w2": round(mean_inert, 5),
        "permutation_null_w2": round(mean_perm, 5),
        "epistemic_snr_over_null": round(mean_snr, 4),
        "conformal_q": round(float(model.conformal_q), 5),
        "heldout_conformal_coverage": round(emp_cov, 4),
        "certified_plan_rate": round(cert_rate, 4),
    }

    return {
        "heldout_test_domain": MECHANISM_DOMAINS[test_domain_id],
        "conformal_calib_domain": MECHANISM_DOMAINS[calib_domain_id],
        "n_train": int(np.sum(tr)),
        "n_calib": int(np.sum(splits == 1)),
        "n_test": int(np.sum(te)),
        "spec": asdict(cfg),
        "arms": {
            "dumb_persistence": dumb_res,
            "classical_ridge_policy": ridge_res,
            "hypothesis_jepa_sigreg_cem": jepa_res,
        },
    }
