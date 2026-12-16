"""Tests for `HypothesisJEPA` Epistemic Belief-State World Model & CEM Experiment Planner."""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from lab_ask_why.world_model_jepa import (
    EXPERIMENT_ACTION_TYPES,
    HAS_TORCH,
    EpistemicIntent,
    HypothesisJEPA,
    HypothesisJEPASpec,
    build_epistemic_world_model_dataset,
    effective_rank,
    evaluate_hypothesis_jepa_loao,
    sliced_w2_distance,
    split_conformal_quantile,
)


def test_spec_is_immutable_and_validates_bounds() -> None:
    spec = HypothesisJEPASpec()
    with pytest.raises(FrozenInstanceError):
        spec.d_model = 64  # type: ignore[misc]

    with pytest.raises(ValueError, match="conformal_alpha"):
        HypothesisJEPASpec(conformal_alpha=1.2)
    with pytest.raises(ValueError, match="min_snr_over_null"):
        HypothesisJEPASpec(min_snr_over_null=0.9)
    with pytest.raises(ValueError, match="backend"):
        HypothesisJEPASpec(backend="jax")


def test_loao_dataset_disjoint_groups_and_train_only_idf() -> None:
    bundle = build_epistemic_world_model_dataset(
        samples_per_domain=30,
        test_domain_id=3,
        calib_domain_id=4,
        seed=17,
    )
    gids = bundle["group_ids"]
    splits = bundle["split_ids"]

    train_groups = set(gids[splits == 0].tolist())
    calib_groups = set(gids[splits == 1].tolist())
    test_groups = set(gids[splits == 2].tolist())

    assert calib_groups == {4}
    assert test_groups == {3}
    assert train_groups.isdisjoint(calib_groups)
    assert train_groups.isdisjoint(test_groups)

    # Unique held-out test tokens must NOT appear in train-only IDF dictionary
    assert "hydroxide" not in bundle["idf_map"]

    with pytest.raises(ValueError, match="disjoint"):
        build_epistemic_world_model_dataset(test_domain_id=2, calib_domain_id=2)


def test_split_conformal_exact_finite_sample_order_statistic() -> None:
    scores = np.arange(1.0, 20.0, dtype=np.float64)  # n = 19 -> ceil(20 * 0.9) = 18
    q90 = split_conformal_quantile(scores, alpha=0.10)
    assert q90 == pytest.approx(18.0)

    # Under-sized calibration set where ceil((n+1)*(1-alpha)) > n returns +inf cleanly
    tiny = np.array([0.1, 0.2, 0.3], dtype=np.float64)
    assert math.isinf(split_conformal_quantile(tiny, alpha=0.10))


def test_hypothesis_jepa_non_collapse_metatoken_invariance_and_dual_null_controls() -> None:
    spec = HypothesisJEPASpec(
        d_model=32,
        d_hidden=64,
        epochs=55,
        cem_candidates=40,
        cem_iters=4,
        seed=42,
        backend="numpy",
    )
    bundle = build_epistemic_world_model_dataset(
        samples_per_domain=60,
        test_domain_id=3,
        calib_domain_id=4,
        seed=42,
    )
    model = HypothesisJEPA(spec=spec)
    metrics = model.fit(
        bundle["states"],
        bundle["actions"],
        bundle["action_types"],
        bundle["next_states_h1"],
        bundle["next_states_h2"],
        bundle["split_ids"],
        corpus_ids=bundle["corpus_ids"],
        optimal_action_types=bundle["optimal_action_types"],
    )
    assert np.isfinite(metrics["final_train_loss"])
    assert np.isfinite(model.conformal_q)

    te = bundle["split_ids"] == 2
    z_te_c0 = model.encode(
        bundle["states"][te],
        corpus_ids=np.zeros(int(np.sum(te)), dtype=np.int64),
        inference_zero_metatoken=True,
    )
    z_te_c2 = model.encode(
        bundle["states"][te],
        corpus_ids=np.full(int(np.sum(te)), 2, dtype=np.int64),
        inference_zero_metatoken=True,
    )
    # Inference zeroing of batch metatoken guarantees exact corpus invariance at test time
    np.testing.assert_allclose(z_te_c0, z_te_c2, atol=1e-6)

    # SIGReg + VICReg must prevent representation collapse on held-out mechanism domain
    erank_te = effective_rank(z_te_c0)
    assert erank_te >= spec.min_erank

    intent = EpistemicIntent(
        claim_text="Serine hydrolase accelerates ester cleavage at pH 8.4",
        hypothesis_h1="Active-site enzymatic catalysis drives cleavage",
        rival_obstruction_h2="Spontaneous alkaline buffer hydrolysis drives cleavage",
        max_cost_norm=0.85,
    )
    plan = model.plan_discriminating_experiment(bundle["states"][te][0], intent=intent, seed=101)
    assert plan.action_type_name in EXPERIMENT_ACTION_TYPES[1:]
    assert plan.expected_w2_h1_vs_h2 > plan.inert_null_w2
    assert plan.expected_w2_h1_vs_h2 > plan.permutation_null_w2
    assert plan.epistemic_snr_over_null >= spec.min_snr_over_null
    assert plan.within_conformal_trust is True
    assert plan.certified_discriminating is True

    # Sham-only intent must fail certification against Dual Null Controls
    sham_intent = EpistemicIntent(
        claim_text="Inert control check",
        hypothesis_h1="H1",
        rival_obstruction_h2="H2",
        allow_sham_only=True,
    )
    sham_plan = model.plan_discriminating_experiment(
        bundle["states"][te][0], intent=sham_intent, seed=101
    )
    assert sham_plan.action_type_id == 0
    assert sham_plan.certified_discriminating is False


def test_loao_evaluation_beats_dumb_and_classical_baselines() -> None:
    report = evaluate_hypothesis_jepa_loao(
        test_domain_id=3,
        calib_domain_id=4,
        samples_per_domain=65,
        spec=HypothesisJEPASpec(epochs=55, seed=42),
    )
    arms = report["arms"]
    dumb = arms["dumb_persistence"]
    ridge = arms["classical_ridge_policy"]
    jepa = arms["hypothesis_jepa_sigreg_cem"]

    assert jepa["probe_r2"] > dumb["probe_r2"]
    assert jepa["probe_mae"] < dumb["probe_mae"]
    assert jepa["rollout_h1_cosine"] > dumb["rollout_h1_cosine"]
    assert jepa["rollout_h1_cosine"] > jepa["latent_persistence_cosine"]
    assert jepa["epistemic_snr_over_null"] > ridge["epistemic_snr_over_null"]
    assert jepa["epistemic_snr_over_null"] >= 1.5
    assert jepa["erank"] >= 4.0
    assert jepa["certified_plan_rate"] >= 0.75
    assert jepa["heldout_conformal_coverage"] >= 0.75


def test_optional_torch_backend_parity_if_installed() -> None:
    z1 = np.random.RandomState(0).randn(16, 12).astype(np.float32)
    z2 = np.random.RandomState(1).randn(16, 12).astype(np.float32) + 0.8
    assert sliced_w2_distance(z1, z2, n_projections=32, seed=0) > 0.2
    assert sliced_w2_distance(z1, z1, n_projections=32, seed=0) == pytest.approx(0.0, abs=1e-6)

    if not HAS_TORCH:
        pytest.skip("PyTorch optional dependency not installed in this environment")

    bundle = build_epistemic_world_model_dataset(samples_per_domain=25, seed=7)
    spec_t = HypothesisJEPASpec(epochs=12, cem_candidates=16, cem_iters=2, backend="torch", seed=7)
    model_t = HypothesisJEPA(spec=spec_t)
    model_t.fit(
        bundle["states"],
        bundle["actions"],
        bundle["action_types"],
        bundle["next_states_h1"],
        bundle["next_states_h2"],
        bundle["split_ids"],
        corpus_ids=bundle["corpus_ids"],
        optimal_action_types=bundle["optimal_action_types"],
    )
    te = bundle["split_ids"] == 2
    plan_t = model_t.plan_discriminating_experiment(bundle["states"][te][0], seed=7)
    assert plan_t.expected_w2_h1_vs_h2 > 0.0
