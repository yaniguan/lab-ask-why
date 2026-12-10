from __future__ import annotations

import math

import numpy as np
import pytest

from lab_ask_why.shift_conformal import (
    apply_conflict_override,
    kish_ess,
    mondrian_thresholds,
    nonconformity_scores,
    pooled_weighted_mondrian_set,
    set_from_thresholds,
    shift_flag,
    similarity_weights,
    target_mondrian_thresholds,
    weighted_mondrian_set,
    weighted_quantile,
)
from lab_ask_why.frontier_verifier import SplitConformalStanceClassifier


def test_weighted_quantile_equal_weights_matches_split_conformal():
    rng = np.random.default_rng(0)
    s = rng.random(57)
    for alpha in (0.05, 0.1, 0.3):
        got = weighted_quantile(s, np.ones_like(s), alpha, test_weight=1.0)
        assert got == pytest.approx(SplitConformalStanceClassifier.conformal_quantile(s, alpha))


def test_weighted_quantile_infinite_and_validation():
    assert math.isinf(weighted_quantile([0.1, 0.2], [1.0, 1.0], 0.1, test_weight=1.0))
    assert math.isinf(weighted_quantile([], [], 0.1))
    with pytest.raises(ValueError):
        weighted_quantile([0.1], [1.0], 1.5)
    with pytest.raises(ValueError):
        weighted_quantile([0.1], [-1.0], 0.1)


def test_weighted_quantile_follows_weight():
    s = np.array([0.1, 0.2, 0.9, 0.95])
    lo = weighted_quantile(s, np.array([10.0, 10.0, 0.1, 0.1]), 0.2, test_weight=0.1)
    hi = weighted_quantile(s, np.array([0.1, 0.1, 10.0, 10.0]), 0.2, test_weight=0.1)
    assert lo < hi


def test_kish_ess_and_flag():
    assert kish_ess(np.ones(40)) == pytest.approx(40.0)
    assert kish_ess(np.array([1.0, 0.0, 0.0])) == pytest.approx(1.0)
    assert kish_ess([]) == 0.0
    assert shift_flag(10.0) and not shift_flag(100.0)


def test_nonconformity_and_sets():
    probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
    np.testing.assert_allclose(nonconformity_scores(probs, ["SUPPORT", "NEI"]), [0.3, 0.2])
    thr = {"SUPPORT": 0.5, "CONTRADICT": 0.5, "NEI": 0.5}
    assert set_from_thresholds(probs[0], thr) == ["SUPPORT"]
    assert set_from_thresholds([0.34, 0.33, 0.33], {k: 0.1 for k in thr}) == ["SUPPORT"]  # never empty
    assert apply_conflict_override(["NEI"], True) == ["SUPPORT", "CONTRADICT", "NEI"]
    assert apply_conflict_override(["NEI"], False) == ["NEI"]


def _synthetic(n, rng, shift=0.0):
    labels = rng.choice(["SUPPORT", "CONTRADICT", "NEI"], size=n).tolist()
    logits = rng.normal(size=(n, 3))
    for i, lab in enumerate(labels):
        logits[i, ["SUPPORT", "CONTRADICT", "NEI"].index(lab)] += 1.5 - shift
    p = np.exp(logits)
    return p / p.sum(1, keepdims=True), labels


def test_target_only_restores_coverage_under_shift():
    rng = np.random.default_rng(1)
    p_src, l_src = _synthetic(400, rng)
    p_tgt, l_tgt = _synthetic(1000, rng, shift=1.2)
    src_thr, _ = mondrian_thresholds(nonconformity_scores(p_src, l_src), l_src, 0.1)
    tgt_thr = target_mondrian_thresholds(p_tgt[:200], l_tgt[:200], 0.1)

    def cov(thr):
        return np.mean([g in set_from_thresholds(p, thr) for p, g in zip(p_tgt[200:], l_tgt[200:])])

    assert cov(src_thr) < 0.85
    assert cov(tgt_thr) >= 0.86


def test_similarity_weights_and_weighted_set():
    cal = np.array([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]])
    w, tw = similarity_weights(np.array([1.0, 0.0]), cal, temperature=0.1)
    assert tw == 1.0 and w[0] == pytest.approx(1.0) and w[1] < 1e-3
    with pytest.raises(ValueError):
        similarity_weights(np.ones(2), cal, temperature=0.0)
    rng = np.random.default_rng(2)
    p, l = _synthetic(300, rng)
    s = nonconformity_scores(p, l)
    pset, ess = weighted_mondrian_set(p[0], s, l, np.ones(300), 0.1)
    thr, _ = mondrian_thresholds(s, l, 0.1)
    assert pset == set_from_thresholds(p[0], thr)
    assert set(ess) == {"SUPPORT", "CONTRADICT", "NEI"}


def test_pooled_set_between_source_and_target():
    rng = np.random.default_rng(3)
    p_src, l_src = _synthetic(400, rng)
    p_tgt, l_tgt = _synthetic(200, rng, shift=1.2)
    s_src = nonconformity_scores(p_src, l_src)
    s_tgt = nonconformity_scores(p_tgt, l_tgt)
    pset, ess = pooled_weighted_mondrian_set(p_tgt[0], s_src, l_src, s_tgt, l_tgt, 0.1)
    assert pset and all(v > 0 for v in ess.values())
