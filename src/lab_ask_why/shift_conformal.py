"""Shift-aware conformal stance sets for cross-corpus use (issue #40).

The committed Mondrian split-conformal sets are calibrated on SciFact
``train_calib`` and lose coverage on other corpora. This module adds three
calibrators that work on the same ``1 - p(label)`` nonconformity scores:

* :func:`target_mondrian_thresholds`: Mondrian split conformal fit only on a
  small labeled slice of the target corpus.
* :func:`similarity_weights` + :func:`weighted_mondrian_set`: source
  calibration points reweighted by embedding similarity to each test claim
  (in the style of DS-CP, arXiv:2510.05566).
* :func:`pooled_weighted_mondrian_set`: source plus target slice pooled into
  one weighted quantile (in the style of Wang and Qiao, arXiv:2502.17744).

:func:`kish_ess` gives the effective calibration sample size behind a
weighted quantile; :func:`shift_flag` turns it into an abstention signal.

Every calibrator takes an optional ``label_space``: the labels the target can
actually take (``("SUPPORT", "CONTRADICT")`` on SciVer). Labels outside it are
never calibrated and never enter a set.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np

STANCE_LABELS: tuple[str, ...] = ("SUPPORT", "CONTRADICT", "NEI")


def nonconformity_scores(probs: np.ndarray, labels: Sequence[str]) -> np.ndarray:
    """``1 - p(gold)`` for each row of a ``(n, 3)`` probability matrix."""
    p = np.asarray(probs, dtype=np.float64)
    idx = np.asarray([STANCE_LABELS.index(lab) for lab in labels], dtype=int)
    if p.ndim != 2 or p.shape[0] != idx.size:
        raise ValueError("probs must be (n, 3) with one label per row")
    return 1.0 - p[np.arange(idx.size), idx]


def weighted_quantile(
    scores: Sequence[float] | np.ndarray,
    weights: Sequence[float] | np.ndarray,
    alpha: float,
    *,
    test_weight: float = 0.0,
) -> float:
    """Weighted conformal quantile with a test point mass at ``+inf``.

    Returns the smallest calibration score ``s`` such that the normalized
    weight of scores ``<= s`` reaches ``1 - alpha``, or ``inf`` if the test
    point's own mass keeps the level out of reach. With equal weights and
    ``test_weight`` equal to one calibration weight this is the usual
    ``ceil((n + 1)(1 - alpha))``-th order statistic.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0, 1)")
    s = np.asarray(scores, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if s.shape != w.shape or s.ndim != 1:
        raise ValueError("scores and weights must be equal-length 1D arrays")
    if np.any(w < 0) or test_weight < 0:
        raise ValueError("weights must be non-negative")
    total = float(np.sum(w)) + float(test_weight)
    if s.size == 0 or total <= 0.0:
        return math.inf
    order = np.argsort(s, kind="stable")
    cum = np.cumsum(w[order]) / total
    hit = np.nonzero(cum >= 1.0 - alpha - 1e-12)[0]
    return float(s[order][hit[0]]) if hit.size else math.inf


def kish_ess(weights: Sequence[float] | np.ndarray) -> float:
    """Kish effective sample size ``(sum w)^2 / sum w^2``."""
    w = np.asarray(weights, dtype=np.float64)
    sq = float(np.sum(w * w))
    return float(np.sum(w)) ** 2 / sq if sq > 0 else 0.0


def shift_flag(ess: float, min_ess: float = 30.0) -> bool:
    """True when the effective calibration sample is too small to trust the set."""
    return bool(ess < float(min_ess))


def _space(label_space: Sequence[str] | None) -> tuple[str, ...]:
    if label_space is None:
        return STANCE_LABELS
    space = tuple(lab for lab in STANCE_LABELS if lab in set(label_space))
    if not space or len(space) != len(set(label_space)):
        raise ValueError(f"label_space must be a non-empty subset of {STANCE_LABELS}")
    return space


def restrict_to_label_space(pset: Sequence[str], label_space: Sequence[str] | None) -> list[str]:
    """Drop labels the target cannot take (may leave the set empty)."""
    space = _space(label_space)
    return [lab for lab in space if lab in pset]


def set_from_thresholds(
    probs: Sequence[float] | np.ndarray,
    thresholds: Mapping[str, float],
    *,
    labels: Sequence[str] = STANCE_LABELS,
    label_space: Sequence[str] | None = None,
) -> list[str]:
    """Labels in ``label_space`` whose ``1 - p`` is within the per-class threshold (never empty).

    ``labels`` names the columns of ``probs``; the fallback for an empty set is
    the most probable label inside ``label_space``.
    """
    p = np.asarray(probs, dtype=np.float64)
    space = _space(label_space)
    cols = [i for i, lab in enumerate(labels) if lab in space]
    out = [labels[i] for i in cols if 1.0 - float(p[i]) <= float(thresholds[labels[i]]) + 1e-12]
    return out or [labels[max(cols, key=lambda i: float(p[i]))]]


def mondrian_thresholds(
    scores: np.ndarray,
    labels: Sequence[str],
    alpha: float,
    *,
    weights: np.ndarray | None = None,
    test_weight: float | None = None,
    min_per_class: int = 5,
    label_space: Sequence[str] | None = None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Per-class (weighted) conformal thresholds and per-class Kish ESS.

    Unweighted: ``test_weight`` defaults to 1, the usual ``n + 1`` correction.
    Classes with fewer than ``min_per_class`` points fall back to the pooled
    threshold. Only classes in ``label_space`` are calibrated, and only their
    points enter the pooled threshold.
    """
    space = _space(label_space)
    s = np.asarray(scores, dtype=np.float64)
    lab = np.asarray(list(labels))
    w = np.ones_like(s) if weights is None else np.asarray(weights, dtype=np.float64)
    tw = 1.0 if test_weight is None else float(test_weight)
    in_space = np.isin(lab, list(space))
    pooled = weighted_quantile(s[in_space], w[in_space], alpha, test_weight=tw)
    thr: dict[str, float] = {}
    ess: dict[str, float] = {}
    for c in space:
        m = lab == c
        ess[c] = kish_ess(w[m])
        thr[c] = weighted_quantile(s[m], w[m], alpha, test_weight=tw) if int(m.sum()) >= min_per_class else pooled
    return thr, ess


def target_mondrian_thresholds(
    target_probs: np.ndarray,
    target_labels: Sequence[str],
    alpha: float,
    *,
    label_space: Sequence[str] | None = None,
) -> dict[str, float]:
    """Calibrator (b): plain Mondrian split conformal on the target slice."""
    return mondrian_thresholds(
        nonconformity_scores(target_probs, target_labels), target_labels, alpha, label_space=label_space
    )[0]


def similarity_weights(
    test_emb: np.ndarray, cal_emb: np.ndarray, *, temperature: float = 0.1
) -> tuple[np.ndarray, float]:
    """Kernel weights ``exp((cos(x, x_i) - 1) / T)`` and the test self-weight (1)."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    t = np.asarray(test_emb, dtype=np.float64)
    c = np.asarray(cal_emb, dtype=np.float64)
    tn = t / max(float(np.linalg.norm(t)), 1e-12)
    cn = c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)
    cos = np.clip(cn @ tn, -1.0, 1.0)
    return np.exp((cos - 1.0) / float(temperature)), 1.0


def weighted_mondrian_set(
    probs: np.ndarray,
    cal_scores: np.ndarray,
    cal_labels: Sequence[str],
    cal_weights: np.ndarray,
    alpha: float,
    *,
    test_weight: float = 1.0,
    labels: Sequence[str] = STANCE_LABELS,
    label_space: Sequence[str] | None = None,
) -> tuple[list[str], dict[str, float]]:
    """Calibrator (c): per-class weighted quantiles for one test point."""
    thr, ess = mondrian_thresholds(
        cal_scores, cal_labels, alpha, weights=cal_weights, test_weight=test_weight, label_space=label_space
    )
    return set_from_thresholds(probs, thr, labels=labels, label_space=label_space), ess


def pooled_weighted_mondrian_set(
    probs: np.ndarray,
    src_scores: np.ndarray,
    src_labels: Sequence[str],
    tgt_scores: np.ndarray,
    tgt_labels: Sequence[str],
    alpha: float,
    *,
    source_mass: float = 1.0,
    src_weights: np.ndarray | None = None,
    labels: Sequence[str] = STANCE_LABELS,
    label_space: Sequence[str] | None = None,
) -> tuple[list[str], dict[str, float]]:
    """Calibrator (d): pooled source + target weighted Mondrian set.

    Target slice points get weight 1 each (and so does the test point). The
    source points share a total mass of ``source_mass * n_target`` per class,
    split in proportion to ``src_weights`` (uniform by default), so the source
    sharpens the quantile without swamping the target slice.
    """
    s_lab = np.asarray(list(src_labels))
    t_lab = np.asarray(list(tgt_labels))
    sw = np.ones(len(s_lab)) if src_weights is None else np.asarray(src_weights, dtype=np.float64)
    w_src = np.zeros(len(s_lab))
    for c in STANCE_LABELS:
        ms, n_t = s_lab == c, int(np.sum(t_lab == c))
        tot = float(np.sum(sw[ms]))
        if tot > 0:
            w_src[ms] = sw[ms] / tot * source_mass * max(n_t, 1)
    scores = np.concatenate([np.asarray(src_scores, float), np.asarray(tgt_scores, float)])
    labs = [*s_lab.tolist(), *t_lab.tolist()]
    w = np.concatenate([w_src, np.ones(len(t_lab))])
    thr, ess = mondrian_thresholds(scores, labs, alpha, weights=w, test_weight=1.0, label_space=label_space)
    return set_from_thresholds(probs, thr, labels=labels, label_space=label_space), ess


def apply_conflict_override(pset: Sequence[str], is_conflict: bool) -> list[str]:
    """Same rule the hybrid verifier applies: contested evidence keeps both stances."""
    out = list(pset)
    if is_conflict:
        for lab in ("SUPPORT", "CONTRADICT"):
            if lab not in out:
                out.append(lab)
    return [lab for lab in STANCE_LABELS if lab in out]


__all__ = [
    "STANCE_LABELS",
    "apply_conflict_override",
    "kish_ess",
    "mondrian_thresholds",
    "nonconformity_scores",
    "pooled_weighted_mondrian_set",
    "restrict_to_label_space",
    "set_from_thresholds",
    "shift_flag",
    "similarity_weights",
    "target_mondrian_thresholds",
    "weighted_mondrian_set",
    "weighted_quantile",
]
