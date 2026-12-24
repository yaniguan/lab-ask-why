"""Shift-aware conformal stance sets on SciVer, CLAIMCHECK and PubMedQA (#40).

Fits the hybrid verifier exactly as ``scripts/benchmark_open_datasets.py``
does (neural verifier off), records each item's stance probabilities, and
compares four calibrators on 10 random stratified 20/80 target splits
(calibrators that need target labels see only the 20% slice; every
calibrator is scored on the same 80%):

* ``a_committed``: the committed SciFact Mondrian quantiles (the sets the
  verifier emits today).
* ``b_target_only``: Mondrian split conformal on the 20% target slice.
* ``c_similarity``: SciFact candidate calibration reweighted per test claim by
  LSA cosine similarity (kernel ``exp((cos - 1) / T)``, T = 0.1 primary,
  0.05, 0.3, 1 and 3 as sensitivity).
* ``d_pooled``: SciFact calibration plus the 20% target slice in one weighted
  Mondrian quantile, source mass equal to target mass per class.

The verifier's contested-conflict rule (add both stances) is applied to every
calibrator, as it is to the committed sets. SciFact dev candidate pairs are
rerun with (c) to check that coverage holds in-domain.

Sets are scored inside each target's label space (#47): SciVer can only be
``SUPPORT`` or ``CONTRADICT``, so its sets are intersected with those two
labels and no calibrator calibrates or adds ``NEI`` there. Besides coverage and
set size, ``all_target_labels_rate`` is the share of sets holding every label
the target can take (a set that does covers trivially).

Usage::

    python scripts/benchmark_shift_conformal.py --output results/shift_conformal_2026.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from lab_ask_why.data import build_noinfo_pairs, build_pairs  # noqa: E402
from lab_ask_why.frontier_verifier import canonicalize_stance_label  # noqa: E402
from lab_ask_why.metrics import wilson_score_interval  # noqa: E402
from lab_ask_why.shift_conformal import (  # noqa: E402
    STANCE_LABELS,
    apply_conflict_override,
    kish_ess,
    nonconformity_scores,
    pooled_weighted_mondrian_set,
    restrict_to_label_space,
    set_from_thresholds,
    similarity_weights,
    target_mondrian_thresholds,
    weighted_mondrian_set,
)

ALPHA = 0.10
TEMPS = (0.05, 0.1, 0.3, 1.0, 3.0)
PRIMARY_T = 0.1
BASELINES = {"sciver": (0.738, 2.187), "claimcheck": (0.583, 1.481)}
TARGET_LABEL_SPACES: dict[str, tuple[str, ...]] = {
    "sciver": ("SUPPORT", "CONTRADICT"),
    "claimcheck": STANCE_LABELS,
    "pubmedqa": STANCE_LABELS,
}
VACUOUS_ALL_LABELS_RATE = 0.9


def stratified_split(labels: Sequence[str], frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    lab = np.asarray(labels)
    tgt: list[int] = []
    for c in sorted(set(lab.tolist())):
        idx = np.nonzero(lab == c)[0]
        rng.shuffle(idx)
        tgt.extend(idx[: max(1, int(round(frac * idx.size)))].tolist())
    t = np.sort(np.asarray(tgt, dtype=int))
    return t, np.setdiff1d(np.arange(lab.size), t)


def score_sets(sets: Sequence[Sequence[str]], gold: Sequence[str], eval_labels: Sequence[str]) -> dict[str, Any]:
    """Coverage and set size inside the target label space ``eval_labels``.

    Each set is first intersected with ``eval_labels``. ``all_target_labels_rate``
    is the share of sets that contain every label in ``eval_labels``.
    """
    sets = [restrict_to_label_space(s, eval_labels) for s in sets]
    cov = np.array([g in s for g, s in zip(gold, sets)], dtype=bool)
    sizes = np.array([len(s) for s in sets], dtype=float)
    by = {}
    for c in eval_labels:
        m = np.array([g == c for g in gold])
        by[c] = float(np.mean(cov[m])) if m.any() else float("nan")
    lo, hi = wilson_score_interval(int(cov.sum()), int(cov.size))
    return {"n": int(cov.size), "coverage": float(cov.mean()), "wilson_95_ci": [float(lo), float(hi)],
            "coverage_by_class": by, "avg_set_size": float(sizes.mean()),
            "singleton_rate": float(np.mean(sizes == 1)),
            "all_target_labels_rate": float(np.mean(sizes == len(set(eval_labels)))),
            "empty_set_rate": float(np.mean(sizes == 0))}


def mean_dicts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"n_eval_per_split": rows[0]["n"]}
    for k in ("coverage", "avg_set_size", "singleton_rate", "all_target_labels_rate", "empty_set_rate"):
        v = np.array([r[k] for r in rows])
        out[k] = round(float(v.mean()), 4)
        out[k + "_std"] = round(float(v.std()), 4)
    out["wilson_95_ci_mean_bounds"] = [round(float(np.mean([r["wilson_95_ci"][i] for r in rows])), 4) for i in (0, 1)]
    out["coverage_by_class"] = {c: round(float(np.nanmean([r["coverage_by_class"][c] for r in rows])), 4)
                                for c in rows[0]["coverage_by_class"]}
    if "mean_kish_ess" in rows[0]:
        out["mean_kish_ess"] = round(float(np.mean([r["mean_kish_ess"] for r in rows])), 2)
    return out


def similarity_sets(probs, conflict, test_emb, cal_emb, cal_scores, cal_labels, T, label_space=STANCE_LABELS):
    sets, ess = [], []
    for i in range(len(probs)):
        w, tw = similarity_weights(test_emb[i], cal_emb, temperature=T)
        s, e = weighted_mondrian_set(probs[i], cal_scores, cal_labels, w, ALPHA, test_weight=tw,
                                     label_space=label_space)
        sets.append(apply_conflict_override(s, conflict[i]))
        ess.append(min(e.values()))
    return sets, float(np.mean(ess))


def run_target(name, items, verifier, cal, cal_emb, cal_scores, n_splits, eval_labels):
    """``eval_labels`` is the target label space: nothing outside it is calibrated, added or scored."""
    probs = np.array([it["probs"] for it in items])
    gold = [it["label"] for it in items]
    conflict = [bool(it["is_contested_conflict"]) for it in items]
    emb = verifier.sent_svd.embed([it["claim"] for it in items])
    per: dict[str, list[dict[str, Any]]] = {}
    sim_cache = {T: similarity_sets(probs, conflict, emb, cal_emb, cal_scores, cal["labels"], T, eval_labels)
                 for T in TEMPS}
    for seed in range(n_splits):
        t_idx, e_idx = stratified_split(gold, 0.2, seed)
        g_e = [gold[i] for i in e_idx]
        rows: dict[str, dict[str, Any]] = {}
        rows["a_committed"] = score_sets([items[i]["conformal_set"] for i in e_idx], g_e, eval_labels)
        thr_b = target_mondrian_thresholds(probs[t_idx], [gold[i] for i in t_idx], ALPHA, label_space=eval_labels)
        rows["b_target_only"] = score_sets(
            [apply_conflict_override(set_from_thresholds(probs[i], thr_b, label_space=eval_labels), conflict[i])
             for i in e_idx], g_e, eval_labels)
        for T in TEMPS:
            sets_all, ess_all = sim_cache[T]
            r = score_sets([sets_all[i] for i in e_idx], g_e, eval_labels)
            r["mean_kish_ess"] = ess_all
            rows[f"c_similarity_T{T}"] = r
        tgt_scores = nonconformity_scores(probs[t_idx], [gold[i] for i in t_idx])
        d_sets, d_ess = [], []
        for i in e_idx:
            s, e = pooled_weighted_mondrian_set(probs[i], cal_scores, cal["labels"], tgt_scores,
                                                [gold[j] for j in t_idx], ALPHA, label_space=eval_labels)
            d_sets.append(apply_conflict_override(s, conflict[i]))
            d_ess.append(min(e[c] for c in eval_labels))
        r = score_sets(d_sets, g_e, eval_labels)
        r["mean_kish_ess"] = float(np.mean(d_ess))
        rows["d_pooled"] = r
        for k, v in rows.items():
            per.setdefault(k, []).append(v)
    return {k: mean_dicts(v) for k, v in per.items()}


def scifact_dev_records(verifier, dev_claims) -> list[dict[str, Any]]:
    recs = []
    ev = [c for c in dev_claims if c.get("evidence")]
    for p in build_pairs(ev, verifier.corpus, strict=True):
        pr = verifier.verify_candidate_sentences(p["claim"], p["sents"], title=p["title"], top_k=3)
        recs.append({"claim": p["claim"], "label": canonicalize_stance_label(p["label"]),
                     "probs": [pr.probabilities[c] for c in STANCE_LABELS],
                     "conformal_set": list(pr.conformal_set), "is_contested_conflict": pr.is_contested_conflict})
    for p in build_noinfo_pairs(dev_claims, verifier.corpus, strict=False):
        pr = verifier.verify_candidate_sentences(p["claim"], p["sents"], title=p["title"], top_k=3)
        recs.append({"claim": p["claim"], "label": "NEI", "probs": [pr.probabilities[c] for c in STANCE_LABELS],
                     "conformal_set": list(pr.conformal_set), "is_contested_conflict": pr.is_contested_conflict})
    return recs


def decide(out: dict[str, Any], vacuous_rate: float = VACUOUS_ALL_LABELS_RATE) -> dict[str, Any]:
    """Success and kill rules from issues #40 and #47.

    A variant whose sets hold every label the target can take at least
    ``vacuous_rate`` of the time covers trivially, so it is not counted as a
    coverage gain. Issue #47: target-only recalibration is useful on SciVer only
    at >= 0.88 coverage with ``all_target_labels_rate`` <= 0.6; if its SciVer
    sets hold both labels >= 80% of the time at >= 0.88 coverage, the sparse
    stance head carries no usable set-valued signal there.
    """
    tg = out["targets"]
    dev = out["scifact_dev_candidate_pairs"]
    c_keys = [k for k in tg["sciver"] if k.startswith("c_similarity_T")]

    def nonvacuous(key: str) -> bool:
        return all(tg[n][key]["all_target_labels_rate"] < vacuous_rate for n in ("sciver", "claimcheck"))

    def passes(key: str) -> bool:
        dev_key = key if key in dev else f"c_similarity_T{PRIMARY_T}"
        return bool(
            nonvacuous(key)
            and all(tg[n][key]["coverage"] >= 0.88 for n in ("sciver", "claimcheck"))
            and all(tg[n][key]["avg_set_size"] <= tg[n]["b_target_only"]["avg_set_size"] for n in ("sciver", "claimcheck"))
            and all(tg[n][key]["singleton_rate"] > tg[n]["b_target_only"]["singleton_rate"] for n in ("sciver", "claimcheck"))
            and dev[dev_key]["coverage"] >= 0.90
        )

    usable_c = [k for k in c_keys if nonvacuous(k)]
    best_gain = max((tg["sciver"][k]["coverage"] - 0.738 for k in usable_c), default=0.0)
    b_vs_d = all(abs(tg[n]["b_target_only"]["coverage"] - tg[n]["d_pooled"]["coverage"]) <= 0.02
                 and abs(tg[n]["b_target_only"]["avg_set_size"] - tg[n]["d_pooled"]["avg_set_size"]) <= 0.05
                 for n in ("sciver", "claimcheck"))
    b_sv = tg["sciver"]["b_target_only"]
    b_useful = bool(b_sv["coverage"] >= 0.88 and b_sv["all_target_labels_rate"] <= 0.6)
    no_set_signal = bool(b_sv["coverage"] >= 0.88 and b_sv["all_target_labels_rate"] >= 0.8)
    return {
        "vacuous_all_target_labels_rate_cutoff": vacuous_rate,
        "vacuous_variants": {n: [k for k in tg[n] if isinstance(tg[n][k], dict)
                                 and tg[n][k]["all_target_labels_rate"] >= vacuous_rate] for n in tg},
        "vacuous_similarity_variants": [k for k in c_keys if not nonvacuous(k)],
        "success_by_variant": {k: passes(k) for k in (*c_keys, "d_pooled")},
        "best_nonvacuous_sciver_gain_c_over_0_738": round(best_gain, 4),
        "kill_c_gain_below_0_05": bool(best_gain < 0.05),
        "kill_b_matches_d": bool(b_vs_d),
        "kill_weighting_path": bool(best_gain < 0.05 or b_vs_d),
        "sciver_b_target_only_coverage": b_sv["coverage"],
        "sciver_b_target_only_all_target_labels_rate": b_sv["all_target_labels_rate"],
        "target_only_useful_on_sciver": b_useful,
        "sparse_head_no_set_signal_on_sciver": no_set_signal,
        "stop_transfer_conformal_on_sparse_head": no_set_signal,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--splits", type=int, default=10)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--output", default=str(REPO_ROOT / "results" / "shift_conformal_2026.json"))
    ap.add_argument("--decide-only", action="store_true", help="Recompute the decision block of an existing --output file.")
    args = ap.parse_args(argv)
    if args.decide_only:
        saved = json.loads(Path(args.output).read_text(encoding="utf-8"))
        saved["decision"] = decide(saved)
        Path(args.output).write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(saved["decision"], indent=2))
        return 0
    from benchmark_open_datasets import run_benchmark_suite

    t0 = time.time()
    sink: dict[str, Any] = {}
    run_benchmark_suite(offline=args.offline, enable_neural=False, stance_item_sink=sink, allow_missing_litqa2=True)
    t_fit = time.time() - t0
    verifier = sink["verifier"]
    cal = verifier.candidate_calibration_records
    cal_scores = nonconformity_scores(cal["probs"], cal["labels"])
    cal_emb = verifier.sent_svd.embed(cal["claims"])
    out: dict[str, Any] = {
        "issue": 40, "label_space_fix_issue": 47, "alpha": ALPHA, "n_splits": args.splits, "target_slice_fraction": 0.2,
        "primary_similarity_temperature": PRIMARY_T, "n_source_calibration": int(cal_scores.size),
        "source_calibration_label_counts": {c: int(sum(1 for x in cal["labels"] if x == c)) for c in STANCE_LABELS},
        "target_label_spaces": {k: list(v) for k, v in TARGET_LABEL_SPACES.items()},
        "targets": {},
    }
    for name, labs in TARGET_LABEL_SPACES.items():
        items = sink.get(name) or []
        out["targets"][name] = {"n_items": len(items), **run_target(name, items, verifier, cal, cal_emb, cal_scores,
                                                                    args.splits, labs)}
        print(name, json.dumps({k: (v.get("coverage"), v.get("avg_set_size")) for k, v in out["targets"][name].items()
                                if isinstance(v, dict)}), flush=True)
    dev = scifact_dev_records(verifier, sink["scifact_dev_claims"])
    probs = np.array([r["probs"] for r in dev])
    gold = [r["label"] for r in dev]
    conflict = [r["is_contested_conflict"] for r in dev]
    emb = verifier.sent_svd.embed([r["claim"] for r in dev])
    dev_out = {"a_committed": score_sets([r["conformal_set"] for r in dev], gold, STANCE_LABELS)}
    for T in TEMPS:
        sets, ess = similarity_sets(probs, conflict, emb, cal_emb, cal_scores, cal["labels"], T)
        dev_out[f"c_similarity_T{T}"] = {**score_sets(sets, gold, STANCE_LABELS), "mean_kish_ess": ess}
    out["scifact_dev_candidate_pairs"] = dev_out

    out["decision"] = decide(out)
    out["committed_baselines"] = {k: {"coverage": v[0], "avg_set_size": v[1]} for k, v in BASELINES.items()}
    out["elapsed_seconds"] = {"suite_fit_and_eval": round(t_fit, 1), "total": round(time.time() - t0, 1)}
    Path(args.output).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out["decision"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
