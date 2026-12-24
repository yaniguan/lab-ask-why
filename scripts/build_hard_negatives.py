"""Build and audit synthetic hard negatives from SciFact train (issue #41).

Generates the minimal-edit pairs that ``train_scifact_gpu.py
--synthetic-negative-ratio`` adds to training, audits them for leakage
against SciFact dev, and scores how the committed sparse hybrid verifier
labels them. Scoring uses pairs built from ``train_calib`` claims, which the
sparse verifier never fits on.

Usage::

    python scripts/build_hard_negatives.py --output results/synthetic_hard_negatives_2026.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from lab_ask_why.data import DEFAULT_ROOT, build_noinfo_pairs, build_pairs, ensure_data, read_jsonl  # noqa: E402
from lab_ask_why.frontier_verifier import (  # noqa: E402
    FrontierHybridVerifier,
    split_scifact_train_fit_and_calib,
)
from lab_ask_why.hard_negatives import EDIT_TYPES, entities, generate_hard_negatives  # noqa: E402

# Measured on train_fit with the generator before the #46 fix (commit c1feaff), using
# ``audit_contradict_labels`` (window 4, stemmed claim tokens). Kept for the before/after record.
PRE_ISSUE_46_TRAIN_FIT = {
    "generator_commit": "c1feaff",
    "selected_by_kind": {"numeric": 57, "direction": 112, "negation": 158, "entity_swap": 63, "paraphrase": 87,
                         "noinfo_adjacent": 220},
    "contradict_label_audit": {
        "numeric": {"n": 57, "unedited_gold_sentence_in_context": 36, "edit_not_near_claim": 31},
        "direction": {"n": 112, "unedited_gold_sentence_in_context": 69, "edit_not_near_claim": 47},
        "negation": {"n": 158, "unedited_gold_sentence_in_context": 89, "edit_not_near_claim": 60},
    },
}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-root", default=DEFAULT_ROOT)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--no-score", action="store_true", help="Skip sparse verifier scoring.")
    ap.add_argument("--output", default=str(REPO_ROOT / "results" / "synthetic_hard_negatives_2026.json"))
    args = ap.parse_args(argv)
    t0 = time.time()
    d = Path(ensure_data(root=str(args.data_root), offline=args.offline))
    corpus = {r["doc_id"]: r for r in read_jsonl("corpus.jsonl", str(d))}
    train = read_jsonl("claims_train.jsonl", str(d))
    dev = read_jsonl("claims_dev.jsonl", str(d))
    dev_texts = [str(c["claim"]) for c in dev]
    fit, calib = split_scifact_train_fit_and_calib(train, calib_fraction=0.25, seed=2026)

    hn_fit = generate_hard_negatives(fit, corpus, forbidden_texts=dev_texts, seed=0)
    hn_cal = generate_hard_negatives(calib, corpus, forbidden_texts=dev_texts, seed=0)
    dev_ents = set().union(*(entities(t) for t in dev_texts))
    dev_ids = {str(c.get("id")) for c in dev}
    audit = {
        "edited_text_entities_in_dev_claims": sum(1 for p in hn_fit.pairs if p.is_edit and entities(p.edited) & dev_ents),
        "context_entities_in_dev_claims_any_pair": sum(1 for p in hn_fit.pairs if entities(p.context) & dev_ents),
        "claim_ids_in_dev": sum(1 for p in hn_fit.pairs if p.claim_id in dev_ids),
        "claim_ids_outside_train_fit": sum(1 for p in hn_fit.pairs if p.claim_id not in {str(c.get("id")) for c in fit}),
    }
    examples = {}
    for k in (*EDIT_TYPES, "paraphrase"):
        ex = [p for p in hn_fit.pairs if p.kind == k][:2]
        examples[k] = [{"claim": p.claim, "original": p.original, "edited": p.edited, "label": p.label} for p in ex]

    out: dict[str, Any] = {
        "issue": 41,
        "label_validity_fix_issue": 46,
        "source": "SciFact claims_train (train_fit 75% / train_calib 25%, seed 2026)",
        "forbidden_texts": "SciFact claims_dev",
        "train_fit": hn_fit.stats,
        "train_calib": hn_cal.stats,
        "leakage_audit_train_fit": audit,
        "contradict_label_audit_train_fit": {"before_issue_46": PRE_ISSUE_46_TRAIN_FIT,
                                             "after": {"selected_by_kind": hn_fit.stats["selected_by_kind"],
                                                       "contradict_label_audit": hn_fit.stats["contradict_label_audit"]}},
        "examples_train_fit": examples,
    }
    if not args.no_score:
        dev_pairs = build_pairs([c for c in dev if c.get("evidence")], corpus, strict=True)
        dev_noinfo = build_noinfo_pairs(dev, corpus, strict=False)
        train_doc_ids = {str(did) for c in train for did in [*(c.get("evidence") or {}), *map(str, c.get("cited_doc_ids") or ())]}
        excl = ({str(p["doc_id"]) for p in dev_pairs} | {str(p["doc_id"]) for p in dev_noinfo}) - train_doc_ids
        ver = FrontierHybridVerifier.fit_on_scifact_train(corpus, train, exclude_doc_ids=excl, svd_components=96,
                                                          alpha=0.10, calib_fraction=0.25, seed=2026)
        rows: dict[str, Counter] = {}
        for p in hn_cal.pairs:
            pr = ver.verify_candidate_sentences(p.claim, list(p.sentences), title=p.title, top_k=3)
            rows.setdefault(p.kind, Counter())[pr.predicted_label] += 1
            rows[p.kind]["_correct"] += int(pr.predicted_label == p.label)
            rows[p.kind]["_n"] += 1
            rows[p.kind]["_gold_in_set"] += int(p.label in pr.conformal_set)
        # Unedited gold rationales of the same calib claims, for reference.
        orig = Counter()
        seen = set()
        for p in hn_cal.pairs:
            if p.is_edit and (p.claim_id, p.doc_id) not in seen:
                seen.add((p.claim_id, p.doc_id))
                ctx = [p.original if s == p.edited else s for s in p.sentences]
                orig[ver.verify_candidate_sentences(p.claim, ctx, title=p.title, top_k=3).predicted_label] += 1
        out["sparse_hybrid_on_train_calib_pairs"] = {
            k: {"n": c["_n"], "accuracy": round(c["_correct"] / c["_n"], 4),
                "gold_in_conformal_set": round(c["_gold_in_set"] / c["_n"], 4),
                "predicted": {lab: c[lab] for lab in ("SUPPORT", "CONTRADICT", "NEI")}}
            for k, c in sorted(rows.items())
        }
        out["sparse_hybrid_on_unedited_rationales"] = dict(orig)
    out["elapsed_seconds"] = round(time.time() - t0, 1)
    Path(args.output).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if not k.startswith("examples")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
