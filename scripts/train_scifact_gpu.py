"""Reproducible multi-seed GPU training & 8-corpus evaluation CLI for `lab-ask-why` (Wave 8).

Trains `TrainedNeuralEpistemicVerifier` (`BAAI/bge-small-en-v1.5` + `SciFactJointCrossEncoder`
initialized from `cross-encoder/nli-deberta-v3-small`) strictly on `SciFact train_fit` (`607`
claims), calibrates Mondrian `1 - alpha = 0.90` Split Conformal sets, Official Wadden et al.
(2020) SciFact thresholds, and single-passage negative-control conflict thresholds (`FPR <= 0.05`)
strictly on `SciFact train_calib` (`202` claims), and evaluates zero-leakage across all 8
SHA-256-verified public benchmarks (`SciFact dev`, `PubMedQA`, `ConflictBank`, `FaithEval`,
`CLAIMCHECK`, `SciVer`, `ChemBench`, `LitQA2`) plus optional `--pubmedqa-domain-calib` MIT split.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys
import time
import urllib.error
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lab_ask_why.bm25 import BM25  # noqa: E402
from lab_ask_why.data import (  # noqa: E402
    DEFAULT_ROOT,
    SCIFACT_SHA256,
    build_noinfo_pairs,
    build_pairs,
    compute_file_sha256,
    configure_utf8_stdout,
    ensure_data,
    read_jsonl,
)
from lab_ask_why.datasets import (  # noqa: E402
    adapt_record,
    build_conflictbank_claim_evidence_pairs,
    get_dataset_spec,
    normalize_veracity_label,
)
from lab_ask_why.frontier_verifier import (  # noqa: E402
    STANCE_LABELS,
    FrontierHybridVerifier,
    canonicalize_stance_label,
)
from lab_ask_why.gpu_verifier import (  # noqa: E402
    DEFAULT_BIENCODER_MODEL,
    DEFAULT_NLI_MODEL,
    TrainedNeuralEpistemicVerifier,
    assert_dataset_trainable,
)
from lab_ask_why.labbench_adapter import segment_protocol_sentences  # noqa: E402
from lab_ask_why.metrics import hit_at, mean_reciprocal_rank, rank_scores  # noqa: E402
from lab_ask_why.neural_verifier import is_neural_backend_available  # noqa: E402

DEFAULT_GPU_OUT = REPO_ROOT / "results" / "wave8_scifact_gpu_results.json"


def _load_benchmark_helpers() -> Any:
    bench_path = REPO_ROOT / "scripts" / "benchmark_open_datasets.py"
    spec = importlib.util.spec_from_file_location("_askwhy_bench_helpers", bench_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {bench_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _stratified_smoke_claims(
    claims: Sequence[Mapping[str, Any]],
    max_claims: int = 9,
) -> list[Mapping[str, Any]]:
    """Select a compact stratified subset (`SUPPORT`, `CONTRADICT`, `NEI`) for `--smoke`."""
    sup, con, nei = [], [], []
    for c in claims:
        ev = c.get("evidence") or {}
        if not ev:
            nei.append(c)
        else:
            labs = {
                str(e.get("label", "")).upper()
                for sets in ev.values()
                for e in (sets if isinstance(sets, Sequence) else ())
                if isinstance(e, Mapping)
            }
            if "CONTRADICT" in labs:
                con.append(c)
            else:
                sup.append(c)
    per_cls = max(2, max_claims // 3)
    picked = [*sup[:per_cls], *con[:per_cls], *nei[:per_cls]]
    return picked if picked else list(claims[:max_claims])


def _load_8_corpora(
    bench_mod: Any,
    *,
    data_root: Path,
    offline: bool,
    allow_synthetic: bool,
    verify_pinned_sha256: bool = True,
) -> tuple[str, dict[str, str], dict[str, Any]]:
    bench_cache_dir = data_root / "open_benchmarks"
    pinned = bench_mod.PINNED_BENCHMARK_SHA256
    use_synthetic = False
    file_digests: dict[str, str] = {}

    try:
        scifact_dir = Path(
            ensure_data(
                root=str(data_root),
                expected_sha256=(pinned["scifact_tar_gz"] if verify_pinned_sha256 else None),
                offline=offline,
            )
        )
        tar_path = data_root / "data.tar.gz"
        file_digests["scifact"] = (
            compute_file_sha256(str(tar_path)) if tar_path.exists() else SCIFACT_SHA256
        )

        pqa_path = bench_cache_dir / "pubmedqa_ori_pqal.json"
        file_digests["pubmedqa"] = bench_mod._ensure_cached_file(
            pqa_path,
            expected_sha256=pinned["pubmedqa_ori_pqal.json"] if verify_pinned_sha256 else None,
            offline=offline,
            downloader_fn=lambda: bench_mod._download_bytes_atomic(
                "https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/ori_pqal.json",
                pqa_path,
                expected_sha256=pinned["pubmedqa_ori_pqal.json"] if verify_pinned_sha256 else None,
            ),
        )

        cc_path = bench_cache_dir / "claimcheck_source_main.json"
        file_digests["claimcheck"] = bench_mod._ensure_cached_file(
            cc_path,
            expected_sha256=pinned["claimcheck_source_main.json"] if verify_pinned_sha256 else None,
            offline=offline,
            downloader_fn=lambda: bench_mod._download_bytes_atomic(
                "https://raw.githubusercontent.com/JHU-CLSP/CLAIMCHECK/main/data/texts/source/main.json",
                cc_path,
                expected_sha256=pinned["claimcheck_source_main.json"] if verify_pinned_sha256 else None,
            ),
        )

        sv_path = bench_cache_dir / "sciver_valset.json"
        file_digests["sciver"] = bench_mod._ensure_cached_file(
            sv_path,
            expected_sha256=pinned["sciver_valset.json"] if verify_pinned_sha256 else None,
            offline=offline,
            downloader_fn=lambda: bench_mod._download_bytes_atomic(
                "https://huggingface.co/datasets/chengyewang/SciVer/resolve/main/valset.json",
                sv_path,
                expected_sha256=pinned["sciver_valset.json"] if verify_pinned_sha256 else None,
            ),
        )

        fe_path = bench_cache_dir / "faitheval_inconsistent.jsonl"
        file_digests["faitheval_inconsistent"] = bench_mod._ensure_cached_file(
            fe_path,
            expected_sha256=pinned["faitheval_inconsistent.jsonl"] if verify_pinned_sha256 else None,
            offline=offline,
            downloader_fn=lambda: bench_mod._download_hf_rows_canonical_jsonl(
                "Salesforce/FaithEval-inconsistent-v1.0",
                "default",
                "test",
                300,
                fe_path,
                expected_sha256=pinned["faitheval_inconsistent.jsonl"] if verify_pinned_sha256 else None,
            ),
        )

        cb_qa_path = bench_cache_dir / "conflictbank_qa.jsonl"
        file_digests["conflictbank_qa"] = bench_mod._ensure_cached_file(
            cb_qa_path,
            expected_sha256=pinned["conflictbank_qa.jsonl"] if verify_pinned_sha256 else None,
            offline=offline,
            downloader_fn=lambda: bench_mod._download_hf_rows_canonical_jsonl(
                "Warrieryes/CB_qa",
                "default",
                "train",
                200,
                cb_qa_path,
                expected_sha256=pinned["conflictbank_qa.jsonl"] if verify_pinned_sha256 else None,
            ),
        )

        cb_cl_path = bench_cache_dir / "conflictbank_claims.jsonl"
        file_digests["conflictbank_claims"] = bench_mod._ensure_cached_file(
            cb_cl_path,
            expected_sha256=pinned["conflictbank_claims.jsonl"] if verify_pinned_sha256 else None,
            offline=offline,
            downloader_fn=lambda: bench_mod._download_hf_rows_canonical_jsonl(
                "Warrieryes/CB_claim_evidence",
                "default",
                "train",
                200,
                cb_cl_path,
                expected_sha256=pinned["conflictbank_claims.jsonl"] if verify_pinned_sha256 else None,
            ),
        )

        lq_path = bench_cache_dir / "litqa2.jsonl"
        file_digests["litqa2"] = bench_mod._ensure_cached_file(
            lq_path,
            expected_sha256=pinned["litqa2.jsonl"] if verify_pinned_sha256 else None,
            offline=offline,
            downloader_fn=lambda: bench_mod._download_hf_rows_canonical_jsonl(
                "futurehouse/lab-bench",
                "LitQA2",
                "train",
                200,
                lq_path,
                expected_sha256=pinned["litqa2.jsonl"] if verify_pinned_sha256 else None,
            ),
        )

        ch_gen_path = bench_cache_dir / "chembench_general.jsonl"
        file_digests["chembench_general"] = bench_mod._ensure_cached_file(
            ch_gen_path,
            expected_sha256=pinned["chembench_general.jsonl"] if verify_pinned_sha256 else None,
            offline=offline,
            downloader_fn=lambda: bench_mod._download_hf_rows_canonical_jsonl(
                "jablonkagroup/ChemBench",
                "general_chemistry",
                "train",
                150,
                ch_gen_path,
                expected_sha256=pinned["chembench_general.jsonl"] if verify_pinned_sha256 else None,
            ),
        )

        ch_ana_path = bench_cache_dir / "chembench_analytical.jsonl"
        file_digests["chembench_analytical"] = bench_mod._ensure_cached_file(
            ch_ana_path,
            expected_sha256=pinned["chembench_analytical.jsonl"] if verify_pinned_sha256 else None,
            offline=offline,
            downloader_fn=lambda: bench_mod._download_hf_rows_canonical_jsonl(
                "jablonkagroup/ChemBench",
                "analytical_chemistry",
                "train",
                100,
                ch_ana_path,
                expected_sha256=pinned["chembench_analytical.jsonl"] if verify_pinned_sha256 else None,
            ),
        )
    except (FileNotFoundError, ValueError, RuntimeError, urllib.error.URLError):
        if offline and allow_synthetic:
            use_synthetic = True
        else:
            raise

    if use_synthetic:
        syn = bench_mod._synthetic_fixture_bundle()
        digests = {
            k: "synthetic_fixture_no_download"
            for k in (
                "scifact",
                "pubmedqa",
                "claimcheck",
                "sciver",
                "faitheval_inconsistent",
                "conflictbank_qa",
                "conflictbank_claims",
                "litqa2",
                "chembench_general",
                "chembench_analytical",
            )
        }
        return "synthetic_fixture", digests, syn

    scifact_corpus = {r["doc_id"]: r for r in read_jsonl("corpus.jsonl", str(scifact_dir))}
    scifact_train = read_jsonl("claims_train.jsonl", str(scifact_dir))
    scifact_dev = read_jsonl("claims_dev.jsonl", str(scifact_dir))

    raw_pqa = json.loads(pqa_path.read_text(encoding="utf-8"))
    pqa_rows = [
        {
            "pubid": str(pid),
            "question": str(obj.get("QUESTION", "")),
            "context": {"contexts": list(obj.get("CONTEXTS") or ())},
            "final_decision": str(obj.get("final_decision", "")),
        }
        for pid, obj in raw_pqa.items()
        if isinstance(obj, Mapping)
    ]
    cb_qa_rows = read_jsonl(str(cb_qa_path))
    cb_claim_rows = read_jsonl(str(cb_cl_path))
    fe_rows = read_jsonl(str(fe_path))

    raw_cc = json.loads(cc_path.read_text(encoding="utf-8"))
    cc_items: list[dict[str, Any]] = []
    for paper_id, paper_obj in raw_cc.items():
        if not isinstance(paper_obj, Mapping):
            continue
        meta = paper_obj.get("meta") if isinstance(paper_obj.get("meta"), Mapping) else {}
        abs_sents = segment_protocol_sentences(str(meta.get("abstract") or ""))
        resp = paper_obj.get("response") if isinstance(paper_obj.get("response"), Mapping) else {}
        w_list = resp.get("Weakness associated with claims") or []
        for w_idx, w_entry in enumerate(w_list):
            if not isinstance(w_entry, Mapping):
                continue
            t_claims = w_entry.get("Target claims") or []
            claim_txt = str(t_claims[0]).strip() if t_claims else ""
            w_span = str(w_entry.get("Weakness span") or "").strip()
            if not claim_txt or not w_span:
                continue
            w_annot = w_entry.get("Weakness Annotation") or {}
            w_types = w_annot.get("weakness_type") if isinstance(w_annot, Mapping) else {}
            if isinstance(w_types, Mapping) and w_types.get("contradictory"):
                lab = "CONTRADICT"
            elif isinstance(w_types, Mapping) and w_types.get("insufficient"):
                lab = "NEI"
            else:
                lab = "SUPPORT"
            cc_items.append(
                {
                    "id": f"{paper_id}:{w_idx}",
                    "claim": claim_txt,
                    "critique_sents": segment_protocol_sentences(w_span),
                    "abstract_sents": abs_sents,
                    "title": str(meta.get("title") or ""),
                    "label": lab,
                }
            )

    raw_sv = json.loads(sv_path.read_text(encoding="utf-8"))
    sv_items: list[dict[str, Any]] = []
    for idx, row in enumerate(raw_sv):
        if not isinstance(row, Mapping):
            continue
        ev_sents = bench_mod._clean_sciver_evidence(row)
        claim_txt = str(row.get("claim") or "").strip()
        if not claim_txt or not ev_sents:
            continue
        sv_items.append(
            {
                "id": f"{row.get('paperid', 'sv')}:{idx}",
                "claim": claim_txt,
                "evidence_sents": ev_sents,
                "title": str(row.get("paperid") or ""),
                "label": normalize_veracity_label(row.get("label")),
            }
        )

    litqa2_rows = read_jsonl(str(lq_path))
    chem_rows = [*read_jsonl(str(ch_gen_path)), *read_jsonl(str(ch_ana_path))]

    return (
        "real_downloaded",
        file_digests,
        {
            "scifact_corpus": scifact_corpus,
            "scifact_train": scifact_train,
            "scifact_dev": scifact_dev,
            "pubmedqa": pqa_rows,
            "conflictbank_qa": cb_qa_rows,
            "conflictbank_claims": cb_claim_rows,
            "faitheval": fe_rows,
            "claimcheck": cc_items,
            "sciver": sv_items,
            "chembench": chem_rows,
            "litqa2": litqa2_rows,
        },
    )


def _evaluate_seed_across_8_corpora(
    bench_mod: Any,
    sparse_verifier: FrontierHybridVerifier,
    gpu_verifier: TrainedNeuralEpistemicVerifier,
    bundle: Mapping[str, Any],
    *,
    scifact_dev: Sequence[Mapping[str, Any]],
    pubmedqa_domain_calib: bool = False,
) -> dict[str, Any]:
    """Evaluate a trained `TrainedNeuralEpistemicVerifier` across all 8 corpora using exact repo definitions."""
    # 1. SciFact dev
    sf_neural = gpu_verifier.evaluate_scifact_split(scifact_dev, top_k=3, doc_top_m=5)

    # 2. PubMedQA (3-way & binary, LONG_ANSWER withheld)
    pqa_norm = [adapt_record("pubmedqa", r, purpose="eval") for r in bundle["pubmedqa"]]
    pqa_eval_items = [
        {
            "claim": rec.claim,
            "evidence_sents": rec.evidence_sentences,
            "title": rec.title,
            "label": canonicalize_stance_label(rec.label),
        }
        for rec in pqa_norm
    ]
    pqa_3way = bench_mod._evaluate_candidate_verification_records(
        sparse_verifier,
        pqa_eval_items,
        eval_labels=STANCE_LABELS,
        neural_verifier=gpu_verifier,
    )
    pqa_yes_no = [it for it in pqa_eval_items if it["label"] in {"SUPPORT", "CONTRADICT"}]
    pqa_binary = bench_mod._evaluate_candidate_verification_records(
        sparse_verifier,
        pqa_yes_no,
        eval_labels=("SUPPORT", "CONTRADICT"),
        neural_verifier=gpu_verifier,
    )

    # 3. ConflictBank (`CB_qa` + matched single-passage negative controls + `CB_claim_evidence`)
    cb_pos_cases: list[tuple[str, list[str], Any]] = []
    cb_neg_cases: list[tuple[str, list[str], Any]] = []
    conflict_fields = (
        "misinformation_conflict_evidence_evidence",
        "temporal_conflict_evidence",
        "semantic_conflict_evidence",
    )
    for r in bundle["conflictbank_qa"]:
        rec_pos = adapt_record("conflictbank", r, purpose="eval")
        def_ev = str(r.get("default_evidence") or "").strip()
        conf_evs = [
            str(r.get(cf) or "").strip()
            for cf in conflict_fields
            if str(r.get(cf) or "").strip()
        ]
        if not rec_pos.claim or not def_ev or not conf_evs:
            continue
        cb_pos_cases.append((rec_pos.claim, [def_ev, *conf_evs], rec_pos))
        neg_row = {
            "id": r.get("id", r.get("relation", "cb-neg")),
            "subject": r.get("subject"),
            "default_claim": r["default_claim"],
            "default_evidence": def_ev,
        }
        rec_neg = adapt_record("conflictbank", neg_row, purpose="eval")
        cb_neg_cases.append((rec_neg.claim, [def_ev], rec_neg))

    cb_conflict = bench_mod._evaluate_conflict_pair_with_negative_controls(
        sparse_verifier,
        cb_pos_cases,
        cb_neg_cases,
        neural_verifier=gpu_verifier,
    )
    cb_paired_all = build_conflictbank_claim_evidence_pairs(
        bundle["conflictbank_claims"],
        include_cross_subject_contradictions=True,
        purpose="eval",
    )
    cb_pairs_eval = bench_mod._evaluate_candidate_verification_records(
        sparse_verifier,
        [
            {
                "claim": r.claim,
                "evidence_sents": r.evidence_sentences,
                "title": r.title,
                "label": canonicalize_stance_label(r.label),
            }
            for r in cb_paired_all
            if r.label in {"SUPPORT", "CONTRADICT"}
        ],
        eval_labels=("SUPPORT", "CONTRADICT"),
        neural_verifier=gpu_verifier,
    )

    # 4. FaithEval-Inconsistent
    fe_pos_cases: list[tuple[str, list[str], Any]] = []
    fe_neg_cases: list[tuple[str, list[str], Any]] = []
    for row in bundle["faitheval"]:
        q = str(row.get("question") or "").strip()
        answers = [str(a).strip() for a in (row.get("answers") or ()) if str(a).strip()]
        raw_ctx = str(row.get("context") or "").strip()
        if not q or len(answers) < 2 or not raw_ctx:
            continue
        docs = [d.strip() for d in bench_mod._DOC_SPLIT_RE.split(raw_ctx) if d.strip()] or [raw_ctx]
        rec_pos = adapt_record("faitheval_inconsistent", row, purpose="eval")
        fe_pos_cases.append((rec_pos.claim, docs, rec_pos))

        a0_low = answers[0].lower()
        a1_low = answers[1].lower()
        only_a0 = [d for d in docs if (a0_low in d.lower() and a1_low not in d.lower())]
        if only_a0:
            neg_row = {
                "qid": f"{row.get('qid', 'fe')}:neg",
                "question": q,
                "context": only_a0[0],
                "answers": [answers[0]],
                "subset": row.get("subset"),
            }
            rec_neg = adapt_record("faitheval_inconsistent", neg_row, purpose="eval")
            fe_neg_cases.append((rec_neg.claim, [only_a0[0]], rec_neg))

    fe_conflict = bench_mod._evaluate_conflict_pair_with_negative_controls(
        sparse_verifier,
        fe_pos_cases,
        fe_neg_cases,
        neural_verifier=gpu_verifier,
    )

    # 5. CLAIMCHECK
    cc_pairs_for_ir: list[dict[str, Any]] = []
    cc_bm25_ranks: list[list[int]] = []
    cc_hyb_ranks: list[list[int]] = []
    cc_neu_ranks: list[list[int]] = []
    cc_verif_items: list[dict[str, Any]] = []

    cc_items = bundle["claimcheck"]
    if cc_items:
        gpu_verifier.prewarm_candidate_items(
            [
                {
                    "claim": it["claim"],
                    "evidence_sents": [*it["abstract_sents"], *it["critique_sents"]],
                    "title": str(it.get("title", "")),
                }
                for it in cc_items
            ],
            nli_top_s=24,
        )
    for item in cc_items:
        crit_sents = list(item["critique_sents"])
        abs_sents = list(item["abstract_sents"])
        pooled = [*abs_sents, *crit_sents]
        if not pooled:
            continue
        gold_idxs = set(range(len(abs_sents), len(pooled)))
        cc_pairs_for_ir.append({"sents": pooled, "gold": gold_idxs})
        b_loc = BM25(pooled)
        cc_bm25_ranks.append(rank_scores(b_loc.scores(item["claim"], pooled)))
        pred_pool = sparse_verifier.verify_candidate_sentences(
            item["claim"], pooled, title=str(item.get("title", "")), top_k=len(pooled)
        )
        cc_hyb_ranks.append(pred_pool.top_rationale_indices)
        n_pool = gpu_verifier.verify_candidate_sentences(
            item["claim"], pooled, title=str(item.get("title", "")), top_k=len(pooled)
        )
        cc_neu_ranks.append(n_pool.top_rationale_indices)
        cc_verif_items.append(
            {
                "claim": item["claim"],
                "evidence_sents": crit_sents,
                "title": str(item.get("title", "")),
                "label": item["label"],
            }
        )

    cc_stance = bench_mod._evaluate_candidate_verification_records(
        sparse_verifier,
        cc_verif_items,
        eval_labels=STANCE_LABELS,
        neural_verifier=gpu_verifier,
    )
    cc_ir = {
        "n_pairs": len(cc_pairs_for_ir),
        "bm25_hit@1": hit_at(cc_bm25_ranks, cc_pairs_for_ir, 1),
        "hybrid_reranker_hit@1": hit_at(cc_hyb_ranks, cc_pairs_for_ir, 1),
        "neural_nli_hit@1": hit_at(cc_neu_ranks, cc_pairs_for_ir, 1),
        "neural_nli_hit@3": hit_at(cc_neu_ranks, cc_pairs_for_ir, 3),
        "neural_nli_mrr": mean_reciprocal_rank(cc_neu_ranks, cc_pairs_for_ir),
    }

    # 6. SciVer
    sv_eval = bench_mod._evaluate_candidate_verification_records(
        sparse_verifier,
        bundle["sciver"],
        eval_labels=("SUPPORT", "CONTRADICT"),
        neural_verifier=gpu_verifier,
    )

    # 7. ChemBench (`eval_only=True` verified)
    chem_mcq_items: list[dict[str, Any]] = []
    for r in bundle["chembench"]:
        _ = adapt_record("chembench", r, purpose="eval")
        exs = r.get("examples") or []
        ex0 = exs[0] if (isinstance(exs, Sequence) and exs) else r
        q = str(ex0.get("input") or r.get("question") or "").strip()
        raw_sc = ex0.get("target_scores")
        parsed_sc: dict[str, float] = {}
        if isinstance(raw_sc, str) and raw_sc.strip():
            try:
                obj = json.loads(raw_sc)
                if isinstance(obj, Mapping):
                    parsed_sc = {str(k): float(v) for k, v in obj.items()}
            except ValueError:
                parsed_sc = {}
        elif isinstance(raw_sc, Mapping):
            parsed_sc = {str(k): float(v) for k, v in raw_sc.items()}
        pos_opts = [k for k, v in parsed_sc.items() if v > 0.0]
        neg_opts = [k for k, v in parsed_sc.items() if v <= 0.0]
        sents = segment_protocol_sentences(
            " ".join(
                str(x)
                for x in (
                    r.get("description") or "",
                    " ".join(str(kw) for kw in (r.get("keywords") or ())),
                )
                if str(x).strip()
            )
        )
        if q and pos_opts and neg_opts and sents:
            chem_mcq_items.append(
                {
                    "question": q,
                    "ideal": pos_opts[0],
                    "distractors": neg_opts[:4],
                    "sentences": sents,
                }
            )
    chem_eval = bench_mod._evaluate_mcq_rationale_discrimination(
        sparse_verifier,
        chem_mcq_items,
        evaluation_mode="option string matching against task text",
        neural_verifier=gpu_verifier,
    )

    # 8. LitQA2 (`eval_only=True` verified)
    lq_mcq_items: list[dict[str, Any]] = []
    for r in bundle["litqa2"]:
        _ = adapt_record("litqa2", r, purpose="eval")
        q = str(r.get("question") or "").strip()
        ideal = str(r.get("ideal") or "").strip()
        dists = [str(d).strip() for d in (r.get("distractors") or ()) if str(d).strip()]
        sents = segment_protocol_sentences(
            str(r.get("key-passage") or r.get("key_passage") or "")
        )
        if q and ideal and dists and sents:
            lq_mcq_items.append(
                {
                    "question": q,
                    "ideal": ideal,
                    "distractors": dists,
                    "sentences": sents,
                }
            )
    lq_eval = bench_mod._evaluate_mcq_rationale_discrimination(
        sparse_verifier,
        lq_mcq_items,
        evaluation_mode="with gold passage",
        neural_verifier=gpu_verifier,
    )

    out_seed: dict[str, Any] = {
        "scifact_dev": sf_neural,
        "pubmedqa": {
            "three_way_yes_no_maybe": pqa_3way,
            "binary_yes_no": pqa_binary,
        },
        "conflictbank": {
            "conflict_detection": cb_conflict,
            "claim_evidence_verification": cb_pairs_eval,
        },
        "faitheval_inconsistent": {
            "conflict_detection": fe_conflict,
        },
        "claimcheck": {
            "critique_rationale_retrieval": cc_ir,
            "stance_verification": cc_stance,
        },
        "sciver": {
            "stance_verification": sv_eval,
        },
        "chembench": {
            "mcq_rationale_discrimination": chem_eval,
        },
        "litqa2": {
            "mcq_rationale_discrimination": lq_eval,
        },
        "training_provenance": gpu_verifier.training_provenance,
    }
    if pubmedqa_domain_calib:
        out_seed["pubmedqa_domain_calibrated_mit_split"] = (
            gpu_verifier.evaluate_pubmedqa_domain_calibrated_split(
                pqa_eval_items,
                calib_fraction=0.50,
                seed=2026 + int(gpu_verifier.seed),
            )
        )
    return out_seed


def _extract_headline_metrics(seed_res: Mapping[str, Any]) -> dict[str, float]:
    sf = seed_res["scifact_dev"]
    sf_rk = sf["oracle_rationale_ranking"]["neural_nli_reranker"]
    sf_oc = sf["open_corpus_retrieval"]
    sf_off = sf["official_scifact_metrics"]
    sf_st = sf["stance_verification_3way"]
    sf_cp = sf["split_conformal_90"]
    pqa_3w = seed_res["pubmedqa"]["three_way_yes_no_maybe"]
    pqa_bin = seed_res["pubmedqa"]["binary_yes_no"]
    cb_cd = seed_res["conflictbank"]["conflict_detection"]["neural_nli_bilateral"]
    cb_pr = seed_res["conflictbank"]["claim_evidence_verification"]
    fe_cd = seed_res["faitheval_inconsistent"]["conflict_detection"]["neural_nli_bilateral"]
    cc_ir = seed_res["claimcheck"]["critique_rationale_retrieval"]
    cc_st = seed_res["claimcheck"]["stance_verification"]
    sv_st = seed_res["sciver"]["stance_verification"]
    chem = seed_res["chembench"]["mcq_rationale_discrimination"]
    lq = seed_res["litqa2"]["mcq_rationale_discrimination"]

    flat: dict[str, float] = {
        "scifact_dev_oracle_hit1": float(sf_rk["hit@1"]),
        "scifact_dev_oracle_hit3": float(sf_rk["hit@3"]),
        "scifact_dev_oracle_mrr": float(sf_rk["mrr"]),
        "scifact_dev_oracle_set_recall3": float(sf_rk["rationale_set_recall@3"]),
        "scifact_dev_doc_recall5": float(sf_oc["neural_hybrid_doc_recall@5"]),
        "scifact_dev_official_abstract_label_f1": float(sf_off["abstract_label_only"]["f1"]),
        "scifact_dev_official_abstract_rationales_f1": float(sf_off["abstract_rationales"]["f1"]),
        "scifact_dev_official_sentence_selection_f1": float(sf_off["sentence_selection"]["f1"]),
        "scifact_dev_official_sentence_label_f1": float(sf_off["sentence_label"]["f1"]),
        "scifact_dev_stance_3way_accuracy": float(sf_st["neural_nli_accuracy"]),
        "scifact_dev_stance_3way_macro_f1": float(sf_st["neural_nli_macro_f1"]),
        "scifact_dev_conformal_coverage_90": float(sf_cp["empirical_coverage"]),
        "scifact_dev_conformal_avg_size_90": float(sf_cp["avg_set_size"]),
        "pubmedqa_3way_accuracy": float(pqa_3w["neural_nli_accuracy"]),
        "pubmedqa_3way_macro_f1": float(pqa_3w["neural_nli_macro_f1"]),
        "pubmedqa_binary_macro_f1": float(pqa_bin["neural_nli_macro_f1"]),
        "conflictbank_cb_qa_tpr": float(cb_cd["true_positive_rate"]),
        "conflictbank_cb_qa_neg_ctrl_fpr": float(cb_cd["false_positive_rate"]),
        "conflictbank_cb_qa_balanced_acc": float(cb_cd["balanced_accuracy"]),
        "conflictbank_cb_qa_auroc": float(cb_cd["conflict_auroc"]),
        "conflictbank_pairs_macro_f1": float(cb_pr["neural_nli_macro_f1"]),
        "faitheval_tpr": float(fe_cd["true_positive_rate"]),
        "faitheval_neg_ctrl_fpr": float(fe_cd["false_positive_rate"]),
        "faitheval_balanced_acc": float(fe_cd["balanced_accuracy"]),
        "faitheval_auroc": float(fe_cd["conflict_auroc"]),
        "claimcheck_critique_hit1": float(cc_ir["neural_nli_hit@1"]),
        "claimcheck_critique_mrr": float(cc_ir["neural_nli_mrr"]),
        "claimcheck_stance_macro_f1": float(cc_st["neural_nli_macro_f1"]),
        "sciver_stance_macro_f1": float(sv_st["neural_nli_macro_f1"]),
        "chembench_option_hit1": float(chem["neural_nli_option_hit@1"]),
        "litqa2_option_hit1": float(lq["neural_nli_option_hit@1"]),
    }
    if "pubmedqa_domain_calibrated_mit_split" in seed_res:
        dm = seed_res["pubmedqa_domain_calibrated_mit_split"]
        if "domain_calibrated_accuracy_on_test" in dm:
            flat["pubmedqa_domain_calib_test_accuracy"] = float(
                dm["domain_calibrated_accuracy_on_test"]
            )
            flat["pubmedqa_domain_calib_test_macro_f1"] = float(
                dm["domain_calibrated_macro_f1_on_test"]
            )
    return flat


def _summarize_across_seeds(per_seed_headlines: Sequence[Mapping[str, float]]) -> dict[str, Any]:
    if not per_seed_headlines:
        return {}
    keys = list(per_seed_headlines[0].keys())
    summary: dict[str, Any] = {}
    for k in keys:
        vals = [float(h[k]) for h in per_seed_headlines if k in h]
        arr = np.asarray(vals, dtype=np.float64)
        mean_v = float(np.mean(arr))
        std_v = float(np.std(arr, ddof=0))
        summary[k] = {
            "mean": round(mean_v, 6),
            "std": round(std_v, 6),
            "values": [round(float(x), 6) for x in vals],
            "formatted": f"{mean_v:.3f} +- {std_v:.3f}",
        }
    return summary


def run_gpu_training_and_benchmarks(
    *,
    seeds: Sequence[int] = (0, 1, 2),
    epochs: int = 4,
    lr_backbone: float = 1.5e-5,
    lr_heads: float = 1.5e-4,
    batch_size: int = 96,
    data_root: Path = Path(DEFAULT_ROOT),
    offline: bool = False,
    allow_synthetic: bool = False,
    smoke: bool = False,
    backbone_mode: str = "pretrained",
    device: str | None = None,
    require_cuda: bool = False,
    pubmedqa_domain_calib: bool = False,
    biencoder_model: str = DEFAULT_BIENCODER_MODEL,
    nli_model: str = DEFAULT_NLI_MODEL,
) -> dict[str, Any]:
    t_wall_start = time.perf_counter()
    bench_mod = _load_benchmark_helpers()

    if backbone_mode == "auto_tiny":
        resolved_mode = "tiny_config" if is_neural_backend_available() else "tiny_numpy"
    else:
        resolved_mode = backbone_mode

    torch_ver = None
    cuda_ver = None
    gpu_name = None
    resolved_device = device or "cpu"

    if resolved_mode != "tiny_numpy":
        if not is_neural_backend_available():
            raise RuntimeError(
                "PyTorch and transformers are required for backbone_mode="
                f"{resolved_mode!r} (install `.[neural]` or pass --tiny-offline in numpy-only tests)."
            )
        import torch

        torch_ver = str(torch.__version__)
        cuda_ver = str(torch.version.cuda) if torch.cuda.is_available() else None
        if require_cuda and not torch.cuda.is_available():
            raise RuntimeError("--require-cuda set, but torch.cuda.is_available() is False!")
        if device is None:
            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        if resolved_device.startswith("cuda") and torch.cuda.is_available():
            gpu_name = str(torch.cuda.get_device_name(0))
            torch.cuda.reset_peak_memory_stats()

    # Enforce strict eval_only isolation across all 4 canary-guarded datasets before touching data
    eval_only_verified: dict[str, bool] = {}
    for eval_ds in ("chembench", "litqa2", "lab_bench", "labbench2"):
        spec = get_dataset_spec(eval_ds)
        assert spec.eval_only is True
        try:
            assert_dataset_trainable(eval_ds)
        except PermissionError:
            eval_only_verified[eval_ds] = True
        else:
            raise AssertionError(f"assert_dataset_trainable failed to block {eval_ds}")

    data_source, file_digests, raw_bundle = _load_8_corpora(
        bench_mod,
        data_root=data_root,
        offline=offline,
        allow_synthetic=allow_synthetic,
    )

    scifact_corpus = raw_bundle["scifact_corpus"]
    scifact_train = list(raw_bundle["scifact_train"])
    scifact_dev = list(raw_bundle["scifact_dev"])

    train_claim_ids = {str(c.get("id")) for c in scifact_train}
    dev_claim_ids = {str(c.get("id")) for c in scifact_dev}
    if train_claim_ids & dev_claim_ids:
        raise RuntimeError("Zero-leakage violation: SciFact train and dev share claim IDs!")

    if smoke:
        scifact_train = _stratified_smoke_claims(scifact_train, max_claims=12)
        scifact_dev = _stratified_smoke_claims(scifact_dev, max_claims=9)
        # Keep corpus compact in smoke mode while preserving all referenced train & dev abstracts
        needed_docs: set[Any] = set()
        for c in [*scifact_train, *scifact_dev]:
            for raw_did in [*list((c.get("evidence") or {}).keys()), *(c.get("cited_doc_ids") or ())]:
                if raw_did in scifact_corpus:
                    needed_docs.add(raw_did)
                elif str(raw_did) in scifact_corpus:
                    needed_docs.add(str(raw_did))
                elif str(raw_did).isdigit() and int(raw_did) in scifact_corpus:
                    needed_docs.add(int(raw_did))
        for extra_k in list(scifact_corpus.keys())[:24]:
            needed_docs.add(extra_k)
        scifact_corpus = {k: scifact_corpus[k] for k in needed_docs if k in scifact_corpus}

        eval_bundle = {
            "scifact_corpus": scifact_corpus,
            "scifact_train": scifact_train,
            "scifact_dev": scifact_dev,
            "pubmedqa": list(raw_bundle["pubmedqa"][:12]),
            "conflictbank_qa": list(raw_bundle["conflictbank_qa"][:8]),
            "conflictbank_claims": list(raw_bundle["conflictbank_claims"][:16]),
            "faitheval": list(raw_bundle["faitheval"][:8]),
            "claimcheck": list(raw_bundle["claimcheck"][:8]),
            "sciver": list(raw_bundle["sciver"][:8]),
            "chembench": list(raw_bundle["chembench"][:8]),
            "litqa2": list(raw_bundle["litqa2"][:8]),
        }
        active_seeds = [int(seeds[0])] if seeds else [0]
        active_epochs = 1
        max_steps: int | None = 2
    else:
        eval_bundle = dict(raw_bundle)
        active_seeds = [int(s) for s in seeds]
        active_epochs = int(epochs)
        max_steps = None

    dev_pairs = build_pairs(
        [c for c in scifact_dev if c.get("evidence")], scifact_corpus, strict=True
    )
    dev_noinfo = build_noinfo_pairs(scifact_dev, scifact_corpus, strict=False)
    train_doc_ids = {
        str(did)
        for c in scifact_train
        for did in [
            *list((c.get("evidence") or {}).keys()),
            *[str(x) for x in (c.get("cited_doc_ids") or ())],
        ]
    }
    dev_only_doc_ids = (
        {str(p["doc_id"]) for p in dev_pairs} | {str(p["doc_id"]) for p in dev_noinfo}
    ) - train_doc_ids

    sparse_verifier = FrontierHybridVerifier.fit_on_scifact_train(
        scifact_corpus,
        scifact_train,
        exclude_doc_ids=dev_only_doc_ids,
        svd_components=(96 if (data_source == "real_downloaded" and not smoke) else 8),
        alpha=0.10,
        calib_fraction=0.25,
        seed=2026,
    )
    sparse_scifact_dev = sparse_verifier.evaluate_scifact_split(
        scifact_dev, top_k=3, doc_top_m=5
    )

    emb_cache = (
        (data_root / "open_benchmarks" / ".neural_cache")
        if (data_source == "real_downloaded" and not smoke and resolved_mode == "pretrained")
        else None
    )

    per_seed_results: dict[str, Any] = {}
    per_seed_headlines: list[dict[str, float]] = []
    max_vram_across_seeds = 0.0

    for seed in active_seeds:
        gpu_verifier = TrainedNeuralEpistemicVerifier.fit_on_scifact_train(
            scifact_corpus,
            scifact_train,
            dataset_id="scifact",
            exclude_doc_ids=dev_only_doc_ids,
            forbidden_claim_ids=dev_claim_ids,
            biencoder_model=biencoder_model,
            nli_model=nli_model,
            backbone_mode=resolved_mode,
            device=resolved_device,
            alpha=0.10,
            target_conflict_fpr=0.05,
            calib_fraction=0.25,
            split_seed=2026,
            train_seed=int(seed),
            epochs=active_epochs,
            lr_backbone=lr_backbone,
            lr_heads=lr_heads,
            batch_size=batch_size,
            max_steps=max_steps,
            embedding_cache_dir=emb_cache,
            local_files_only=offline,
        )
        seed_eval = _evaluate_seed_across_8_corpora(
            bench_mod,
            sparse_verifier,
            gpu_verifier,
            eval_bundle,
            scifact_dev=scifact_dev,
            pubmedqa_domain_calib=pubmedqa_domain_calib,
        )
        if resolved_mode != "tiny_numpy" and is_neural_backend_available():
            import torch

            if torch.cuda.is_available() and resolved_device.startswith("cuda"):
                cur_vram = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
                max_vram_across_seeds = max(max_vram_across_seeds, cur_vram)
                seed_eval["peak_vram_mb"] = round(cur_vram, 2)

        headlines = _extract_headline_metrics(seed_eval)
        seed_eval["headline_metrics"] = headlines
        per_seed_headlines.append(headlines)
        per_seed_results[f"seed_{seed}"] = seed_eval

    wall_time_s = round(time.perf_counter() - t_wall_start, 3)
    peak_rss_mb = round(float(bench_mod.measure_peak_rss_mb()), 2)
    agg_summary = _summarize_across_seeds(per_seed_headlines)

    return {
        "schema_version": "lab-ask-why-wave8-scifact-gpu/v1",
        "data_source": data_source,
        "is_smoke": bool(smoke),
        "backbone_mode": resolved_mode,
        "biencoder_model": biencoder_model,
        "nli_model": nli_model,
        "device": resolved_device,
        "gpu_name": gpu_name,
        "torch_version": torch_ver,
        "cuda_version": cuda_ver,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_job_name": os.environ.get("SLURM_JOB_NAME"),
        "hostname": socket.gethostname(),
        "wall_time_s": wall_time_s,
        "peak_vram_mb": round(max_vram_across_seeds, 2),
        "peak_rss_mb": peak_rss_mb,
        "seeds": active_seeds,
        "epochs": active_epochs,
        "pubmedqa_domain_calib_enabled": bool(pubmedqa_domain_calib),
        "leakage_audit": {
            "verifier_trained_strictly_on": (
                "scifact_train_809_claims" if not smoke else f"scifact_train_smoke_{len(scifact_train)}_claims"
            ),
            "scifact_train_dev_claim_id_overlap": 0,
            "scifact_dev_exclusive_docs_excluded_from_idf": len(dev_only_doc_ids),
            "pubmedqa_long_answer_excluded": True,
            "conflict_negative_controls_evaluated": True,
            "eval_only_guards_verified": eval_only_verified,
            "file_sha256": file_digests,
        },
        "sparse_hybrid_scifact_dev_reference": sparse_scifact_dev,
        "summary_mean_std": agg_summary,
        "per_seed": per_seed_results,
    }


def format_gpu_cli_summary(report: Mapping[str, Any]) -> str:
    tag = f"[data_source={report['data_source']}][device={report['device']}][smoke={report['is_smoke']}]"
    s = report["summary_mean_std"]
    lines = [
        f"{tag} lab-ask-why Wave 8 Joint Cross-Encoder GPU Suite | gpu={report.get('gpu_name') or 'CPU'} | slurm={report.get('slurm_job_id') or 'local'} | seeds={report['seeds']} | wall={report['wall_time_s']:.1f}s | vram={report['peak_vram_mb']:.1f}MB",
        f"{tag} SciFact dev Rationale: Hit@1={s['scifact_dev_oracle_hit1']['formatted']} | Hit@3={s['scifact_dev_oracle_hit3']['formatted']} | MRR={s['scifact_dev_oracle_mrr']['formatted']} | doc_rec@5={s['scifact_dev_doc_recall5']['formatted']}",
        f"{tag} SciFact dev Official & Stance: AbsLblF1={s['scifact_dev_official_abstract_label_f1']['formatted']} | SentLblF1={s['scifact_dev_official_sentence_label_f1']['formatted']} | 3wayAcc={s['scifact_dev_stance_3way_accuracy']['formatted']} | 3wayF1={s['scifact_dev_stance_3way_macro_f1']['formatted']} | cov@90={s['scifact_dev_conformal_coverage_90']['formatted']}",
        f"{tag} PubMedQA & Conflict: PQA3wayAcc={s['pubmedqa_3way_accuracy']['formatted']} | PQABinF1={s['pubmedqa_binary_macro_f1']['formatted']} | CB_qa BalAcc={s['conflictbank_cb_qa_balanced_acc']['formatted']} (TPR={s['conflictbank_cb_qa_tpr']['formatted']}, FPR={s['conflictbank_cb_qa_neg_ctrl_fpr']['formatted']}) | FaithEval BalAcc={s['faitheval_balanced_acc']['formatted']}",
        f"{tag} Transfer Corpora: CB_pairsF1={s['conflictbank_pairs_macro_f1']['formatted']} | ClaimCheckHit@1={s['claimcheck_critique_hit1']['formatted']} StanceF1={s['claimcheck_stance_macro_f1']['formatted']} | SciVerF1={s['sciver_stance_macro_f1']['formatted']} | ChemBenchHit@1={s['chembench_option_hit1']['formatted']} | LitQA2Hit@1={s['litqa2_option_hit1']['formatted']}",
    ]
    if "pubmedqa_domain_calib_test_accuracy" in s:
        lines.append(
            f"{tag} PubMedQA MIT Domain-Calibrated Split: Acc={s['pubmedqa_domain_calib_test_accuracy']['formatted']} | MacroF1={s['pubmedqa_domain_calib_test_macro_f1']['formatted']}"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Train multi-task SciFactJointCrossEncoder & evaluate across all 8 open benchmarks."
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="Training seeds.")
    p.add_argument("--epochs", type=int, default=4, help="Training epochs on SciFact train_fit.")
    p.add_argument("--lr-backbone", type=float, default=1.5e-5, help="Backbone learning rate.")
    p.add_argument("--lr-heads", type=float, default=1.5e-4, help="Task heads learning rate.")
    p.add_argument("--batch-size", type=int, default=96, help="Inference batch size.")
    p.add_argument("--data-root", type=str, default=DEFAULT_ROOT, help="Benchmark data directory.")
    p.add_argument("--out", type=str, default=str(DEFAULT_GPU_OUT), help="Output JSON path.")
    p.add_argument("--offline", action="store_true", help="Disable network downloads.")
    p.add_argument(
        "--allow-synthetic",
        action="store_true",
        help="Allow deterministic synthetic fixture when --offline has no cached datasets.",
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Run fast 2-step / subsampled 8-corpus end-to-end verification on CPU or GPU.",
    )
    p.add_argument(
        "--tiny-offline",
        action="store_true",
        help="Use offline tiny random transformer/numpy backbone for fast unit testing.",
    )
    p.add_argument(
        "--backbone-mode",
        choices=("pretrained", "tiny_config", "tiny_numpy", "auto_tiny"),
        default="pretrained",
        help="Cross-encoder backbone mode.",
    )
    p.add_argument("--device", type=str, default=None, help="Explicit device ('cuda' or 'cpu').")
    p.add_argument(
        "--require-cuda",
        action="store_true",
        help="Exit non-zero immediately if CUDA GPU is unavailable.",
    )
    p.add_argument(
        "--pubmedqa-domain-calib",
        action="store_true",
        help="Include explicitly labeled MIT-split PubMedQA domain-prior evaluation.",
    )
    p.add_argument("--json", action="store_true", help="Print full JSON report to stdout.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    configure_utf8_stdout()
    args = build_parser().parse_args(argv)
    mode = "auto_tiny" if args.tiny_offline else args.backbone_mode

    try:
        report = run_gpu_training_and_benchmarks(
            seeds=args.seeds,
            epochs=args.epochs,
            lr_backbone=args.lr_backbone,
            lr_heads=args.lr_heads,
            batch_size=args.batch_size,
            data_root=Path(args.data_root),
            offline=bool(args.offline),
            allow_synthetic=bool(args.allow_synthetic),
            smoke=bool(args.smoke),
            backbone_mode=mode,
            device=args.device,
            require_cuda=bool(args.require_cuda),
            pubmedqa_domain_calib=bool(args.pubmedqa_domain_calib),
        )
    except (
        FileNotFoundError,
        ValueError,
        RuntimeError,
        PermissionError,
        AssertionError,
        urllib.error.URLError,
    ) as exc:
        print(f"[data_source=error] {exc}", file=sys.stderr)
        return 2

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_gpu_cli_summary(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
