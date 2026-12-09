"""Multi-task GPU Joint Cross-Encoder Reranker, Abstract-Context Stance & Conflict Verifier.

Architecture (`Layer L6` Epistemic Brain — Wave 8 GPU Upgrade):
1. Stage 1 Hybrid Dense + Lexical Retrieval (`Reciprocal Rank Fusion`, RRF):
   - `BAAI/bge-small-en-v1.5` (`384`-dim CLS embeddings, GPU/CPU batched)
   - Biomedical Okapi `BM25` + `EntityNumericNegationIndex` with strict background-only IDF
     excluding `SciFact dev` and `SciFact train_calib`-exclusive abstracts.
2. Stage 2 Multi-Task `SciFactJointCrossEncoder` (`cross-encoder/nli-deberta-v3-small` backbone):
   - **Head A — Rationale Sentence Selection Head**: Scores `(contextual_sentence, claim)` via
     `[CLS]` hidden states + NLI representations, trained with Binary Cross-Entropy + Pairwise
     Margin Ranking Loss (`margin = 1.0`) over verbatim gold rationale sentences vs hard-negative
     non-rationale sentences mined from gold abstracts and top Stage-1 retrieved abstracts inside
     `SciFact train_fit` (`607` claims).
   - **Head B — Abstract-Context 3-Way Stance Head (`SUPPORT`, `CONTRADICT`, `NEI`)**: Scores
     `(selected_rationale_context, claim)` trained with real scientific `NEI` pairs mined strictly
     from `SciFact train_fit` (`NOINFO` claims + unannotated Stage-1 retrieved abstracts) plus
     syntactic polar-question views generated strictly from `SciFact train_fit` claims.
   - **Calibrated Bilateral Cross-Passage Conflict Score & Mondrian Split Conformal Sets**:
     Computes rationale-gated + mutual cross-passage contradiction probabilities calibrated
     strictly on `SciFact train_calib` (`202` claims) single-passage negative controls
     (`target_fpr <= 0.05`, without artificial upper clamping) alongside Mondrian `1 - alpha = 0.90`
     Split Conformal sets and Official Wadden et al. (2020) SciFact abstention thresholds.

Zero-Leakage & Canary Discipline:
- Asserts `spec.eval_only is False` and scans for benchmark canary markers (`ChemBench`,
  `LitQA2`, `LAB-Bench`, `LABBench2`) prior to any fit.
- Never trains or tunes parameters on `SciFact dev` (`300` claims) or `SciFact train_calib`
  (`202` claims, reserved strictly for conformal quantiles and decision thresholds).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import inspect
import math
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from lab_ask_why.bm25 import BM25, tokenize
from lab_ask_why.data import build_noinfo_pairs, build_pairs
from lab_ask_why.datasets import (
    contains_eval_canary,
    enforce_dataset_guard,
    get_dataset_spec,
)
from lab_ask_why.frontier_verifier import (
    STANCE_LABELS,
    ConformalStancePrediction,
    EntityNumericNegationIndex,
    SplitConformalStanceClassifier,
    _STANCE_TO_IDX,
    _directional_interaction,
    _fit_multinomial_logistic,
    canonicalize_stance_label,
    split_scifact_train_fit_and_calib,
)
from lab_ask_why.labbench_adapter import segment_protocol_sentences
from lab_ask_why.metrics import (
    compute_auroc,
    compute_official_scifact_metrics,
    hit_at,
    macro_f1_score,
    majority_class_stance_baseline,
    mean_reciprocal_rank,
    rank_scores,
    rationale_set_recall_at,
    sentence_recall_at,
    wilson_score_interval,
)
from lab_ask_why.neural_verifier import (
    DEFAULT_BIENCODER_MODEL,
    DEFAULT_NLI_MODEL,
    is_neural_backend_available,
)
from lab_ask_why.retrieval import _NEGATION_TOKENS, _reciprocal_rank_fusion

_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
_DOC_SPLIT_RE = re.compile(r"(?=\bDocument(?:\s+\d+)?\s*:)")
_SYNTHETIC_TITLE_PREFIX_RE = re.compile(
    r"^(?:PubMed|BioASQ|SciVer|CLAIMCHECK|FaithEval|ConflictBank|ChemBench|litqa|lab_bench|labbench)\b",
    re.IGNORECASE,
)

# Frozen bi-encoder runtime & embedding caches (safe to share across seeds because Stage-1 BGE is frozen).
_FROZEN_BIENCODER_CACHE: dict[tuple[str, str], tuple[Any, Any]] = {}
_FROZEN_BIENCODER_TEXT_CACHE: dict[tuple[str, str, bool, int, str], np.ndarray] = {}
_MAX_FROZEN_BIENCODER_TEXT_CACHE = 200_000

# Deterministic English verb inflections for syntactic declarative->interrogative augmentation
# applied strictly to SciFact train_fit claims (zero external text).
_SINGULAR_TO_BASE_VERB: dict[str, str] = {
    "increases": "increase",
    "decreases": "decrease",
    "reduces": "reduce",
    "activates": "activate",
    "inhibits": "inhibit",
    "induces": "induce",
    "prevents": "prevent",
    "promotes": "promote",
    "suppresses": "suppress",
    "protects": "protect",
    "causes": "cause",
    "enhances": "enhance",
    "impairs": "impair",
    "abolishes": "abolish",
    "blocks": "block",
    "elevates": "elevate",
    "lowers": "lower",
    "regulates": "regulate",
    "upregulates": "upregulate",
    "downregulates": "downregulate",
    "improves": "improve",
    "worsens": "worsen",
    "requires": "require",
    "alters": "alter",
    "affects": "affect",
    "contributes": "contribute",
    "correlates": "correlate",
}
_PLURAL_VERBS: frozenset[str] = frozenset(_SINGULAR_TO_BASE_VERB.values())


@dataclass(frozen=True)
class RationaleTrainingPair:
    """Mined `(claim, pos_sentence, hard_neg_sentence)` pair strictly from `SciFact train_fit`."""

    claim_id: str
    claim: str
    pos_sentence: str
    neg_sentence: str
    pos_stance_idx: int
    neg_source: str  # "in_abstract" or "retrieved_abstract"


@dataclass(frozen=True)
class StanceContextExample:
    """Mined `(claim, selected_rationale_context, stance_idx)` strictly from `SciFact train_fit`."""

    claim_id: str
    claim: str
    rationale_context: str
    stance_idx: int
    source_kind: str  # "gold_rationale", "noisy_rationale", "noinfo_cited", "unannotated_retrieved", "polar_question"


@dataclass
class MultiTaskMiningSummary:
    """Structured dataset & zero-leakage audit receipt for `SciFact train_fit` multi-task mining."""

    rationale_triplets: list[RationaleTrainingPair]
    negative_sentences: list[tuple[str, str]]
    stance_examples: list[StanceContextExample]
    n_fit_claims: int
    n_support_contexts: int
    n_contradict_contexts: int
    n_nei_contexts: int


def assert_dataset_trainable(
    dataset_id: str,
    claims: Sequence[Mapping[str, Any]] | None = None,
    corpus: Mapping[Any, Mapping[str, Any]] | None = None,
    *,
    forbidden_claim_ids: Iterable[Any] | None = None,
) -> None:
    """Assert `spec.eval_only is False`, enforce canary guard, and verify zero claim-ID leakage."""
    spec = get_dataset_spec(dataset_id)
    if spec.eval_only is not False:
        raise PermissionError(
            f"Refusing to fit neural verifier on eval_only=True dataset {spec.dataset_id!r}"
        )
    enforce_dataset_guard(spec, purpose="train")

    forbidden = {str(cid) for cid in (forbidden_claim_ids or ())}
    if claims is not None:
        for row in claims:
            if contains_eval_canary(row):
                raise PermissionError(
                    f"Training claim record in {dataset_id!r} contains an evaluation-only canary marker."
                )
            cid = str(row.get("id", ""))
            if cid and cid in forbidden:
                raise ValueError(
                    f"Zero-leakage violation: claim_id={cid!r} overlaps held-out dev/calibration split!"
                )
    if corpus is not None and len(corpus) <= 256:
        for doc in corpus.values():
            if contains_eval_canary(doc):
                raise PermissionError(
                    f"Corpus document in {dataset_id!r} contains an evaluation-only canary marker."
                )


def _clean_contextual_sentence(title: str, sentence: str) -> str:
    """Prepend `title` only when it is a genuine article title rather than a dataset ID tag."""
    s_clean = str(sentence).strip()
    t_clean = str(title).strip().rstrip(".")
    if not t_clean or _SYNTHETIC_TITLE_PREFIX_RE.match(t_clean) or " " not in t_clean:
        return s_clean
    return f"{t_clean}. {s_clean}"


def scifact_claim_to_polar_question(claim: str) -> str:
    """Deterministically convert a declarative `SciFact` claim into a biomedical polar question.

    Operates strictly on the input claim string with zero external text so `SciFactJointCrossEncoder`
    learns syntactic invariance between declarative claims (`SciFact`) and interrogative biomedical
    questions (`PubMedQA` `yes`/`no`/`maybe`).
    """
    text = str(claim).strip()
    if not text:
        return text
    if text.endswith("?"):
        return text
    core = text.rstrip(".!; ")
    words = core.split()
    if len(words) < 3:
        return f"Does the evidence show that {core}?"

    # Match auxiliary verb `is` / `are` / `can` / `may` in the first 10 tokens
    for i in range(1, min(10, len(words) - 1)):
        low = words[i].lower()
        subj = " ".join(words[:i])
        rest = " ".join(words[i + 1 :])
        if subj and subj[0].isupper() and not subj.isupper() and len(subj.split()) >= 2:
            subj = subj[0].lower() + subj[1:]
        if low in {"is", "are", "can", "may", "was", "were"}:
            aux = low.capitalize()
            return f"{aux} {subj} {rest}?"
        if low in _SINGULAR_TO_BASE_VERB:
            base_v = _SINGULAR_TO_BASE_VERB[low]
            return f"Does {subj} {base_v} {rest}?"
        if low in _PLURAL_VERBS:
            return f"Do {subj} {low} {rest}?"

    lowered = core[0].lower() + core[1:] if (len(core) > 1 and not core[:2].isupper()) else core
    return f"Does experimental evidence support that {lowered}?"


def compute_multitask_loss_numpy_ref(
    pos_rat_logits: np.ndarray,
    neg_rat_logits: np.ndarray,
    stance_logits: np.ndarray,
    stance_targets: np.ndarray,
    *,
    margin: float = 1.0,
    rank_weight: float = 0.75,
) -> dict[str, float]:
    """Pure-NumPy reference implementation of the joint rationale BCE + margin + 3-way stance loss."""
    p_pos = np.asarray(pos_rat_logits, dtype=np.float64)
    p_neg = np.asarray(neg_rat_logits, dtype=np.float64)
    bce_pos = float(np.mean(np.logaddexp(0.0, -p_pos))) if p_pos.size else 0.0
    bce_neg = float(np.mean(np.logaddexp(0.0, p_neg))) if p_neg.size else 0.0
    bce_loss = 0.5 * (bce_pos + bce_neg)
    margin_loss = (
        float(np.mean(np.maximum(0.0, float(margin) - (p_pos - p_neg))))
        if (p_pos.size and p_neg.size)
        else 0.0
    )

    s_log = np.asarray(stance_logits, dtype=np.float64)
    y_st = np.asarray(stance_targets, dtype=np.int64)
    if s_log.size and y_st.size:
        shifted = s_log - np.max(s_log, axis=-1, keepdims=True)
        log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
        stance_ce = float(-np.mean(log_probs[np.arange(len(y_st)), y_st]))
    else:
        stance_ce = 0.0

    total = stance_ce + bce_loss + float(rank_weight) * margin_loss
    return {
        "total_loss": total,
        "stance_ce_loss": stance_ce,
        "rationale_bce_loss": bce_loss,
        "rationale_margin_loss": margin_loss,
    }


def mine_scifact_multitask_examples(
    fit_claims: Sequence[Mapping[str, Any]],
    corpus: Mapping[Any, Mapping[str, Any]],
    *,
    retrieve_docs_fn: Any,
    score_sentences_stage1_fn: Any,
    seed: int = 0,
    max_in_abstract_negs: int = 3,
    max_retrieved_negs: int = 2,
    polar_question_fraction: float = 0.25,
) -> MultiTaskMiningSummary:
    """Mine hard-negative rationale triplets and real scientific `NEI` stance contexts from `fit_claims`.

    Strictly operates on `fit_claims` (`607` claims on `SciFact train_fit`) — never accesses
    `calib_claims` (`202` claims) or `dev_claims` (`300` claims).
    """
    rng = np.random.default_rng(seed)

    def _resolve_doc(raw_id: Any) -> tuple[Any, Mapping[str, Any]] | None:
        if raw_id in corpus:
            return raw_id, corpus[raw_id]
        s_id = str(raw_id)
        if s_id in corpus:
            return s_id, corpus[s_id]
        if s_id.isdigit() and int(s_id) in corpus:
            return int(s_id), corpus[int(s_id)]
        return None

    triplets: list[RationaleTrainingPair] = []
    standalone_negs: list[tuple[str, str]] = []
    stance_examples: list[StanceContextExample] = []

    for c in fit_claims:
        cid = str(c.get("id", ""))
        claim_str = str(c["claim"]).strip()
        if not claim_str:
            continue
        ev = c.get("evidence") or {}
        cited_raw = {str(x) for x in (c.get("cited_doc_ids") or ())}
        ev_doc_strs = {str(k) for k in ev.keys()}
        top_docs = list(retrieve_docs_fn(claim_str, top_m=5))

        if ev:
            gold_sent_tokens: set[str] = set()
            for raw_did, sets in ev.items():
                resolved = _resolve_doc(raw_did)
                if resolved is None:
                    continue
                _, doc = resolved
                title = str(doc.get("title", ""))
                sents = [str(s) for s in doc.get("abstract", ())]
                if not sents:
                    continue
                labs = {
                    str(e.get("label", "")).upper()
                    for e in (sets if isinstance(sets, Sequence) else ())
                    if isinstance(e, Mapping)
                }
                doc_lab = "CONTRADICT" if "CONTRADICT" in labs else "SUPPORT"
                st_idx = _STANCE_TO_IDX[doc_lab]

                gold_idxs = sorted(
                    {
                        int(si)
                        for e in (sets if isinstance(sets, Sequence) else ())
                        if isinstance(e, Mapping)
                        for si in (e.get("sentences") or ())
                        if 0 <= int(si) < len(sents)
                    }
                )
                if not gold_idxs:
                    continue
                gold_set = set(gold_idxs)
                for gi in gold_idxs:
                    gold_sent_tokens.update(tokenize(sents[gi]))

                # 1. Exact gold rationale context stance example
                gold_ctx = _clean_contextual_sentence(
                    title, " ".join(sents[gi] for gi in gold_idxs[:3])
                )
                stance_examples.append(
                    StanceContextExample(
                        claim_id=cid,
                        claim=claim_str,
                        rationale_context=gold_ctx,
                        stance_idx=st_idx,
                        source_kind="gold_rationale",
                    )
                )
                if rng.random() < polar_question_fraction:
                    stance_examples.append(
                        StanceContextExample(
                            claim_id=cid,
                            claim=scifact_claim_to_polar_question(claim_str),
                            rationale_context=gold_ctx,
                            stance_idx=st_idx,
                            source_kind="polar_question",
                        )
                    )

                # Score all sentences in gold doc by Stage-1 relevance to mine hard in-abstract negatives
                s1_scores = np.asarray(
                    score_sentences_stage1_fn(claim_str, sents, title=title),
                    dtype=np.float64,
                )
                non_gold_ranked = [
                    int(i)
                    for i in np.argsort(-s1_scores, kind="stable")
                    if int(i) not in gold_set
                ]

                # 2. Realistic noisy top-3 context (gold + top Stage-1 distractor in natural order)
                if non_gold_ranked:
                    noisy_idxs = sorted({*gold_idxs[:2], non_gold_ranked[0]})[:3]
                    noisy_ctx = _clean_contextual_sentence(
                        title, " ".join(sents[ni] for ni in noisy_idxs)
                    )
                    if noisy_ctx != gold_ctx:
                        stance_examples.append(
                            StanceContextExample(
                                claim_id=cid,
                                claim=claim_str,
                                rationale_context=noisy_ctx,
                                stance_idx=st_idx,
                                source_kind="noisy_rationale",
                            )
                        )

                hard_in_negs = non_gold_ranked[:max_in_abstract_negs]
                for gi in gold_idxs:
                    pos_ctx_s = _clean_contextual_sentence(title, sents[gi])
                    for ni in hard_in_negs:
                        neg_ctx_s = _clean_contextual_sentence(title, sents[ni])
                        triplets.append(
                            RationaleTrainingPair(
                                claim_id=cid,
                                claim=claim_str,
                                pos_sentence=pos_ctx_s,
                                neg_sentence=neg_ctx_s,
                                pos_stance_idx=st_idx,
                                neg_source="in_abstract",
                            )
                        )

                # 3. Cross-abstract retrieved hard-negative sentences & unannotated NEI contexts
                ret_neg_sents: list[str] = []
                added_unannot_nei = 0
                for cand_did in top_docs:
                    if str(cand_did) in ev_doc_strs or str(cand_did) in cited_raw:
                        continue
                    r_doc_pair = _resolve_doc(cand_did)
                    if r_doc_pair is None:
                        continue
                    _, r_doc = r_doc_pair
                    r_title = str(r_doc.get("title", ""))
                    r_sents = [str(s) for s in r_doc.get("abstract", ())]
                    if not r_sents:
                        continue
                    r_s1 = np.asarray(
                        score_sentences_stage1_fn(claim_str, r_sents, title=r_title),
                        dtype=np.float64,
                    )
                    r_top = [int(i) for i in np.argsort(-r_s1, kind="stable")[:3]]
                    if not r_top:
                        continue
                    top_r_toks = set(tokenize(r_sents[r_top[0]]))
                    # Guard against false-negative duplicate rationales in unannotated abstracts
                    jaccard_with_gold = (
                        len(top_r_toks & gold_sent_tokens)
                        / float(max(1, len(top_r_toks | gold_sent_tokens)))
                        if gold_sent_tokens
                        else 0.0
                    )
                    if jaccard_with_gold >= 0.55:
                        continue
                    ret_neg_sents.append(_clean_contextual_sentence(r_title, r_sents[r_top[0]]))
                    if added_unannot_nei < 1:
                        nei_ctx = _clean_contextual_sentence(
                            r_title, " ".join(r_sents[i] for i in sorted(r_top[:2]))
                        )
                        stance_examples.append(
                            StanceContextExample(
                                claim_id=cid,
                                claim=claim_str,
                                rationale_context=nei_ctx,
                                stance_idx=_STANCE_TO_IDX["NEI"],
                                source_kind="unannotated_retrieved",
                            )
                        )
                        added_unannot_nei += 1
                    if len(ret_neg_sents) >= max_retrieved_negs:
                        break

                pos_anchor = _clean_contextual_sentence(title, sents[gold_idxs[0]])
                for r_neg_s in ret_neg_sents[:max_retrieved_negs]:
                    triplets.append(
                        RationaleTrainingPair(
                            claim_id=cid,
                            claim=claim_str,
                            pos_sentence=pos_anchor,
                            neg_sentence=r_neg_s,
                            pos_stance_idx=st_idx,
                            neg_source="retrieved_abstract",
                        )
                    )
        else:
            # Real scientific `NOINFO` (`NEI`) claim in `SciFact train_fit`
            nei_doc_candidates: list[Any] = []
            for raw_cid in c.get("cited_doc_ids") or ():
                nei_doc_candidates.append(raw_cid)
            for td in top_docs[:2]:
                if str(td) not in {str(x) for x in nei_doc_candidates}:
                    nei_doc_candidates.append(td)

            for idx_d, raw_did in enumerate(nei_doc_candidates[:2]):
                resolved = _resolve_doc(raw_did)
                if resolved is None:
                    continue
                _, doc = resolved
                title = str(doc.get("title", ""))
                sents = [str(s) for s in doc.get("abstract", ())]
                if not sents:
                    continue
                s1 = np.asarray(
                    score_sentences_stage1_fn(claim_str, sents, title=title),
                    dtype=np.float64,
                )
                top_idx = [int(i) for i in np.argsort(-s1, kind="stable")[: min(3, len(sents))]]
                if not top_idx:
                    continue
                standalone_negs.append(
                    (claim_str, _clean_contextual_sentence(title, sents[top_idx[0]]))
                )
                nei_ctx = _clean_contextual_sentence(
                    title, " ".join(sents[i] for i in sorted(top_idx[:3]))
                )
                stance_examples.append(
                    StanceContextExample(
                        claim_id=cid,
                        claim=claim_str,
                        rationale_context=nei_ctx,
                        stance_idx=_STANCE_TO_IDX["NEI"],
                        source_kind="noinfo_cited" if idx_d == 0 else "unannotated_retrieved",
                    )
                )
                if idx_d == 0 and rng.random() < polar_question_fraction:
                    stance_examples.append(
                        StanceContextExample(
                            claim_id=cid,
                            claim=scifact_claim_to_polar_question(claim_str),
                            rationale_context=nei_ctx,
                            stance_idx=_STANCE_TO_IDX["NEI"],
                            source_kind="polar_question",
                        )
                    )

    n_sup = sum(1 for ex in stance_examples if ex.stance_idx == 0)
    n_con = sum(1 for ex in stance_examples if ex.stance_idx == 1)
    n_nei = sum(1 for ex in stance_examples if ex.stance_idx == 2)
    return MultiTaskMiningSummary(
        rationale_triplets=triplets,
        negative_sentences=standalone_negs,
        stance_examples=stance_examples,
        n_fit_claims=len(fit_claims),
        n_support_contexts=n_sup,
        n_contradict_contexts=n_con,
        n_nei_contexts=n_nei,
    )


def calibrate_bilateral_conflict_threshold(
    negative_control_scores: Sequence[float],
    *,
    target_fpr: float = 0.05,
    min_threshold: float = 0.15,
) -> dict[str, float]:
    """Calibrate bilateral cross-passage conflict threshold on single-passage negative controls.

    Uses the exact finite-sample quantile `ceil((n + 1) * (1 - target_fpr)) / n` WITHOUT an
    artificial `0.85` upper clamp so `empirical_fpr <= target_fpr` holds even when raw neural
    probabilities are sharp.
    """
    if not (0.0 < target_fpr < 0.5):
        raise ValueError(f"target_fpr must lie in (0, 0.5), got {target_fpr!r}")
    arr = np.asarray(negative_control_scores, dtype=np.float64)
    if arr.size == 0:
        return {
            "threshold": max(0.35, float(min_threshold)),
            "target_fpr": float(target_fpr),
            "calib_empirical_fpr": 0.0,
            "n_calib_negative_controls": 0,
        }
    q_val = SplitConformalStanceClassifier.conformal_quantile(arr, alpha=float(target_fpr))
    # Add tiny tie-breaking epsilon when q_val < 1.0 so boundary ties at 0.0 or discrete values do not fire
    if q_val >= 1.0 - 1e-9:
        strict_95 = float(np.quantile(arr, 1.0 - float(target_fpr)))
        threshold = max(float(min_threshold), min(0.9999, strict_95 + 1e-5))
    else:
        threshold = max(float(min_threshold), min(0.9999, float(q_val) + 1e-6))
    emp_fpr = float(np.mean(arr >= threshold))
    return {
        "threshold": float(threshold),
        "target_fpr": float(target_fpr),
        "calib_empirical_fpr": emp_fpr,
        "n_calib_negative_controls": int(arr.size),
    }


def _resolve_nli_label_map(config_obj: Any) -> dict[str, int]:
    id2label = {int(k): str(v).lower() for k, v in (getattr(config_obj, "id2label", None) or {}).items()}
    label_map: dict[str, int] = {}
    for idx, name in id2label.items():
        if "entail" in name or "support" in name:
            label_map["SUPPORT"] = idx
        elif "contradict" in name or "refut" in name:
            label_map["CONTRADICT"] = idx
        elif "neutral" in name or "nei" in name:
            label_map["NEI"] = idx
    if set(label_map.keys()) != {"SUPPORT", "CONTRADICT", "NEI"}:
        label_map = {"CONTRADICT": 0, "SUPPORT": 1, "NEI": 2}
    return label_map


def pad_length_to_multiple(
    length: int,
    *,
    multiple: int = 8,
    max_length: int = 256,
) -> int:
    """Round sequence length up to a multiple of `multiple` (e.g. 8 for Tensor Cores), capped at `max_length`."""
    cap = max(1, int(max_length))
    mult = max(1, int(multiple))
    raw = max(1, min(int(length), cap))
    aligned = ((raw + mult - 1) // mult) * mult
    return min(cap, aligned)


def _tokenize_pairs_unpadded(
    tokenizer: Any,
    premises: Sequence[str],
    hypotheses: Sequence[str] | None = None,
    *,
    max_length: int = 256,
) -> dict[str, list[list[int]]]:
    """Tokenize text or `(premise, hypothesis)` pairs without padding so exact token lengths are known."""
    enc = tokenizer(
        list(premises),
        list(hypotheses) if hypotheses is not None else None,
        padding=False,
        truncation=True,
        max_length=int(max_length),
        return_tensors=None,
    )
    out: dict[str, list[list[int]]] = {
        "input_ids": [list(row) for row in enc["input_ids"]],
    }
    if "attention_mask" in enc and enc["attention_mask"] is not None:
        out["attention_mask"] = [list(row) for row in enc["attention_mask"]]
    else:
        out["attention_mask"] = [[1] * len(row) for row in out["input_ids"]]
    if "token_type_ids" in enc and enc["token_type_ids"] is not None:
        out["token_type_ids"] = [list(row) for row in enc["token_type_ids"]]
    return out


def _collate_padded_batch(
    unpadded: Mapping[str, Sequence[Sequence[int]]],
    indices: Sequence[int],
    *,
    pad_token_id: int = 0,
    dynamic_pad: bool = True,
    pad_to_multiple_of: int = 8,
    max_length: int = 256,
    device: str = "cpu",
) -> tuple[dict[str, Any], int, int]:
    """Collate `indices` into contiguous PyTorch tensors padded to batch-max multiple of 8 (or fixed `max_length`)."""
    import torch

    bsz = len(indices)
    ids_list = unpadded["input_ids"]
    tt_list = unpadded.get("token_type_ids")
    lengths = [min(len(ids_list[i]), int(max_length)) for i in indices]
    actual_tokens = int(sum(lengths))
    batch_max = max(lengths, default=1)
    if dynamic_pad:
        target_len = pad_length_to_multiple(
            batch_max,
            multiple=pad_to_multiple_of,
            max_length=max_length,
        )
    else:
        target_len = max(batch_max, int(max_length))

    pad_id = int(pad_token_id or 0)
    if pad_id == 0:
        input_ids_np = np.zeros((bsz, target_len), dtype=np.int64)
    else:
        input_ids_np = np.full((bsz, target_len), pad_id, dtype=np.int64)
    attn_mask_np = np.zeros((bsz, target_len), dtype=np.int64)
    tt_np = np.zeros((bsz, target_len), dtype=np.int64) if tt_list is not None else None

    for row_pos, src_idx in enumerate(indices):
        row_ids = ids_list[src_idx]
        seq_l = min(len(row_ids), target_len)
        if seq_l > 0:
            input_ids_np[row_pos, :seq_l] = row_ids[:seq_l]
            attn_mask_np[row_pos, :seq_l] = 1
            if tt_np is not None and tt_list is not None:
                tt_np[row_pos, :seq_l] = tt_list[src_idx][:seq_l]

    non_blocking = device.startswith("cuda")
    batch_tensors: dict[str, Any] = {
        "input_ids": torch.from_numpy(input_ids_np).to(device, non_blocking=non_blocking),
        "attention_mask": torch.from_numpy(attn_mask_np).to(device, non_blocking=non_blocking),
    }
    if tt_np is not None:
        batch_tensors["token_type_ids"] = torch.from_numpy(tt_np).to(
            device, non_blocking=non_blocking
        )
    return batch_tensors, actual_tokens, int(bsz * target_len)


def _patch_deberta_sdpa_attention(backbone: Any, *, enabled: bool = True) -> int:
    """Route `DebertaV2` `DisentangledSelfAttention` softmax+bmm through PyTorch 2.x `F.scaled_dot_product_attention`."""
    import torch
    import torch.nn.functional as F

    if not hasattr(F, "scaled_dot_product_attention"):
        return 0

    patched = 0
    for mod in backbone.modules():
        if mod.__class__.__name__ != "DisentangledSelfAttention":
            continue
        if not hasattr(mod, "_eager_forward"):
            mod._eager_forward = mod.forward
        if not enabled:
            mod.forward = mod._eager_forward
            mod._sdpa_enabled = False
            continue
        if getattr(mod, "_sdpa_enabled", False):
            patched += 1
            continue

        def _make_sdpa_forward(attn_mod: Any, fallback_fn: Any) -> Any:
            def _sdpa_forward(
                hidden_states: Any,
                attention_mask: Any,
                output_attentions: bool = False,
                query_states: Any = None,
                relative_pos: Any = None,
                rel_embeddings: Any = None,
            ) -> tuple[Any, Any]:
                if output_attentions:
                    return fallback_fn(
                        hidden_states,
                        attention_mask,
                        output_attentions=output_attentions,
                        query_states=query_states,
                        relative_pos=relative_pos,
                        rel_embeddings=rel_embeddings,
                    )
                if query_states is None:
                    query_states = hidden_states
                bsz, q_len, _ = query_states.size()
                k_len = hidden_states.size(1)
                n_heads = attn_mod.num_attention_heads
                q = attn_mod.transpose_for_scores(attn_mod.query_proj(query_states), n_heads)
                k = attn_mod.transpose_for_scores(attn_mod.key_proj(hidden_states), n_heads)
                v = attn_mod.transpose_for_scores(attn_mod.value_proj(hidden_states), n_heads)
                head_dim = q.size(-1)

                scale_factor = (
                    1
                    + int("c2p" in attn_mod.pos_att_type)
                    + int("p2c" in attn_mod.pos_att_type)
                )
                inv_scale = 1.0 / math.sqrt(float(head_dim * scale_factor))

                mask_bool = attention_mask.bool()
                if mask_bool.dim() == 3:
                    mask_bool = mask_bool.unsqueeze(1)
                fmin = torch.finfo(q.dtype).min

                if attn_mod.relative_attention and rel_embeddings is not None:
                    rel_emb = attn_mod.pos_dropout(rel_embeddings)
                    rel_att = attn_mod.disentangled_attention_bias(
                        q, k, relative_pos, rel_emb, scale_factor
                    ).view(bsz, n_heads, q_len, k_len)
                    attn_bias = rel_att.masked_fill(~mask_bool, fmin)
                else:
                    attn_bias = torch.zeros(
                        (bsz, 1, q_len, k_len), dtype=q.dtype, device=q.device
                    ).masked_fill(~mask_bool, fmin)

                drop_p = float(attn_mod.dropout.p) if attn_mod.training else 0.0
                ctx = F.scaled_dot_product_attention(
                    q.view(bsz, n_heads, q_len, head_dim),
                    k.view(bsz, n_heads, k_len, head_dim),
                    v.view(bsz, n_heads, k_len, head_dim),
                    attn_mask=attn_bias,
                    dropout_p=drop_p,
                    scale=inv_scale,
                )
                ctx = ctx.permute(0, 2, 1, 3).contiguous().view(bsz, q_len, n_heads * head_dim)
                return (ctx, None)

            return _sdpa_forward

        mod.forward = _make_sdpa_forward(mod, mod._eager_forward)
        mod._sdpa_enabled = True
        patched += 1
    return patched


class TinyHashTokenizer:
    """Offline deterministic wordpiece-hash tokenizer used ONLY for unit tests (`backbone_mode='tiny_config'`)."""

    def __init__(self, vocab_size: int = 320) -> None:
        self.vocab_size = max(64, int(vocab_size))
        self.pad_token_id = 0
        self.cls_token_id = 1
        self.sep_token_id = 2

    def _encode_one(self, text: str, budget: int) -> list[int]:
        toks = tokenize(text)
        out: list[int] = []
        for t in toks[: max(1, budget)]:
            digest = hashlib.blake2b(t.encode("utf-8"), digest_size=4).digest()
            tid = 3 + (int.from_bytes(digest, "little") % (self.vocab_size - 3))
            out.append(tid)
        return out or [3]

    def __call__(
        self,
        text: Sequence[str] | str,
        text_pair: Sequence[str] | str | None = None,
        *,
        padding: bool | str = True,
        truncation: bool = True,
        max_length: int = 128,
        pad_to_multiple_of: int | None = None,
        return_tensors: str | None = "pt",
    ) -> dict[str, Any]:
        _ = truncation
        t_list = [text] if isinstance(text, str) else list(text)
        p_list = (
            None
            if text_pair is None
            else ([text_pair] if isinstance(text_pair, str) else list(text_pair))
        )
        rows_ids: list[list[int]] = []
        rows_tt: list[list[int]] = []
        cap = max(8, int(max_length))
        for idx, a_txt in enumerate(t_list):
            if p_list is None:
                a_ids = self._encode_one(str(a_txt), cap - 2)
                ids = [self.cls_token_id, *a_ids, self.sep_token_id]
                tt = [0] * len(ids)
            else:
                b_txt = str(p_list[idx])
                half = max(2, (cap - 3) // 2)
                a_ids = self._encode_one(str(a_txt), half)
                b_ids = self._encode_one(b_txt, cap - 3 - len(a_ids))
                ids = [self.cls_token_id, *a_ids, self.sep_token_id, *b_ids, self.sep_token_id]
                tt = [0] * (len(a_ids) + 2) + [1] * (len(b_ids) + 1)
            rows_ids.append(ids[:cap])
            rows_tt.append(tt[:cap])

        if not padding and return_tensors is None:
            return {
                "input_ids": rows_ids,
                "attention_mask": [[1] * len(r) for r in rows_ids],
                "token_type_ids": rows_tt,
            }

        max_l = max((len(r) for r in rows_ids), default=2)
        if padding == "max_length":
            max_l = cap
        elif pad_to_multiple_of is not None and int(pad_to_multiple_of) > 1:
            max_l = pad_length_to_multiple(
                max_l,
                multiple=int(pad_to_multiple_of),
                max_length=cap,
            )
        pad_ids = [r + [self.pad_token_id] * (max_l - len(r)) for r in rows_ids]
        pad_mask = [[1] * len(r) + [0] * (max_l - len(r)) for r in rows_ids]
        pad_tt = [t + [0] * (max_l - len(t)) for t in rows_tt]

        if return_tensors == "pt":
            import torch

            return {
                "input_ids": torch.tensor(pad_ids, dtype=torch.long),
                "attention_mask": torch.tensor(pad_mask, dtype=torch.long),
                "token_type_ids": torch.tensor(pad_tt, dtype=torch.long),
            }
        return {
            "input_ids": np.asarray(pad_ids, dtype=np.int64),
            "attention_mask": np.asarray(pad_mask, dtype=np.int64),
            "token_type_ids": np.asarray(pad_tt, dtype=np.int64),
        }


class _NumpyTinyJointCrossEncoder:
    """Lightweight pure-NumPy fallback used ONLY when `backbone_mode='tiny_numpy'` in numpy-only CI."""

    def __init__(self, dim: int = 48, seed: int = 0) -> None:
        self.dim = max(16, int(dim))
        rng = np.random.default_rng(seed)
        self.w_rat = rng.normal(0.0, 0.15, size=(12,))
        self.b_rat = 0.0
        self.w_st = rng.normal(0.0, 0.15, size=(12, 3))
        self.b_st = np.zeros(3, dtype=np.float64)

    @staticmethod
    def _pair_features(premise: str, hypothesis: str) -> np.ndarray:
        p_toks = tokenize(premise)
        h_toks = tokenize(hypothesis)
        p_set = set(p_toks)
        h_set = set(h_toks)
        p_neg = bool(p_set & _NEGATION_TOKENS)
        h_neg = bool(h_set & _NEGATION_TOKENS)
        p_content = {t for t in p_set if t not in _NEGATION_TOKENS}
        h_content = {t for t in h_set if t not in _NEGATION_TOKENS}
        ov = len(p_content & h_content) / float(max(1, len(h_content)))
        jac = len(p_content & h_content) / float(max(1, len(p_content | h_content)))
        neg_xor = 1.0 if (p_neg != h_neg) else 0.0
        neg_both = 1.0 if (p_neg and h_neg) else 0.0
        len_ratio = min(2.0, len(p_toks) / float(max(1, len(h_toks))))
        is_q = 1.0 if hypothesis.strip().endswith("?") else 0.0
        opp_words = {"inhibit", "inhibits", "abolish", "abolishes", "reduces", "decreases", "fails", "prevent", "prevents"}
        pos_words = {"activate", "activates", "increase", "increases", "enhances", "promotes", "protects", "stabilizes"}
        dir_opp = 1.0 if ((bool(p_set & opp_words) and bool(h_set & pos_words)) or (bool(p_set & pos_words) and bool(h_set & opp_words))) else 0.0
        dir_same = 1.0 if ((bool(p_set & opp_words) and bool(h_set & opp_words)) or (bool(p_set & pos_words) and bool(h_set & pos_words))) else 0.0
        return np.array(
            [ov, jac, ov * (1.0 - neg_xor), ov * neg_xor, neg_both, dir_same, dir_opp, len_ratio, is_q, float(ov > 0.35), float(ov < 0.18), 1.0],
            dtype=np.float64,
        )

    def fit_multitask(
        self,
        mining: MultiTaskMiningSummary,
        *,
        epochs: int = 3,
        max_steps: int | None = None,
        lr: float = 0.08,
        seed: int = 0,
    ) -> list[dict[str, float]]:
        rng = np.random.default_rng(seed)
        history: list[dict[str, float]] = []
        steps_run = 0
        for ep in range(max(1, int(epochs))):
            ep_losses: list[float] = []
            trip_idx = rng.permutation(len(mining.rationale_triplets)) if mining.rationale_triplets else np.zeros(0, dtype=int)
            st_idx = rng.permutation(len(mining.stance_examples)) if mining.stance_examples else np.zeros(0, dtype=int)
            n_batches = max(1, max(len(trip_idx), len(st_idx)) // 8)
            for b in range(n_batches):
                t_sub = [mining.rationale_triplets[int(i)] for i in trip_idx[b * 8 : (b + 1) * 8]]
                s_sub = [mining.stance_examples[int(i)] for i in st_idx[b * 8 : (b + 1) * 8]]
                loss_val = 0.0
                if t_sub:
                    xp = np.vstack([self._pair_features(t.pos_sentence, t.claim) for t in t_sub])
                    xn = np.vstack([self._pair_features(t.neg_sentence, t.claim) for t in t_sub])
                    rp = xp @ self.w_rat + self.b_rat
                    rn = xn @ self.w_rat + self.b_rat
                    sp = 1.0 / (1.0 + np.exp(-np.clip(rp, -20.0, 20.0)))
                    sn = 1.0 / (1.0 + np.exp(-np.clip(rn, -20.0, 20.0)))
                    active = (1.0 - (rp - rn)) > 0.0
                    gp = 0.5 * (sp - 1.0) - 0.75 * active.astype(np.float64)
                    gn = 0.5 * sn + 0.75 * active.astype(np.float64)
                    grad_w = (xp.T @ gp + xn.T @ gn) / float(len(t_sub)) + 0.01 * self.w_rat
                    grad_b = float(np.mean(gp + gn))
                    self.w_rat -= lr * grad_w
                    self.b_rat -= lr * grad_b
                    loss_val += compute_multitask_loss_numpy_ref(rp, rn, np.zeros((0, 3)), np.zeros(0, dtype=int))["total_loss"]
                if s_sub:
                    xs = np.vstack([self._pair_features(s.rationale_context, s.claim) for s in s_sub])
                    ys = np.array([s.stance_idx for s in s_sub], dtype=np.int64)
                    logits = xs @ self.w_st + self.b_st[None, :]
                    shifted = logits - np.max(logits, axis=1, keepdims=True)
                    probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=1, keepdims=True)
                    one_hot = np.zeros_like(probs)
                    one_hot[np.arange(len(ys)), ys] = 1.0
                    diff = (probs - one_hot) / float(len(ys))
                    self.w_st -= lr * (xs.T @ diff + 0.01 * self.w_st)
                    self.b_st -= lr * np.sum(diff, axis=0)
                    loss_val += compute_multitask_loss_numpy_ref(np.zeros(0), np.zeros(0), logits, ys)["stance_ce_loss"]
                ep_losses.append(loss_val)
                steps_run += 1
                if max_steps is not None and steps_run >= max_steps:
                    break
            history.append({"epoch": float(ep + 1), "mean_loss": float(np.mean(ep_losses)) if ep_losses else 0.0})
            if max_steps is not None and steps_run >= max_steps:
                break
        return history

    def predict_pairs(self, pairs: Sequence[tuple[str, str]]) -> tuple[np.ndarray, np.ndarray]:
        if not pairs:
            return np.zeros(0, dtype=np.float64), np.zeros((0, 3), dtype=np.float64)
        x = np.vstack([self._pair_features(p, h) for p, h in pairs])
        r_log = x @ self.w_rat + self.b_rat
        r_prob = 1.0 / (1.0 + np.exp(-np.clip(r_log, -20.0, 20.0)))
        s_log = x @ self.w_st + self.b_st[None, :]
        shifted = s_log - np.max(s_log, axis=1, keepdims=True)
        s_prob = np.exp(shifted) / np.sum(np.exp(shifted), axis=1, keepdims=True)
        return r_prob.astype(np.float64), s_prob.astype(np.float64)


def build_scifact_joint_cross_encoder(
    backbone_model: Any,
    idx_map: Mapping[str, int] | None = None,
    *,
    dropout: float = 0.10,
    freeze_word_embeddings: bool = True,
    enable_sdpa: bool = True,
) -> Any:
    """Construct `SciFactJointCrossEncoder` (`torch.nn.Module`) wrapping a HuggingFace sequence classifier."""
    import torch
    import torch.nn as nn

    resolved_map = dict(idx_map) if idx_map is not None else _resolve_nli_label_map(backbone_model.config)
    hidden_size = int(getattr(backbone_model.config, "hidden_size", 768))
    vocab_size = int(getattr(backbone_model.config, "vocab_size", 0))
    accepts_tt = "token_type_ids" in inspect.signature(backbone_model.forward).parameters
    sdpa_layers = _patch_deberta_sdpa_attention(backbone_model, enabled=bool(enable_sdpa))

    if freeze_word_embeddings and vocab_size > 2048:
        emb_layer = backbone_model.get_input_embeddings()
        if emb_layer is not None:
            for param in emb_layer.parameters():
                param.requires_grad = False

    class _SciFactJointCrossEncoderModule(nn.Module):
        """Multi-task DeBERTa-v3 cross-encoder with Rationale Selection + 3-Way Stance Heads."""

        def __init__(self) -> None:
            super().__init__()
            self.backbone = backbone_model
            self.hidden_size = hidden_size
            self.idx_map = resolved_map
            self._accepts_token_type_ids = accepts_tt
            self._fast_kernel_mode = bool(enable_sdpa)
            self.sdpa_patched_layers = int(sdpa_layers)
            cfg_attn = str(getattr(backbone_model.config, "_attn_implementation", "") or "")
            self.attn_backend = (
                "sdpa"
                if (enable_sdpa and (sdpa_layers > 0 or cfg_attn == "sdpa"))
                else (cfg_attn or "eager")
            )
            self._compiled_forward: Any = None
            self.compile_active: bool = False
            self.compile_fallback_reason: str | None = None

            perm = torch.tensor(
                [resolved_map["SUPPORT"], resolved_map["CONTRADICT"], resolved_map["NEI"]],
                dtype=torch.long,
            )
            self.register_buffer("_perm_idx", perm, persistent=True)

            mid_dim = max(16, hidden_size // 2)
            # Head A: Rationale Sentence Selection Head ([CLS] + canonical NLI probs & logits)
            # Initialized around the exact analytical log-odds of non-NEI evidence so step 0
            # preserves pretrained NLI ranking and learns SciFact rationale residuals smoothly.
            self.rationale_head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(hidden_size + 6, mid_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(mid_dim, 1),
            )
            nn.init.zeros_(self.rationale_head[-1].weight)
            nn.init.zeros_(self.rationale_head[-1].bias)
            self.rat_prior_scale = nn.Parameter(torch.tensor(0.50))

            # Head B: Abstract-Context 3-Way Stance Residual Adapter initialized at zero
            # so step-0 predictions preserve 100% of pretrained DeBERTa-v3 NLI semantics.
            self.stance_adapter = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(hidden_size, mid_dim),
                nn.GELU(),
                nn.Linear(mid_dim, 3),
            )
            nn.init.zeros_(self.stance_adapter[-1].weight)
            nn.init.zeros_(self.stance_adapter[-1].bias)
            self.logit_scale = nn.Parameter(torch.ones(1))
            self.stance_bias = nn.Parameter(torch.zeros(3))

        def set_fast_kernel_mode(self, enabled: bool) -> None:
            """Toggle SDPA + zero-intermediate-hidden-states CLS readout (`True`) vs legacy eager (`False`)."""
            self._fast_kernel_mode = bool(enabled)
            _patch_deberta_sdpa_attention(self.backbone, enabled=bool(enabled))

        def enable_torch_compile(self, mode: str = "reduce-overhead") -> bool:
            """Optionally compile `_forward_core` with `torch.compile(..., mode=mode, dynamic=True)`."""
            if not hasattr(torch, "compile"):
                self.compile_fallback_reason = "torch.compile unavailable"
                return False
            try:
                self._compiled_forward = torch.compile(
                    self._forward_core,
                    mode=mode,
                    dynamic=True,
                )
                self.compile_active = True
                return True
            except Exception as exc:
                self._compiled_forward = None
                self.compile_active = False
                self.compile_fallback_reason = f"{type(exc).__name__}: {exc}"
                return False

        def _forward_core(
            self,
            input_ids: Any,
            attention_mask: Any | None = None,
            token_type_ids: Any | None = None,
        ) -> dict[str, Any]:
            if (
                self._fast_kernel_mode
                and hasattr(self.backbone, "deberta")
                and hasattr(self.backbone, "pooler")
                and hasattr(self.backbone, "classifier")
            ):
                deb_kwargs: dict[str, Any] = {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "output_hidden_states": False,
                    "return_dict": True,
                }
                if token_type_ids is not None and self._accepts_token_type_ids:
                    deb_kwargs["token_type_ids"] = token_type_ids
                enc_out = self.backbone.deberta(**deb_kwargs)
                encoder_layer = enc_out[0]
                cls_hidden = encoder_layer[:, 0, :]
                pooled = self.backbone.dropout(self.backbone.pooler(encoder_layer))
                raw_logits = self.backbone.classifier(pooled)
            elif (
                self._fast_kernel_mode
                and hasattr(self.backbone, "bert")
                and hasattr(self.backbone, "dropout")
                and hasattr(self.backbone, "classifier")
            ):
                bert_kwargs: dict[str, Any] = {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "output_hidden_states": False,
                    "return_dict": True,
                }
                if token_type_ids is not None and self._accepts_token_type_ids:
                    bert_kwargs["token_type_ids"] = token_type_ids
                enc_out = self.backbone.bert(**bert_kwargs)
                cls_hidden = enc_out.last_hidden_state[:, 0, :]
                raw_logits = self.backbone.classifier(self.backbone.dropout(enc_out[1]))
            else:
                kwargs: dict[str, Any] = {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "output_hidden_states": True,
                    "return_dict": True,
                }
                if token_type_ids is not None and self._accepts_token_type_ids:
                    kwargs["token_type_ids"] = token_type_ids
                outputs = self.backbone(**kwargs)
                raw_logits = outputs.logits
                cls_hidden = outputs.hidden_states[-1][:, 0, :]

            canon_base = raw_logits.index_select(dim=-1, index=self._perm_idx)
            stance_logits = (
                self.logit_scale * canon_base
                + self.stance_adapter(cls_hidden)
                + self.stance_bias
            )
            stance_probs = torch.softmax(stance_logits, dim=-1)
            rat_in = torch.cat([cls_hidden, stance_probs, canon_base], dim=-1)
            non_nei_log_odds = torch.logsumexp(canon_base[:, :2], dim=-1) - canon_base[:, 2]
            rationale_logits = (
                self.rat_prior_scale * non_nei_log_odds
                + self.rationale_head(rat_in).squeeze(-1)
            )
            return {
                "rationale_logits": rationale_logits,
                "stance_logits": stance_logits,
            }

        def forward(
            self,
            input_ids: Any,
            attention_mask: Any | None = None,
            token_type_ids: Any | None = None,
        ) -> dict[str, Any]:
            if self._compiled_forward is not None:
                try:
                    return self._compiled_forward(
                        input_ids,
                        attention_mask=attention_mask,
                        token_type_ids=token_type_ids,
                    )
                except Exception as exc:
                    self._compiled_forward = None
                    self.compile_active = False
                    self.compile_fallback_reason = f"{type(exc).__name__}: {exc}"
            return self._forward_core(
                input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
            )

        def compute_multitask_batch_loss(
            self,
            *,
            pos_enc: Mapping[str, Any] | None = None,
            neg_enc: Mapping[str, Any] | None = None,
            pos_stance_targets: Any | None = None,
            ctx_enc: Mapping[str, Any] | None = None,
            ctx_stance_targets: Any | None = None,
            stance_class_weights: Any | None = None,
            margin: float = 1.0,
            rank_weight: float = 0.75,
            sent_stance_weight: float = 0.30,
            label_smoothing: float = 0.03,
        ) -> dict[str, Any]:
            import torch.nn.functional as F

            device = self._perm_idx.device
            total_loss = torch.zeros((), device=device, dtype=torch.float32)
            rat_bce = torch.zeros((), device=device, dtype=torch.float32)
            rat_margin = torch.zeros((), device=device, dtype=torch.float32)
            sent_ce = torch.zeros((), device=device, dtype=torch.float32)
            ctx_ce = torch.zeros((), device=device, dtype=torch.float32)

            if pos_enc is not None and neg_enc is not None:
                if (
                    self._fast_kernel_mode
                    and pos_enc["input_ids"].shape[1] == neg_enc["input_ids"].shape[1]
                    and set(pos_enc.keys()) == set(neg_enc.keys())
                ):
                    b_pos = int(pos_enc["input_ids"].shape[0])
                    fused_enc = {
                        k: torch.cat([pos_enc[k], neg_enc[k]], dim=0)
                        for k in pos_enc.keys()
                        if pos_enc[k] is not None and neg_enc[k] is not None
                    }
                    fused_out = self.forward(**fused_enc)
                    r_pos = fused_out["rationale_logits"][:b_pos].float()
                    r_neg = fused_out["rationale_logits"][b_pos:].float()
                    s_pos = fused_out["stance_logits"][:b_pos].float()
                    s_neg = fused_out["stance_logits"][b_pos:].float()
                else:
                    pos_out = self.forward(**pos_enc)
                    neg_out = self.forward(**neg_enc)
                    r_pos = pos_out["rationale_logits"].float()
                    r_neg = neg_out["rationale_logits"].float()
                    s_pos = pos_out["stance_logits"].float()
                    s_neg = neg_out["stance_logits"].float()

                ones = torch.ones_like(r_pos)
                zeros = torch.zeros_like(r_neg)
                rat_bce = 0.5 * (
                    F.binary_cross_entropy_with_logits(r_pos, ones)
                    + F.binary_cross_entropy_with_logits(r_neg, zeros)
                )
                rat_margin = F.margin_ranking_loss(r_pos, r_neg, ones, margin=float(margin))
                total_loss = total_loss + rat_bce + float(rank_weight) * rat_margin

                if pos_stance_targets is not None:
                    nei_targets = torch.full_like(pos_stance_targets, _STANCE_TO_IDX["NEI"])
                    sent_ce = 0.5 * (
                        F.cross_entropy(
                            s_pos,
                            pos_stance_targets,
                            label_smoothing=float(label_smoothing),
                        )
                        + F.cross_entropy(
                            s_neg,
                            nei_targets,
                            label_smoothing=float(label_smoothing),
                        )
                    )
                    total_loss = total_loss + float(sent_stance_weight) * sent_ce

            if ctx_enc is not None and ctx_stance_targets is not None:
                ctx_out = self.forward(**ctx_enc)
                ctx_logits = ctx_out["stance_logits"].float()
                ctx_ce = F.cross_entropy(
                    ctx_logits,
                    ctx_stance_targets,
                    weight=stance_class_weights,
                    label_smoothing=float(label_smoothing),
                )
                has_ev_targets = (ctx_stance_targets != _STANCE_TO_IDX["NEI"]).float()
                ctx_ev_bce = F.binary_cross_entropy_with_logits(
                    ctx_out["rationale_logits"].float(),
                    has_ev_targets,
                )
                total_loss = total_loss + ctx_ce + 0.25 * ctx_ev_bce

            return {
                "loss": total_loss,
                "rationale_bce": rat_bce.detach(),
                "rationale_margin": rat_margin.detach(),
                "sentence_stance_ce": sent_ce.detach(),
                "context_stance_ce": ctx_ce.detach(),
            }

    return _SciFactJointCrossEncoderModule()


class SciFactJointCrossEncoder:
    """Public factory & typed wrapper for the multi-task `SciFactJointCrossEncoder` PyTorch module."""

    def __new__(
        cls,
        backbone_model: Any,
        idx_map: Mapping[str, int] | None = None,
        *,
        dropout: float = 0.10,
        freeze_word_embeddings: bool = True,
        enable_sdpa: bool = True,
    ) -> Any:
        return build_scifact_joint_cross_encoder(
            backbone_model,
            idx_map,
            dropout=dropout,
            freeze_word_embeddings=freeze_word_embeddings,
            enable_sdpa=enable_sdpa,
        )

    @classmethod
    def from_pretrained_or_tiny(
        cls,
        nli_model: str = DEFAULT_NLI_MODEL,
        *,
        backbone_mode: str = "pretrained",
        local_files_only: bool = False,
        dropout: float = 0.10,
        enable_sdpa: bool = True,
        seed: int = 0,
    ) -> tuple[Any, Any, dict[str, int]]:
        """Instantiate `(tokenizer, joint_model, idx_map)` for pretrained HF or offline tiny test config."""
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, BertConfig

        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        if backbone_mode == "tiny_config":
            cfg = BertConfig(
                vocab_size=320,
                hidden_size=32,
                num_hidden_layers=2,
                num_attention_heads=4,
                intermediate_size=64,
                num_labels=3,
                hidden_dropout_prob=0.05,
                attention_probs_dropout_prob=0.05,
                id2label={0: "contradiction", 1: "entailment", 2: "neutral"},
                label2id={"contradiction": 0, "entailment": 1, "neutral": 2},
            )
            if enable_sdpa:
                try:
                    backbone = AutoModelForSequenceClassification.from_config(
                        cfg, attn_implementation="sdpa"
                    )
                except (TypeError, ValueError):
                    backbone = AutoModelForSequenceClassification.from_config(cfg)
            else:
                backbone = AutoModelForSequenceClassification.from_config(cfg)
            tok: Any = TinyHashTokenizer(vocab_size=320)
            idx_map = _resolve_nli_label_map(cfg)
            joint = build_scifact_joint_cross_encoder(
                backbone,
                idx_map,
                dropout=dropout,
                freeze_word_embeddings=False,
                enable_sdpa=enable_sdpa,
            )
            return tok, joint, idx_map

        tok = AutoTokenizer.from_pretrained(nli_model, local_files_only=local_files_only)
        if enable_sdpa:
            try:
                backbone = AutoModelForSequenceClassification.from_pretrained(
                    nli_model,
                    local_files_only=local_files_only,
                    attn_implementation="sdpa",
                )
            except (TypeError, ValueError):
                backbone = AutoModelForSequenceClassification.from_pretrained(
                    nli_model,
                    local_files_only=local_files_only,
                )
        else:
            backbone = AutoModelForSequenceClassification.from_pretrained(
                nli_model,
                local_files_only=local_files_only,
            )
        idx_map = _resolve_nli_label_map(backbone.config)
        joint = build_scifact_joint_cross_encoder(
            backbone,
            idx_map,
            dropout=dropout,
            freeze_word_embeddings=True,
            enable_sdpa=enable_sdpa,
        )
        return tok, joint, idx_map


def _load_frozen_biencoder(
    biencoder_model: str,
    *,
    device: str,
    backbone_mode: str = "pretrained",
    local_files_only: bool = False,
    enable_sdpa: bool = True,
) -> tuple[Any, Any, int]:
    """Load frozen Stage-1 dense bi-encoder (`BAAI/bge-small-en-v1.5`) or offline tiny encoder."""
    if backbone_mode == "tiny_numpy":
        return None, None, 64

    import torch
    from transformers import AutoModel, AutoTokenizer, BertConfig

    if backbone_mode == "tiny_config":
        torch.manual_seed(42)
        cfg = BertConfig(
            vocab_size=320,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            intermediate_size=64,
        )
        if enable_sdpa:
            try:
                mod = AutoModel.from_config(cfg, attn_implementation="sdpa").eval().to(device)
            except (TypeError, ValueError):
                mod = AutoModel.from_config(cfg).eval().to(device)
        else:
            mod = AutoModel.from_config(cfg).eval().to(device)
        return TinyHashTokenizer(vocab_size=320), mod, 32

    cache_key = (biencoder_model, device)
    cached = _FROZEN_BIENCODER_CACHE.get(cache_key)
    if cached is not None:
        tok, mod = cached
        return tok, mod, int(getattr(mod.config, "hidden_size", 384))

    tok = AutoTokenizer.from_pretrained(biencoder_model, local_files_only=local_files_only)
    if enable_sdpa:
        try:
            mod = AutoModel.from_pretrained(
                biencoder_model,
                local_files_only=local_files_only,
                attn_implementation="sdpa",
            )
        except (TypeError, ValueError):
            mod = AutoModel.from_pretrained(biencoder_model, local_files_only=local_files_only)
    else:
        mod = AutoModel.from_pretrained(biencoder_model, local_files_only=local_files_only)
    mod.eval()
    mod.to(device)
    for p in mod.parameters():
        p.requires_grad = False
    _FROZEN_BIENCODER_CACHE[cache_key] = (tok, mod)
    return tok, mod, int(getattr(mod.config, "hidden_size", 384))


def _set_all_seeds(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    if is_neural_backend_available():
        import torch

        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))


class TrainedNeuralEpistemicVerifier:
    """GPU/CPU Multi-Task Trained Neural Verifier (`BGE` + `SciFactJointCrossEncoder` + Mondrian Conformal)."""

    default_nli_top_s: int = 24

    def __init__(
        self,
        corpus: Mapping[Any, Mapping[str, Any]],
        *,
        exclude_doc_ids: Iterable[Any] | None = None,
        biencoder_model: str = DEFAULT_BIENCODER_MODEL,
        nli_model: str = DEFAULT_NLI_MODEL,
        backbone_mode: str = "pretrained",
        device: str | None = None,
        alpha: float = 0.10,
        target_conflict_fpr: float = 0.05,
        batch_size: int = 96,
        dynamic_batching: bool = True,
        dedup_cache: bool = True,
        pad_to_multiple_of: int = 8,
        enable_sdpa: bool = True,
        compile_gpu: bool = False,
        embedding_cache_dir: Path | None = None,
        local_files_only: bool = False,
        seed: int = 0,
    ) -> None:
        if not corpus:
            raise ValueError("TrainedNeuralEpistemicVerifier requires a non-empty corpus")
        self.corpus = corpus
        self.biencoder_model = biencoder_model
        self.nli_model = nli_model
        self.backbone_mode = backbone_mode
        self.alpha = float(alpha)
        self.target_conflict_fpr = float(target_conflict_fpr)
        self.batch_size = max(16, int(batch_size))
        self.dynamic_batching = bool(dynamic_batching)
        self.dedup_cache = bool(dedup_cache)
        self.pad_to_multiple_of = max(1, int(pad_to_multiple_of))
        self.enable_sdpa = bool(enable_sdpa)
        self.compile_gpu = bool(compile_gpu)
        self.local_files_only = bool(local_files_only)
        self.seed = int(seed)
        self._embedding_cache_dir = embedding_cache_dir

        if backbone_mode == "tiny_numpy":
            self.device = "cpu"
        elif device is not None:
            self.device = str(device)
        elif is_neural_backend_available():
            import torch

            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            raise RuntimeError(
                "PyTorch and transformers are required unless backbone_mode='tiny_numpy'"
            )

        self._bi_tok, self._bi_mod, self.embed_dim = _load_frozen_biencoder(
            biencoder_model,
            device=self.device,
            backbone_mode=backbone_mode,
            local_files_only=local_files_only,
            enable_sdpa=self.enable_sdpa,
        )

        if backbone_mode == "tiny_numpy":
            self._nli_tok = None
            self.cross_encoder: Any = _NumpyTinyJointCrossEncoder(seed=seed)
            self._idx_map = {"SUPPORT": 0, "CONTRADICT": 1, "NEI": 2}
        else:
            self._nli_tok, self.cross_encoder, self._idx_map = (
                SciFactJointCrossEncoder.from_pretrained_or_tiny(
                    nli_model,
                    backbone_mode=backbone_mode,
                    local_files_only=local_files_only,
                    enable_sdpa=self.enable_sdpa,
                    seed=seed,
                )
            )
            self.cross_encoder.to(self.device)
            self.cross_encoder.eval()
            if self.compile_gpu:
                self.cross_encoder.enable_torch_compile(mode="reduce-overhead")

        excluded = {str(did) for did in (exclude_doc_ids or ())}
        self.excluded_doc_ids = frozenset(excluded)

        self.doc_ids: list[Any] = []
        self.abstract_blobs: list[str] = []
        bg_doc_blobs: list[str] = []
        doc_bg_mask: list[bool] = []

        self.all_sentences: list[str] = []
        self.all_sent_titles: list[str] = []
        self.all_sent_contextual: list[str] = []
        bg_sentences: list[str] = []
        self.doc_sent_spans: dict[Any, tuple[int, int]] = {}
        self.sent_to_doc: list[tuple[Any, int]] = []

        for doc_id, doc in corpus.items():
            title = str(doc.get("title", ""))
            sents = [str(s) for s in doc.get("abstract", ())]
            self.doc_ids.append(doc_id)
            blob = (title + ". " + " ".join(sents)).strip() if title else " ".join(sents).strip()
            self.abstract_blobs.append(blob)
            is_bg = str(doc_id) not in excluded
            doc_bg_mask.append(is_bg)
            if is_bg:
                bg_doc_blobs.append(blob)

            start = len(self.all_sentences)
            for j, s in enumerate(sents):
                self.all_sentences.append(s)
                self.all_sent_titles.append(title)
                self.all_sent_contextual.append(_clean_contextual_sentence(title, s))
                self.sent_to_doc.append((doc_id, j))
                if is_bg:
                    bg_sentences.append(s)
            self.doc_sent_spans[doc_id] = (start, len(self.all_sentences))

        use_bg_docs = bg_doc_blobs if (excluded and bg_doc_blobs) else None
        use_bg_sents = bg_sentences if (excluded and bg_sentences) else None
        use_doc_mask = doc_bg_mask if (excluded and bg_doc_blobs) else None

        self.doc_bm25 = BM25(self.abstract_blobs, idf_sentences=use_bg_docs)
        self.sent_bm25 = BM25(
            self.all_sentences if self.all_sentences else [""],
            idf_sentences=use_bg_sents,
        )
        self.doc_entity_idx = EntityNumericNegationIndex(self.abstract_blobs, idf_mask=use_doc_mask)

        self._query_emb_cache: dict[str, np.ndarray] = {}
        self._passage_emb_cache: dict[str, np.ndarray] = {}
        self._joint_pair_cache: dict[tuple[str, str], tuple[float, np.ndarray]] = {}
        self.pair_scoring_stats: dict[str, Any] = {}
        self.reset_pair_scoring_stats(clear_cache=False)

        self.doc_embeddings = self._load_or_encode_doc_embeddings(embedding_cache_dir)

        # 8-feature stance calibration heads (fit on train_fit, Mondrian conformal on train_calib)
        default_w = np.zeros((8, 3), dtype=np.float64)
        default_w[0, 0] = 1.0
        default_w[1, 1] = 1.0
        default_w[2, 2] = 1.0
        self.open_stance_head = SplitConformalStanceClassifier(
            weights=default_w.copy(),
            bias=np.zeros(3, dtype=np.float64),
            feat_mean=np.zeros(8, dtype=np.float64),
            feat_std=np.ones(8, dtype=np.float64),
            alpha=self.alpha,
            conformal_mode="mondrian",
        )
        self.cand_stance_head = SplitConformalStanceClassifier(
            weights=default_w.copy(),
            bias=np.zeros(3, dtype=np.float64),
            feat_mean=np.zeros(8, dtype=np.float64),
            feat_std=np.ones(8, dtype=np.float64),
            alpha=self.alpha,
            conformal_mode="mondrian",
        )
        self.conflict_threshold: float = 0.42
        self.official_doc_threshold: float = 0.56
        self.official_sent_threshold: float = 0.45
        self.training_provenance: dict[str, Any] = {
            "trained": False,
            "device": self.device,
            "backbone_mode": self.backbone_mode,
            "biencoder_model": self.biencoder_model,
            "nli_model": self.nli_model,
            "alpha": self.alpha,
        }

    def reset_pair_scoring_stats(self, *, clear_cache: bool = True) -> None:
        """Reset pair-scoring throughput, padding, and deduplication telemetry counters."""
        if clear_cache:
            self._joint_pair_cache.clear()
        self.pair_scoring_stats = {
            "pair_requests_total": 0,
            "unique_pairs_scored": 0,
            "cache_hits": 0,
            "forward_batches": 0,
            "actual_tokens": 0,
            "padded_tokens": 0,
            "fixed256_equiv_tokens": 0,
            "kernel_wall_time_s": 0.0,
            "peak_batch_tensor_mb": 0.0,
        }

    def get_pair_scoring_telemetry(self) -> dict[str, Any]:
        """Return structured telemetry summary for pair scoring, padding waste, and cache hits."""
        s = self.pair_scoring_stats
        req = int(s.get("pair_requests_total", 0))
        uniq = int(s.get("unique_pairs_scored", 0))
        hits = int(s.get("cache_hits", 0))
        act_tok = int(s.get("actual_tokens", 0))
        pad_tok = int(s.get("padded_tokens", 0))
        fix_tok = int(s.get("fixed256_equiv_tokens", 0))
        kwall = float(s.get("kernel_wall_time_s", 0.0))
        waste_pct = (
            100.0 * float(max(0, pad_tok - act_tok)) / float(max(1, pad_tok))
            if pad_tok > 0
            else 0.0
        )
        return {
            "pair_requests_total": req,
            "unique_pairs_scored": uniq,
            "cache_hits": hits,
            "dedup_hit_rate": round(float(hits) / float(max(1, req)), 6),
            "forward_batches": int(s.get("forward_batches", 0)),
            "actual_tokens": act_tok,
            "padded_tokens": pad_tok,
            "fixed256_equiv_tokens": fix_tok,
            "token_padding_waste_pct": round(waste_pct, 3),
            "token_reduction_vs_fixed256_x": round(
                float(fix_tok) / float(max(1, pad_tok)), 4
            )
            if pad_tok > 0
            else 1.0,
            "kernel_wall_time_s": round(kwall, 6),
            "raw_kernel_pairs_per_sec": round(
                float(uniq) / max(kwall, 1e-9), 2
            )
            if uniq > 0
            else 0.0,
            "peak_batch_tensor_mb": round(float(s.get("peak_batch_tensor_mb", 0.0)), 3),
            "cache_size": len(self._joint_pair_cache),
        }

    def clear_inference_caches(self) -> None:
        """Clear cross-encoder `(premise, hypothesis)` score cache whenever backbone weights update."""
        self._joint_pair_cache.clear()

    def _load_or_encode_doc_embeddings(self, cache_dir: Path | None) -> np.ndarray:
        if self.backbone_mode != "pretrained":
            return self.encode_texts(self.abstract_blobs, is_query=False, max_length=128)

        digest = hashlib.sha256(
            (
                self.biencoder_model
                + "\n"
                + "\n".join(self.abstract_blobs[:64])
                + f"\n{len(self.abstract_blobs)}"
            ).encode("utf-8")
        ).hexdigest()[:20]
        cache_file = cache_dir / f"bge_docs_{digest}.npz" if cache_dir is not None else None
        if cache_file is not None and cache_file.is_file():
            try:
                loaded = np.load(cache_file)
                d_emb = np.asarray(loaded["doc_emb"], dtype=np.float32)
                if d_emb.shape[0] == len(self.abstract_blobs):
                    return d_emb
            except Exception:
                pass

        doc_emb = self.encode_texts(self.abstract_blobs, is_query=False, max_length=192)
        if cache_file is not None:
            try:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(cache_file, doc_emb=doc_emb)
            except OSError:
                pass
        return doc_emb

    def encode_texts(
        self,
        texts: Sequence[str],
        *,
        is_query: bool = False,
        max_length: int = 160,
    ) -> np.ndarray:
        """Encode texts into L2-normalized float32 embeddings via length-sorted dynamic padding."""
        if not texts:
            return np.zeros((0, self.embed_dim), dtype=np.float32)

        if self.backbone_mode == "tiny_numpy":
            mat = np.zeros((len(texts), self.embed_dim), dtype=np.float32)
            for row_i, txt in enumerate(texts):
                for tok in tokenize(txt):
                    h = int.from_bytes(
                        hashlib.blake2b(tok.encode("utf-8"), digest_size=2).digest(), "little"
                    )
                    mat[row_i, h % self.embed_dim] += 1.0
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            return np.where(norms > 1e-8, mat / np.maximum(norms, 1e-8), 0.0).astype(np.float32)

        import torch

        prefixed = (
            [f"{_BGE_QUERY_PREFIX}{t}" for t in texts]
            if (is_query and self.backbone_mode == "pretrained" and "bge" in self.biencoder_model.lower())
            else list(texts)
        )
        unpadded = _tokenize_pairs_unpadded(self._bi_tok, prefixed, None, max_length=max_length)
        ids_list = unpadded["input_ids"]
        if self.dynamic_batching:
            order = sorted(range(len(prefixed)), key=lambda i: (len(ids_list[i]), prefixed[i]))
        else:
            order = list(range(len(prefixed)))

        out_chunks: list[np.ndarray] = []
        bs = max(32, self.batch_size)
        pad_id = int(getattr(self._bi_tok, "pad_token_id", 0) or 0)
        use_cuda_amp = self.device.startswith("cuda")
        amp_dtype = (
            torch.bfloat16
            if (use_cuda_amp and torch.cuda.is_bf16_supported())
            else torch.float16
        )

        with torch.inference_mode():
            for start in range(0, len(order), bs):
                batch_idx = order[start : start + bs]
                enc_dev, _, _ = _collate_padded_batch(
                    unpadded,
                    batch_idx,
                    pad_token_id=pad_id,
                    dynamic_pad=self.dynamic_batching,
                    pad_to_multiple_of=self.pad_to_multiple_of,
                    max_length=max_length,
                    device=self.device,
                )
                with torch.amp.autocast(
                    device_type="cuda" if use_cuda_amp else "cpu",
                    dtype=amp_dtype if use_cuda_amp else torch.float32,
                    enabled=use_cuda_amp,
                ):
                    cls_vec = self._bi_mod(**enc_dev).last_hidden_state[:, 0].float()
                normed = torch.nn.functional.normalize(cls_vec, p=2, dim=-1)
                out_chunks.append(normed.cpu().numpy().astype(np.float32))

        stacked = np.vstack(out_chunks)
        restored = np.empty_like(stacked)
        for sorted_pos, orig_idx in enumerate(order):
            restored[orig_idx] = stacked[sorted_pos]
        return restored

    def encode_queries_cached(self, queries: Sequence[str]) -> np.ndarray:
        if not queries:
            return np.zeros((0, self.embed_dim), dtype=np.float32)
        share_global = self.backbone_mode == "pretrained"
        missing: list[str] = []
        for q in dict.fromkeys(queries):
            if q in self._query_emb_cache:
                continue
            if share_global:
                g_key = (self.biencoder_model, self.device, True, 128, q)
                g_vec = _FROZEN_BIENCODER_TEXT_CACHE.get(g_key)
                if g_vec is not None:
                    self._query_emb_cache[q] = g_vec
                    continue
            missing.append(q)
        if missing:
            embs = self.encode_texts(missing, is_query=True, max_length=128)
            for q, vec in zip(missing, embs):
                self._query_emb_cache[q] = vec
                if share_global and len(_FROZEN_BIENCODER_TEXT_CACHE) < _MAX_FROZEN_BIENCODER_TEXT_CACHE:
                    _FROZEN_BIENCODER_TEXT_CACHE[
                        (self.biencoder_model, self.device, True, 128, q)
                    ] = vec
        return np.vstack([self._query_emb_cache[q] for q in queries])

    def encode_passages_cached(self, passages: Sequence[str], *, max_length: int = 160) -> np.ndarray:
        if not passages:
            return np.zeros((0, self.embed_dim), dtype=np.float32)
        share_global = self.backbone_mode == "pretrained"
        max_l = int(max_length)
        missing: list[str] = []
        for p in dict.fromkeys(passages):
            if p in self._passage_emb_cache:
                continue
            if share_global:
                g_key = (self.biencoder_model, self.device, False, max_l, p)
                g_vec = _FROZEN_BIENCODER_TEXT_CACHE.get(g_key)
                if g_vec is not None:
                    self._passage_emb_cache[p] = g_vec
                    continue
            missing.append(p)
        if missing:
            embs = self.encode_texts(missing, is_query=False, max_length=max_l)
            for p, vec in zip(missing, embs):
                self._passage_emb_cache[p] = vec
                if share_global and len(_FROZEN_BIENCODER_TEXT_CACHE) < _MAX_FROZEN_BIENCODER_TEXT_CACHE:
                    _FROZEN_BIENCODER_TEXT_CACHE[
                        (self.biencoder_model, self.device, False, max_l, p)
                    ] = vec
        return np.vstack([self._passage_emb_cache[p] for p in passages])

    def score_joint_pairs(
        self,
        pairs: Sequence[tuple[str, str]],
        *,
        max_length: int = 256,
        dynamic_batching: bool | None = None,
        dedup_cache: bool | None = None,
        pad_to_multiple_of: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Score `(premise, hypothesis)` pairs into `(rationale_probs: (N,), stance_probs: (N, 3))`."""
        if not pairs:
            return np.zeros(0, dtype=np.float64), np.zeros((0, 3), dtype=np.float64)

        use_dyn = self.dynamic_batching if dynamic_batching is None else bool(dynamic_batching)
        use_dedup = self.dedup_cache if dedup_cache is None else bool(dedup_cache)
        pad_mult = (
            self.pad_to_multiple_of
            if pad_to_multiple_of is None
            else max(1, int(pad_to_multiple_of))
        )
        cap_len = max(8, int(max_length))

        self.pair_scoring_stats["pair_requests_total"] = (
            int(self.pair_scoring_stats.get("pair_requests_total", 0)) + len(pairs)
        )

        if use_dedup:
            to_score = [p for p in dict.fromkeys(pairs) if p not in self._joint_pair_cache]
            self.pair_scoring_stats["cache_hits"] = (
                int(self.pair_scoring_stats.get("cache_hits", 0)) + (len(pairs) - len(to_score))
            )
        else:
            to_score = list(pairs)

        scored_local: dict[int, tuple[float, np.ndarray]] = {}
        if to_score:
            t_k0 = time.perf_counter()
            self.pair_scoring_stats["unique_pairs_scored"] = (
                int(self.pair_scoring_stats.get("unique_pairs_scored", 0)) + len(to_score)
            )
            if self.backbone_mode == "tiny_numpy":
                r_p, s_p = self.cross_encoder.predict_pairs(to_score)
                for m_idx, p_key in enumerate(to_score):
                    val_pair = (float(r_p[m_idx]), s_p[m_idx].copy())
                    if use_dedup:
                        self._joint_pair_cache[p_key] = val_pair
                    else:
                        scored_local[m_idx] = val_pair
            else:
                import torch

                self.cross_encoder.eval()
                premises_all = [p[0] for p in to_score]
                hypotheses_all = [p[1] for p in to_score]
                unpadded = _tokenize_pairs_unpadded(
                    self._nli_tok,
                    premises_all,
                    hypotheses_all,
                    max_length=cap_len,
                )
                ids_list = unpadded["input_ids"]
                if use_dyn:
                    # Canonical `(token_len, premise, hypothesis)` sort guarantees 100% bit-exact
                    # mini-batch composition and output parity across ANY permutation of `pairs`!
                    order = sorted(
                        range(len(to_score)),
                        key=lambda i: (len(ids_list[i]), to_score[i][0], to_score[i][1]),
                    )
                else:
                    order = list(range(len(to_score)))

                bs = max(32, self.batch_size)
                pad_id = int(getattr(self._nli_tok, "pad_token_id", 0) or 0)
                use_cuda_amp = self.device.startswith("cuda")
                amp_dtype = (
                    torch.bfloat16
                    if (use_cuda_amp and torch.cuda.is_bf16_supported())
                    else torch.float16
                )
                hidden_sz = int(getattr(self.cross_encoder, "hidden_size", 768))
                n_layers = int(
                    getattr(getattr(self.cross_encoder.backbone, "config", None), "num_hidden_layers", 6)
                )
                n_heads = int(
                    getattr(getattr(self.cross_encoder.backbone, "config", None), "num_attention_heads", 12)
                )
                fast_k = bool(getattr(self.cross_encoder, "_fast_kernel_mode", True))
                grad_ctx = torch.inference_mode() if use_dyn else torch.no_grad()

                with grad_ctx:
                    for start in range(0, len(order), bs):
                        b_idx = order[start : start + bs]
                        enc_dev, act_tok, pad_tok = _collate_padded_batch(
                            unpadded,
                            b_idx,
                            pad_token_id=pad_id,
                            dynamic_pad=use_dyn,
                            pad_to_multiple_of=pad_mult,
                            max_length=cap_len,
                            device=self.device,
                        )
                        b_cur = len(b_idx)
                        l_cur = int(enc_dev["input_ids"].shape[1])
                        elem_bytes = 2.0 if use_cuda_amp else 4.0
                        # Live forward tensor footprint: hidden buffers + attention matrices
                        hidden_mult = 2.0 if fast_k else float(n_layers + 2)
                        attn_mult = 1.0 if fast_k else 2.0
                        batch_mb = (
                            (
                                hidden_mult * b_cur * l_cur * hidden_sz
                                + attn_mult * b_cur * n_heads * l_cur * l_cur
                            )
                            * elem_bytes
                            / (1024.0 * 1024.0)
                        )
                        if batch_mb > float(self.pair_scoring_stats.get("peak_batch_tensor_mb", 0.0)):
                            self.pair_scoring_stats["peak_batch_tensor_mb"] = batch_mb

                        self.pair_scoring_stats["forward_batches"] = (
                            int(self.pair_scoring_stats.get("forward_batches", 0)) + 1
                        )
                        self.pair_scoring_stats["actual_tokens"] = (
                            int(self.pair_scoring_stats.get("actual_tokens", 0)) + act_tok
                        )
                        self.pair_scoring_stats["padded_tokens"] = (
                            int(self.pair_scoring_stats.get("padded_tokens", 0)) + pad_tok
                        )
                        self.pair_scoring_stats["fixed256_equiv_tokens"] = (
                            int(self.pair_scoring_stats.get("fixed256_equiv_tokens", 0))
                            + b_cur * cap_len
                        )

                        with torch.amp.autocast(
                            device_type="cuda" if use_cuda_amp else "cpu",
                            dtype=amp_dtype if use_cuda_amp else torch.float32,
                            enabled=use_cuda_amp,
                        ):
                            out = self.cross_encoder(**enc_dev)
                            r_probs = torch.sigmoid(out["rationale_logits"].float()).cpu().numpy()
                            s_probs = (
                                torch.softmax(out["stance_logits"].float(), dim=-1).cpu().numpy()
                            )
                        for pos_in_b, m_idx in enumerate(b_idx):
                            row_s = s_probs[pos_in_b].astype(np.float64)
                            row_s /= max(float(np.sum(row_s)), 1e-12)
                            val_pair = (float(r_probs[pos_in_b]), row_s)
                            if use_dedup:
                                self._joint_pair_cache[to_score[m_idx]] = val_pair
                            else:
                                scored_local[m_idx] = val_pair

            self.pair_scoring_stats["kernel_wall_time_s"] = (
                float(self.pair_scoring_stats.get("kernel_wall_time_s", 0.0))
                + (time.perf_counter() - t_k0)
            )

        if use_dedup:
            rat_arr = np.array([self._joint_pair_cache[p][0] for p in pairs], dtype=np.float64)
            st_arr = np.vstack([self._joint_pair_cache[p][1] for p in pairs])
        else:
            rat_arr = np.array([scored_local[i][0] for i in range(len(pairs))], dtype=np.float64)
            st_arr = np.vstack([scored_local[i][1] for i in range(len(pairs))])
        return rat_arr, st_arr

    score_pairs = score_joint_pairs

    def _resolve_doc_key(self, raw_doc_id: Any) -> Any | None:
        if raw_doc_id in self.doc_sent_spans:
            return raw_doc_id
        s_id = str(raw_doc_id)
        if s_id in self.doc_sent_spans:
            return s_id
        if s_id.isdigit() and int(s_id) in self.doc_sent_spans:
            return int(s_id)
        return None

    def retrieve_stage1_docs(self, claim: str, *, top_m: int = 5) -> list[Any]:
        """Stage 1 hybrid document retrieval fusing `BGE-small` dense cosine + `BM25` + `Entity` RRF."""
        q_vec = self.encode_queries_cached([claim])[0]
        dense_cos = np.clip(self.doc_embeddings @ q_vec, -1.0, 1.0).astype(np.float64)
        bm25_sc = self.doc_bm25.score_indexed(claim)
        ent_sc = self.doc_entity_idx.overlap_scores(claim)
        rrf = _reciprocal_rank_fusion(
            [bm25_sc, np.maximum(0.0, dense_cos), ent_sc],
            rrf_k=60,
            weights=[1.35, 1.25, 0.35],
        )
        bm25_max = float(np.max(bm25_sc)) if bm25_sc.size > 0 else 0.0
        bm25_rel = (bm25_sc / bm25_max) if bm25_max > 0.0 else np.zeros_like(bm25_sc)
        combined = (
            0.42 * bm25_rel
            + 0.43 * np.maximum(0.0, dense_cos)
            + 0.15 * (rrf / ((1.35 + 1.25 + 0.35) / 61.0))
        )
        m = max(1, min(int(top_m), len(self.doc_ids)))
        order = np.lexsort((-dense_cos, -bm25_sc, -combined))[:m]
        return [self.doc_ids[int(i)] for i in order]

    def _score_sentences_stage1(
        self,
        claim: str,
        sentences: Sequence[str],
        *,
        title: str = "",
    ) -> np.ndarray:
        clean = [str(s).strip() for s in sentences if str(s).strip()]
        if not clean:
            return np.zeros(0, dtype=np.float64)
        q_vec = self.encode_queries_cached([claim])[0]
        ctx = [_clean_contextual_sentence(title, s) for s in clean]
        s_embs = self.encode_passages_cached(ctx, max_length=160)
        dense_cos = np.clip(s_embs @ q_vec, -1.0, 1.0).astype(np.float64)
        bm25_norm = np.maximum(
            self.sent_bm25.normalized_scores(claim, clean),
            BM25(clean).score_indexed_normalized(claim),
        )
        return 0.58 * np.maximum(0.0, dense_cos) + 0.42 * bm25_norm

    @staticmethod
    def _compose_stance_features(
        ctx_stance_prob: np.ndarray,
        sent_stance_probs: np.ndarray,
        rat_probs: np.ndarray,
        rel_scores: np.ndarray,
        bm25_norm: np.ndarray,
        dense_cos: np.ndarray,
    ) -> np.ndarray:
        """Build 8-dim stance feature vector combining abstract-context & sentence-level neural scores."""
        feat = np.zeros(8, dtype=np.float64)
        if rat_probs.size == 0 or sent_stance_probs.shape[0] == 0:
            feat[2] = 2.0
            feat[7] = 1.0
            return feat

        c_clipped = np.clip(ctx_stance_prob, 1e-5, 1.0 - 1e-5)
        feat[0] = float(math.log(float(c_clipped[0])))
        feat[1] = float(math.log(float(c_clipped[1])))
        feat[2] = float(math.log(float(c_clipped[2])))

        order = np.argsort(-rel_scores, kind="stable")
        top = order[: min(3, len(order))]
        w_raw = np.maximum(rat_probs[top], 1e-3)
        w = w_raw / float(np.sum(w_raw))

        feat[3] = float(np.sum(w * sent_stance_probs[top, 0]))
        feat[4] = float(np.sum(w * sent_stance_probs[top, 1]))
        feat[5] = float(np.max(rat_probs[top]))
        feat[6] = float(
            0.55 * max(0.0, float(np.max(dense_cos[top])))
            + 0.45 * float(np.max(bm25_norm[top]))
        )
        feat[7] = 0.0
        return feat

    def _open_claim_bundle(
        self,
        claim: str,
        *,
        doc_top_m: int = 5,
        nli_top_s: int = 24,
    ) -> dict[str, Any]:
        top_docs = self.retrieve_stage1_docs(claim, top_m=doc_top_m)
        gids: list[int] = []
        for did in top_docs:
            lo, hi = self.doc_sent_spans[did]
            gids.extend(range(lo, hi))
        if not gids:
            empty_f = self._compose_stance_features(
                np.array([0.05, 0.05, 0.90]),
                np.zeros((0, 3)),
                np.zeros(0),
                np.zeros(0),
                np.zeros(0),
                np.zeros(0),
            )
            return {
                "top_docs": top_docs,
                "ranked_gids": [],
                "rel_scores": np.zeros(0),
                "rat_probs": np.zeros(0),
                "stance_probs": np.zeros((0, 3)),
                "feat": empty_f,
            }

        q_vec = self.encode_queries_cached([claim])[0]
        ctx_texts = [self.all_sent_contextual[g] for g in gids]
        s_embs = self.encode_passages_cached(ctx_texts, max_length=160)
        dense_cos = np.clip(s_embs @ q_vec, -1.0, 1.0).astype(np.float64)
        bm25_norm = self.sent_bm25.score_indexed_normalized(claim, gids)
        bm25_raw = self.sent_bm25.score_indexed(claim, gids)
        bm25_max = float(np.max(bm25_raw)) if bm25_raw.size > 0 else 0.0
        bm25_rel = (bm25_raw / bm25_max) if bm25_max > 0.0 else np.zeros_like(bm25_raw)
        stage1_rel = 0.55 * np.maximum(0.0, dense_cos) + 0.45 * np.maximum(bm25_norm, 0.5 * bm25_rel)

        pre_order = np.argsort(-stage1_rel, kind="stable")[: min(int(nli_top_s), len(gids))]
        sel_gids = [gids[int(i)] for i in pre_order]
        rat_probs, s_probs = self.score_joint_pairs(
            [(self.all_sent_contextual[g], claim) for g in sel_gids],
            max_length=256,
        )
        non_nei = 1.0 - s_probs[:, 2]
        rel_scores = 0.58 * rat_probs + 0.18 * non_nei + 0.24 * stage1_rel[pre_order]
        rerank_order = np.argsort(-rel_scores, kind="stable")

        ordered_gids = [sel_gids[int(i)] for i in rerank_order]
        ordered_rel = rel_scores[rerank_order]
        ordered_rat = rat_probs[rerank_order]
        ordered_st = s_probs[rerank_order]
        ordered_bm25 = bm25_norm[pre_order][rerank_order]
        ordered_dense = dense_cos[pre_order][rerank_order]

        # Build coherent abstract rationale context from the best retrieved document
        best_doc = self.sent_to_doc[ordered_gids[0]][0]
        doc_chosen = [
            g for g, rp in zip(ordered_gids[:6], ordered_rat[:6])
            if self.sent_to_doc[g][0] == best_doc and (rp >= 0.20 or g == ordered_gids[0])
        ][:3]
        doc_chosen_sorted = sorted(doc_chosen)
        best_title = str(self.corpus[best_doc].get("title", ""))
        ctx_blob = _clean_contextual_sentence(
            best_title,
            " ".join(self.all_sentences[g] for g in doc_chosen_sorted),
        )
        _, ctx_st = self.score_joint_pairs([(ctx_blob, claim)], max_length=256)

        feat = self._compose_stance_features(
            ctx_st[0],
            ordered_st,
            ordered_rat,
            ordered_rel,
            ordered_bm25,
            ordered_dense,
        )
        return {
            "top_docs": top_docs,
            "ranked_gids": ordered_gids,
            "rel_scores": ordered_rel,
            "rat_probs": ordered_rat,
            "stance_probs": ordered_st,
            "ctx_stance_prob": ctx_st[0],
            "feat": feat,
        }

    def _candidate_sentences_bundle(
        self,
        claim: str,
        sentences: Sequence[str],
        *,
        title: str = "",
        nli_top_s: int = 24,
    ) -> dict[str, Any]:
        clean = [str(s).strip() for s in sentences if str(s).strip()]
        if not clean:
            empty_f = self._compose_stance_features(
                np.array([0.05, 0.05, 0.90]),
                np.zeros((0, 3)),
                np.zeros(0),
                np.zeros(0),
                np.zeros(0),
                np.zeros(0),
            )
            return {
                "ranked_indices": [],
                "rel_scores": np.zeros(0),
                "rat_probs": np.zeros(0),
                "stance_probs": np.zeros((0, 3)),
                "feat": empty_f,
            }

        q_vec = self.encode_queries_cached([claim])[0]
        contextual = [_clean_contextual_sentence(title, s) for s in clean]
        s_embs_all = self.encode_passages_cached(contextual, max_length=160)
        dense_all = np.clip(s_embs_all @ q_vec, -1.0, 1.0).astype(np.float64)
        bm25_norm_all = np.maximum(
            self.sent_bm25.normalized_scores(claim, clean),
            BM25(clean).score_indexed_normalized(claim),
        )
        stage1_all = 0.58 * np.maximum(0.0, dense_all) + 0.42 * bm25_norm_all

        if len(clean) <= nli_top_s:
            pre_idx = list(range(len(clean)))
        else:
            pre_idx = [int(i) for i in np.argsort(-stage1_all, kind="stable")[:nli_top_s]]

        dense_cos = dense_all[pre_idx]
        bm25_norm = bm25_norm_all[pre_idx]
        stage1_sub = stage1_all[pre_idx]

        rat_probs, s_probs = self.score_joint_pairs(
            [(contextual[i], claim) for i in pre_idx],
            max_length=256,
        )
        non_nei = 1.0 - s_probs[:, 2]
        rel_scores = 0.58 * rat_probs + 0.18 * non_nei + 0.24 * stage1_sub
        order = np.argsort(-rel_scores, kind="stable")

        ranked_indices = [pre_idx[int(i)] for i in order]
        if len(ranked_indices) < len(clean):
            seen = set(ranked_indices)
            for idx in np.argsort(-stage1_all, kind="stable"):
                ix = int(idx)
                if ix not in seen:
                    ranked_indices.append(ix)

        ordered_rel = rel_scores[order]
        ordered_rat = rat_probs[order]
        ordered_st = s_probs[order]
        ordered_bm25 = bm25_norm[order]
        ordered_dense = dense_cos[order]

        chosen_local = [
            ranked_indices[k]
            for k in range(min(3, len(ordered_rat)))
            if k == 0 or ordered_rat[k] >= 0.20
        ]
        ctx_blob = _clean_contextual_sentence(
            title,
            " ".join(clean[i] for i in sorted(chosen_local)),
        )
        _, ctx_st = self.score_joint_pairs([(ctx_blob, claim)], max_length=256)

        feat = self._compose_stance_features(
            ctx_st[0],
            ordered_st,
            ordered_rat,
            ordered_rel,
            ordered_bm25,
            ordered_dense,
        )
        return {
            "ranked_indices": ranked_indices,
            "rel_scores": ordered_rel,
            "rat_probs": ordered_rat,
            "stance_probs": ordered_st,
            "ctx_stance_prob": ctx_st[0],
            "feat": feat,
        }

    def prewarm_stage1_mining(
        self,
        claims: Sequence[Mapping[str, Any]],
        *,
        top_m: int = 5,
    ) -> None:
        """Batch-encode queries & candidate sentences for `mine_scifact_multitask_examples`."""
        if not claims:
            return
        claim_strs = [str(c.get("claim", "")).strip() for c in claims if str(c.get("claim", "")).strip()]
        self.encode_queries_cached(claim_strs)
        touched_gids: list[int] = []
        for c in claims:
            c_str = str(c.get("claim", "")).strip()
            if not c_str:
                continue
            for did in self.retrieve_stage1_docs(c_str, top_m=top_m):
                lo, hi = self.doc_sent_spans[did]
                touched_gids.extend(range(lo, hi))
            ev = c.get("evidence") or {}
            for raw_did in [*list(ev.keys()), *(c.get("cited_doc_ids") or ())]:
                d_key = self._resolve_doc_key(raw_did)
                if d_key is not None:
                    lo, hi = self.doc_sent_spans[d_key]
                    touched_gids.extend(range(lo, hi))
        if touched_gids:
            uniq_ctx = [self.all_sent_contextual[g] for g in dict.fromkeys(touched_gids)]
            self.encode_passages_cached(uniq_ctx, max_length=160)

    def prewarm_scifact_claims(
        self,
        claims: Sequence[Mapping[str, Any]],
        *,
        doc_top_m: int = 5,
        nli_top_s: int = 24,
        official_max_cand_docs: int = 4,
        include_candidate_abstracts: bool = False,
    ) -> None:
        """Single-pass deduplicated Wave-A (sentences) + Wave-B (contexts) prewarm across a SciFact split."""
        if not claims or not self.dedup_cache:
            return
        claim_strs = [str(c["claim"]) for c in claims]
        self.encode_queries_cached(claim_strs)

        max_m = max(int(doc_top_m), int(official_max_cand_docs))
        touched_gids: list[int] = []
        per_claim_open: list[tuple[str, list[Any], list[int]]] = []
        per_claim_off_docs: list[tuple[str, list[Any]]] = []
        per_claim_cand_docs: list[tuple[str, list[Any]]] = []
        wave_a_pairs: list[tuple[str, str]] = []

        for c in claims:
            c_str = str(c["claim"])
            top_all = self.retrieve_stage1_docs(c_str, top_m=max_m)
            top_open = top_all[: max(1, min(int(doc_top_m), len(top_all)))]
            top_off = (
                top_all[: min(int(official_max_cand_docs), len(top_all))]
                if official_max_cand_docs > 0
                else []
            )
            gids_open: list[int] = []
            for did in top_open:
                lo, hi = self.doc_sent_spans[did]
                gids_open.extend(range(lo, hi))
            per_claim_open.append((c_str, top_open, gids_open))
            per_claim_off_docs.append((c_str, top_off))
            touched_gids.extend(gids_open)

            for did in top_off:
                lo, hi = self.doc_sent_spans[did]
                touched_gids.extend(range(lo, hi))
                for g in range(lo, hi):
                    wave_a_pairs.append((self.all_sent_contextual[g], c_str))

            ev = c.get("evidence") or {}
            cited_list = list(c.get("cited_doc_ids") or ())
            for raw_did in [*list(ev.keys()), *cited_list]:
                d_key = self._resolve_doc_key(raw_did)
                if d_key is not None:
                    lo, hi = self.doc_sent_spans[d_key]
                    touched_gids.extend(range(lo, hi))
                    for g in range(lo, hi):
                        wave_a_pairs.append((self.all_sent_contextual[g], c_str))

            if include_candidate_abstracts:
                cand_dkeys: list[Any] = []
                if ev:
                    for raw_did in ev.keys():
                        dk = self._resolve_doc_key(raw_did)
                        if dk is not None:
                            cand_dkeys.append(dk)
                else:
                    raw_nei = list(cited_list) if cited_list else (top_open[:1] if top_open else [])
                    for raw_did in raw_nei:
                        dk = self._resolve_doc_key(raw_did)
                        if dk is not None:
                            cand_dkeys.append(dk)
                for dk in cand_dkeys:
                    lo, hi = self.doc_sent_spans[dk]
                    touched_gids.extend(range(lo, hi))
                    for g in range(lo, hi):
                        wave_a_pairs.append((self.all_sent_contextual[g], c_str))
                per_claim_cand_docs.append((c_str, cand_dkeys))

        if touched_gids:
            uniq_ctx = [self.all_sent_contextual[g] for g in dict.fromkeys(touched_gids)]
            self.encode_passages_cached(uniq_ctx, max_length=160)

        open_sel_records: list[tuple[str, list[int], np.ndarray]] = []
        for c_str, _, gids_open in per_claim_open:
            if not gids_open:
                continue
            q_vec = self._query_emb_cache[c_str]
            s_embs = np.vstack(
                [self._passage_emb_cache[self.all_sent_contextual[g]] for g in gids_open]
            )
            dense_cos = np.clip(s_embs @ q_vec, -1.0, 1.0).astype(np.float64)
            bm25_norm = self.sent_bm25.score_indexed_normalized(c_str, gids_open)
            bm25_raw = self.sent_bm25.score_indexed(c_str, gids_open)
            bm25_max = float(np.max(bm25_raw)) if bm25_raw.size > 0 else 0.0
            bm25_rel = (bm25_raw / bm25_max) if bm25_max > 0.0 else np.zeros_like(bm25_raw)
            stage1_rel = 0.55 * np.maximum(0.0, dense_cos) + 0.45 * np.maximum(
                bm25_norm, 0.5 * bm25_rel
            )
            pre_order = np.argsort(-stage1_rel, kind="stable")[: min(int(nli_top_s), len(gids_open))]
            sel_gids = [gids_open[int(i)] for i in pre_order]
            for g in sel_gids:
                wave_a_pairs.append((self.all_sent_contextual[g], c_str))
            open_sel_records.append((c_str, sel_gids, stage1_rel[pre_order]))

        # Wave A: Score every unique `(contextual_sentence, claim)` pair across Official F1,
        # Oracle Ranking, 3-Way Stance, and Mondrian Conformal ONCE!
        if wave_a_pairs:
            self.score_joint_pairs(wave_a_pairs, max_length=256)

        # Wave B: Construct & deduplicate all `(rationale_context, claim)` pairs across Official F1,
        # Open-Corpus 3-Way Stance, and Candidate Conformal so identical contexts score ONCE!
        wave_b_ctx_pairs: list[tuple[str, str]] = []
        for c_str, sel_gids, s1_sub in open_sel_records:
            rat_p = np.array(
                [self._joint_pair_cache[(self.all_sent_contextual[g], c_str)][0] for g in sel_gids],
                dtype=np.float64,
            )
            st_p = np.vstack(
                [self._joint_pair_cache[(self.all_sent_contextual[g], c_str)][1] for g in sel_gids]
            )
            rel_sc = 0.58 * rat_p + 0.18 * (1.0 - st_p[:, 2]) + 0.24 * s1_sub
            r_ord = np.argsort(-rel_sc, kind="stable")
            ord_gids = [sel_gids[int(i)] for i in r_ord]
            ord_rat = rat_p[r_ord]
            best_doc = self.sent_to_doc[ord_gids[0]][0]
            doc_chosen = sorted(
                [
                    g
                    for g, rp in zip(ord_gids[:6], ord_rat[:6])
                    if self.sent_to_doc[g][0] == best_doc and (rp >= 0.20 or g == ord_gids[0])
                ][:3]
            )
            best_title = str(self.corpus[best_doc].get("title", ""))
            open_ctx = _clean_contextual_sentence(
                best_title,
                " ".join(self.all_sentences[g] for g in doc_chosen),
            )
            wave_b_ctx_pairs.append((open_ctx, c_str))

        for c_str, top_off in per_claim_off_docs:
            for did in top_off:
                lo, hi = self.doc_sent_spans[did]
                if lo >= hi:
                    continue
                gids_d = list(range(lo, hi))
                rat_d = np.array(
                    [self._joint_pair_cache[(self.all_sent_contextual[g], c_str)][0] for g in gids_d],
                    dtype=np.float64,
                )
                top_local = sorted(
                    int(i)
                    for i in np.argsort(-rat_d, kind="stable")[:3]
                    if float(rat_d[int(i)]) >= 0.20 or int(i) == int(np.argmax(rat_d))
                )[:3]
                title_d = str(self.corpus[did].get("title", ""))
                sents_d = [str(s) for s in self.corpus[did].get("abstract", ())]
                off_ctx = _clean_contextual_sentence(
                    title_d,
                    " ".join(sents_d[i] for i in top_local),
                )
                wave_b_ctx_pairs.append((off_ctx, c_str))

        for c_str, cand_dkeys in per_claim_cand_docs:
            q_vec = self._query_emb_cache[c_str]
            for dk in cand_dkeys:
                doc = self.corpus[dk]
                title_c = str(doc.get("title", ""))
                clean_c = [str(s).strip() for s in doc.get("abstract", ()) if str(s).strip()]
                if not clean_c:
                    continue
                ctx_c = [_clean_contextual_sentence(title_c, s) for s in clean_c]
                s_embs_c = np.vstack([self._passage_emb_cache[ct] for ct in ctx_c])
                dense_c = np.clip(s_embs_c @ q_vec, -1.0, 1.0).astype(np.float64)
                bm25_c = np.maximum(
                    self.sent_bm25.normalized_scores(c_str, clean_c),
                    BM25(clean_c).score_indexed_normalized(c_str),
                )
                stage1_c = 0.58 * np.maximum(0.0, dense_c) + 0.42 * bm25_c
                pre_c = (
                    list(range(len(clean_c)))
                    if len(clean_c) <= nli_top_s
                    else [int(i) for i in np.argsort(-stage1_c, kind="stable")[:nli_top_s]]
                )
                rat_c = np.array([self._joint_pair_cache[(ctx_c[i], c_str)][0] for i in pre_c])
                st_c = np.vstack([self._joint_pair_cache[(ctx_c[i], c_str)][1] for i in pre_c])
                rel_c = 0.58 * rat_c + 0.18 * (1.0 - st_c[:, 2]) + 0.24 * stage1_c[pre_c]
                ord_c = np.argsort(-rel_c, kind="stable")
                ranked_c = [pre_c[int(i)] for i in ord_c]
                chosen_c = [
                    ranked_c[k]
                    for k in range(min(3, len(ord_c)))
                    if k == 0 or rat_c[int(ord_c[k])] >= 0.20
                ]
                cand_ctx = _clean_contextual_sentence(
                    title_c,
                    " ".join(clean_c[i] for i in sorted(chosen_c)),
                )
                wave_b_ctx_pairs.append((cand_ctx, c_str))

        if wave_b_ctx_pairs:
            self.score_joint_pairs(wave_b_ctx_pairs, max_length=256)

    def prewarm_candidate_items(
        self,
        items: Sequence[Mapping[str, Any]],
        *,
        nli_top_s: int = 24,
    ) -> None:
        """Batch-encode and batch-score an entire candidate-verification dataset on GPU/CPU."""
        if not items or not self.dedup_cache:
            return
        claims = [str(it["claim"]) for it in items]
        self.encode_queries_cached(claims)

        all_ctx_sents: list[str] = []
        prepared: list[tuple[str, str, list[str], list[str]]] = []
        for it in items:
            c_str = str(it["claim"])
            title = str(it.get("title", ""))
            clean = [str(s).strip() for s in it["evidence_sents"] if str(s).strip()]
            ctx = [_clean_contextual_sentence(title, s) for s in clean]
            prepared.append((c_str, title, clean, ctx))
            all_ctx_sents.extend(ctx)

        if all_ctx_sents:
            self.encode_passages_cached(all_ctx_sents, max_length=160)

        sent_pairs: list[tuple[str, str]] = []
        for c_str, _, clean, ctx in prepared:
            if not clean:
                continue
            if len(clean) <= nli_top_s:
                for ct in ctx:
                    sent_pairs.append((ct, c_str))
            else:
                q_vec = self._query_emb_cache[c_str]
                s_embs = np.vstack([self._passage_emb_cache[ct] for ct in ctx])
                dense_all = np.clip(s_embs @ q_vec, -1.0, 1.0).astype(np.float64)
                bm25_norm_all = np.maximum(
                    self.sent_bm25.normalized_scores(c_str, clean),
                    BM25(clean).score_indexed_normalized(c_str),
                )
                stage1_all = 0.58 * np.maximum(0.0, dense_all) + 0.42 * bm25_norm_all
                top_i = np.argsort(-stage1_all, kind="stable")[:nli_top_s]
                for idx in top_i:
                    sent_pairs.append((ctx[int(idx)], c_str))

        if sent_pairs:
            self.score_joint_pairs(sent_pairs, max_length=256)

        # Second batched pass: prewarm the exact selected rationale contexts across all items!
        ctx_pairs: list[tuple[str, str]] = []
        for c_str, title, clean, ctx in prepared:
            if not clean:
                continue
            q_vec = self._query_emb_cache[c_str]
            s_embs = np.vstack([self._passage_emb_cache[ct] for ct in ctx])
            dense_all = np.clip(s_embs @ q_vec, -1.0, 1.0).astype(np.float64)
            bm25_norm_all = np.maximum(
                self.sent_bm25.normalized_scores(c_str, clean),
                BM25(clean).score_indexed_normalized(c_str),
            )
            stage1_all = 0.58 * np.maximum(0.0, dense_all) + 0.42 * bm25_norm_all
            pre_idx = (
                list(range(len(clean)))
                if len(clean) <= nli_top_s
                else [int(i) for i in np.argsort(-stage1_all, kind="stable")[:nli_top_s]]
            )
            rat_p = np.array([self._joint_pair_cache[(ctx[i], c_str)][0] for i in pre_idx])
            st_p = np.vstack([self._joint_pair_cache[(ctx[i], c_str)][1] for i in pre_idx])
            rel = 0.58 * rat_p + 0.18 * (1.0 - st_p[:, 2]) + 0.24 * stage1_all[pre_idx]
            order = np.argsort(-rel, kind="stable")
            ranked = [pre_idx[int(i)] for i in order]
            chosen = [
                ranked[k]
                for k in range(min(3, len(order)))
                if k == 0 or rat_p[int(order[k])] >= 0.20
            ]
            ctx_blob = _clean_contextual_sentence(
                title,
                " ".join(clean[i] for i in sorted(chosen)),
            )
            ctx_pairs.append((ctx_blob, c_str))

        if ctx_pairs:
            self.score_joint_pairs(ctx_pairs, max_length=256)

    def _prepare_conflict_units(
        self,
        claim: str,
        passages_or_sentences: Sequence[str],
    ) -> tuple[list[str], bool]:
        raw_units = [str(u).strip() for u in passages_or_sentences if str(u).strip()]
        if len(raw_units) == 1:
            doc_parts = [d.strip() for d in _DOC_SPLIT_RE.split(raw_units[0]) if d.strip()]
            if len(doc_parts) >= 2:
                units = doc_parts
                has_multi_passage = True
            else:
                units = [s.strip() for s in segment_protocol_sentences(raw_units[0]) if s.strip()]
                has_multi_passage = False
        else:
            units = raw_units
            avg_words = float(np.mean([len(u.split()) for u in units])) if units else 0.0
            has_doc_headers = sum(1 for u in units if u.lower().startswith("document")) >= 2
            has_multi_passage = has_doc_headers or (len(units) <= 8 and avg_words >= 12.0)

        if len(units) < 2:
            return units, has_multi_passage

        q_vec = self.encode_queries_cached([claim])[0]
        prepared: list[str] = []
        for u in units:
            sents = [s.strip() for s in segment_protocol_sentences(u) if s.strip()]
            if len(sents) <= 2:
                prepared.append(u)
            else:
                embs = self.encode_passages_cached(sents, max_length=160)
                sims = embs @ q_vec
                top2 = sorted(int(i) for i in np.argsort(-sims, kind="stable")[:2])
                prepared.append(" ".join(sents[i] for i in top2))
        return prepared, has_multi_passage

    def prewarm_conflict_cases(
        self,
        cases: Sequence[tuple[str, list[str], Any]],
    ) -> None:
        """Batch-encode and batch-score both unit-claim and cross-unit conflict pairs."""
        if not cases or not self.dedup_cache:
            return
        self.encode_queries_cached([c for c, _, _ in cases])
        unit_claim_pairs: list[tuple[str, str]] = []
        prepared_cases: list[tuple[str, list[str]]] = []
        for claim, raw_passages, _ in cases:
            units, _ = self._prepare_conflict_units(claim, raw_passages)
            if len(units) < 2:
                continue
            prepared_cases.append((claim, units))
            for u in units:
                unit_claim_pairs.append((u, claim))

        if unit_claim_pairs:
            self.score_joint_pairs(unit_claim_pairs, max_length=256)

        cross_unit_pairs: list[tuple[str, str]] = []
        for claim, units in prepared_cases:
            rat_u = np.array([self._joint_pair_cache[(u, claim)][0] for u in units])
            top_u = [int(i) for i in np.argsort(-rat_u, kind="stable")[: min(4, len(units))]]
            for a_idx in range(len(top_u)):
                for b_idx in range(a_idx + 1, len(top_u)):
                    ua = units[top_u[a_idx]]
                    ub = units[top_u[b_idx]]
                    cross_unit_pairs.append((ua, ub))
                    cross_unit_pairs.append((ub, ua))

        if cross_unit_pairs:
            self.score_joint_pairs(cross_unit_pairs, max_length=256)

    def prewarm_mcq_items(self, mcq_items: Sequence[Mapping[str, Any]]) -> None:
        """Batch-encode and batch-score MCQ option discrimination items."""
        if not mcq_items or not self.dedup_cache:
            return
        questions = [
            str(it["question"]).strip()
            for it in mcq_items
            if str(it.get("question", "")).strip()
        ]
        self.encode_queries_cached(questions)

        all_sents: list[str] = []
        all_opts: list[str] = []
        for it in mcq_items:
            sents = [str(s).strip() for s in it["sentences"] if str(s).strip()]
            all_sents.extend(sents)
            all_opts.append(str(it["ideal"]).strip())
            all_opts.extend(str(d).strip() for d in it["distractors"] if str(d).strip())

        if all_sents or all_opts:
            self.encode_passages_cached([*all_sents, *all_opts], max_length=160)

        sent_q_pairs: list[tuple[str, str]] = []
        for it in mcq_items:
            q = str(it["question"]).strip()
            sents = [str(s).strip() for s in it["sentences"] if str(s).strip()]
            if q and len(sents) > 3:
                for s in sents:
                    sent_q_pairs.append((s, q))
        if sent_q_pairs:
            self.score_joint_pairs(sent_q_pairs, max_length=256)

        premises: list[str] = []
        opt_pairs: list[tuple[str, str]] = []
        for it in mcq_items:
            q = str(it["question"]).strip()
            ideal = str(it["ideal"]).strip()
            dists = [str(d).strip() for d in it["distractors"] if str(d).strip()]
            sents = [str(s).strip() for s in it["sentences"] if str(s).strip()]
            if not q or not ideal or not dists or not sents:
                continue
            prem = self._select_mcq_premise(q, sents)
            premises.append(prem)
            for opt in [ideal, *dists]:
                hyp = f"{q} Proposed answer: {opt}" if q.endswith("?") else f"{q.rstrip('.')} -- {opt}"
                opt_pairs.append((prem, hyp))

        if premises:
            self.encode_passages_cached(premises, max_length=224)
        if opt_pairs:
            self.score_joint_pairs(opt_pairs, max_length=256)

    def _select_mcq_premise(self, question: str, clean_sents: Sequence[str]) -> str:
        if len(clean_sents) <= 3:
            return " ".join(clean_sents)
        q_vec = self.encode_queries_cached([question])[0]
        s_embs = self.encode_passages_cached(clean_sents, max_length=160)
        dense_sim = np.clip(s_embs @ q_vec, -1.0, 1.0).astype(np.float64)
        rat_p, _ = self.score_joint_pairs([(s, question) for s in clean_sents], max_length=256)
        comb = 0.50 * rat_p + 0.50 * np.maximum(0.0, dense_sim)
        top_idx = sorted(int(i) for i in np.argsort(-comb, kind="stable")[:3])
        return " ".join(clean_sents[i] for i in top_idx)

    def score_bilateral_conflict(
        self,
        claim: str,
        passages_or_sentences: Sequence[str],
    ) -> dict[str, Any]:
        """Compute Rationale-Gated Directional Bilateral Cross-Passage Conflict Score.

        Combines:
          1. Rationale-gated claim opposition `min(r_i * P_sup(u_i, claim), r_j * P_con(u_j, claim))`
             modulated by mutual cross-unit contradiction `max(P_con(u_i -> u_j), P_con(u_j -> u_i))`.
          2. Mutual cross-passage contradiction `min(anchor_i, rel_j) * P_mutual_contra(u_i, u_j)`
             when two distinct claim-grounded passages assert mutually contradictory answers.
        """
        units, has_multi_passage = self._prepare_conflict_units(claim, passages_or_sentences)
        if len(units) < 2:
            return {
                "conflict_score": 0.0,
                "is_conflict": False,
                "max_support_prob": 0.0,
                "max_contradict_prob": 0.0,
                "n_units": len(units),
            }

        rat_u, st_u = self.score_joint_pairs([(u, claim) for u in units], max_length=256)
        p_sup = st_u[:, 0]
        p_con = st_u[:, 1]

        q_toks = [
            t
            for t in dict.fromkeys(tokenize(claim))
            if t not in _NEGATION_TOKENS and t not in {"proposed", "answer"}
        ]
        q_idfs = np.array(
            [self.sent_bm25.idf.get(t, self.sent_bm25.default_idf) for t in q_toks],
            dtype=np.float64,
        )
        q_tot_idf = float(np.sum(q_idfs)) if q_idfs.size > 0 else 1.0
        idf_cov = np.zeros(len(units), dtype=np.float64)
        explicit_opp_cue = np.zeros(len(units), dtype=np.float64)
        for idx_u, u in enumerate(units):
            u_set = set(tokenize(u))
            if q_toks and u_set:
                matched_idf = sum(
                    float(q_idfs[qi]) for qi, qt in enumerate(q_toks) if qt in u_set
                )
                idf_cov[idx_u] = matched_idf / q_tot_idf
            neg_xor, _, _, dir_opp = _directional_interaction(claim, u)
            explicit_opp_cue[idx_u] = min(1.0, 0.55 * neg_xor + 0.60 * min(1.0, dir_opp))

        top_u = [int(i) for i in np.argsort(-rat_u, kind="stable")[: min(4, len(units))]]
        cross_pairs: list[tuple[str, str]] = []
        cross_keys: list[tuple[int, int]] = []
        if has_multi_passage:
            for a_pos in range(len(top_u)):
                for b_pos in range(a_pos + 1, len(top_u)):
                    ia, ib = top_u[a_pos], top_u[b_pos]
                    cross_pairs.append((units[ia], units[ib]))
                    cross_pairs.append((units[ib], units[ia]))
                    cross_keys.append((ia, ib))

        mutual_contra: dict[tuple[int, int], float] = {}
        if cross_pairs:
            _, cross_st = self.score_joint_pairs(cross_pairs, max_length=256)
            for k_idx, (ia, ib) in enumerate(cross_keys):
                mc = max(float(cross_st[2 * k_idx, 1]), float(cross_st[2 * k_idx + 1, 1]))
                mutual_contra[(ia, ib)] = mc
                mutual_contra[(ib, ia)] = mc

        rel_u = 0.65 * rat_u + 0.35 * idf_cov
        best_score = 0.0
        n_u = len(units)

        for i in range(n_u):
            if not has_multi_passage and idf_cov[i] < 0.35:
                continue
            sup_eff = float(rat_u[i] * p_sup[i])
            anchor_i = max(sup_eff, 0.85 * float(rel_u[i] * idf_cov[i]))
            for j in range(n_u):
                if i == j:
                    continue
                if has_multi_passage:
                    con_eff = float(rat_u[j] * p_con[j])
                    mc = mutual_contra.get((i, j), 0.0)
                    claim_opp = min(sup_eff, con_eff) * (0.45 + 0.55 * mc)
                    mutual_opp = (
                        0.85 * min(anchor_i, float(rel_u[j])) * mc
                        if (idf_cov[i] >= 0.25 and idf_cov[j] >= 0.25)
                        else 0.0
                    )
                    cand = max(claim_opp, mutual_opp)
                else:
                    # Within a single coherent passage, sentences are background/elaboration of one
                    # study unless both carry >= 0.35 claim IDF coverage AND explicit negation/directional opposition.
                    if idf_cov[j] < 0.35 or explicit_opp_cue[j] < 0.45:
                        continue
                    con_eff = float(rat_u[j] * p_con[j] * explicit_opp_cue[j])
                    cand = 0.70 * min(sup_eff, con_eff)
                if cand > best_score:
                    best_score = cand

        return {
            "conflict_score": float(best_score),
            "is_conflict": bool(best_score >= self.conflict_threshold),
            "max_support_prob": float(np.max(rat_u * p_sup)),
            "max_contradict_prob": float(np.max(rat_u * p_con)),
            "n_units": n_u,
        }

    def verify_candidate_sentences(
        self,
        claim: str,
        sentences: Sequence[str],
        *,
        title: str = "",
        top_k: int = 3,
        alpha: float | None = None,
    ) -> ConformalStancePrediction:
        """Score candidate sentences & selected rationale context and return Mondrian conformal set."""
        cb = self._candidate_sentences_bundle(claim, sentences, title=title)
        probs, _ = self.cand_stance_head.predict_proba_from_features(cb["feat"])
        pset = self.cand_stance_head.prediction_set_from_probs(probs, alpha_override=alpha)
        pred_lab = STANCE_LABELS[int(np.argmax(probs))]
        ranked = cb["ranked_indices"][: max(1, min(int(top_k), len(cb["ranked_indices"])))]
        r_scores = [
            float(cb["rel_scores"][i]) if i < len(cb["rel_scores"]) else 0.0
            for i in range(len(ranked))
        ]

        st_mat = cb["stance_probs"]
        rat_vec = cb["rat_probs"]
        best_conf = 0.0
        if st_mat.shape[0] >= 2:
            for i in range(st_mat.shape[0]):
                for j in range(st_mat.shape[0]):
                    if i != j:
                        best_conf = max(
                            best_conf,
                            0.72 * min(float(rat_vec[i] * st_mat[i, 0]), float(rat_vec[j] * st_mat[j, 1])),
                        )
        return ConformalStancePrediction(
            predicted_label=pred_lab,
            probabilities={STANCE_LABELS[i]: float(probs[i]) for i in range(3)},
            conformal_set=pset,
            alpha=float(alpha if alpha is not None else self.cand_stance_head.alpha),
            is_contested_conflict=bool(best_conf >= self.conflict_threshold),
            top_rationale_indices=ranked,
            top_rationale_scores=r_scores,
        )

    def score_mcq_options(
        self,
        question: str,
        options: Sequence[str],
        sentences: Sequence[str],
    ) -> list[float]:
        """Score MCQ options via `SciFactJointCrossEncoder` + `BGE` + `EntityNumericNegation`."""
        clean_sents = [str(s).strip() for s in sentences if str(s).strip()]
        if not clean_sents or not options:
            return [0.0] * len(options)

        premise = self._select_mcq_premise(question, clean_sents)
        hyps = [
            f"{question} Proposed answer: {opt}" if question.endswith("?") else f"{question.rstrip('.')} -- {opt}"
            for opt in options
        ]
        rat_p, st_p = self.score_joint_pairs([(premise, h) for h in hyps], max_length=256)
        opt_embs = self.encode_passages_cached(list(options), max_length=64)
        prem_emb = self.encode_passages_cached([premise], max_length=224)[0]
        dense_sim = np.clip(opt_embs @ prem_emb, 0.0, 1.0).astype(np.float64)

        bm25_loc = BM25(clean_sents)
        ent_loc = EntityNumericNegationIndex(clean_sents)
        lex_scores = np.array(
            [
                0.55 * float(np.max(bm25_loc.normalized_scores(opt, clean_sents)))
                + 0.45 * float(np.max(ent_loc.overlap_scores(opt)))
                for opt in options
            ],
            dtype=np.float64,
        )
        scores = (st_p[:, 0] - 0.35 * st_p[:, 1] + 0.15 * rat_p) + 0.22 * dense_sim + 0.18 * lex_scores
        return [float(x) for x in scores]

    def _fit_torch_cross_encoder(
        self,
        mining: MultiTaskMiningSummary,
        val_claims: Sequence[Mapping[str, Any]],
        *,
        epochs: int = 4,
        lr_backbone: float = 1.5e-5,
        lr_heads: float = 1.5e-4,
        weight_decay: float = 0.01,
        triplet_batch_size: int = 16,
        context_batch_size: int = 24,
        max_steps: int | None = None,
        seed: int = 0,
    ) -> dict[str, Any]:
        import torch

        _set_all_seeds(seed)
        rng = np.random.default_rng(seed)
        use_cuda = self.device.startswith("cuda")
        amp_dtype = (
            torch.bfloat16
            if (use_cuda and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        use_scaler = bool(use_cuda and amp_dtype == torch.float16)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        backbone_params = [p for p in self.cross_encoder.backbone.parameters() if p.requires_grad]
        head_params = [
            *list(self.cross_encoder.rationale_head.parameters()),
            self.cross_encoder.rat_prior_scale,
            *list(self.cross_encoder.stance_adapter.parameters()),
            self.cross_encoder.logit_scale,
            self.cross_encoder.stance_bias,
        ]
        optimizer = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": float(lr_backbone), "weight_decay": float(weight_decay)},
                {"params": head_params, "lr": float(lr_heads), "weight_decay": float(weight_decay)},
            ]
        )

        triplets = mining.rationale_triplets
        contexts = mining.stance_examples
        t_bs = max(1, int(triplet_batch_size))
        c_bs = max(1, int(context_batch_size))
        n_trip_batches = math.ceil(len(triplets) / t_bs) if triplets else 0
        n_ctx_batches = math.ceil(len(contexts) / c_bs) if contexts else 0
        steps_per_epoch = max(1, max(n_trip_batches, n_ctx_batches))
        total_planned_steps = (
            min(int(max_steps), steps_per_epoch * max(1, int(epochs)))
            if max_steps is not None
            else steps_per_epoch * max(1, int(epochs))
        )
        warmup_steps = max(1, int(0.10 * total_planned_steps))

        pad_id = int(getattr(self._nli_tok, "pad_token_id", 0) or 0)
        unpadded_pos: dict[str, list[list[int]]] | None = None
        unpadded_neg: dict[str, list[list[int]]] | None = None
        trip_base_lens = np.zeros(0, dtype=np.float64)
        trip_stance_np = np.zeros(0, dtype=np.int64)
        if triplets:
            unpadded_pos = _tokenize_pairs_unpadded(
                self._nli_tok,
                [t.pos_sentence for t in triplets],
                [t.claim for t in triplets],
                max_length=192,
            )
            unpadded_neg = _tokenize_pairs_unpadded(
                self._nli_tok,
                [t.neg_sentence for t in triplets],
                [t.claim for t in triplets],
                max_length=192,
            )
            trip_base_lens = np.array(
                [
                    max(len(unpadded_pos["input_ids"][i]), len(unpadded_neg["input_ids"][i]))
                    for i in range(len(triplets))
                ],
                dtype=np.float64,
            )
            trip_stance_np = np.array([t.pos_stance_idx for t in triplets], dtype=np.int64)

        unpadded_ctx: dict[str, list[list[int]]] | None = None
        ctx_base_lens = np.zeros(0, dtype=np.float64)
        ctx_stance_np = np.zeros(0, dtype=np.int64)
        if contexts:
            unpadded_ctx = _tokenize_pairs_unpadded(
                self._nli_tok,
                [c.rationale_context for c in contexts],
                [c.claim for c in contexts],
                max_length=256,
            )
            ctx_base_lens = np.array(
                [len(unpadded_ctx["input_ids"][i]) for i in range(len(contexts))],
                dtype=np.float64,
            )
            ctx_stance_np = np.array([c.stance_idx for c in contexts], dtype=np.int64)

        # Inverse-sqrt class balancing for 3-way abstract-context stance
        st_counts = np.array(
            [
                max(1, mining.n_support_contexts),
                max(1, mining.n_contradict_contexts),
                max(1, mining.n_nei_contexts),
            ],
            dtype=np.float32,
        )
        cls_w_np = np.power(np.sum(st_counts) / (3.0 * st_counts), 0.5)
        cls_w_np /= float(np.mean(cls_w_np))
        cls_weights = torch.tensor(cls_w_np, dtype=torch.float32, device=self.device)

        best_val_score = -1.0
        best_state = copy.deepcopy(self.cross_encoder.state_dict())
        epoch_history: list[dict[str, float]] = []
        global_step = 0
        train_actual_tokens = 0
        train_padded_tokens = 0
        train_fixed_tokens = 0

        val_ev_pairs = build_pairs(
            [c for c in val_claims if c.get("evidence")], self.corpus, strict=False
        )

        for ep in range(max(1, int(epochs))):
            self.cross_encoder.train()
            trip_chunks: list[list[int]] = []
            if triplets:
                if self.dynamic_batching:
                    t_keys = trip_base_lens + rng.uniform(0.0, 0.99, size=len(triplets))
                    t_sorted = [int(i) for i in np.argsort(t_keys, kind="stable")]
                else:
                    t_sorted = [int(i) for i in rng.permutation(len(triplets))]
                raw_t_chunks = [
                    t_sorted[s : s + t_bs] for s in range(0, len(t_sorted), t_bs)
                ]
                t_chunk_perm = rng.permutation(len(raw_t_chunks))
                trip_chunks = [raw_t_chunks[int(ci)] for ci in t_chunk_perm]

            ctx_chunks: list[list[int]] = []
            if contexts:
                if self.dynamic_batching:
                    c_keys = ctx_base_lens + rng.uniform(0.0, 0.99, size=len(contexts))
                    c_sorted = [int(i) for i in np.argsort(c_keys, kind="stable")]
                else:
                    c_sorted = [int(i) for i in rng.permutation(len(contexts))]
                raw_c_chunks = [
                    c_sorted[s : s + c_bs] for s in range(0, len(c_sorted), c_bs)
                ]
                c_chunk_perm = rng.permutation(len(raw_c_chunks))
                ctx_chunks = [raw_c_chunks[int(ci)] for ci in c_chunk_perm]

            ep_losses: list[float] = []
            ep_rat_bce: list[float] = []
            ep_rat_mrg: list[float] = []
            ep_ctx_ce: list[float] = []

            for step_i in range(steps_per_epoch):
                # Cosine schedule with linear warmup
                if global_step < warmup_steps:
                    lr_mult = float(global_step + 1) / float(warmup_steps)
                else:
                    prog = float(global_step - warmup_steps) / float(
                        max(1, total_planned_steps - warmup_steps)
                    )
                    lr_mult = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
                optimizer.param_groups[0]["lr"] = float(lr_backbone) * lr_mult
                optimizer.param_groups[1]["lr"] = float(lr_heads) * lr_mult

                pos_enc_dev = None
                neg_enc_dev = None
                pos_st_dev = None
                if trip_chunks and unpadded_pos is not None and unpadded_neg is not None:
                    t_idx = trip_chunks[step_i % len(trip_chunks)]
                    joint_max = max(
                        max(len(unpadded_pos["input_ids"][i]) for i in t_idx),
                        max(len(unpadded_neg["input_ids"][i]) for i in t_idx),
                    )
                    joint_target_len = (
                        pad_length_to_multiple(
                            joint_max,
                            multiple=self.pad_to_multiple_of,
                            max_length=192,
                        )
                        if self.dynamic_batching
                        else 192
                    )
                    pos_enc_dev, act_p, pad_p = _collate_padded_batch(
                        unpadded_pos,
                        t_idx,
                        pad_token_id=pad_id,
                        dynamic_pad=False,
                        max_length=joint_target_len,
                        device=self.device,
                    )
                    neg_enc_dev, act_n, pad_n = _collate_padded_batch(
                        unpadded_neg,
                        t_idx,
                        pad_token_id=pad_id,
                        dynamic_pad=False,
                        max_length=joint_target_len,
                        device=self.device,
                    )
                    train_actual_tokens += act_p + act_n
                    train_padded_tokens += pad_p + pad_n
                    train_fixed_tokens += 2 * len(t_idx) * 192
                    pos_st_dev = torch.from_numpy(trip_stance_np[t_idx]).to(
                        self.device, non_blocking=use_cuda
                    )

                ctx_enc_dev = None
                ctx_st_dev = None
                if ctx_chunks and unpadded_ctx is not None:
                    c_idx = ctx_chunks[step_i % len(ctx_chunks)]
                    ctx_enc_dev, act_c, pad_c = _collate_padded_batch(
                        unpadded_ctx,
                        c_idx,
                        pad_token_id=pad_id,
                        dynamic_pad=self.dynamic_batching,
                        pad_to_multiple_of=self.pad_to_multiple_of,
                        max_length=256,
                        device=self.device,
                    )
                    train_actual_tokens += act_c
                    train_padded_tokens += pad_c
                    train_fixed_tokens += len(c_idx) * 256
                    ctx_st_dev = torch.from_numpy(ctx_stance_np[c_idx]).to(
                        self.device, non_blocking=use_cuda
                    )

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(
                    device_type="cuda" if use_cuda else "cpu",
                    dtype=amp_dtype if use_cuda else torch.float32,
                    enabled=use_cuda,
                ):
                    loss_dict = self.cross_encoder.compute_multitask_batch_loss(
                        pos_enc=pos_enc_dev,
                        neg_enc=neg_enc_dev,
                        pos_stance_targets=pos_st_dev,
                        ctx_enc=ctx_enc_dev,
                        ctx_stance_targets=ctx_st_dev,
                        stance_class_weights=cls_weights,
                    )
                    loss = loss_dict["loss"]

                if torch.isfinite(loss):
                    if use_scaler:
                        scaler.scale(loss).backward()
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(self.cross_encoder.parameters(), max_norm=1.0)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(self.cross_encoder.parameters(), max_norm=1.0)
                        optimizer.step()

                    ep_losses.append(float(loss.detach().cpu().item()))
                    ep_rat_bce.append(float(loss_dict["rationale_bce"].cpu().item()))
                    ep_rat_mrg.append(float(loss_dict["rationale_margin"].cpu().item()))
                    ep_ctx_ce.append(float(loss_dict["context_stance_ce"].cpu().item()))

                global_step += 1
                if max_steps is not None and global_step >= int(max_steps):
                    break

            self.cross_encoder.eval()
            self.clear_inference_caches()

            val_hit1 = 0.0
            val_st_f1 = 0.0
            if val_claims and max_steps is None:
                self.prewarm_scifact_claims(
                    val_claims,
                    doc_top_m=5,
                    nli_top_s=16,
                    official_max_cand_docs=0,
                )
                if val_ev_pairs:
                    v_ranks: list[list[int]] = []
                    for vp in val_ev_pairs:
                        did = self._resolve_doc_key(vp["doc_id"])
                        if did is None:
                            continue
                        lo, hi = self.doc_sent_spans[did]
                        ctx_p = [self.all_sent_contextual[g] for g in range(lo, hi)]
                        r_p, s_p = self.score_joint_pairs(
                            [(ct, vp["claim"]) for ct in ctx_p], max_length=256
                        )
                        v_ranks.append(rank_scores(0.75 * r_p + 0.25 * (1.0 - s_p[:, 2])))
                    if v_ranks and len(v_ranks) == len(val_ev_pairs):
                        val_hit1 = hit_at(v_ranks, val_ev_pairs, 1)

                y_vt: list[str] = []
                y_vp: list[str] = []
                for vc in val_claims:
                    ev = vc.get("evidence") or {}
                    if not ev:
                        g_l = "NEI"
                    else:
                        labs = {
                            str(e.get("label", "")).upper()
                            for sets in ev.values()
                            for e in (sets if isinstance(sets, Sequence) else ())
                            if isinstance(e, Mapping)
                        }
                        g_l = "CONTRADICT" if "CONTRADICT" in labs else "SUPPORT"
                    y_vt.append(g_l)
                    ob = self._open_claim_bundle(str(vc["claim"]), doc_top_m=5, nli_top_s=16)
                    y_vp.append(STANCE_LABELS[int(np.argmax(ob["ctx_stance_prob"]))])
                val_st_f1 = macro_f1_score(y_vt, y_vp, labels=STANCE_LABELS)
                val_composite = 0.50 * val_hit1 + 0.50 * val_st_f1
                if val_composite >= best_val_score - 1e-6:
                    best_val_score = val_composite
                    best_state = copy.deepcopy(self.cross_encoder.state_dict())
            else:
                best_state = copy.deepcopy(self.cross_encoder.state_dict())

            epoch_history.append(
                {
                    "epoch": float(ep + 1),
                    "steps": float(global_step),
                    "mean_total_loss": float(np.mean(ep_losses)) if ep_losses else 0.0,
                    "mean_rationale_bce": float(np.mean(ep_rat_bce)) if ep_rat_bce else 0.0,
                    "mean_rationale_margin": float(np.mean(ep_rat_mrg)) if ep_rat_mrg else 0.0,
                    "mean_context_stance_ce": float(np.mean(ep_ctx_ce)) if ep_ctx_ce else 0.0,
                    "inner_val_hit1": round(float(val_hit1), 4),
                    "inner_val_stance_macro_f1": round(float(val_st_f1), 4),
                }
            )
            if max_steps is not None and global_step >= int(max_steps):
                break

        self.cross_encoder.load_state_dict(best_state)
        self.cross_encoder.eval()
        self.clear_inference_caches()
        return {
            "total_steps": global_step,
            "amp_dtype": str(amp_dtype) if use_cuda else "float32",
            "dynamic_batching": bool(self.dynamic_batching),
            "pad_to_multiple_of": int(self.pad_to_multiple_of),
            "attn_backend": str(getattr(self.cross_encoder, "attn_backend", "eager")),
            "compile_active": bool(getattr(self.cross_encoder, "compile_active", False)),
            "train_actual_tokens": int(train_actual_tokens),
            "train_padded_tokens": int(train_padded_tokens),
            "train_fixed_equiv_tokens": int(train_fixed_tokens),
            "train_token_reduction_vs_fixed_x": round(
                float(train_fixed_tokens) / float(max(1, train_padded_tokens)), 4
            )
            if train_padded_tokens > 0
            else 1.0,
            "best_inner_val_composite": round(float(best_val_score), 4),
            "epoch_history": epoch_history,
        }

    def _predict_official_scifact_with_thresholds(
        self,
        claims: Sequence[Mapping[str, Any]],
        doc_bundles: Mapping[str, list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]],
        *,
        doc_thresh: float,
        sent_thresh: float,
        top_k: int = 3,
    ) -> dict[str, dict[str, dict[str, Any]]]:
        preds: dict[str, dict[str, dict[str, Any]]] = {}
        for c in claims:
            cid = str(c.get("id"))
            doc_map: dict[str, dict[str, Any]] = {}
            for did_str, rat_p, sent_st, ctx_st in doc_bundles.get(cid, ()):
                doc_ev = 0.58 * float(1.0 - ctx_st[2]) + 0.42 * float(np.max(rat_p))
                if doc_ev < doc_thresh:
                    continue
                doc_lab = "CONTRADICT" if float(ctx_st[1]) > float(ctx_st[0]) else "SUPPORT"
                lab_idx = 1 if doc_lab == "CONTRADICT" else 0
                sent_joint = 0.68 * rat_p + 0.32 * sent_st[:, lab_idx]
                sel = sorted(
                    int(idx)
                    for idx in np.argsort(-sent_joint, kind="stable")[:top_k]
                    if float(sent_joint[int(idx)]) >= sent_thresh
                )
                if not sel:
                    sel = [int(np.argmax(sent_joint))]
                doc_map[did_str] = {"label": doc_lab, "sentences": sel[:3]}
            preds[cid] = doc_map
        return preds

    def _build_official_doc_bundles(
        self,
        claims: Sequence[Mapping[str, Any]],
        *,
        max_cand_docs: int = 4,
    ) -> dict[str, list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]]:
        sent_pairs: list[tuple[str, str]] = []
        claim_doc_spans: list[tuple[str, str, Any, int, int, int, int]] = []
        for c in claims:
            cid = str(c.get("id"))
            c_str = str(c["claim"])
            for did in self.retrieve_stage1_docs(c_str, top_m=max_cand_docs):
                lo, hi = self.doc_sent_spans[did]
                if lo >= hi:
                    continue
                p_start = len(sent_pairs)
                for g in range(lo, hi):
                    sent_pairs.append((self.all_sent_contextual[g], c_str))
                claim_doc_spans.append((cid, c_str, did, lo, hi, p_start, len(sent_pairs)))

        sent_rat_all, sent_st_all = (
            self.score_joint_pairs(sent_pairs, max_length=256)
            if sent_pairs
            else (np.zeros(0, dtype=np.float64), np.zeros((0, 3), dtype=np.float64))
        )

        ctx_pairs: list[tuple[str, str]] = []
        staged: list[tuple[str, np.ndarray, np.ndarray]] = []
        for cid, c_str, did, lo, hi, p_start, p_end in claim_doc_spans:
            _ = (lo, hi)
            rat_p = sent_rat_all[p_start:p_end]
            sent_st = sent_st_all[p_start:p_end]
            top_local = sorted(
                int(i)
                for i in np.argsort(-rat_p, kind="stable")[:3]
                if float(rat_p[int(i)]) >= 0.20 or int(i) == int(np.argmax(rat_p))
            )[:3]
            title = str(self.corpus[did].get("title", ""))
            sents = [str(s) for s in self.corpus[did].get("abstract", ())]
            ctx_blob = _clean_contextual_sentence(
                title, " ".join(sents[i] for i in top_local)
            )
            ctx_pairs.append((ctx_blob, c_str))
            staged.append((cid, str(did), rat_p, sent_st))  # type: ignore[arg-type]

        _, ctx_st_all = (
            self.score_joint_pairs(ctx_pairs, max_length=256)
            if ctx_pairs
            else (np.zeros(0, dtype=np.float64), np.zeros((0, 3), dtype=np.float64))
        )

        bundles: dict[str, list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]] = {}
        for idx_s, (cid, did_str, rat_p, sent_st) in enumerate(staged):  # type: ignore[misc]
            bundles.setdefault(cid, []).append((did_str, rat_p, sent_st, ctx_st_all[idx_s]))
        return bundles

    @staticmethod
    def _fit_calibrated_head(
        x_rows: Sequence[np.ndarray],
        y_rows: Sequence[int],
        *,
        alpha: float = 0.10,
        l2_reg: float = 6.0,
    ) -> SplitConformalStanceClassifier:
        sx = np.vstack(x_rows)
        sy = np.asarray(y_rows, dtype=np.int32)
        w_mat, b_vec, mean, std = _fit_multinomial_logistic(
            sx, sy, l2_reg=float(l2_reg), sample_weight=None
        )
        return SplitConformalStanceClassifier(
            w_mat, b_vec, mean, std, alpha=alpha, conformal_mode="mondrian"
        )

    @classmethod
    def fit_on_scifact_train(
        cls,
        corpus: Mapping[Any, Mapping[str, Any]],
        train_claims: Sequence[Mapping[str, Any]],
        *,
        dataset_id: str = "scifact",
        exclude_doc_ids: Iterable[Any] | None = None,
        forbidden_claim_ids: Iterable[Any] | None = None,
        biencoder_model: str = DEFAULT_BIENCODER_MODEL,
        nli_model: str = DEFAULT_NLI_MODEL,
        backbone_mode: str = "pretrained",
        device: str | None = None,
        alpha: float = 0.10,
        target_conflict_fpr: float = 0.05,
        calib_fraction: float = 0.25,
        split_seed: int = 2026,
        train_seed: int = 0,
        epochs: int = 4,
        lr_backbone: float = 1.5e-5,
        lr_heads: float = 1.5e-4,
        batch_size: int = 96,
        triplet_batch_size: int = 16,
        context_batch_size: int = 24,
        dynamic_batching: bool = True,
        dedup_cache: bool = True,
        pad_to_multiple_of: int = 8,
        enable_sdpa: bool = True,
        compile_gpu: bool = False,
        max_steps: int | None = None,
        embedding_cache_dir: Path | None = None,
        local_files_only: bool = False,
        synthetic_negative_ratio: float = 0.0,
        synthetic_forbidden_texts: Sequence[str] = (),
    ) -> "TrainedNeuralEpistemicVerifier":
        """Train `SciFactJointCrossEncoder` strictly on `SciFact train_fit` and calibrate on `train_calib`.

        ``synthetic_negative_ratio > 0`` adds deterministic minimal-edit hard
        negatives (and equal-count label-preserving controls) built from the
        backbone training claims only, at that ratio to the natural
        CONTRADICT/NEI stance examples (issue #41). Pairs whose edited text
        carries an entity from ``synthetic_forbidden_texts`` (pass SciFact dev
        claims) are dropped.
        """
        t0 = time.perf_counter()
        assert_dataset_trainable(
            dataset_id,
            train_claims,
            corpus,
            forbidden_claim_ids=forbidden_claim_ids,
        )

        fit_claims, calib_claims = split_scifact_train_fit_and_calib(
            train_claims, calib_fraction=calib_fraction, seed=split_seed
        )
        fit_id_set = {str(c.get("id")) for c in fit_claims}
        cal_id_set = {str(c.get("id")) for c in calib_claims}
        if fit_id_set & cal_id_set:
            raise RuntimeError("Zero-leakage violation: fit_claims and calib_claims overlap!")

        fit_doc_ids = {
            str(did)
            for c in fit_claims
            for did in [
                *list((c.get("evidence") or {}).keys()),
                *[str(x) for x in (c.get("cited_doc_ids") or ())],
            ]
        }
        calib_doc_ids = {
            str(did)
            for c in calib_claims
            for did in [
                *list((c.get("evidence") or {}).keys()),
                *[str(x) for x in (c.get("cited_doc_ids") or ())],
            ]
        }
        combined_excl = {str(did) for did in (exclude_doc_ids or ())} | (
            calib_doc_ids - fit_doc_ids
        )
        if len(combined_excl) >= len(corpus):
            combined_excl = {str(did) for did in (exclude_doc_ids or ())}

        if is_neural_backend_available() and backbone_mode != "tiny_numpy":
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

        verifier = cls(
            corpus,
            exclude_doc_ids=combined_excl,
            biencoder_model=biencoder_model,
            nli_model=nli_model,
            backbone_mode=backbone_mode,
            device=device,
            alpha=alpha,
            target_conflict_fpr=target_conflict_fpr,
            batch_size=batch_size,
            dynamic_batching=dynamic_batching,
            dedup_cache=dedup_cache,
            pad_to_multiple_of=pad_to_multiple_of,
            enable_sdpa=enable_sdpa,
            compile_gpu=compile_gpu,
            embedding_cache_dir=embedding_cache_dir,
            local_files_only=local_files_only,
            seed=train_seed,
        )

        # Internal 85/15 split strictly inside `fit_claims` (`516` backbone + `91` combiner/early-stop)
        # so post-hoc calibration heads see out-of-sample cross-encoder logits while leaving
        # `calib_claims` (`202` claims) 100% untouched for Mondrian conformal + thresholds!
        if len(fit_claims) >= 40 and max_steps is None:
            backbone_fit_claims, inner_val_claims = split_scifact_train_fit_and_calib(
                fit_claims, calib_fraction=0.15, seed=split_seed + 17 + int(train_seed)
            )
            combiner_fit_claims: Sequence[Mapping[str, Any]] = inner_val_claims
        else:
            backbone_fit_claims = list(fit_claims)
            inner_val_claims = []
            combiner_fit_claims = list(fit_claims)

        verifier.prewarm_stage1_mining(backbone_fit_claims, top_m=5)
        mining = mine_scifact_multitask_examples(
            backbone_fit_claims,
            corpus,
            retrieve_docs_fn=verifier.retrieve_stage1_docs,
            score_sentences_stage1_fn=verifier._score_sentences_stage1,
            seed=train_seed,
            polar_question_fraction=0.35,
        )
        synthetic_summary: dict[str, Any] = {"ratio": float(synthetic_negative_ratio), "n_added": 0}
        if synthetic_negative_ratio > 0.0:
            from .hard_negatives import generate_hard_negatives

            n_natural_neg = sum(
                1 for ex in mining.stance_examples if ex.stance_idx != _STANCE_TO_IDX["SUPPORT"]
            )
            hn = generate_hard_negatives(
                backbone_fit_claims,
                corpus,
                forbidden_texts=synthetic_forbidden_texts,
                max_edits=int(round(synthetic_negative_ratio * n_natural_neg)),
                seed=train_seed,
            )
            for pr in hn.pairs:
                mining.stance_examples.append(
                    StanceContextExample(
                        claim_id=pr.claim_id,
                        claim=pr.claim,
                        rationale_context=_clean_contextual_sentence(pr.title, pr.context),
                        stance_idx=_STANCE_TO_IDX[pr.label],
                        source_kind=f"synthetic_{pr.kind}",
                    )
                )
            synthetic_summary.update(
                {"n_natural_negatives": n_natural_neg, "n_added": len(hn.pairs), **hn.stats}
            )

        if backbone_mode == "tiny_numpy":
            hist = verifier.cross_encoder.fit_multitask(
                mining,
                epochs=epochs,
                max_steps=max_steps,
                seed=train_seed,
            )
            optim_stats: dict[str, Any] = {
                "total_steps": len(hist),
                "amp_dtype": "numpy_float64",
                "epoch_history": hist,
            }
        else:
            optim_stats = verifier._fit_torch_cross_encoder(
                mining,
                inner_val_claims,
                epochs=epochs,
                lr_backbone=lr_backbone,
                lr_heads=lr_heads,
                triplet_batch_size=triplet_batch_size,
                context_batch_size=context_batch_size,
                max_steps=max_steps,
                seed=train_seed,
            )

        verifier.reset_pair_scoring_stats(clear_cache=True)
        verifier.prewarm_scifact_claims(
            [*combiner_fit_claims, *calib_claims],
            doc_top_m=5,
            nli_top_s=24,
            official_max_cand_docs=4,
            include_candidate_abstracts=True,
        )

        def _gold_stance(c_obj: Mapping[str, Any]) -> str:
            ev = c_obj.get("evidence") or {}
            if not ev:
                return "NEI"
            labs = {
                str(e.get("label", "")).upper()
                for sets in ev.values()
                for e in (sets if isinstance(sets, Sequence) else ())
                if isinstance(e, Mapping)
            }
            return "CONTRADICT" if "CONTRADICT" in labs else "SUPPORT"

        open_fit_x: list[np.ndarray] = []
        open_fit_y: list[int] = []
        cand_fit_x: list[np.ndarray] = []
        cand_fit_y: list[int] = []

        for c in combiner_fit_claims:
            g_lab = _gold_stance(c)
            c_str = str(c["claim"])
            ob = verifier._open_claim_bundle(c_str, doc_top_m=5, nli_top_s=24)
            open_fit_x.append(ob["feat"])
            open_fit_y.append(_STANCE_TO_IDX[g_lab])

            ev = c.get("evidence") or {}
            if ev:
                for raw_did, sets in ev.items():
                    d_key = verifier._resolve_doc_key(raw_did)
                    if d_key is None:
                        continue
                    p_labs = {
                        str(e.get("label", "")).upper()
                        for e in (sets if isinstance(sets, Sequence) else ())
                        if isinstance(e, Mapping)
                    }
                    p_lab = "CONTRADICT" if "CONTRADICT" in p_labs else "SUPPORT"
                    doc = corpus[d_key]
                    cb = verifier._candidate_sentences_bundle(
                        c_str,
                        list(doc.get("abstract", ())),
                        title=str(doc.get("title", "")),
                    )
                    cand_fit_x.append(cb["feat"])
                    cand_fit_y.append(_STANCE_TO_IDX[p_lab])
            else:
                # Include both cited NOINFO docs and top retrieved unannotated docs so cand_stance_head
                # sees realistic NEI candidate contexts!
                nei_dids = list(c.get("cited_doc_ids") or ())[:1]
                if not nei_dids and ob["top_docs"]:
                    nei_dids = [ob["top_docs"][0]]
                for raw_did in nei_dids:
                    d_key = verifier._resolve_doc_key(raw_did)
                    if d_key is not None:
                        doc = corpus[d_key]
                        cb = verifier._candidate_sentences_bundle(
                            c_str,
                            list(doc.get("abstract", ())),
                            title=str(doc.get("title", "")),
                        )
                        cand_fit_x.append(cb["feat"])
                        cand_fit_y.append(_STANCE_TO_IDX["NEI"])

        if len(open_fit_x) >= 6:
            verifier.open_stance_head = cls._fit_calibrated_head(
                open_fit_x, open_fit_y, alpha=alpha, l2_reg=6.0
            )
        if len(cand_fit_x) >= 6:
            verifier.cand_stance_head = cls._fit_calibrated_head(
                cand_fit_x, cand_fit_y, alpha=alpha, l2_reg=6.0
            )

        # --- Calibrate strictly on `calib_claims` (`202` claims) ---
        # 1. Single-passage AND split-same-abstract negative controls from `calib_claims`
        cal_neg_cases: list[tuple[str, list[str], Any]] = []
        for c in calib_claims:
            c_str = str(c["claim"])
            ev = c.get("evidence") or {}
            cand_raw_dids = list(ev.keys()) if ev else list((c.get("cited_doc_ids") or ())[:1])
            for raw_did in cand_raw_dids:
                d_key = verifier._resolve_doc_key(raw_did)
                if d_key is None:
                    continue
                sents = [str(s) for s in corpus[d_key].get("abstract", ()) if str(s).strip()]
                if len(sents) >= 2:
                    # Single-passage paragraph negative control (matches ConflictBank/FaithEval single-doc controls)
                    cal_neg_cases.append((c_str, [" ".join(sents)], None))
                if len(sents) >= 6:
                    # Non-conflicting 2-half passage control from the SAME coherent abstract
                    mid = len(sents) // 2
                    cal_neg_cases.append(
                        (c_str, [" ".join(sents[:mid]), " ".join(sents[mid:])], None)
                    )
        verifier.prewarm_conflict_cases(cal_neg_cases)

        open_cal_probs: list[np.ndarray] = []
        open_cal_labels: list[str] = []
        cand_cal_probs: list[np.ndarray] = []
        cand_cal_labels: list[str] = []

        for c in calib_claims:
            g_lab = _gold_stance(c)
            c_str = str(c["claim"])
            ob = verifier._open_claim_bundle(c_str, doc_top_m=5, nli_top_s=24)
            op, _ = verifier.open_stance_head.predict_proba_from_features(ob["feat"])
            open_cal_probs.append(op)
            open_cal_labels.append(g_lab)

            ev = c.get("evidence") or {}
            if ev:
                for raw_did, sets in ev.items():
                    d_key = verifier._resolve_doc_key(raw_did)
                    if d_key is None:
                        continue
                    p_labs = {
                        str(e.get("label", "")).upper()
                        for e in (sets if isinstance(sets, Sequence) else ())
                        if isinstance(e, Mapping)
                    }
                    p_lab = "CONTRADICT" if "CONTRADICT" in p_labs else "SUPPORT"
                    doc = corpus[d_key]
                    cb = verifier._candidate_sentences_bundle(
                        c_str,
                        list(doc.get("abstract", ())),
                        title=str(doc.get("title", "")),
                    )
                    cp, _ = verifier.cand_stance_head.predict_proba_from_features(cb["feat"])
                    cand_cal_probs.append(cp)
                    cand_cal_labels.append(p_lab)
            else:
                for raw_did in (c.get("cited_doc_ids") or ()):
                    d_key = verifier._resolve_doc_key(raw_did)
                    if d_key is not None:
                        doc = corpus[d_key]
                        cb = verifier._candidate_sentences_bundle(
                            c_str,
                            list(doc.get("abstract", ())),
                            title=str(doc.get("title", "")),
                        )
                        cp, _ = verifier.cand_stance_head.predict_proba_from_features(cb["feat"])
                        cand_cal_probs.append(cp)
                        cand_cal_labels.append("NEI")

        open_cal_summary = (
            verifier.open_stance_head.calibrate_split_conformal(
                np.vstack(open_cal_probs), open_cal_labels, alpha=alpha
            )
            if open_cal_probs
            else {}
        )
        cand_cal_summary = (
            verifier.cand_stance_head.calibrate_split_conformal(
                np.vstack(cand_cal_probs), cand_cal_labels, alpha=alpha
            )
            if cand_cal_probs
            else {}
        )

        neg_conflict_scores = [
            verifier.score_bilateral_conflict(c_str, p_list)["conflict_score"]
            for c_str, p_list, _ in cal_neg_cases
        ]
        conflict_cal = calibrate_bilateral_conflict_threshold(
            neg_conflict_scores,
            target_fpr=target_conflict_fpr,
            min_threshold=0.18,
        )
        verifier.conflict_threshold = float(conflict_cal["threshold"])

        # 2. Calibrate Official Wadden et al. (2020) SciFact thresholds strictly on `calib_claims`
        if len(calib_claims) >= 6:
            cal_doc_bundles = verifier._build_official_doc_bundles(calib_claims, max_cand_docs=4)
            best_f1 = -1.0
            best_dt = verifier.official_doc_threshold
            best_st = verifier.official_sent_threshold
            for dt in (0.40, 0.46, 0.52, 0.58, 0.64, 0.70, 0.76):
                for st in (0.30, 0.38, 0.45, 0.52, 0.60, 0.68):
                    p_map = verifier._predict_official_scifact_with_thresholds(
                        calib_claims,
                        cal_doc_bundles,
                        doc_thresh=dt,
                        sent_thresh=st,
                        top_k=3,
                    )
                    m_cal = compute_official_scifact_metrics(
                        calib_claims, p_map, max_sentences_per_doc=3
                    )
                    score_cal = (
                        0.55 * float(m_cal["sentence_label"]["f1"])
                        + 0.45 * float(m_cal["abstract_rationales"]["f1"])
                    )
                    if score_cal > best_f1 + 1e-9:
                        best_f1 = score_cal
                        best_dt = dt
                        best_st = st
            verifier.official_doc_threshold = float(best_dt)
            verifier.official_sent_threshold = float(best_st)

        peak_vram_mb = 0.0
        gpu_name = None
        if is_neural_backend_available() and backbone_mode != "tiny_numpy":
            import torch

            if torch.cuda.is_available() and verifier.device.startswith("cuda"):
                peak_vram_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
                gpu_name = str(torch.cuda.get_device_name(0))

        verifier.training_provenance = {
            "trained": True,
            "train_source": "scifact_train_fit_only",
            "dataset_id": dataset_id,
            "device": verifier.device,
            "gpu_name": gpu_name,
            "backbone_mode": backbone_mode,
            "biencoder_model": verifier.biencoder_model,
            "nli_model": verifier.nli_model,
            "split_seed": int(split_seed),
            "train_seed": int(train_seed),
            "epochs": int(epochs),
            "total_train_claims": len(train_claims),
            "train_fit_claims": len(fit_claims),
            "backbone_fit_claims": len(backbone_fit_claims),
            "combiner_val_claims": len(inner_val_claims),
            "train_calib_claims": len(calib_claims),
            "excluded_eval_doc_count": len(verifier.excluded_doc_ids),
            "mined_rationale_triplets": len(mining.rationale_triplets),
            "mined_stance_contexts": len(mining.stance_examples),
            "mined_stance_class_counts": {
                "SUPPORT": mining.n_support_contexts,
                "CONTRADICT": mining.n_contradict_contexts,
                "NEI": mining.n_nei_contexts,
            },
            "optimization": optim_stats,
            "synthetic_hard_negatives": synthetic_summary,
            "calibration_pair_telemetry": verifier.get_pair_scoring_telemetry(),
            "alpha": verifier.alpha,
            "open_conformal_calibration": open_cal_summary,
            "candidate_conformal_calibration": cand_cal_summary,
            "conflict_calibration": conflict_cal,
            "conflict_threshold": round(float(verifier.conflict_threshold), 6),
            "official_doc_threshold": round(float(verifier.official_doc_threshold), 4),
            "official_sent_threshold": round(float(verifier.official_sent_threshold), 4),
            "fit_wall_time_s": round(time.perf_counter() - t0, 3),
            "peak_vram_mb": round(peak_vram_mb, 2),
        }
        return verifier

    def evaluate_scifact_split(
        self,
        claims: Sequence[Mapping[str, Any]],
        *,
        top_k: int = 3,
        doc_top_m: int = 5,
    ) -> dict[str, Any]:
        """Evaluate oracle ranking, open-corpus RRF, Official SciFact F1, and Mondrian conformal sets."""
        t_eval0 = time.perf_counter()
        ev_claims = [c for c in claims if c.get("evidence")]
        pairs = build_pairs(ev_claims, self.corpus, strict=True)
        noinfo_pairs = build_noinfo_pairs(claims, self.corpus, strict=False)

        if claims:
            self.encode_queries_cached([str(c["claim"]) for c in claims])

        self.prewarm_scifact_claims(
            claims,
            doc_top_m=doc_top_m,
            nli_top_s=24,
            official_max_cand_docs=4,
        )
        off_doc_bundles = self._build_official_doc_bundles(claims, max_cand_docs=4)
        official_preds = self._predict_official_scifact_with_thresholds(
            claims,
            off_doc_bundles,
            doc_thresh=self.official_doc_threshold,
            sent_thresh=self.official_sent_threshold,
            top_k=top_k,
        )

        bge_ranks: list[list[int]] = []
        joint_ranks: list[list[int]] = []
        for p in pairs:
            did = self._resolve_doc_key(p["doc_id"])
            assert did is not None
            lo, hi = self.doc_sent_spans[did]
            gids = list(range(lo, hi))
            q_vec = self._query_emb_cache[p["claim"]]
            ctx_p = [self.all_sent_contextual[g] for g in gids]
            d_cos = np.clip(self.encode_passages_cached(ctx_p) @ q_vec, -1.0, 1.0).astype(
                np.float64
            )
            bge_ranks.append(rank_scores(d_cos))

            rat_p, st_p = self.score_joint_pairs([(ct, p["claim"]) for ct in ctx_p], max_length=256)
            bm25_n = self.sent_bm25.score_indexed_normalized(p["claim"], gids)
            comb = (
                0.62 * rat_p
                + 0.16 * (1.0 - st_p[:, 2])
                + 0.12 * np.maximum(0.0, d_cos)
                + 0.10 * bm25_n
            )
            joint_ranks.append(rank_scores(comb))

        y_true_all: list[str] = []
        y_pred_neural: list[str] = []
        conformal_covered: list[bool] = []
        conformal_sizes: list[int] = []
        conformal_by_class: dict[str, list[bool]] = {lab: [] for lab in STANCE_LABELS}

        open_doc_hits: list[float] = []
        bge_doc_hits: list[float] = []
        open_sent_h1: list[float] = []
        open_sent_h3: list[float] = []
        open_sent_mrr: list[float] = []
        ev_max_rel: list[float] = []
        ni_max_rel: list[float] = []

        for c in claims:
            c_str = str(c["claim"])
            ev = c.get("evidence") or {}
            if not ev:
                gold_lab = "NEI"
            else:
                labs = {
                    str(e.get("label", "")).upper()
                    for sets in ev.values()
                    for e in (sets if isinstance(sets, Sequence) else ())
                    if isinstance(e, Mapping)
                }
                gold_lab = "CONTRADICT" if "CONTRADICT" in labs else "SUPPORT"
            y_true_all.append(gold_lab)

            q_vec = self._query_emb_cache[c_str]
            if ev:
                gold_docs = {str(did) for did in ev.keys()}
                bge_top = {
                    str(self.doc_ids[int(i)])
                    for i in np.argsort(-(self.doc_embeddings @ q_vec), kind="stable")[:doc_top_m]
                }
                bge_doc_hits.append(len(gold_docs & bge_top) / len(gold_docs))

            ob = self._open_claim_bundle(c_str, doc_top_m=doc_top_m, nli_top_s=24)
            probs, _ = self.open_stance_head.predict_proba_from_features(ob["feat"])
            pset = self.open_stance_head.prediction_set_from_probs(probs)
            pred_lab = STANCE_LABELS[int(np.argmax(probs))]
            y_pred_neural.append(pred_lab)

            is_cov = gold_lab in pset
            conformal_covered.append(is_cov)
            conformal_by_class[gold_lab].append(is_cov)
            conformal_sizes.append(len(pset))

            max_rel = float(ob["rel_scores"][0]) if ob["rel_scores"].size > 0 else 0.0
            if ev:
                ev_max_rel.append(max_rel)
                gold_docs = {str(did) for did in ev.keys()}
                pred_docs = {str(did) for did in ob["top_docs"]}
                open_doc_hits.append(len(gold_docs & pred_docs) / len(gold_docs))

                gold_sent_pairs = {
                    (str(did), int(si))
                    for did, sets in ev.items()
                    for s in sets
                    for si in s.get("sentences", ())
                }
                pred_pairs = [
                    (str(self.sent_to_doc[g][0]), int(self.sent_to_doc[g][1]))
                    for g in ob["ranked_gids"]
                ]
                open_sent_h1.append(float(bool(set(pred_pairs[:1]) & gold_sent_pairs)))
                open_sent_h3.append(float(bool(set(pred_pairs[:top_k]) & gold_sent_pairs)))
                rr_val = 0.0
                for rk, sp in enumerate(pred_pairs, start=1):
                    if sp in gold_sent_pairs:
                        rr_val = 1.0 / float(rk)
                        break
                open_sent_mrr.append(rr_val)
            else:
                ni_max_rel.append(max_rel)

        def _pack_rank(ranks: Sequence[Sequence[int]]) -> dict[str, float]:
            return {
                "hit@1": hit_at(ranks, pairs, 1),
                f"hit@{top_k}": hit_at(ranks, pairs, top_k),
                "mrr": mean_reciprocal_rank(ranks, pairs),
                f"sentence_recall@{top_k}": sentence_recall_at(ranks, pairs, top_k),
                f"rationale_set_recall@{top_k}": rationale_set_recall_at(ranks, pairs, top_k),
            }

        maj = majority_class_stance_baseline(y_true_all, eval_labels=STANCE_LABELS)
        cov_ci_by_class = {
            lab: {
                "n": len(vals),
                "coverage": float(np.mean(vals)) if vals else float("nan"),
                "wilson_95_ci": list(wilson_score_interval(int(sum(vals)), len(vals))),
            }
            for lab, vals in conformal_by_class.items()
        }
        official_metrics = compute_official_scifact_metrics(
            claims, official_preds, max_sentences_per_doc=3
        )

        return {
            "total_claims": len(claims),
            "noinfo_cited_pairs": len(noinfo_pairs),
            "device": self.device,
            "biencoder_model": self.biencoder_model,
            "nli_model": self.nli_model,
            "oracle_rationale_ranking": {
                "bge_biencoder": _pack_rank(bge_ranks),
                "neural_nli_reranker": _pack_rank(joint_ranks),
            },
            "open_corpus_retrieval": {
                f"bge_doc_recall@{doc_top_m}": (
                    float(np.mean(bge_doc_hits)) if bge_doc_hits else float("nan")
                ),
                f"neural_hybrid_doc_recall@{doc_top_m}": (
                    float(np.mean(open_doc_hits)) if open_doc_hits else float("nan")
                ),
                "neural_nli_sentence_hit@1": (
                    float(np.mean(open_sent_h1)) if open_sent_h1 else float("nan")
                ),
                f"neural_nli_sentence_hit@{top_k}": (
                    float(np.mean(open_sent_h3)) if open_sent_h3 else float("nan")
                ),
                "neural_nli_sentence_mrr": (
                    float(np.mean(open_sent_mrr)) if open_sent_mrr else float("nan")
                ),
                "neural_auroc_vs_nei": compute_auroc(ev_max_rel, ni_max_rel),
            },
            "official_scifact_metrics": official_metrics,
            "stance_verification_3way": {
                **maj,
                "neural_nli_macro_f1": macro_f1_score(
                    y_true_all, y_pred_neural, labels=STANCE_LABELS
                ),
                "neural_nli_accuracy": (
                    float(np.mean([yt == yp for yt, yp in zip(y_true_all, y_pred_neural)]))
                    if y_true_all
                    else float("nan")
                ),
            },
            "split_conformal_90": {
                "target_coverage": 1.0 - self.open_stance_head.alpha,
                "alpha": self.open_stance_head.alpha,
                "empirical_coverage": (
                    float(np.mean(conformal_covered)) if conformal_covered else float("nan")
                ),
                "empirical_wilson_95_ci": list(
                    wilson_score_interval(int(sum(conformal_covered)), len(conformal_covered))
                ),
                "avg_set_size": (
                    float(np.mean(conformal_sizes)) if conformal_sizes else float("nan")
                ),
                "single_label_set_rate": (
                    float(sum(1 for s in conformal_sizes if s == 1))
                    / float(len(conformal_sizes))
                    if conformal_sizes
                    else 0.0
                ),
                "multi_label_set_rate": (
                    float(sum(1 for s in conformal_sizes if s >= 2))
                    / float(len(conformal_sizes))
                    if conformal_sizes
                    else 0.0
                ),
                "coverage_by_class": {
                    lab: (float(np.mean(vals)) if vals else float("nan"))
                    for lab, vals in conformal_by_class.items()
                },
                "coverage_by_class_detail": cov_ci_by_class,
            },
            "eval_wall_time_s": round(time.perf_counter() - t_eval0, 4),
            "pair_scoring_telemetry": self.get_pair_scoring_telemetry(),
            "training_provenance": dict(self.training_provenance),
        }

    def benchmark_scifact_squeeze(
        self,
        claims: Sequence[Mapping[str, Any]],
        *,
        top_k: int = 3,
        doc_top_m: int = 5,
    ) -> dict[str, Any]:
        """Benchmark Before (fixed `max_length=256`, unsorted, multi-pass) vs After (`pad-to-batch-max` + SDPA + single-pass dedup cache)."""
        import gc

        if not claims:
            return {}

        # Prewarm frozen Stage-1 BGE embeddings once so both Before & After measure cross-encoder + eval strictly
        self.prewarm_stage1_mining(claims, top_m=max(5, int(doc_top_m)))

        prev_dyn = self.dynamic_batching
        prev_dedup = self.dedup_cache
        has_fast_toggle = hasattr(self.cross_encoder, "set_fast_kernel_mode")
        prev_fast = bool(getattr(self.cross_encoder, "_fast_kernel_mode", True))

        def _read_current_mem_mb() -> tuple[float, float]:
            vram = 0.0
            if self.backbone_mode != "tiny_numpy" and is_neural_backend_available():
                import torch

                if torch.cuda.is_available() and self.device.startswith("cuda"):
                    vram = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
            rss = 0.0
            proc_status = Path("/proc/self/status")
            if proc_status.is_file():
                try:
                    for line in proc_status.read_text(encoding="utf-8").splitlines():
                        if line.startswith("VmRSS:"):
                            parts = line.split()
                            if len(parts) >= 2:
                                rss = float(parts[1]) / 1024.0
                            break
                except OSError:
                    rss = 0.0
            return vram, rss

        try:
            # --- 1. BEFORE: Fixed max_length=256, unsorted, eager + output_hidden_states=True, multi-pass ---
            self.dynamic_batching = False
            self.dedup_cache = False
            if has_fast_toggle:
                self.cross_encoder.set_fast_kernel_mode(False)
            self.reset_pair_scoring_stats(clear_cache=True)
            gc.collect()
            if self.backbone_mode != "tiny_numpy" and is_neural_backend_available():
                import torch

                if torch.cuda.is_available() and self.device.startswith("cuda"):
                    torch.cuda.reset_peak_memory_stats()

            t_b0 = time.perf_counter()
            eval_before = self.evaluate_scifact_split(claims, top_k=top_k, doc_top_m=doc_top_m)
            wall_before = max(time.perf_counter() - t_b0, 1e-9)
            tel_before = self.get_pair_scoring_telemetry()
            vram_before, rss_before = _read_current_mem_mb()

            # --- 2. AFTER: Length-sorted dynamic pad-to-batch-max (multiple of 8), SDPA, inference_mode, single-pass dedup ---
            self.dynamic_batching = True
            self.dedup_cache = True
            if has_fast_toggle:
                self.cross_encoder.set_fast_kernel_mode(True)
            self.reset_pair_scoring_stats(clear_cache=True)
            gc.collect()
            if self.backbone_mode != "tiny_numpy" and is_neural_backend_available():
                import torch

                if torch.cuda.is_available() and self.device.startswith("cuda"):
                    torch.cuda.reset_peak_memory_stats()

            t_a0 = time.perf_counter()
            eval_after = self.evaluate_scifact_split(claims, top_k=top_k, doc_top_m=doc_top_m)
            wall_after = max(time.perf_counter() - t_a0, 1e-9)
            tel_after = self.get_pair_scoring_telemetry()
            vram_after, rss_after = _read_current_mem_mb()
        finally:
            self.dynamic_batching = prev_dyn
            self.dedup_cache = prev_dedup
            if has_fast_toggle:
                self.cross_encoder.set_fast_kernel_mode(prev_fast)

        n_c = max(1, len(claims))
        req_b = int(tel_before["pair_requests_total"])
        req_a = int(tel_after["pair_requests_total"])
        eff_pps_before = float(req_b) / wall_before
        eff_pps_after = float(req_a) / wall_after
        ms_claim_before = 1000.0 * wall_before / float(n_c)
        ms_claim_after = 1000.0 * wall_after / float(n_c)
        raw_pps_before = float(tel_before["raw_kernel_pairs_per_sec"])
        raw_pps_after = float(tel_after["raw_kernel_pairs_per_sec"])
        peak_mem_before = vram_before if vram_before > 0.0 else float(tel_before["peak_batch_tensor_mb"])
        peak_mem_after = vram_after if vram_after > 0.0 else float(tel_after["peak_batch_tensor_mb"])

        hit1_diff = abs(
            float(eval_before["oracle_rationale_ranking"]["neural_nli_reranker"]["hit@1"])
            - float(eval_after["oracle_rationale_ranking"]["neural_nli_reranker"]["hit@1"])
        )
        sent_f1_diff = abs(
            float(eval_before["official_scifact_metrics"]["sentence_label"]["f1"])
            - float(eval_after["official_scifact_metrics"]["sentence_label"]["f1"])
        )
        stance_f1_diff = abs(
            float(eval_before["stance_verification_3way"]["neural_nli_macro_f1"])
            - float(eval_after["stance_verification_3way"]["neural_nli_macro_f1"])
        )
        cov_diff = abs(
            float(eval_before["split_conformal_90"]["empirical_coverage"])
            - float(eval_after["split_conformal_90"]["empirical_coverage"])
        )

        return {
            "n_claims_benchmarked": len(claims),
            "device": self.device,
            "before_unsqueezed": {
                "mode": "fixed_max_length_256_unsorted_multipass_eager",
                "eval_wall_time_s": round(wall_before, 4),
                "ms_per_claim": round(ms_claim_before, 3),
                "effective_eval_pairs_per_sec": round(eff_pps_before, 2),
                "raw_kernel_pairs_per_sec": round(raw_pps_before, 2),
                "peak_activation_or_vram_mb": round(peak_mem_before, 2),
                "peak_vram_mb": round(vram_before, 2),
                "vm_rss_mb": round(rss_before, 2),
                **tel_before,
            },
            "after_r01_squeezed": {
                "mode": "length_sorted_dynamic_pad8_sdpa_inference_mode_single_pass_dedup",
                "eval_wall_time_s": round(wall_after, 4),
                "ms_per_claim": round(ms_claim_after, 3),
                "effective_eval_pairs_per_sec": round(eff_pps_after, 2),
                "raw_kernel_pairs_per_sec": round(raw_pps_after, 2),
                "peak_activation_or_vram_mb": round(peak_mem_after, 2),
                "peak_vram_mb": round(vram_after, 2),
                "vm_rss_mb": round(rss_after, 2),
                **tel_after,
            },
            "speedup_summary": {
                "eval_wall_speedup_x": round(wall_before / wall_after, 3),
                "ms_per_claim_before": round(ms_claim_before, 3),
                "ms_per_claim_after": round(ms_claim_after, 3),
                "effective_pairs_per_sec_speedup_x": round(
                    eff_pps_after / max(eff_pps_before, 1e-9), 3
                ),
                "raw_kernel_pairs_per_sec_speedup_x": round(
                    raw_pps_after / max(raw_pps_before, 1e-9), 3
                ),
                "padded_token_reduction_x": round(
                    float(tel_before["padded_tokens"])
                    / float(max(1, int(tel_after["padded_tokens"]))),
                    3,
                ),
                "duplicate_pair_forwards_eliminated": int(
                    int(tel_before["unique_pairs_scored"]) - int(tel_after["unique_pairs_scored"])
                ),
                "peak_activation_memory_reduction_x": round(
                    peak_mem_before / max(peak_mem_after, 1e-9), 3
                )
                if peak_mem_after > 0.0
                else 1.0,
            },
            "parity_audit": {
                "oracle_hit1_abs_diff": round(hit1_diff, 8),
                "official_sentence_label_f1_abs_diff": round(sent_f1_diff, 8),
                "stance_3way_macro_f1_abs_diff": round(stance_f1_diff, 8),
                "conformal_coverage_90_abs_diff": round(cov_diff, 8),
                "exact_metric_parity": bool(
                    max(hit1_diff, sent_f1_diff, stance_f1_diff, cov_diff) <= 1e-6
                ),
            },
        }

    def evaluate_pubmedqa_domain_calibrated_split(
        self,
        pqa_items: Sequence[Mapping[str, Any]],
        *,
        calib_fraction: float = 0.50,
        seed: int = 2026,
    ) -> dict[str, Any]:
        """Optional MIT-licensed `PubMedQA` (`eval_only=False`) domain-prior + Mondrian calibration split.

        Strictly keeps the `SciFact`-trained neural backbone frozen (zero weight updates!),
        partitions `pqa_items` (`1,000` `pqa_labeled` items, `LONG_ANSWER` withheld) into a
        disjoint stratified `domain_calib` (`50%`) and `heldout_test` (`50%`) split, fits a
        lightweight 8-feature domain-prior head + Mondrian `90%` conformal quantiles on
        `domain_calib`, and evaluates strictly on `heldout_test`.
        """
        assert_dataset_trainable("pubmedqa")
        if len(pqa_items) < 2:
            return {"n_calib": 0, "n_test": len(pqa_items), "note": "insufficient items for split"}

        buckets: dict[str, list[tuple[int, Mapping[str, Any]]]] = {
            lab: [] for lab in STANCE_LABELS
        }
        for idx, it in enumerate(pqa_items):
            lab = canonicalize_stance_label(it["label"])
            buckets[lab].append((idx, it))

        rng = np.random.default_rng(seed)
        cal_items: list[Mapping[str, Any]] = []
        test_items: list[Mapping[str, Any]] = []
        cal_ids: set[int] = set()
        test_ids: set[int] = set()

        for lab in STANCE_LABELS:
            rows = buckets[lab]
            if not rows:
                continue
            perm = rng.permutation(len(rows))
            n_cal = max(1, int(round(len(rows) * float(calib_fraction)))) if len(rows) >= 2 else 0
            c_pos = set(int(x) for x in perm[:n_cal])
            for pos, (orig_i, row) in enumerate(rows):
                if pos in c_pos:
                    cal_items.append(row)
                    cal_ids.add(orig_i)
                else:
                    test_items.append(row)
                    test_ids.add(orig_i)

        # If every class had only 1 item (e.g. 3-item synthetic fixture), split overall list 50/50
        if not cal_items or not test_items:
            perm_all = rng.permutation(len(pqa_items))
            n_c = max(1, len(pqa_items) // 2)
            cal_ids = {int(i) for i in perm_all[:n_c]}
            test_ids = {int(i) for i in perm_all[n_c:]}
            cal_items = [pqa_items[i] for i in sorted(cal_ids)]
            test_items = [pqa_items[i] for i in sorted(test_ids)]

        assert not (cal_ids & test_ids), "PubMedQA domain_calib and heldout_test must be disjoint"
        self.prewarm_candidate_items([*cal_items, *test_items], nli_top_s=24)

        # Split `cal_items` 70/30 into prior-fit (`350`) and conformal-quantiles (`150`) for valid coverage
        n_prior = max(1, int(round(0.70 * len(cal_items))))
        cal_perm = rng.permutation(len(cal_items))
        prior_sub = [cal_items[int(i)] for i in cal_perm[:n_prior]]
        conf_sub = [cal_items[int(i)] for i in cal_perm[n_prior:]] or prior_sub

        px: list[np.ndarray] = []
        py: list[int] = []
        for it in prior_sub:
            cb = self._candidate_sentences_bundle(
                str(it["claim"]), it["evidence_sents"], title=str(it.get("title", ""))
            )
            px.append(cb["feat"])
            py.append(_STANCE_TO_IDX[canonicalize_stance_label(it["label"])])

        domain_head = self._fit_calibrated_head(px, py, alpha=self.alpha, l2_reg=4.0)

        c_probs: list[np.ndarray] = []
        c_labs: list[str] = []
        for it in conf_sub:
            cb = self._candidate_sentences_bundle(
                str(it["claim"]), it["evidence_sents"], title=str(it.get("title", ""))
            )
            p_vec, _ = domain_head.predict_proba_from_features(cb["feat"])
            c_probs.append(p_vec)
            c_labs.append(canonicalize_stance_label(it["label"]))
        domain_head.calibrate_split_conformal(np.vstack(c_probs), c_labs, alpha=self.alpha)

        y_true: list[str] = []
        y_zs: list[str] = []
        y_dom: list[str] = []
        dom_cov: list[bool] = []
        dom_sizes: list[int] = []
        dom_by_cls: dict[str, list[bool]] = {lab: [] for lab in STANCE_LABELS}

        for it in test_items:
            gold = canonicalize_stance_label(it["label"])
            y_true.append(gold)
            cb = self._candidate_sentences_bundle(
                str(it["claim"]), it["evidence_sents"], title=str(it.get("title", ""))
            )
            zs_p, _ = self.cand_stance_head.predict_proba_from_features(cb["feat"])
            y_zs.append(STANCE_LABELS[int(np.argmax(zs_p))])

            dm_p, _ = domain_head.predict_proba_from_features(cb["feat"])
            pset = domain_head.prediction_set_from_probs(dm_p)
            y_dom.append(STANCE_LABELS[int(np.argmax(dm_p))])
            covered = gold in pset
            dom_cov.append(covered)
            dom_by_cls[gold].append(covered)
            dom_sizes.append(len(pset))

        maj = majority_class_stance_baseline(y_true, eval_labels=STANCE_LABELS)
        return {
            "evaluation_regime": "domain_prior_calibrated_mit_split_backbone_frozen",
            "spdx_license": "MIT",
            "eval_only": False,
            "long_answer_excluded": True,
            "n_domain_calib": len(cal_items),
            "n_heldout_test": len(test_items),
            "calib_test_overlap": 0,
            **maj,
            "zero_shot_scifact_head_accuracy_on_test": float(
                np.mean([yt == yp for yt, yp in zip(y_true, y_zs)])
            ),
            "zero_shot_scifact_head_macro_f1_on_test": macro_f1_score(
                y_true, y_zs, labels=STANCE_LABELS
            ),
            "domain_calibrated_accuracy_on_test": float(
                np.mean([yt == yp for yt, yp in zip(y_true, y_dom)])
            ),
            "domain_calibrated_macro_f1_on_test": macro_f1_score(
                y_true, y_dom, labels=STANCE_LABELS
            ),
            "conformal_coverage_90": float(np.mean(dom_cov)) if dom_cov else float("nan"),
            "conformal_avg_set_size_90": float(np.mean(dom_sizes)) if dom_sizes else float("nan"),
            "conformal_coverage_by_class_90": {
                lab: (float(np.mean(vals)) if vals else float("nan"))
                for lab, vals in dom_by_cls.items()
            },
        }
