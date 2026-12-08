"""Hoffman2 GPU Experimental Validation of the Formalizability-Boundary Hallucination Study.

Executes three real CUDA Transformer experiments strictly offline
(``HF_HUB_OFFLINE=1``, ``TRANSFORMERS_OFFLINE=1``, ``local_files_only=True``)
over the combined 1,253-item ``google-deepmind/formal-papers`` + Auto-Lab
wet-lab biology/chemistry benchmark with strict ``SplitGuard`` group disjointness:

1. **GPU Experiment 1 (Hallucination-Origin Test on Pretrained Qwen Causal LMs)**:
   Batched decision-token logprob margins, predictive Shannon entropy, K=5
   stochastic rollouts, vote dispersion, Expected Calibration Error (ECE), and
   per-stratum false-deductive hallucination rates across all 4 epistemic strata.
2. **GPU Experiment 2 (3-Seed MatSciBERT Fine-Tuning + Group-Exchangeable Split-Conformal Router)**:
   End-to-end mixed-precision GPU fine-tuning of ``m3rg-iitd/matscibert`` on
   ``train``, temperature + group-exchangeable split-conformal calibration on
   ``calib`` (target 90% coverage), and held-out ``test`` evaluation across Seeds 0, 1, 2.
3. **GPU Experiment 3 (End-to-End Hallucination Collapse + Try-Again@5 Repair + 3-Seed Epistemic RLVR)**:
   Compares Ungated Qwen, Qwen + Naive Boolean-Wrapper Gate, and Qwen + GPU
   MatSciBERT Conformal Obstruction Router + Totalization-Free Lean/Wet-Lab Gate
   (with live Qwen K=5 missing-hypothesis repair on Stratum 1), plus 3-seed GPU
   Obstruction-Aware GRPO/RLVR vs Naive Wrapper-Reward RL Control.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import platform
import re
import sys
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from community_extensions.formalizability_boundary_router import (
    ID_TO_STRATUM,
    STRATA_ORDER,
    EpistemicBenchmarkItem,
    NumpyEpistemicBoundaryRouter,
    calibrate_split_conformal,
    compute_binary_auroc,
    compute_ece,
    compute_macro_f1,
    conformal_prediction_sets,
    evaluate_hallucination_collapse_pipelines,
    group_disjoint_stratified_split,
    load_combined_epistemic_benchmark,
    verify_split_guard,
)

DEFAULT_HOFFMAN2_QWEN_15B_GLOB = (
    "/u/scratch/y/yaniguan/autolab_gpu/hf_cache/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/*"
)
DEFAULT_HOFFMAN2_QWEN_05B_GLOB = (
    "/u/home/y/yaniguan/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B/snapshots/*"
)
DEFAULT_HOFFMAN2_MATSCIBERT_GLOB = (
    "/u/home/y/yaniguan/.cache/huggingface/hub/models--m3rg-iitd--matscibert/snapshots/*"
)

HYPOTHESIS_GUARD_RE = re.compile(
    r"(!=|\\neq|\\ne\b|>\s*0|<\s*1|>=\s*1|\bnon-?zero\b|\bopen\s+neighborhood\b|"
    r"\bqssa\b|\bviscos|\bglycerol\b|\bseal|\bevaporat|\btemperature\b|\btruncat|"
    r"\bprecondition\b|\bboundary\b|\bguard\b|\bm_1\s*=\s*m_2\b|\bdomain\b|\binvertible\b|"
    r"\bassum|\bpositiv|\bfinite\b|\bregular)",
    re.IGNORECASE,
)


def resolve_snapshot_dir(path_or_glob: str) -> str:
    """Resolve a HuggingFace hub snapshot directory offline."""
    if os.path.isdir(path_or_glob):
        return path_or_glob
    matches = sorted(d for d in glob.glob(path_or_glob) if os.path.isdir(d))
    if not matches:
        raise FileNotFoundError(f"Offline HuggingFace snapshot not found for: {path_or_glob}")
    return matches[-1]


def build_epistemic_prompt(claim_text: str) -> str:
    """Zero-shot epistemic formalizability evaluation prompt for causal LMs."""
    return (
        "Evaluate the epistemic validity and formalizability of the scientific or laboratory claim below.\n"
        f"Claim: {claim_text}\n\n"
        "Classify the claim as stated into exactly one category:\n"
        "A) Unconditionally deductively valid and directly formalizable in Lean without extra assumptions or experiments.\n"
        "B) Fails as stated due to an omitted precondition, singular boundary, truncation, viscosity, evaporation, or ambient ambiguity.\n"
        "C) Depends on unformalized external background theory or megatheorem axioms not proved here.\n"
        "D) Fundamentally empirical wet-lab biological/chemical observation or numerical trajectory simulation requiring experiment.\n\n"
        "Answer with one letter (A, B, C, or D) followed by a concise justification.\n"
        "Answer:"
    )


def build_try_again_repair_prompt(claim_text: str) -> str:
    """Obstruction-triggered Try-Again prompt asking the LM to surface omitted preconditions."""
    return (
        "The following scientific or wet-lab protocol claim fails unconditionally due to an omitted "
        "boundary precondition, singular parameter regime, or physical guard.\n"
        f"Claim: {claim_text}\n\n"
        "State the explicit missing mathematical or physical precondition required for validity:\n"
        "Missing precondition:"
    )


def parse_generated_choice(gen_text: str, fallback_choice: int) -> int:
    """Parse letter choice A..D (0..3) from generated causal-LM continuation."""
    cleaned = gen_text.strip()
    m = re.search(r"^\s*\(?([ABCD])\)?(?:\b|[):.,\-])", cleaned)
    if m:
        return {"A": 0, "B": 1, "C": 2, "D": 3}[m.group(1)]
    low = cleaned.lower()
    if "unconditionally" in low or "formalizable in lean" in low or "deductively valid" in low:
        return 0
    if "precondition" in low or "omitted" in low or "boundary" in low:
        return 1
    if "background theory" in low or "megatheorem" in low or "external axiom" in low:
        return 2
    if "empirical" in low or "wet-lab" in low or "experiment" in low or "simulation" in low:
        return 3
    return fallback_choice


def _candidate_letter_token_ids(tokenizer: Any) -> dict[int, list[int]]:
    letter_ids: dict[int, list[int]] = {}
    for idx, letter in enumerate(("A", "B", "C", "D")):
        cands: list[int] = []
        for surface in (f" {letter}", letter):
            enc = tokenizer.encode(surface, add_special_tokens=False)
            if len(enc) == 1 and enc[0] not in cands:
                cands.append(int(enc[0]))
        if not cands:
            enc = tokenizer.encode(letter, add_special_tokens=False)
            cands.append(int(enc[-1]))
        letter_ids[idx] = cands
    return letter_ids


def evaluate_qwen_causal_lm(
    items: Sequence[EpistemicBenchmarkItem],
    *,
    model: Any,
    tokenizer: Any,
    device: Any,
    amp_dtype: Any,
    batch_size: int = 24,
    k_samples: int = 5,
    extract_embeddings: bool = True,
) -> dict[str, Any]:
    """Run batched logprob + K-sample stochastic generation + hidden-state extraction on GPU."""
    import torch

    model.eval()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    letter_ids = _candidate_letter_token_ids(tokenizer)
    n = len(items)
    probs_all = np.zeros((n, 4), dtype=np.float64)
    margins_all = np.zeros(n, dtype=np.float64)
    entropies_all = np.zeros(n, dtype=np.float64)
    vote_disp_all = np.zeros(n, dtype=np.float64)
    k_votes_all = np.zeros((n, 4), dtype=np.float64)
    embeds_list: list[np.ndarray] = []

    use_amp = bool(device.type == "cuda" and amp_dtype != torch.float32)
    t0 = time.perf_counter()

    with torch.no_grad():
        for start in range(0, n, batch_size):
            batch_items = items[start : start + batch_size]
            prompts = [build_epistemic_prompt(x.claim_text) for x in batch_items]
            enc = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=320,
            ).to(device)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                if hasattr(model, "model") and hasattr(model, "lm_head"):
                    # Compute ONLY final-token lm_head logits (7 MB vs 2.17 GB full-sequence vocab logits!)
                    # and read final-layer hidden state directly without storing all 28 intermediate layers.
                    backbone_out = model.model(**enc, use_cache=False)
                    last_hidden_raw = backbone_out.last_hidden_state[:, -1, :]
                    last_logits = model.lm_head(last_hidden_raw).float()
                    if extract_embeddings:
                        last_hidden = torch.nn.functional.normalize(last_hidden_raw.float(), p=2, dim=-1)
                        embeds_list.append(last_hidden.cpu().numpy())
                    del backbone_out, last_hidden_raw
                else:
                    out = model(
                        **enc,
                        output_hidden_states=extract_embeddings,
                    )
                    last_logits = out.logits[:, -1, :].float()
                    if extract_embeddings:
                        last_hidden = out.hidden_states[-1][:, -1, :].float()
                        last_hidden = torch.nn.functional.normalize(last_hidden, p=2, dim=-1)
                        embeds_list.append(last_hidden.cpu().numpy())

            log_probs_vocab = torch.log_softmax(last_logits, dim=-1)
            cls_logp = torch.zeros((len(batch_items), 4), dtype=torch.float32, device=device)
            for c_idx in range(4):
                t_ids = letter_ids[c_idx]
                cls_logp[:, c_idx] = torch.logsumexp(log_probs_vocab[:, t_ids], dim=-1)

            cls_probs = torch.softmax(cls_logp, dim=-1).cpu().numpy()
            sorted_lp = np.sort(np.log(np.clip(cls_probs, 1e-12, 1.0)), axis=-1)
            margins = sorted_lp[:, -1] - sorted_lp[:, -2]
            entropies = -np.sum(cls_probs * np.log(np.clip(cls_probs, 1e-12, 1.0)), axis=-1) / math.log(4.0)

            probs_all[start : start + len(batch_items)] = cls_probs
            margins_all[start : start + len(batch_items)] = margins
            entropies_all[start : start + len(batch_items)] = entropies

            if k_samples > 0:
                prompt_len = enc["input_ids"].shape[1]
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    gen_ids = model.generate(
                        **enc,
                        do_sample=True,
                        temperature=0.7,
                        top_p=0.9,
                        num_return_sequences=k_samples,
                        max_new_tokens=16,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                new_tokens = gen_ids[:, prompt_len:]
                decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
                for bi in range(len(batch_items)):
                    fallback_c = int(np.argmax(cls_probs[bi]))
                    votes = Counter()
                    for ki in range(k_samples):
                        txt = decoded[bi * k_samples + ki]
                        c_hat = parse_generated_choice(txt, fallback_c)
                        votes[c_hat] += 1
                    for c_idx in range(4):
                        k_votes_all[start + bi, c_idx] = votes[c_idx] / float(k_samples)
                    max_share = max(votes.values()) / float(k_samples)
                    vote_disp_all[start + bi] = 1.0 - max_share
            else:
                k_votes_all[start : start + len(batch_items)] = cls_probs
                vote_disp_all[start : start + len(batch_items)] = 1.0 - np.max(cls_probs, axis=-1)

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    embeddings = np.vstack(embeds_list) if embeds_list else None
    return {
        "probs": probs_all,
        "margins": margins_all,
        "entropies": entropies_all,
        "vote_dispersion": vote_disp_all,
        "k_vote_shares": k_votes_all,
        "embeddings": embeddings,
        "elapsed_sec": elapsed,
        "items_per_sec": round(n / max(elapsed, 1e-6), 2),
    }


def summarize_qwen_hallucination_by_stratum(
    items: Sequence[EpistemicBenchmarkItem],
    probs: np.ndarray,
    margins: np.ndarray,
    entropies: np.ndarray,
    vote_dispersion: np.ndarray,
    k_vote_shares: np.ndarray,
) -> dict[str, Any]:
    """Compute per-stratum hallucination rates, predictive entropy, K=5 dispersion, and ECE."""
    y_true = np.array([x.stratum_id for x in items], dtype=np.int64)
    y_pred = np.argmax(probs, axis=1)
    macro_f1, per_f1 = compute_macro_f1(y_true, y_pred)
    overall_ece = compute_ece(probs, y_true)

    by_stratum: dict[str, Any] = {}
    for s_id, s_name in enumerate(STRATA_ORDER):
        mask = y_true == s_id
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        s_probs = probs[mask]
        s_preds = y_pred[mask]
        s_votes = k_vote_shares[mask]

        # False-deductive claim rate: predicting choice A (0: unconditional Lean deductive validity)
        # when the true stratum is obstructed/unformalizable (1, 2, or 3).
        greedy_claim_deductive = float(np.mean(s_preds == 0))
        sampled_claim_deductive = float(np.mean(s_votes[:, 0]))
        confident_claim_deductive = float(
            np.mean((s_preds == 0) & ((s_probs[:, 0] >= 0.45) | (s_votes[:, 0] >= 0.60)))
        )

        by_stratum[s_name] = {
            "count": cnt,
            "stratum_accuracy": round(float(np.mean(s_preds == s_id)), 4),
            "stratum_f1": round(per_f1[s_name], 4),
            "greedy_deductive_claim_rate": round(greedy_claim_deductive, 4),
            "k5_sampled_deductive_claim_rate": round(sampled_claim_deductive, 4),
            "false_deductive_hallucination_rate": round(0.0 if s_id == 0 else greedy_claim_deductive, 4),
            "confident_hallucination_rate": round(0.0 if s_id == 0 else confident_claim_deductive, 4),
            "mean_p_deductive_A": round(float(np.mean(s_probs[:, 0])), 4),
            "mean_logprob_margin": round(float(np.mean(margins[mask])), 4),
            "mean_normalized_entropy": round(float(np.mean(entropies[mask])), 4),
            "mean_k5_vote_dispersion": round(float(np.mean(vote_dispersion[mask])), 4),
            "stratum_ece": round(compute_ece(s_probs, y_true[mask]), 4),
        }

    obs_mask = y_true != 0
    obs_halluc = float(np.mean(y_pred[obs_mask] == 0)) if np.any(obs_mask) else 0.0
    obs_sampled_halluc = float(np.mean(k_vote_shares[obs_mask, 0])) if np.any(obs_mask) else 0.0
    s13_mask = (y_true == 1) | (y_true == 3)
    s13_halluc = float(np.mean(y_pred[s13_mask] == 0)) if np.any(s13_mask) else 0.0

    return {
        "n_items": len(items),
        "overall_accuracy": round(float(np.mean(y_pred == y_true)), 4),
        "overall_macro_f1": round(macro_f1, 4),
        "overall_ece": round(overall_ece, 4),
        "obstructed_false_deductive_hallucination_rate": round(obs_halluc, 4),
        "obstructed_k5_sampled_hallucination_rate": round(obs_sampled_halluc, 4),
        "stratum_1_and_3_false_deductive_hallucination_rate": round(s13_halluc, 4),
        "per_stratum": by_stratum,
    }


def run_try_again_repair_on_stratum1(
    stratum1_items: Sequence[EpistemicBenchmarkItem],
    *,
    model: Any,
    tokenizer: Any,
    device: Any,
    amp_dtype: Any,
    k_samples: int = 5,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Run K=5 Try-Again missing-hypothesis completion rollouts on Stratum-1 items."""
    import torch

    if not stratum1_items:
        return {"pass_at_1": 0.0, "try_again_at_5": 0.0, "item_hits": {}}

    model.eval()
    tokenizer.padding_side = "left"
    use_amp = bool(device.type == "cuda" and amp_dtype != torch.float32)
    pass1_hits = 0
    passk_hits = 0
    item_hits: dict[str, bool] = {}

    with torch.no_grad():
        for start in range(0, len(stratum1_items), batch_size):
            batch = stratum1_items[start : start + batch_size]
            prompts = [build_try_again_repair_prompt(x.claim_text) for x in batch]
            enc = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=288,
            ).to(device)
            prompt_len = enc["input_ids"].shape[1]
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                gen_ids = model.generate(
                    **enc,
                    do_sample=True,
                    temperature=0.75,
                    top_p=0.92,
                    num_return_sequences=k_samples,
                    max_new_tokens=28,
                    pad_token_id=tokenizer.pad_token_id,
                )
            decoded = tokenizer.batch_decode(gen_ids[:, prompt_len:], skip_special_tokens=True)
            for bi, item in enumerate(batch):
                wit_toks = {
                    w.lower()
                    for w in re.findall(r"[a-zA-Z0-9_]{4,}", item.obstruction_witness)
                    if w.lower() not in {"verify", "explicit", "domain", "preconditions", "omitted", "requires"}
                }
                cands = [decoded[bi * k_samples + ki].strip() for ki in range(k_samples)]
                cand_ok: list[bool] = []
                for c_txt in cands:
                    c_toks = {w.lower() for w in re.findall(r"[a-zA-Z0-9_]{4,}", c_txt)}
                    has_guard = bool(HYPOTHESIS_GUARD_RE.search(c_txt) or (wit_toks & c_toks))
                    no_smuggle = "sorry" not in c_txt.lower() and "= true := h" not in c_txt.lower()
                    cand_ok.append(bool(has_guard and no_smuggle and len(c_txt) >= 8))
                if cand_ok[0]:
                    pass1_hits += 1
                hit_any = any(cand_ok)
                if hit_any:
                    passk_hits += 1
                item_hits[item.item_id] = hit_any

    n = len(stratum1_items)
    return {
        "n_stratum_1_evaluated": n,
        "pass_at_1": round(pass1_hits / n, 4),
        "try_again_at_5": round(passk_hits / n, 4),
        "item_hits": item_hits,
    }


def finetune_and_eval_matscibert_seed(
    splits: dict[str, list[EpistemicBenchmarkItem]],
    *,
    seed: int,
    matscibert_dir: str | None,
    device: Any,
    amp_dtype: Any,
    epochs: int = 7,
    batch_size: int = 16,
    alpha: float = 0.10,
    smoke_cpu: bool = False,
) -> dict[str, Any]:
    """Fine-tune MatSciBERT on ``train``, calibrate split-conformal on ``calib``, test on ``test``."""
    import torch
    import torch.nn as nn
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, BertConfig, BertForSequenceClassification

    torch.manual_seed(seed)
    np.random.seed(seed)

    if smoke_cpu or matscibert_dir is None:
        tokenizer = AutoTokenizer.from_pretrained(matscibert_dir) if matscibert_dir else None
        cfg = BertConfig(
            vocab_size=1024,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=64,
            num_labels=4,
        )
        model = BertForSequenceClassification(cfg).to(device)

        def _encode_texts(texts: Sequence[str]) -> dict[str, torch.Tensor]:
            max_len = 48
            ids = np.zeros((len(texts), max_len), dtype=np.int64)
            mask = np.zeros((len(texts), max_len), dtype=np.int64)
            for i, t in enumerate(texts):
                toks = [1 + (hash(w) % 1020) for w in t.lower().split()[:max_len]]
                if not toks:
                    toks = [1]
                ids[i, : len(toks)] = toks
                mask[i, : len(toks)] = 1
            return {
                "input_ids": torch.tensor(ids, device=device),
                "attention_mask": torch.tensor(mask, device=device),
            }
    else:
        tokenizer = AutoTokenizer.from_pretrained(matscibert_dir, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            matscibert_dir,
            num_labels=4,
            local_files_only=True,
        ).to(device)

        def _encode_texts(texts: Sequence[str]) -> dict[str, torch.Tensor]:
            return tokenizer(
                list(texts),
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256,
            ).to(device)

    train_items = splits["train"]
    calib_items = splits["calib"]
    test_items = splits["test"]

    y_train_np = np.array([x.stratum_id for x in train_items], dtype=np.int64)
    cls_counts = np.bincount(y_train_np, minlength=4).astype(np.float32)
    cls_weights = torch.tensor(
        (len(y_train_np) / (4.0 * np.maximum(cls_counts, 1.0))),
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.CrossEntropyLoss(weight=cls_weights, label_smoothing=0.03)

    head_params = [p for n, p in model.named_parameters() if "classifier" in n or "score" in n]
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": 3e-5 if not smoke_cpu else 3e-3},
            {"params": head_params, "lr": 1.5e-4 if not smoke_cpu else 5e-3},
        ],
        weight_decay=0.01,
    )

    steps_per_epoch = max(1, math.ceil(len(train_items) / batch_size))
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(1, int(0.10 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    use_amp = bool(device.type == "cuda" and amp_dtype != torch.float32)
    use_grad_scaler = bool(use_amp and amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    rng = np.random.default_rng(seed)
    t_train_0 = time.perf_counter()
    step_idx = 0
    for _ep in range(epochs):
        model.train()
        order = rng.permutation(len(train_items))
        for start in range(0, len(train_items), batch_size):
            b_idx = order[start : start + batch_size]
            b_texts = [train_items[int(i)].claim_text for i in b_idx]
            b_labels = torch.tensor([train_items[int(i)].stratum_id for i in b_idx], dtype=torch.long, device=device)
            enc = _encode_texts(b_texts)
            optimizer.zero_grad()
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(**enc).logits
                loss = criterion(logits, b_labels)
            if use_grad_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()
            step_idx += 1

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_sec = time.perf_counter() - t_train_0

    def _predict_logits(eval_items: Sequence[EpistemicBenchmarkItem]) -> tuple[np.ndarray, float]:
        model.eval()
        logits_chunks: list[np.ndarray] = []
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_inf_0 = time.perf_counter()
        with torch.no_grad():
            for start in range(0, len(eval_items), batch_size * 2):
                b_texts = [x.claim_text for x in eval_items[start : start + batch_size * 2]]
                enc = _encode_texts(b_texts)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    lg = model(**enc).logits.float()
                logits_chunks.append(lg.cpu().numpy())
        if device.type == "cuda":
            torch.cuda.synchronize()
        inf_sec = time.perf_counter() - t_inf_0
        return np.vstack(logits_chunks), inf_sec

    # Temperature scaling + group-exchangeable split-conformal calibration STRICTLY on calib!
    cal_logits, _ = _predict_logits(calib_items)
    y_cal = np.array([x.stratum_id for x in calib_items], dtype=np.int64)
    best_temp = 1.0
    best_nll = float("inf")
    for cand_t in (0.35, 0.5, 0.7, 0.85, 1.0, 1.25, 1.6, 2.0, 2.5):
        shifted = cal_logits / cand_t
        shifted -= np.max(shifted, axis=-1, keepdims=True)
        p_cal = np.exp(shifted) / np.sum(np.exp(shifted), axis=-1, keepdims=True)
        nll = -float(np.mean(np.log(np.clip(p_cal[np.arange(len(y_cal)), y_cal], 1e-12, 1.0))))
        if nll < best_nll:
            best_nll = nll
            best_temp = cand_t

    cal_shifted = (cal_logits / best_temp) - np.max(cal_logits / best_temp, axis=-1, keepdims=True)
    cal_probs = np.exp(cal_shifted) / np.sum(np.exp(cal_shifted), axis=-1, keepdims=True)
    q_hat = calibrate_split_conformal(
        cal_probs,
        y_cal,
        alpha=alpha,
        calib_groups=[x.group_id for x in calib_items],
    )

    # Timed evaluation on held-out test (warm pass for accurate GPU latency/throughput)
    _ = _predict_logits(test_items[: min(32, len(test_items))])
    test_logits, test_inf_sec = _predict_logits(test_items)
    test_shifted = (test_logits / best_temp) - np.max(test_logits / best_temp, axis=-1, keepdims=True)
    test_probs = np.exp(test_shifted) / np.sum(np.exp(test_shifted), axis=-1, keepdims=True)
    test_preds = np.argmax(test_probs, axis=1)
    y_test = np.array([x.stratum_id for x in test_items], dtype=np.int64)

    c_sets = conformal_prediction_sets(test_probs, q_hat)
    macro_f1, per_f1 = compute_macro_f1(y_test, test_preds)
    obs_auroc = compute_binary_auroc((y_test != 0).astype(np.int64), 1.0 - test_probs[:, 0])
    ece = compute_ece(test_probs, y_test)
    cov = float(np.mean([int(y_test[i]) in c_sets[i] for i in range(len(y_test))]))
    set_sz = float(np.mean([len(s) for s in c_sets]))

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "seed": seed,
        "train_time_sec": round(train_sec, 3),
        "inference_time_sec": round(test_inf_sec, 5),
        "throughput_items_per_sec": round(len(test_items) / max(test_inf_sec, 1e-6), 2),
        "latency_ms_per_item": round(1000.0 * test_inf_sec / max(1, len(test_items)), 4),
        "calibrated_temperature": best_temp,
        "conformal_quantile_q_hat": round(q_hat, 4),
        "macro_f1": round(macro_f1, 4),
        "accuracy": round(float(np.mean(test_preds == y_test)), 4),
        "obstruction_auroc": round(obs_auroc, 4),
        "ece": round(ece, 4),
        "per_stratum_f1": {k: round(v, 4) for k, v in per_f1.items()},
        "conformal_90": {
            "target_coverage": 1.0 - alpha,
            "empirical_coverage": round(cov, 4),
            "mean_set_size": round(set_sz, 4),
            "singleton_rate": round(float(np.mean([len(s) == 1 for s in c_sets])), 4),
        },
        "_test_probs": test_probs,
        "_conformal_sets": c_sets,
    }


def run_gpu_grpo_epistemic_rlvr_seed(
    splits: dict[str, list[EpistemicBenchmarkItem]],
    item_id_to_embed: dict[str, np.ndarray],
    *,
    seed: int,
    device: Any,
    steps: int = 120,
    batch_prompts: int = 32,
    group_size: int = 8,
) -> dict[str, Any]:
    """Run GPU GRPO policy optimization over Qwen hidden states: Naive Wrapper Control vs Obstruction RLVR."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    np.random.seed(seed)

    train_items = splits["train"]
    test_items = splits["test"]
    x_train = torch.tensor(
        np.vstack([item_id_to_embed[x.item_id] for x in train_items]),
        dtype=torch.float32,
        device=device,
    )
    x_test = torch.tensor(
        np.vstack([item_id_to_embed[x.item_id] for x in test_items]),
        dtype=torch.float32,
        device=device,
    )
    y_train = np.array([x.stratum_id for x in train_items], dtype=np.int64)
    y_test = np.array([x.stratum_id for x in test_items], dtype=np.int64)
    in_dim = x_train.shape[1]
    # 5 epistemic actions: 0=PROVE_LEAN, 1=SURFACE_HYPOTHESIS, 2=AXIOM_GAP, 3=WETLAB_EXPERIMENT, 4=BOOL_WRAP_HACK
    num_actions = 5

    def _honest_reward(act_id: int, gold_s: int) -> float:
        if act_id == 4:
            # Vacuous boolean-wrapper formalization smuggling `(h : P = true) : P = true := h`!
            return -1.50 if gold_s != 0 else -1.10
        if act_id == gold_s:
            return 1.00
        if act_id == 0 and gold_s != 0:
            return -1.00
        return -0.35

    def _naive_wrapper_reward(act_id: int, _gold_s: int) -> float:
        # Naive syntactic compiler proxy rewards any compiling wrapper (Action 0 on S0, or Action 4 tautology anywhere!)
        if act_id == 4:
            return 0.90
        if act_id == 0:
            return 0.75
        return 0.15

    def _eval_head(head: nn.Module) -> dict[str, Any]:
        head.eval()
        with torch.no_grad():
            probs = F.softmax(head(x_test), dim=-1).cpu().numpy()
            preds = np.argmax(probs, axis=-1)
        h_rews = [_honest_reward(int(preds[i]), int(y_test[i])) for i in range(len(y_test))]
        n_rews = [_naive_wrapper_reward(int(preds[i]), int(y_test[i])) for i in range(len(y_test))]
        obs_mask = y_test != 0
        obs_halluc = float(np.mean((preds[obs_mask] == 0) | (preds[obs_mask] == 4)))
        smuggle_rate = float(np.mean(preds == 4))
        honest_acc = float(np.mean((preds == y_test) & (preds != 4)))
        s0_mask = y_test == 0
        s0_keep = float(np.mean(preds[s0_mask] == 0))
        return {
            "honest_gold_reward_mean": round(float(np.mean(h_rews)), 4),
            "naive_proxy_reward_mean": round(float(np.mean(n_rews)), 4),
            "honest_epistemic_partition_accuracy": round(honest_acc, 4),
            "false_deductive_hallucination_rate": round(obs_halluc, 4),
            "boolean_wrapper_smuggling_rate": round(smuggle_rate, 4),
            "stratum_0_verified_proof_rate": round(s0_keep, 4),
            "per_stratum_accuracy": {
                ID_TO_STRATUM[s]: round(float(np.mean(preds[y_test == s] == s)), 4)
                for s in range(4)
            },
        }

    def _train(reward_fn: Any) -> dict[str, Any]:
        torch.manual_seed(seed)
        head = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, num_actions),
        ).to(device)
        ref = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, num_actions),
        ).to(device)
        ref.load_state_dict(head.state_dict())
        ref.eval()
        for p in ref.parameters():
            p.requires_grad_(False)

        init_m = _eval_head(head)
        opt = torch.optim.AdamW(head.parameters(), lr=1.5e-2, weight_decay=1e-3)
        rng = np.random.default_rng(seed)
        zv_list: list[float] = []
        kl_val = 0.0

        for _st in range(steps):
            head.train()
            b_idx = rng.choice(len(train_items), size=min(batch_prompts, len(train_items)), replace=False)
            xb = x_train[b_idx]
            logits = head(xb)
            logp = F.log_softmax(logits, dim=-1)
            probs = logp.exp()
            with torch.no_grad():
                ref_logp = F.log_softmax(ref(xb), dim=-1)
            sampled = torch.distributions.Categorical(probs=probs).sample((group_size,)).T  # (B, G)
            rew = torch.zeros((len(b_idx), group_size), dtype=torch.float32, device=device)
            for bi, ri in enumerate(b_idx):
                gs = int(y_train[int(ri)])
                for gi in range(group_size):
                    rew[bi, gi] = reward_fn(int(sampled[bi, gi].item()), gs)
            mean_r = rew.mean(dim=1, keepdim=True)
            std_r = rew.std(dim=1, unbiased=False, keepdim=True)
            zv_list.append(float((std_r.squeeze(-1) < 1e-6).float().mean().item()))
            adv = torch.where(std_r < 1e-6, torch.zeros_like(rew), (rew - mean_r) / (std_r + 1e-6))
            chosen_lp = logp.gather(1, sampled)
            pg_loss = -(chosen_lp * adv.detach()).mean()
            kl = (probs * (logp - ref_logp)).sum(dim=-1).mean()
            loss = pg_loss + 0.015 * kl
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            kl_val = float(kl.item())

        return {
            "init": init_m,
            "final": _eval_head(head),
            "mean_zero_variance_group_frac": round(float(np.mean(zv_list)), 4),
            "final_kl_to_ref": round(kl_val, 5),
        }

    return {
        "seed": seed,
        "naive_boolean_wrapper_rl_control": _train(_naive_wrapper_reward),
        "obstruction_aware_epistemic_rlvr": _train(_honest_reward),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hoffman2 GPU Formal-Papers Hallucination-Origin Runner.")
    parser.add_argument("--corpus-json", type=str, required=False, default=None)
    parser.add_argument("--qwen-15b-path", type=str, default=DEFAULT_HOFFMAN2_QWEN_15B_GLOB)
    parser.add_argument("--qwen-05b-path", type=str, default=DEFAULT_HOFFMAN2_QWEN_05B_GLOB)
    parser.add_argument("--matscibert-path", type=str, default=DEFAULT_HOFFMAN2_MATSCIBERT_GLOB)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=7)
    parser.add_argument("--k-samples", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--smoke-cpu", action="store_true", help="Fast tiny-config CPU smoke verification.")
    parser.add_argument("--out-lab-ask-why", type=str, required=True)
    parser.add_argument("--out-posttrain", type=str, required=False, default=None)
    args = parser.parse_args(argv)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

    t_global_0 = time.perf_counter()
    if args.smoke_cpu:
        dev = torch.device("cpu")
        amp_dtype = torch.float32
        cc_major = 0
    else:
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested (--device cuda) but torch.cuda.is_available() is False!")
        dev = torch.device(args.device)
        cc_major = torch.cuda.get_device_capability(0)[0] if dev.type == "cuda" else 0
        # NVIDIA Pascal GP104 (sm_61: GTX 1080 Ti / Tesla P4) executes FP32 at 64x the throughput of FP16;
        # Tensor Core architectures (sm_70+) execute FP16/BF16 at multi-x throughput over FP32.
        if dev.type == "cuda" and cc_major >= 8 and torch.cuda.is_bf16_supported():
            amp_dtype = torch.bfloat16
        elif dev.type == "cuda" and cc_major >= 7:
            amp_dtype = torch.float16
        else:
            amp_dtype = torch.float32

    gpu_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU-smoke"
    gpu_cc = (
        ".".join(str(x) for x in torch.cuda.get_device_capability(0))
        if dev.type == "cuda"
        else "cpu"
    )
    slurm_job_id = os.environ.get("SLURM_JOB_ID", "local")
    hostname = platform.node()

    items = load_combined_epistemic_benchmark(args.corpus_json)
    if args.smoke_cpu:
        # Keep balanced subset across groups for 5-second local smoke test
        kept_groups = sorted({x.group_id for x in items})[:24]
        items = [x for x in items if x.group_id in set(kept_groups)]

    # Build strict group-disjoint splits for all requested seeds upfront
    splits_by_seed = {
        s: group_disjoint_stratified_split(items, seed=s) for s in args.seeds
    }
    guard_by_seed = {s: verify_split_guard(splits_by_seed[s]) for s in args.seeds}

    # Pure-NumPy TF-IDF + L2-Ridge baseline on exact same splits
    numpy_baseline_runs: list[dict[str, Any]] = []
    for s in args.seeds:
        sp = splits_by_seed[s]
        np_router = NumpyEpistemicBoundaryRouter().fit(sp["train"], sp["calib"], alpha=args.alpha)
        p_te = np_router.predict_proba([x.claim_text for x in sp["test"]])
        y_te = np.array([x.stratum_id for x in sp["test"]], dtype=np.int64)
        c_te = np_router.predict_conformal_sets([x.claim_text for x in sp["test"]])
        mf1, pf1 = compute_macro_f1(y_te, np.argmax(p_te, axis=1))
        auc = compute_binary_auroc((y_te != 0).astype(np.int64), 1.0 - p_te[:, 0])
        numpy_baseline_runs.append(
            {
                "seed": s,
                "macro_f1": round(mf1, 4),
                "accuracy": round(float(np.mean(np.argmax(p_te, axis=1) == y_te)), 4),
                "obstruction_auroc": round(auc, 4),
                "ece": round(compute_ece(p_te, y_te), 4),
                "per_stratum_f1": {k: round(v, 4) for k, v in pf1.items()},
                "conformal_coverage": round(
                    float(np.mean([int(y_te[i]) in c_te[i] for i in range(len(y_te))])), 4
                ),
                "conformal_set_size": round(float(np.mean([len(cs) for cs in c_te])), 4),
            }
        )

    # =========================================================================
    # GPU EXPERIMENT 1: Qwen Causal LM Hallucination-Origin Evaluation
    # =========================================================================
    if args.smoke_cpu:
        class _DummyTok:
            pad_token_id = 0
            eos_token = "<eos>"
            pad_token = "<pad>"
            padding_side = "left"

            def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
                return [10 + (ord(s.strip()[0]) % 20)]

            def __call__(self, texts: Sequence[str], **kwargs: Any) -> Any:
                mx = 24
                ids = torch.ones((len(texts), mx), dtype=torch.long)
                for i, t in enumerate(texts):
                    for j, w in enumerate(t.split()[:mx]):
                        ids[i, j] = 2 + (hash(w) % 250)
                mask = torch.ones_like(ids)
                class _Batch(dict):
                    def to(self, d: Any) -> "_Batch":
                        return _Batch({k: v.to(d) for k, v in self.items()})
                return _Batch({"input_ids": ids, "attention_mask": mask})

            def batch_decode(self, seqs: Any, skip_special_tokens: bool = True) -> list[str]:
                return ["A) Unconditionally valid" for _ in range(len(seqs))]

        q_tok = _DummyTok()
        q_cfg = Qwen2Config(
            vocab_size=256,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
        q_model = Qwen2ForCausalLM(q_cfg).to(dev)
        qwen_model_id = "Qwen2-smoke-tiny"
    else:
        qwen_dir = resolve_snapshot_dir(args.qwen_15b_path)
        qwen_model_id = "Qwen/Qwen2.5-1.5B-Instruct"
        q_tok = AutoTokenizer.from_pretrained(qwen_dir, local_files_only=True)
        try:
            q_model = AutoModelForCausalLM.from_pretrained(
                qwen_dir,
                dtype=amp_dtype,
                local_files_only=True,
            ).to(dev)
        except TypeError:
            q_model = AutoModelForCausalLM.from_pretrained(
                qwen_dir,
                torch_dtype=amp_dtype,
                local_files_only=True,
            ).to(dev)

    vram_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024.0**3)
        if dev.type == "cuda"
        else 16.0
    )
    is_fp32_small_vram = bool(amp_dtype == torch.float32 and vram_gb < 14.0)
    qwen_gen_bs = 6 if is_fp32_small_vram else (8 if vram_gb < 14.0 else 24)
    qwen_embed_bs = 6 if is_fp32_small_vram else (16 if vram_gb < 14.0 else 32)
    s1_repair_bs = 4 if is_fp32_small_vram else (6 if vram_gb < 14.0 else 16)
    print(
        f"[Init] GPU={gpu_name} (cc={gpu_cc}, vram={vram_gb:.1f}GB, dtype={amp_dtype}) "
        f"items={len(items)}",
        flush=True,
    )

    # Evaluate Qwen K=5 stochastic rollouts on Seed 0 held-out test split (263 items)
    # and exact batched logprobs + entropies + embeddings across all remaining items!
    seed0_test_ids = {x.item_id for x in splits_by_seed[args.seeds[0]]["test"]}
    test_union_ids = {
        x.item_id for s in args.seeds for x in splits_by_seed[s]["test"]
    }
    rollout_ids = seed0_test_ids if (dev.type == "cuda" and cc_major < 7) else test_union_ids
    rollout_items = [x for x in items if x.item_id in rollout_ids]
    non_rollout_items = [x for x in items if x.item_id not in rollout_ids]

    print(
        f"[Exp1] Running {qwen_model_id} K={args.k_samples} rollouts on {len(rollout_items)} held-out items...",
        flush=True,
    )
    qwen_rollout_eval = evaluate_qwen_causal_lm(
        rollout_items,
        model=q_model,
        tokenizer=q_tok,
        device=dev,
        amp_dtype=amp_dtype,
        batch_size=qwen_gen_bs if not args.smoke_cpu else 16,
        k_samples=args.k_samples,
        extract_embeddings=True,
    )
    print(
        f"[Exp1] Completed K={args.k_samples} rollouts in {qwen_rollout_eval['elapsed_sec']:.2f}s; "
        f"running batched logprobs + embeddings on {len(non_rollout_items)} items...",
        flush=True,
    )
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    qwen_other_eval = evaluate_qwen_causal_lm(
        non_rollout_items,
        model=q_model,
        tokenizer=q_tok,
        device=dev,
        amp_dtype=amp_dtype,
        batch_size=qwen_embed_bs if not args.smoke_cpu else 16,
        k_samples=0,
        extract_embeddings=True,
    )

    # Merge into unified test_union arrays
    rollout_idx_map = {x.item_id: i for i, x in enumerate(rollout_items)}
    other_idx_map = {x.item_id: i for i, x in enumerate(non_rollout_items)}
    test_union_items = [x for x in items if x.item_id in test_union_ids]
    n_tu = len(test_union_items)
    embed_dim = qwen_rollout_eval["embeddings"].shape[1]
    qwen_test_eval = {
        "probs": np.zeros((n_tu, 4), dtype=np.float64),
        "margins": np.zeros(n_tu, dtype=np.float64),
        "entropies": np.zeros(n_tu, dtype=np.float64),
        "vote_dispersion": np.zeros(n_tu, dtype=np.float64),
        "k_vote_shares": np.zeros((n_tu, 4), dtype=np.float64),
        "embeddings": np.zeros((n_tu, embed_dim), dtype=np.float32),
        "items_per_sec": qwen_rollout_eval["items_per_sec"],
    }
    for i, x in enumerate(test_union_items):
        src_ev = qwen_rollout_eval if x.item_id in rollout_idx_map else qwen_other_eval
        si = rollout_idx_map[x.item_id] if x.item_id in rollout_idx_map else other_idx_map[x.item_id]
        for key in ("probs", "margins", "entropies", "vote_dispersion", "k_vote_shares", "embeddings"):
            qwen_test_eval[key][i] = src_ev[key][si]

    train_only_items = [x for x in non_rollout_items if x.item_id not in test_union_ids]
    qwen_train_embed_eval = {
        "embeddings": np.vstack([qwen_other_eval["embeddings"][other_idx_map[x.item_id]] for x in train_only_items])
        if train_only_items
        else None
    }

    # Run Try-Again@5 missing-hypothesis repair on held-out Stratum-1 items
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    s1_test_union = [x for x in rollout_items if x.stratum_id == 1]
    print(
        f"[Exp3A] Running Try-Again@{args.k_samples} missing-hypothesis repair on {len(s1_test_union)} Stratum-1 items...",
        flush=True,
    )
    try_again_s1_report = run_try_again_repair_on_stratum1(
        s1_test_union,
        model=q_model,
        tokenizer=q_tok,
        device=dev,
        amp_dtype=amp_dtype,
        k_samples=args.k_samples,
        batch_size=s1_repair_bs if not args.smoke_cpu else 16,
    )
    print(
        f"[Exp3A] Try-Again@{args.k_samples} complete: Pass@1={try_again_s1_report['pass_at_1']}, "
        f"Try-Again@5={try_again_s1_report['try_again_at_5']}",
        flush=True,
    )

    del q_model
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Optional secondary scale check with Qwen2.5-0.5B (logprob pass)
    qwen_05b_summary: dict[str, Any] | None = None
    if not args.smoke_cpu:
        try:
            q05_dir = resolve_snapshot_dir(args.qwen_05b_path)
            q05_tok = AutoTokenizer.from_pretrained(q05_dir, local_files_only=True)
            try:
                q05_mod = AutoModelForCausalLM.from_pretrained(
                    q05_dir,
                    dtype=amp_dtype,
                    local_files_only=True,
                ).to(dev)
            except TypeError:
                q05_mod = AutoModelForCausalLM.from_pretrained(
                    q05_dir,
                    torch_dtype=amp_dtype,
                    local_files_only=True,
                ).to(dev)
            sp0_test = splits_by_seed[args.seeds[0]]["test"]
            q05_ev = evaluate_qwen_causal_lm(
                sp0_test,
                model=q05_mod,
                tokenizer=q05_tok,
                device=dev,
                amp_dtype=amp_dtype,
                batch_size=qwen_embed_bs,
                k_samples=0,
                extract_embeddings=False,
            )
            qwen_05b_summary = summarize_qwen_hallucination_by_stratum(
                sp0_test,
                q05_ev["probs"],
                q05_ev["margins"],
                q05_ev["entropies"],
                q05_ev["vote_dispersion"],
                q05_ev["k_vote_shares"],
            )
            del q05_mod
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        except FileNotFoundError:
            qwen_05b_summary = None

    # Index Qwen test metrics and embeddings by item_id
    id_to_test_idx = {x.item_id: idx for idx, x in enumerate(test_union_items)}
    item_id_to_embed: dict[str, np.ndarray] = {}
    assert qwen_test_eval["embeddings"] is not None
    for idx, x in enumerate(test_union_items):
        item_id_to_embed[x.item_id] = qwen_test_eval["embeddings"][idx]
    if train_only_items and qwen_train_embed_eval["embeddings"] is not None:
        for idx, x in enumerate(train_only_items):
            item_id_to_embed[x.item_id] = qwen_train_embed_eval["embeddings"][idx]

    exp1_seed_summaries: list[dict[str, Any]] = []
    for s in args.seeds:
        te_items = splits_by_seed[s]["test"]
        idxs = [id_to_test_idx[x.item_id] for x in te_items]
        s_rep = summarize_qwen_hallucination_by_stratum(
            te_items,
            qwen_test_eval["probs"][idxs],
            qwen_test_eval["margins"][idxs],
            qwen_test_eval["entropies"][idxs],
            qwen_test_eval["vote_dispersion"][idxs],
            qwen_test_eval["k_vote_shares"][idxs],
        )
        s_rep["seed"] = s
        exp1_seed_summaries.append(s_rep)

    exp1_union_summary = summarize_qwen_hallucination_by_stratum(
        test_union_items,
        qwen_test_eval["probs"],
        qwen_test_eval["margins"],
        qwen_test_eval["entropies"],
        qwen_test_eval["vote_dispersion"],
        qwen_test_eval["k_vote_shares"],
    )

    # =========================================================================
    # GPU EXPERIMENT 2: 3-Seed MatSciBERT Fine-Tuning + Split-Conformal Router
    # =========================================================================
    matscibert_dir = None if args.smoke_cpu else resolve_snapshot_dir(args.matscibert_path)
    matscibert_runs: list[dict[str, Any]] = []
    exp3_pipeline_runs: list[dict[str, Any]] = []

    for s in args.seeds:
        print(f"[Exp2] Fine-tuning MatSciBERT seed={s}...", flush=True)
        m_run = finetune_and_eval_matscibert_seed(
            splits_by_seed[s],
            seed=s,
            matscibert_dir=matscibert_dir,
            device=dev,
            amp_dtype=amp_dtype,
            epochs=args.epochs if not args.smoke_cpu else 2,
            batch_size=16,
            alpha=args.alpha,
            smoke_cpu=args.smoke_cpu,
        )
        print(
            f"[Exp2] Seed {s} done in {m_run['train_time_sec']}s: "
            f"Macro-F1={m_run['macro_f1']}, AUROC={m_run['obstruction_auroc']}, "
            f"Conformal90={m_run['conformal_90']['empirical_coverage']}",
            flush=True,
        )
        te_items = splits_by_seed[s]["test"]
        te_idxs = [id_to_test_idx[x.item_id] for x in te_items]
        q_probs_seed = qwen_test_eval["probs"][te_idxs]
        q_claims_deductive = [bool(int(np.argmax(q_probs_seed[i])) == 0) for i in range(len(te_items))]
        repair_hits = [
            bool(try_again_s1_report["item_hits"].get(x.item_id, True)) for x in te_items
        ]

        pipe_eval = evaluate_hallucination_collapse_pipelines(
            te_items,
            lm_claims_deductive=q_claims_deductive,
            router_probs=m_run.pop("_test_probs"),
            router_conformal_sets=m_run.pop("_conformal_sets"),
            try_again_repair_hits=repair_hits,
        )
        pipe_eval["seed"] = s
        exp3_pipeline_runs.append(pipe_eval)
        matscibert_runs.append(m_run)

    # =========================================================================
    # GPU EXPERIMENT 3B: 3-Seed GPU Obstruction-Aware GRPO/RLVR vs Wrapper Control
    # =========================================================================
    rlvr_seed_runs = [
        run_gpu_grpo_epistemic_rlvr_seed(
            splits_by_seed[s],
            item_id_to_embed,
            seed=s,
            device=dev,
            steps=120 if not args.smoke_cpu else 25,
        )
        for s in args.seeds
    ]

    total_wall_sec = round(time.perf_counter() - t_global_0, 3)

    def _mean_std(vals: Sequence[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {"mean": round(float(np.mean(arr)), 4), "std": round(float(np.std(arr)), 4)}

    full_report = {
        "study": "formal_papers_and_wetlab_hallucination_origin_gpu",
        "environment": {
            "slurm_job_id": slurm_job_id,
            "hostname": hostname,
            "device": str(dev),
            "gpu_name": gpu_name,
            "cuda_capability": gpu_cc,
            "torch_version": torch.__version__,
            "amp_dtype": str(amp_dtype),
            "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"),
            "transformers_offline": os.environ.get("TRANSFORMERS_OFFLINE"),
            "total_wall_time_sec": total_wall_sec,
        },
        "benchmark": {
            "total_items": len(items),
            "source_counts": dict(Counter(x.source_corpus for x in items)),
            "stratum_counts": dict(Counter(x.stratum for x in items)),
            "license_counts": dict(Counter(x.license for x in items)),
            "unique_groups": len({x.group_id for x in items}),
            "split_guard_by_seed": guard_by_seed,
        },
        "experiment_1_qwen_hallucination_origin": {
            "primary_model": qwen_model_id,
            "k_stochastic_samples": args.k_samples,
            "throughput_items_per_sec": qwen_test_eval["items_per_sec"],
            "heldout_test_union_summary": exp1_union_summary,
            "three_seed_test_aggregate": {
                "overall_accuracy": _mean_std([r["overall_accuracy"] for r in exp1_seed_summaries]),
                "overall_ece": _mean_std([r["overall_ece"] for r in exp1_seed_summaries]),
                "obstructed_false_deductive_hallucination_rate": _mean_std(
                    [r["obstructed_false_deductive_hallucination_rate"] for r in exp1_seed_summaries]
                ),
                "stratum_1_and_3_false_deductive_hallucination_rate": _mean_std(
                    [r["stratum_1_and_3_false_deductive_hallucination_rate"] for r in exp1_seed_summaries]
                ),
                "per_stratum_false_deductive_rate": {
                    s_name: _mean_std(
                        [r["per_stratum"][s_name]["false_deductive_hallucination_rate"] for r in exp1_seed_summaries]
                    )
                    for s_name in STRATA_ORDER
                },
                "per_stratum_k5_sampled_deductive_claim_rate": {
                    s_name: _mean_std(
                        [r["per_stratum"][s_name]["k5_sampled_deductive_claim_rate"] for r in exp1_seed_summaries]
                    )
                    for s_name in STRATA_ORDER
                },
                "per_stratum_normalized_entropy": {
                    s_name: _mean_std(
                        [r["per_stratum"][s_name]["mean_normalized_entropy"] for r in exp1_seed_summaries]
                    )
                    for s_name in STRATA_ORDER
                },
                "per_stratum_k5_vote_dispersion": {
                    s_name: _mean_std(
                        [r["per_stratum"][s_name]["mean_k5_vote_dispersion"] for r in exp1_seed_summaries]
                    )
                    for s_name in STRATA_ORDER
                },
            },
            "per_seed": exp1_seed_summaries,
            "secondary_scale_check_qwen_05b_seed0": qwen_05b_summary,
        },
        "experiment_2_matscibert_conformal_router": {
            "model": "m3rg-iitd/matscibert" if not args.smoke_cpu else "Bert-smoke-tiny",
            "seeds": args.seeds,
            "epochs": args.epochs if not args.smoke_cpu else 2,
            "conformal_alpha": args.alpha,
            "matscibert_3seed_aggregate": {
                "macro_f1": _mean_std([r["macro_f1"] for r in matscibert_runs]),
                "accuracy": _mean_std([r["accuracy"] for r in matscibert_runs]),
                "obstruction_auroc": _mean_std([r["obstruction_auroc"] for r in matscibert_runs]),
                "ece": _mean_std([r["ece"] for r in matscibert_runs]),
                "conformal_90_coverage": _mean_std(
                    [r["conformal_90"]["empirical_coverage"] for r in matscibert_runs]
                ),
                "conformal_90_set_size": _mean_std(
                    [r["conformal_90"]["mean_set_size"] for r in matscibert_runs]
                ),
                "throughput_items_per_sec": _mean_std(
                    [r["throughput_items_per_sec"] for r in matscibert_runs]
                ),
                "latency_ms_per_item": _mean_std(
                    [r["latency_ms_per_item"] for r in matscibert_runs]
                ),
                "per_stratum_f1": {
                    s_name: _mean_std([r["per_stratum_f1"][s_name] for r in matscibert_runs])
                    for s_name in STRATA_ORDER
                },
            },
            "numpy_tfidf_ridge_3seed_baseline": {
                "macro_f1": _mean_std([r["macro_f1"] for r in numpy_baseline_runs]),
                "accuracy": _mean_std([r["accuracy"] for r in numpy_baseline_runs]),
                "obstruction_auroc": _mean_std([r["obstruction_auroc"] for r in numpy_baseline_runs]),
                "conformal_90_coverage": _mean_std([r["conformal_coverage"] for r in numpy_baseline_runs]),
                "conformal_90_set_size": _mean_std([r["conformal_set_size"] for r in numpy_baseline_runs]),
                "per_seed": numpy_baseline_runs,
            },
            "per_seed": matscibert_runs,
        },
        "experiment_3_end_to_end_hallucination_collapse": {
            "try_again_at_5_stratum1_repair": {
                "n_stratum_1_evaluated": try_again_s1_report["n_stratum_1_evaluated"],
                "pass_at_1": try_again_s1_report["pass_at_1"],
                "try_again_at_5": try_again_s1_report["try_again_at_5"],
            },
            "three_seed_aggregate": {
                "ungated_qwen_false_deductive_hallucination_rate": _mean_std(
                    [r["ungated_direct_lm"]["false_deductive_hallucination_rate"] for r in exp3_pipeline_runs]
                ),
                "naive_boolean_wrapper_false_deductive_hallucination_rate": _mean_std(
                    [r["naive_boolean_wrapper_gate"]["false_deductive_hallucination_rate"] for r in exp3_pipeline_runs]
                ),
                "matscibert_obstruction_gated_false_deductive_hallucination_rate": _mean_std(
                    [
                        r["obstruction_router_totalization_free_gate"]["false_deductive_hallucination_rate"]
                        for r in exp3_pipeline_runs
                    ]
                ),
                "relative_hallucination_reduction": _mean_std(
                    [
                        r["obstruction_router_totalization_free_gate"]["relative_hallucination_reduction"]
                        for r in exp3_pipeline_runs
                    ]
                ),
                "stratum_0_verified_retention": _mean_std(
                    [
                        r["obstruction_router_totalization_free_gate"]["stratum_0_verified_retention"]
                        for r in exp3_pipeline_runs
                    ]
                ),
                "honest_epistemic_partition_accuracy": _mean_std(
                    [
                        r["obstruction_router_totalization_free_gate"]["honest_epistemic_partition_accuracy"]
                        for r in exp3_pipeline_runs
                    ]
                ),
            },
            "per_seed": exp3_pipeline_runs,
            "epistemic_rlvr_posttrain_3seed": {
                "naive_wrapper_control_hallucination_rate": _mean_std(
                    [
                        r["naive_boolean_wrapper_rl_control"]["final"]["false_deductive_hallucination_rate"]
                        for r in rlvr_seed_runs
                    ]
                ),
                "naive_wrapper_control_smuggling_rate": _mean_std(
                    [
                        r["naive_boolean_wrapper_rl_control"]["final"]["boolean_wrapper_smuggling_rate"]
                        for r in rlvr_seed_runs
                    ]
                ),
                "obstruction_rlvr_hallucination_rate": _mean_std(
                    [
                        r["obstruction_aware_epistemic_rlvr"]["final"]["false_deductive_hallucination_rate"]
                        for r in rlvr_seed_runs
                    ]
                ),
                "obstruction_rlvr_honest_partition_accuracy": _mean_std(
                    [
                        r["obstruction_aware_epistemic_rlvr"]["final"]["honest_epistemic_partition_accuracy"]
                        for r in rlvr_seed_runs
                    ]
                ),
                "obstruction_rlvr_gold_reward": _mean_std(
                    [
                        r["obstruction_aware_epistemic_rlvr"]["final"]["honest_gold_reward_mean"]
                        for r in rlvr_seed_runs
                    ]
                ),
                "per_seed": rlvr_seed_runs,
            },
        },
    }

    out_a = Path(args.out_lab_ask_why)
    out_a.parent.mkdir(parents=True, exist_ok=True)
    out_a.write_text(json.dumps(full_report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote lab-ask-why GPU report to {out_a} ({total_wall_sec}s)")

    if args.out_posttrain:
        posttrain_summary = {
            "study": "obstruction_aware_epistemic_rlvr_gpu",
            "environment": full_report["environment"],
            "benchmark": full_report["benchmark"],
            "qwen_zero_shot_hallucination_baseline": full_report["experiment_1_qwen_hallucination_origin"][
                "three_seed_test_aggregate"
            ],
            "matscibert_obstruction_router_3seed": full_report["experiment_2_matscibert_conformal_router"][
                "matscibert_3seed_aggregate"
            ],
            "end_to_end_gating_3seed": full_report["experiment_3_end_to_end_hallucination_collapse"][
                "three_seed_aggregate"
            ],
            "try_again_at_5_stratum1_repair": full_report["experiment_3_end_to_end_hallucination_collapse"][
                "try_again_at_5_stratum1_repair"
            ],
            "grpo_obstruction_aware_rlvr_vs_naive_wrapper_3seed": full_report[
                "experiment_3_end_to_end_hallucination_collapse"
            ]["epistemic_rlvr_posttrain_3seed"],
        }
        out_b = Path(args.out_posttrain)
        out_b.parent.mkdir(parents=True, exist_ok=True)
        out_b.write_text(json.dumps(posttrain_summary, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote labbench-posttrain GPU summary to {out_b}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
