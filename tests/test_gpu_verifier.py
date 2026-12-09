"""Offline unit tests for Wave 8 `SciFactJointCrossEncoder`, `TrainedNeuralEpistemicVerifier`, and GPU CLI."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from lab_ask_why import (
    EVAL_ONLY_CANARY_NEEDLES,
    STANCE_LABELS,
    SciFactJointCrossEncoder,
    TrainedNeuralEpistemicVerifier,
    assert_dataset_trainable,
    calibrate_bilateral_conflict_threshold,
    compute_multitask_loss_numpy_ref,
    is_neural_backend_available,
    mine_scifact_multitask_examples,
    pad_length_to_multiple,
    scifact_claim_to_polar_question,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_gpu_cli_module() -> Any:
    path = REPO_ROOT / "scripts" / "train_scifact_gpu.py"
    spec = importlib.util.spec_from_file_location("train_scifact_gpu_cli", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_synthetic_scifact_dataset() -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    corpus: dict[int, dict[str, Any]] = {}
    train_claims: list[dict[str, Any]] = []
    dev_claims: list[dict[str, Any]] = []

    for idx in range(1, 31):
        corpus[idx] = {
            "doc_id": idx,
            "title": f"Experimental Kinase Signaling Study {idx}",
            "abstract": [
                f"Background: Metabolic pathway P{idx} regulates cellular homeostasis in hepatocytes.",
                f"Methods: Cultured cells were treated with compound C{idx} across standard buffers.",
                f"Results: Compound C{idx} activates kinase K{idx} and increases substrate phosphorylation by {20 + idx}%.",
                f"Inhibitor B{idx} abolishes kinase K{idx} catalysis and reduces survival rather than activating K{idx}.",
                f"Control vehicle DMSO did not alter baseline actin expression in replicate wells.",
                f"Conclusions: Selective modulation of kinase K{idx} controls metabolic flux in pathway P{idx}.",
            ],
        }

    for i in range(1, 25):
        if i <= 8:
            train_claims.append(
                {
                    "id": 1000 + i,
                    "claim": f"Compound C{i} activates kinase K{i} and increases substrate phosphorylation.",
                    "evidence": {str(i): [{"sentences": [2], "label": "SUPPORT"}]},
                    "cited_doc_ids": [i],
                }
            )
        elif i <= 16:
            train_claims.append(
                {
                    "id": 1000 + i,
                    "claim": f"Inhibitor B{i} activates kinase K{i} and increases survival.",
                    "evidence": {str(i): [{"sentences": [3], "label": "CONTRADICT"}]},
                    "cited_doc_ids": [i],
                }
            )
        else:
            train_claims.append(
                {
                    "id": 1000 + i,
                    "claim": f"Compound C{i} induces room-temperature superconductivity in cuprates.",
                    "evidence": {},
                    "cited_doc_ids": [i],
                }
            )

    for j in range(25, 31):
        if j <= 26:
            dev_claims.append(
                {
                    "id": 2000 + j,
                    "claim": f"Compound C{j} activates kinase K{j} and increases substrate phosphorylation.",
                    "evidence": {str(j): [{"sentences": [2], "label": "SUPPORT"}]},
                    "cited_doc_ids": [j],
                }
            )
        elif j <= 28:
            dev_claims.append(
                {
                    "id": 2000 + j,
                    "claim": f"Inhibitor B{j} activates kinase K{j} and increases survival.",
                    "evidence": {str(j): [{"sentences": [3], "label": "CONTRADICT"}]},
                    "cited_doc_ids": [j],
                }
            )
        else:
            dev_claims.append(
                {
                    "id": 2000 + j,
                    "claim": f"Compound C{j} regulates stellar nucleosynthesis in supernovae.",
                    "evidence": {},
                    "cited_doc_ids": [j],
                }
            )

    return corpus, train_claims, dev_claims


def test_eval_only_canary_and_split_leakage_guards() -> None:
    # 1. All 4 eval_only datasets MUST reject training fits with PermissionError
    for eval_ds in ("chembench", "litqa2", "lab_bench", "labbench2"):
        with pytest.raises(PermissionError, match="eval_only"):
            assert_dataset_trainable(eval_ds)

    # 2. Trainable datasets pass guard cleanly
    assert_dataset_trainable("scifact", [{"id": 1, "claim": "Metformin activates AMPK."}])
    assert_dataset_trainable("pubmedqa", [{"id": 2, "claim": "Does metformin activate AMPK?"}])

    # 3. Canary GUID needle inside any training claim or corpus document raises PermissionError
    canary_claim = [{"id": 99, "claim": f" leaked item {EVAL_ONLY_CANARY_NEEDLES[0]}"}]
    with pytest.raises(PermissionError, match="canary"):
        assert_dataset_trainable("scifact", canary_claim)

    canary_corpus = {1: {"doc_id": 1, "title": "Leak", "abstract": [EVAL_ONLY_CANARY_NEEDLES[-1]]}}
    with pytest.raises(PermissionError, match="canary"):
        assert_dataset_trainable("scifact", [{"id": 1, "claim": "Clean claim."}], canary_corpus)

    # 4. Overlap with held-out dev/calib claim IDs raises ValueError
    with pytest.raises(ValueError, match="Zero-leakage violation"):
        assert_dataset_trainable(
            "scifact",
            [{"id": "dev-42", "claim": "Some claim."}],
            forbidden_claim_ids={"dev-42", "dev-99"},
        )


def test_hard_negative_and_scientific_nei_mining_and_polar_questions() -> None:
    corpus, train_claims, _ = _build_synthetic_scifact_dataset()

    def _dummy_retrieve(claim: str, top_m: int = 5) -> list[int]:
        _ = claim
        return list(corpus.keys())[:top_m]

    def _dummy_s1_score(claim: str, sents: list[str], title: str = "") -> np.ndarray:
        _ = title
        c_words = set(claim.lower().split())
        return np.array(
            [len(c_words & set(s.lower().split())) / float(max(1, len(c_words))) for s in sents],
            dtype=np.float64,
        )

    mining = mine_scifact_multitask_examples(
        train_claims,
        corpus,
        retrieve_docs_fn=_dummy_retrieve,
        score_sentences_stage1_fn=_dummy_s1_score,
        seed=7,
        polar_question_fraction=0.50,
    )

    assert mining.n_fit_claims == len(train_claims)
    assert len(mining.rationale_triplets) > 20
    assert any(t.neg_source == "in_abstract" for t in mining.rationale_triplets)
    assert any(t.neg_source == "retrieved_abstract" for t in mining.rationale_triplets)
    for t in mining.rationale_triplets:
        assert t.pos_sentence != t.neg_sentence
        assert t.pos_stance_idx in {0, 1}

    assert mining.n_support_contexts >= 8
    assert mining.n_contradict_contexts >= 8
    assert mining.n_nei_contexts >= 8
    source_kinds = {ex.source_kind for ex in mining.stance_examples}
    assert "gold_rationale" in source_kinds
    assert "noinfo_cited" in source_kinds
    assert "unannotated_retrieved" in source_kinds
    assert "polar_question" in source_kinds

    q1 = scifact_claim_to_polar_question("Metformin activates hepatic AMPK signaling.")
    assert q1.endswith("?") and q1.startswith("Does ")
    q2 = scifact_claim_to_polar_question("Rare variants are associated with complex traits.")
    assert q2.endswith("?") and q2.startswith("Are ")


def test_multitask_loss_properties_and_optional_torch_cross_encoder() -> None:
    # 1. Reference multi-task loss verifies BCE + pairwise margin + 3-way CE properties
    good = compute_multitask_loss_numpy_ref(
        pos_rat_logits=np.array([2.5, 2.2]),
        neg_rat_logits=np.array([-2.0, -1.8]),
        stance_logits=np.array([[3.0, -1.0, -1.0], [-1.0, 3.0, -1.0]]),
        stance_targets=np.array([0, 1]),
        margin=1.0,
    )
    bad = compute_multitask_loss_numpy_ref(
        pos_rat_logits=np.array([-1.0, -0.5]),
        neg_rat_logits=np.array([1.5, 1.2]),
        stance_logits=np.array([[-1.0, 2.0, 1.0], [2.0, -1.0, 1.0]]),
        stance_targets=np.array([0, 1]),
        margin=1.0,
    )
    assert good["rationale_margin_loss"] == pytest.approx(0.0)
    assert bad["rationale_margin_loss"] > 1.5
    assert good["total_loss"] < bad["total_loss"]

    if not is_neural_backend_available():
        return

    # 2. Full PyTorch + Transformers offline tiny BertConfig autograd & residual init verification
    import torch

    tok, joint_model, idx_map = SciFactJointCrossEncoder.from_pretrained_or_tiny(
        backbone_mode="tiny_config",
        seed=11,
    )
    assert set(idx_map.keys()) == {"SUPPORT", "CONTRADICT", "NEI"}
    joint_model.train()

    pos_enc = tok(
        ["Compound C1 activates kinase K1.", "Inhibitor B2 abolishes kinase K2."],
        ["Compound C1 activates kinase K1.", "Inhibitor B2 activates kinase K2."],
        return_tensors="pt",
    )
    neg_enc = tok(
        ["DMSO vehicle did not alter actin.", "Background homeostasis pathway."],
        ["Compound C1 activates kinase K1.", "Inhibitor B2 activates kinase K2."],
        return_tensors="pt",
    )
    ctx_enc = tok(
        [
            "Compound C1 activates kinase K1.",
            "Inhibitor B2 abolishes kinase K2.",
            "DMSO vehicle did not alter actin.",
        ],
        [
            "Compound C1 activates kinase K1.",
            "Inhibitor B2 activates kinase K2.",
            "Compound C1 induces superconductivity.",
        ],
        return_tensors="pt",
    )
    pos_st = torch.tensor([0, 1], dtype=torch.long)
    ctx_st = torch.tensor([0, 1, 2], dtype=torch.long)

    opt = torch.optim.AdamW(joint_model.parameters(), lr=5e-3)
    initial_loss = None
    final_loss = None
    for step_i in range(6):
        opt.zero_grad()
        out_loss = joint_model.compute_multitask_batch_loss(
            pos_enc=pos_enc,
            neg_enc=neg_enc,
            pos_stance_targets=pos_st,
            ctx_enc=ctx_enc,
            ctx_stance_targets=ctx_st,
        )
        loss_t = out_loss["loss"]
        assert torch.isfinite(loss_t)
        loss_t.backward()
        if step_i == 0:
            initial_loss = float(loss_t.item())
            assert joint_model.stance_bias.grad is not None
            assert joint_model.rationale_head[1].weight.grad is not None
        opt.step()
        final_loss = float(loss_t.item())

    assert initial_loss is not None and final_loss is not None
    assert final_loss < initial_loss


def test_single_passage_negative_control_fpr_calibration_and_end_to_end_verifier() -> None:
    # Regression guard for old 0.85 upper-clamp bug when NLI probabilities are sharp (0.88..0.98)
    sharp_neg_scores = [0.10 + 0.01 * i for i in range(85)] + [
        0.88, 0.89, 0.90, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97,
        0.975, 0.98, 0.985, 0.99, 0.992,
    ]
    cal = calibrate_bilateral_conflict_threshold(sharp_neg_scores, target_fpr=0.05)
    assert cal["threshold"] > 0.90, "Must NOT artificially clamp threshold at 0.85!"
    assert cal["calib_empirical_fpr"] <= 0.05

    corpus, train_claims, dev_claims = _build_synthetic_scifact_dataset()
    mode = "tiny_config" if is_neural_backend_available() else "tiny_numpy"

    verifier = TrainedNeuralEpistemicVerifier.fit_on_scifact_train(
        corpus,
        train_claims,
        dataset_id="scifact",
        exclude_doc_ids={str(d) for d in range(25, 31)},
        forbidden_claim_ids={c["id"] for c in dev_claims},
        backbone_mode=mode,
        alpha=0.10,
        target_conflict_fpr=0.05,
        calib_fraction=0.25,
        split_seed=2026,
        train_seed=0,
        epochs=2,
        max_steps=4,
    )

    prov = verifier.training_provenance
    assert prov["trained"] is True
    assert prov["conflict_calibration"]["calib_empirical_fpr"] <= 0.05
    assert verifier.open_stance_head.is_calibrated is True
    assert verifier.cand_stance_head.is_calibrated is True

    dev_eval = verifier.evaluate_scifact_split(dev_claims, top_k=3, doc_top_m=5)
    assert dev_eval["total_claims"] == len(dev_claims)
    assert 0.0 <= dev_eval["oracle_rationale_ranking"]["neural_nli_reranker"]["hit@1"] <= 1.0
    assert 0.0 <= dev_eval["split_conformal_90"]["empirical_coverage"] <= 1.0

    pred = verifier.verify_candidate_sentences(
        dev_claims[0]["claim"],
        corpus[25]["abstract"],
        title=corpus[25]["title"],
        top_k=2,
    )
    assert pred.predicted_label in STANCE_LABELS
    assert abs(sum(pred.probabilities.values()) - 1.0) < 1e-6
    assert len(pred.conformal_set) >= 1

    mcq_sc = verifier.score_mcq_options(
        "Which kinase does Compound C25 activate?",
        ["kinase K25", "actin", "cuprate"],
        corpus[25]["abstract"],
    )
    assert len(mcq_sc) == 3

    pqa_items = [
        {
            "claim": f"Does Compound C{i} activate kinase K{i}?",
            "evidence_sents": corpus[i]["abstract"],
            "title": f"PubMed:{i}",
            "label": "SUPPORT" if i % 3 == 0 else ("CONTRADICT" if i % 3 == 1 else "NEI"),
        }
        for i in range(1, 13)
    ]
    dom_res = verifier.evaluate_pubmedqa_domain_calibrated_split(pqa_items, calib_fraction=0.5, seed=2026)
    assert dom_res["calib_test_overlap"] == 0
    assert dom_res["n_domain_calib"] + dom_res["n_heldout_test"] == 12


def test_train_scifact_gpu_cli_smoke_and_fail_closed(tmp_path: Path) -> None:
    cli_mod = _load_gpu_cli_module()
    empty_root = tmp_path / "empty_bench_data"
    out_json = tmp_path / "smoke_gpu_out.json"

    # 1. Fail closed when --offline without cached data and without --allow-synthetic
    rc_fail = cli_mod.main(
        [
            "--smoke",
            "--offline",
            "--tiny-offline",
            "--data-root",
            str(empty_root),
            "--out",
            str(out_json),
        ]
    )
    assert rc_fail != 0
    assert not out_json.exists()

    # 2. End-to-end --smoke --offline --allow-synthetic --tiny-offline --compile-gpu --pubmedqa-domain-calib
    rc_ok = cli_mod.main(
        [
            "--smoke",
            "--offline",
            "--allow-synthetic",
            "--tiny-offline",
            "--compile-gpu",
            "--pubmedqa-domain-calib",
            "--data-root",
            str(empty_root),
            "--out",
            str(out_json),
        ]
    )
    assert rc_ok == 0
    assert out_json.is_file()

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "lab-ask-why-wave8-scifact-gpu/v1"
    assert payload["data_source"] == "synthetic_fixture"
    assert payload["is_smoke"] is True
    assert "device" in payload
    assert "cpu_model" in payload
    assert "gpu_name" in payload
    assert "slurm_job_id" in payload
    assert payload["dynamic_length_sorted_batching"] is True
    assert payload["pad_to_multiple_of"] == 8
    assert payload["single_pass_pair_dedup_cache"] is True
    assert payload["compile_gpu_requested"] is True
    assert "squeeze_benchmark" in payload
    assert payload["squeeze_benchmark"]["parity_audit"]["exact_metric_parity"] is True
    assert payload["wall_time_s"] >= 0.0
    assert payload["peak_vram_mb"] >= 0.0
    assert payload["leakage_audit"]["scifact_train_dev_claim_id_overlap"] == 0
    assert all(payload["leakage_audit"]["eval_only_guards_verified"].values())
    assert "scifact_dev_oracle_hit1" in payload["summary_mean_std"]
    assert "conflictbank_cb_qa_neg_ctrl_fpr" in payload["summary_mean_std"]
    assert "pubmedqa_domain_calib_test_accuracy" in payload["summary_mean_std"]


def test_dynamic_length_sorted_batching_order_restoration_and_unsorted_parity() -> None:
    assert pad_length_to_multiple(1, multiple=8, max_length=256) == 8
    assert pad_length_to_multiple(8, multiple=8, max_length=256) == 8
    assert pad_length_to_multiple(9, multiple=8, max_length=256) == 16
    assert pad_length_to_multiple(43, multiple=8, max_length=256) == 48
    assert pad_length_to_multiple(253, multiple=8, max_length=256) == 256

    corpus, _, _ = _build_synthetic_scifact_dataset()
    mode = "tiny_config" if is_neural_backend_available() else "tiny_numpy"
    verifier = TrainedNeuralEpistemicVerifier(
        corpus,
        backbone_mode=mode,
        batch_size=16,
        dynamic_batching=True,
        dedup_cache=True,
        pad_to_multiple_of=8,
        seed=13,
    )

    # Construct 40 heterogeneous-length (premise, hypothesis) pairs spanning multiple mini-batches
    pairs: list[tuple[str, str]] = []
    for idx in range(40):
        repeat_n = 1 + (idx * 7) % 11
        premise = " ".join(
            [f"Compound C{idx} modulates kinase K{idx} phosphorylation by {10 + idx}%."] * repeat_n
        )
        hyp = (
            f"Compound C{idx} activates kinase K{idx}."
            if idx % 2 == 0
            else f"Does Compound C{idx} inhibit pathway P{idx} in cultured hepatocytes under buffer {idx}?"
        )
        pairs.append((premise, hyp))

    # 1. Exact permutation invariance across random input shuffles (100% bit-exact order restoration!)
    verifier.reset_pair_scoring_stats(clear_cache=True)
    rat_ref, st_ref = verifier.score_joint_pairs(pairs, max_length=256, dynamic_batching=True, dedup_cache=False)
    tel_dyn = verifier.get_pair_scoring_telemetry()

    rng = np.random.default_rng(2026)
    for _ in range(5):
        perm = rng.permutation(len(pairs))
        inv_perm = np.argsort(perm)
        shuffled_pairs = [pairs[int(i)] for i in perm]
        verifier.reset_pair_scoring_stats(clear_cache=True)
        rat_shuf, st_shuf = verifier.score_joint_pairs(
            shuffled_pairs,
            max_length=256,
            dynamic_batching=True,
            dedup_cache=False,
        )
        np.testing.assert_allclose(rat_shuf[inv_perm], rat_ref, rtol=0.0, atol=1e-7)
        np.testing.assert_allclose(st_shuf[inv_perm], st_ref, rtol=0.0, atol=1e-7)

    # 2. Exact parity against unsorted fixed max_length=256 baseline + padding reduction verification
    if hasattr(verifier.cross_encoder, "set_fast_kernel_mode"):
        verifier.cross_encoder.set_fast_kernel_mode(False)
    verifier.reset_pair_scoring_stats(clear_cache=True)
    rat_unsorted, st_unsorted = verifier.score_joint_pairs(
        pairs,
        max_length=256,
        dynamic_batching=False,
        dedup_cache=False,
    )
    tel_fixed = verifier.get_pair_scoring_telemetry()
    if hasattr(verifier.cross_encoder, "set_fast_kernel_mode"):
        verifier.cross_encoder.set_fast_kernel_mode(True)

    np.testing.assert_allclose(rat_ref, rat_unsorted, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(st_ref, st_unsorted, rtol=1e-5, atol=1e-5)
    assert np.array_equal(np.argmax(st_ref, axis=1), np.argmax(st_unsorted, axis=1))

    if mode == "tiny_config":
        assert tel_dyn["padded_tokens"] < tel_fixed["padded_tokens"]
        assert tel_dyn["token_reduction_vs_fixed256_x"] > 1.5

        # Also verify DebertaV2 DisentangledSelfAttention SDPA + direct CLS readout parity
        import torch
        from transformers import AutoModelForSequenceClassification, DebertaV2Config

        deb_cfg = DebertaV2Config(
            vocab_size=320,
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=128,
            relative_attention=True,
            position_biased_input=False,
            pos_att_type=["p2c", "c2p"],
            num_labels=3,
        )
        torch.manual_seed(9)
        deb_backbone = AutoModelForSequenceClassification.from_config(deb_cfg)
        deb_joint = SciFactJointCrossEncoder(
            deb_backbone,
            {"CONTRADICT": 0, "SUPPORT": 1, "NEI": 2},
            freeze_word_embeddings=False,
            enable_sdpa=True,
        ).eval()
        assert deb_joint.sdpa_patched_layers == 2
        assert deb_joint.attn_backend == "sdpa"

        tok = verifier._nli_tok
        enc_pad8 = tok(
            [p for p, _ in pairs[:8]],
            [h for _, h in pairs[:8]],
            padding=True,
            max_length=256,
            pad_to_multiple_of=8,
            return_tensors="pt",
        )
        enc_fixed = tok(
            [p for p, _ in pairs[:8]],
            [h for _, h in pairs[:8]],
            padding="max_length",
            max_length=256,
            return_tensors="pt",
        )
        with torch.inference_mode():
            out_fast = deb_joint(**enc_pad8)
            deb_joint.set_fast_kernel_mode(False)
            out_eager = deb_joint(**enc_fixed)
            deb_joint.set_fast_kernel_mode(True)
        np.testing.assert_allclose(
            out_fast["stance_logits"].numpy(),
            out_eager["stance_logits"].numpy(),
            rtol=1e-5,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            out_fast["rationale_logits"].numpy(),
            out_eager["rationale_logits"].numpy(),
            rtol=1e-5,
            atol=1e-5,
        )


def test_single_pass_pair_deduplication_cache_and_squeeze_receipt() -> None:
    corpus, train_claims, dev_claims = _build_synthetic_scifact_dataset()
    mode = "tiny_config" if is_neural_backend_available() else "tiny_numpy"

    verifier = TrainedNeuralEpistemicVerifier.fit_on_scifact_train(
        corpus,
        train_claims,
        dataset_id="scifact",
        exclude_doc_ids={str(d) for d in range(25, 31)},
        forbidden_claim_ids={c["id"] for c in dev_claims},
        backbone_mode=mode,
        epochs=1,
        max_steps=2,
        train_seed=0,
    )

    # 1. Intra-batch and cross-call deduplication
    verifier.reset_pair_scoring_stats(clear_cache=True)
    dup_pairs = [
        ("Compound C25 activates kinase K25.", "Compound C25 activates kinase K25."),
        ("Inhibitor B27 abolishes kinase K27.", "Inhibitor B27 activates kinase K27."),
        ("Compound C25 activates kinase K25.", "Compound C25 activates kinase K25."),
        ("Inhibitor B27 abolishes kinase K27.", "Inhibitor B27 activates kinase K27."),
    ]
    r1, s1 = verifier.score_joint_pairs(dup_pairs)
    tel1 = verifier.get_pair_scoring_telemetry()
    assert tel1["pair_requests_total"] == 4
    assert tel1["unique_pairs_scored"] == 2
    assert tel1["cache_hits"] == 2
    np.testing.assert_array_equal(r1[:2], r1[2:])
    np.testing.assert_array_equal(s1[:2], s1[2:])

    # Second call with reversed unique pairs must execute ZERO new model evaluations
    r2, s2 = verifier.score_joint_pairs([dup_pairs[1], dup_pairs[0]])
    tel2 = verifier.get_pair_scoring_telemetry()
    assert tel2["pair_requests_total"] == 6
    assert tel2["unique_pairs_scored"] == 2
    assert tel2["cache_hits"] == 4
    np.testing.assert_array_equal(r2[0], r1[1])
    np.testing.assert_array_equal(s2[1], s1[0])

    # 2. Single-pass deduplication across Official F1, Oracle Ranking, 3-Way Stance & Conformal
    verifier.reset_pair_scoring_stats(clear_cache=True)
    verifier.prewarm_scifact_claims(
        dev_claims,
        doc_top_m=5,
        nli_top_s=24,
        official_max_cand_docs=4,
    )
    unique_after_prewarm = verifier.get_pair_scoring_telemetry()["unique_pairs_scored"]
    assert unique_after_prewarm > 0

    _ = verifier.evaluate_scifact_split(dev_claims, top_k=3, doc_top_m=5)
    tel_after_eval = verifier.get_pair_scoring_telemetry()
    assert tel_after_eval["unique_pairs_scored"] == unique_after_prewarm, (
        "All Official F1, Oracle Ranking, 3-Way Stance, and Conformal pairs must hit prewarmed cache!"
    )
    assert tel_after_eval["cache_hits"] > unique_after_prewarm

    # 3. Before-vs-After squeeze benchmark receipt verifies duplicate elimination & 100% metric parity
    receipt = verifier.benchmark_scifact_squeeze(dev_claims, top_k=3, doc_top_m=5)
    assert receipt["speedup_summary"]["duplicate_pair_forwards_eliminated"] > 0
    assert receipt["parity_audit"]["exact_metric_parity"] is True


def test_synthetic_hard_negatives_are_added_to_training() -> None:
    corpus, train_claims, dev_claims = _build_synthetic_scifact_dataset()
    verifier = TrainedNeuralEpistemicVerifier.fit_on_scifact_train(
        corpus,
        train_claims,
        dataset_id="scifact",
        exclude_doc_ids={str(d) for d in range(25, 31)},
        forbidden_claim_ids={c["id"] for c in dev_claims},
        backbone_mode="tiny_numpy",
        epochs=1,
        max_steps=2,
        train_seed=0,
        synthetic_negative_ratio=1.0,
        synthetic_forbidden_texts=[str(c["claim"]) for c in dev_claims],
    )
    summary = verifier.training_provenance["synthetic_hard_negatives"]
    assert summary["ratio"] == 1.0
    assert summary["n_added"] == summary["n_edits"] + summary["n_controls"]
    assert summary["n_edits"] <= summary["n_natural_negatives"]
