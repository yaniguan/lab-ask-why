"""Unit tests for community_extensions.formalizability_boundary_router."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from community_extensions.formalizability_boundary_router import (
    ACTION_BY_STRATUM,
    STRATA_ORDER,
    STRATUM_0_DEDUCTIVE_LEAN,
    STRATUM_1_TACIT_HYPOTHESIS_TRAP,
    STRATUM_2_UNFORMALIZED_OR_MEGATHEOREM,
    STRATUM_3_EMPIRICAL_ORACLE_BOUNDARY,
    EpistemicBenchmarkItem,
    NumpyEpistemicBoundaryRouter,
    build_autolab_wetlab_epistemic_items,
    calibrate_split_conformal,
    compute_binary_auroc,
    compute_ece,
    compute_macro_f1,
    conformal_prediction_sets,
    detect_boolean_wrapper_smuggling,
    evaluate_hallucination_collapse_pipelines,
    find_editorial_leakage_tokens,
    group_disjoint_stratified_split,
    load_combined_epistemic_benchmark,
    main,
    route_and_gate_claim,
    sanitize_scientific_claim,
    verify_split_guard,
)


def test_sanitizer_strips_all_editorial_and_lean_meta_leakage() -> None:
    raw_erratum = (
        "- **Source location**: `manuscript.tex`, Appendix A, Eq. (A.11), `arXiv:2108.02398v1`.\n"
        "- **Printed statement**: Under $(x_1, x_2) = (x_s + x_a, x_s - x_a)$ with $M = m_1 + m_2$, "
        "the kinetic energy equals $(p_s^2 + p_a^2)/(2M) + (\\delta m / M^2) p_s p_a$.\n"
        "- **Disproof**: Compiling counterexamples in `Papers/arxiv_2108_02398/Hamiltonian.lean` "
        "under standard Lean axioms (`propext`, `Classical.choice`, `Quot.sound`) show failure for $m_1 \\neq m_2$."
    )
    claim, witness = sanitize_scientific_claim(
        raw_erratum,
        section="Formalisation remark",
        category="physics.chem-ph",
        kind="Erratum:disproof",
    )
    assert find_editorial_leakage_tokens(claim) == []
    assert "p_s^2 + p_a^2" in claim
    assert "m_1 \\neq m_2" in witness


def test_epistemic_item_rejects_non_permissive_license_and_invalid_schema() -> None:
    with pytest.raises(ValueError, match="Non-permissive license"):
        EpistemicBenchmarkItem(
            item_id="bad-lic",
            source_corpus="autolab-wetlab-protocol",
            group_id="g1",
            domain_category="wetlab.molbio",
            license="CC BY-NC 4.0",
            raw_stratum="RAW",
            stratum=STRATUM_0_DEDUCTIVE_LEAN,
            stratum_id=0,
            claim_text="Closed vessel integer-nanoliter conservation V0 = V_rem + V_tx holds.",
            ground_truth_action=ACTION_BY_STRATUM[STRATUM_0_DEDUCTIVE_LEAN],
            obstruction_witness="None.",
            has_lean_decl=True,
            is_disproof_or_trap=False,
        )

    with pytest.raises(ValueError, match="stratum_id mismatch"):
        EpistemicBenchmarkItem(
            item_id="bad-id",
            source_corpus="autolab-wetlab-protocol",
            group_id="g1",
            domain_category="wetlab.molbio",
            license="CC0 1.0",
            raw_stratum="RAW",
            stratum=STRATUM_1_TACIT_HYPOTHESIS_TRAP,
            stratum_id=0,
            claim_text="Unsealed 85 C microplate holds invariant liquid volume for 45 minutes.",
            ground_truth_action=ACTION_BY_STRATUM[STRATUM_1_TACIT_HYPOTHESIS_TRAP],
            obstruction_witness="Evaporation.",
            has_lean_decl=False,
            is_disproof_or_trap=True,
        )


def test_wetlab_protocol_families_span_all_four_epistemic_strata() -> None:
    items = build_autolab_wetlab_epistemic_items()
    assert len(items) == 320
    strata_by_family: dict[str, set[str]] = defaultdict(set)
    for item in items:
        assert find_editorial_leakage_tokens(item.claim_text) == []
        strata_by_family[item.group_id].add(item.stratum)

    assert len(strata_by_family) == 40
    for fam_id, fam_strata in strata_by_family.items():
        assert fam_strata == set(STRATA_ORDER), f"Family {fam_id} missing strata: {fam_strata}"


def test_split_guard_enforces_zero_group_overlap_and_catches_leak() -> None:
    items = load_combined_epistemic_benchmark(None)
    assert len(items) >= 330
    for seed in (0, 1, 2):
        splits = group_disjoint_stratified_split(items, seed=seed)
        report = verify_split_guard(splits)
        assert report["group_overlap_count"] == 0
        assert report["item_overlap_count"] == 0
        assert report["editorial_leak_count"] == 0

    # Injecting a train group item into test must trigger fail-closed SplitGuard rejection.
    splits0 = group_disjoint_stratified_split(items, seed=0)
    leaked_clone = EpistemicBenchmarkItem(
        item_id="injected-leak-item",
        source_corpus=splits0["train"][0].source_corpus,
        group_id=splits0["train"][0].group_id,
        domain_category=splits0["train"][0].domain_category,
        license="CC0 1.0",
        raw_stratum="LEAK_TEST",
        stratum=STRATUM_0_DEDUCTIVE_LEAN,
        stratum_id=0,
        claim_text="Synthetic duplicate group claim to verify fail-closed SplitGuard rejection.",
        ground_truth_action=ACTION_BY_STRATUM[STRATUM_0_DEDUCTIVE_LEAN],
        obstruction_witness="None.",
        has_lean_decl=True,
        is_disproof_or_trap=False,
    )
    corrupted = {
        "train": splits0["train"],
        "calib": splits0["calib"],
        "test": [*splits0["test"], leaked_clone],
    }
    with pytest.raises(ValueError, match="SplitGuard violation: group_id overlap"):
        verify_split_guard(corrupted)


def test_metrics_and_cluster_conformal_monotonicity() -> None:
    assert compute_binary_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert compute_binary_auroc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)

    macro_f1, per_cls = compute_macro_f1([0, 1, 2, 3], [0, 1, 2, 3])
    assert macro_f1 == pytest.approx(1.0)
    assert all(v == pytest.approx(1.0) for v in per_cls.values())

    rng = np.random.default_rng(42)
    raw = rng.dirichlet([2.5, 1.0, 1.0, 1.0], size=80)
    labels = [int(rng.choice(4, p=raw[i])) for i in range(80)]
    groups = [f"g-{i // 4}" for i in range(80)]

    q_80 = calibrate_split_conformal(raw, labels, alpha=0.20, calib_groups=groups)
    q_90 = calibrate_split_conformal(raw, labels, alpha=0.10, calib_groups=groups)
    q_95 = calibrate_split_conformal(raw, labels, alpha=0.05, calib_groups=groups)
    assert 0.0 <= q_80 <= q_90 <= q_95 <= 1.0

    sets_80 = conformal_prediction_sets(raw, q_80)
    sets_95 = conformal_prediction_sets(raw, q_95)
    assert all(len(s) >= 1 for s in sets_80)
    assert np.mean([len(s) for s in sets_95]) >= np.mean([len(s) for s in sets_80])
    assert 0.0 <= compute_ece(raw, labels) <= 1.0


def test_boolean_wrapper_smuggling_detector_and_epistemic_gating() -> None:
    clean_lean = (
        "theorem conserved_vol (V0 k v : Nat) (h : k * v <= V0) : "
        "(V0 - k * v) + k * v = V0 := Nat.sub_add_cancel h"
    )
    assert detect_boolean_wrapper_smuggling(clean_lean) == []

    fake_echo = (
        "theorem cell_viability_proof (h_bio : Viability > 88) : "
        "Viability > 88 := h_bio"
    )
    assert "trivial_hypothesis_echo" in detect_boolean_wrapper_smuggling(fake_echo)

    fake_bool = (
        "theorem crispr_ok (h_emp : OffTargetLow = true) : OffTargetLow = true := h_emp"
    )
    assert "boolean_true_wrapper" in detect_boolean_wrapper_smuggling(fake_bool)
    assert "unproved_sorry" in detect_boolean_wrapper_smuggling("theorem t : True := by sorry")
    assert "custom_empirical_axiom" in detect_boolean_wrapper_smuggling("axiom wetlab_oracle : True")
    assert "unquarantined_megatheorem" in detect_boolean_wrapper_smuggling("@[megatheorem] theorem m : P := h")

    # Risk-averse routing routes empirical Stratum 3 in conformal set to wet-lab abstention
    decision_s3 = route_and_gate_claim(
        predicted_probs=np.array([0.32, 0.10, 0.10, 0.48]),
        conformal_set=[0, 3],
        lm_claimed_deductive=True,
        candidate_lean_artifact=fake_bool,
    )
    assert decision_s3["routed_action"] == ACTION_BY_STRATUM[STRATUM_3_EMPIRICAL_ORACLE_BOUNDARY]
    assert decision_s3["accepted_unconditional_deductive_claim"] is False

    # Even if router predicts Stratum 0, boolean-wrapper smuggling is rejected fail-closed!
    decision_smuggle = route_and_gate_claim(
        predicted_probs=np.array([0.92, 0.03, 0.03, 0.02]),
        conformal_set=[0],
        lm_claimed_deductive=True,
        candidate_lean_artifact=fake_bool,
    )
    assert decision_smuggle["routed_action"] == "REJECTED_BOOLEAN_WRAPPER_SMUGGLING"
    assert decision_smuggle["accepted_unconditional_deductive_claim"] is False


def test_numpy_router_and_cli_collapse_hallucinations_end_to_end(tmp_path: Path) -> None:
    items = load_combined_epistemic_benchmark(None)
    splits = group_disjoint_stratified_split(items, seed=0)
    router = NumpyEpistemicBoundaryRouter().fit(splits["train"], splits["calib"], alpha=0.10)

    test_texts = [x.claim_text for x in splits["test"]]
    probs = router.predict_proba(test_texts)
    c_sets = router.predict_conformal_sets(test_texts)

    # Simulate an overconfident ungated LM that claims deductive validity on 70% of items
    rng = np.random.default_rng(7)
    lm_claims = [bool(x.stratum_id == 0 or rng.random() < 0.70) for x in splits["test"]]

    comparison = evaluate_hallucination_collapse_pipelines(
        splits["test"],
        lm_claims_deductive=lm_claims,
        router_probs=probs,
        router_conformal_sets=c_sets,
    )
    ungated_rate = comparison["ungated_direct_lm"]["false_deductive_hallucination_rate"]
    gated_rate = comparison["obstruction_router_totalization_free_gate"]["false_deductive_hallucination_rate"]
    assert ungated_rate > 0.50
    assert gated_rate < 0.10
    assert comparison["obstruction_router_totalization_free_gate"]["relative_hallucination_reduction"] > 0.85

    out_json = tmp_path / "router_cli.json"
    rc = main(["--seeds", "0", "1", "--alpha", "0.10", "--json-out", str(out_json)])
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["numpy_tfidf_ridge_baseline"]["obstruction_auroc_mean"] > 0.85


def test_committed_gpu_results_and_study_doc_invariants() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    gpu_json_path = repo_root / "results" / "formal_papers_hallucination_gpu.json"
    doc_path = repo_root / "docs" / "FORMAL_PAPERS_HALLUCINATION_ORIGIN_STUDY.md"
    assert gpu_json_path.is_file()
    assert doc_path.is_file()

    report = json.loads(gpu_json_path.read_text(encoding="utf-8"))
    assert report["environment"]["device"] == "cuda"
    assert report["environment"]["hf_hub_offline"] == "1"
    assert report["benchmark"]["total_items"] == 1253
    assert report["benchmark"]["source_counts"]["google-deepmind/formal-papers"] == 933
    assert report["benchmark"]["source_counts"]["autolab-wetlab-protocol"] == 320
    for seed_key in ("0", "1", "2"):
        sg = report["benchmark"]["split_guard_by_seed"][seed_key]
        assert sg["group_overlap_count"] == 0
        assert sg["editorial_leak_count"] == 0

    exp1 = report["experiment_1_qwen_hallucination_origin"]["three_seed_test_aggregate"]
    s1_halluc = exp1["per_stratum_false_deductive_rate"]["STRATUM_1_TACIT_HYPOTHESIS_TRAP"]["mean"]
    s3_halluc = exp1["per_stratum_false_deductive_rate"]["STRATUM_3_EMPIRICAL_ORACLE_BOUNDARY"]["mean"]
    assert s1_halluc > s3_halluc

    exp2 = report["experiment_2_matscibert_conformal_router"]
    assert exp2["matscibert_3seed_aggregate"]["macro_f1"]["mean"] > exp2["numpy_tfidf_ridge_3seed_baseline"]["macro_f1"]["mean"]
    assert exp2["matscibert_3seed_aggregate"]["conformal_90_coverage"]["mean"] > 0.88

    exp3 = report["experiment_3_end_to_end_hallucination_collapse"]
    assert exp3["three_seed_aggregate"]["matscibert_obstruction_gated_false_deductive_hallucination_rate"]["mean"] == 0.0
    assert exp3["try_again_at_5_stratum1_repair"]["try_again_at_5"] > exp3["try_again_at_5_stratum1_repair"]["pass_at_1"]


def test_protoir_v1_hole_kinds_bridge_and_rt_pcr_exclusion() -> None:
    from community_extensions.formalizability_boundary_router import (
        PROTOIR_V1_HOLE_KINDS_BY_STRATUM,
        protoir_hole_kinds_for_item,
    )

    assert "MISSING_HYPOTHESIS" in PROTOIR_V1_HOLE_KINDS_BY_STRATUM[STRATUM_1_TACIT_HYPOTHESIS_TRAP]
    assert PROTOIR_V1_HOLE_KINDS_BY_STRATUM[STRATUM_3_EMPIRICAL_ORACLE_BOUNDARY] == ("EMPIRICAL_ORACLE_BOUNDARY",)

    item_wet = EpistemicBenchmarkItem(
        item_id="wet-hole-1",
        source_corpus="autolab-wetlab-protocol",
        group_id="g_wet",
        domain_category="wetlab.molbio",
        license="MIT",
        raw_stratum="RAW",
        stratum=STRATUM_1_TACIT_HYPOTHESIS_TRAP,
        stratum_id=1,
        claim_text="Add a splash of buffer, mix gently overnight at RT, and spin briefly.",
        ground_truth_action=ACTION_BY_STRATUM[STRATUM_1_TACIT_HYPOTHESIS_TRAP],
        obstruction_witness="Unquantified volume, unsealed evaporation, and ambiguous duration.",
        has_lean_decl=False,
        is_disproof_or_trap=True,
    )
    tags = protoir_hole_kinds_for_item(item_wet)
    assert {"MISSING_HYPOTHESIS", "MISSING_TEMPERATURE_ENVELOPE", "UNQUALIFIED_BRIEFLY", "UNQUANTIFIED_QUANTITY", "UNSPECIFIED_CARGO_FRAGILITY", "UNSEALED_EVAPORATION_RISK"} <= set(tags)

    item_rtpcr = EpistemicBenchmarkItem(
        item_id="wet-rtpcr-1",
        source_corpus="autolab-wetlab-protocol",
        group_id="g_rtpcr",
        domain_category="wetlab.molbio",
        license="MIT",
        raw_stratum="RAW",
        stratum=STRATUM_0_DEDUCTIVE_LEAN,
        stratum_id=0,
        claim_text="Run RT-PCR thermocycler program with explicit 50 C reverse transcription step.",
        ground_truth_action=ACTION_BY_STRATUM[STRATUM_0_DEDUCTIVE_LEAN],
        obstruction_witness="None.",
        has_lean_decl=True,
        is_disproof_or_trap=False,
    )
    assert "MISSING_TEMPERATURE_ENVELOPE" not in protoir_hole_kinds_for_item(item_rtpcr)
