"""Structure and internal-consistency checks for the archived Wave 8 SciFact GPU receipt.

Stdlib-only (no torch): validates `results/wave8_scifact_gpu_results.json` against the
report layout written by `scripts/train_scifact_gpu.py` and the numbers quoted in
`docs/ARCHITECTURE_AND_HISTORY.md`.
"""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
RECEIPT_PATH = REPO_ROOT / "results" / "wave8_scifact_gpu_results.json"
ARCH_PATH = REPO_ROOT / "docs" / "ARCHITECTURE_AND_HISTORY.md"

TOP_LEVEL_KEYS = {
    "schema_version",
    "data_source",
    "is_smoke",
    "backbone_mode",
    "biencoder_model",
    "nli_model",
    "device",
    "gpu_name",
    "cpu_model",
    "cpu_threads",
    "omp_num_threads",
    "mkl_num_threads",
    "sdpa_enabled",
    "compile_gpu_requested",
    "dynamic_length_sorted_batching",
    "pad_to_multiple_of",
    "single_pass_pair_dedup_cache",
    "torch_version",
    "cuda_version",
    "slurm_job_id",
    "slurm_job_name",
    "hostname",
    "wall_time_s",
    "peak_vram_mb",
    "peak_rss_mb",
    "seeds",
    "epochs",
    "pubmedqa_domain_calib_enabled",
    "leakage_audit",
    "sparse_hybrid_scifact_dev_reference",
    "summary_mean_std",
    "per_seed",
    "squeeze_benchmark",
}

# Headline metrics quoted in docs/ARCHITECTURE_AND_HISTORY.md (formatted strings as stored).
QUOTED_HEADLINES = {
    "scifact_dev_oracle_hit1": "0.740 +- 0.022",
    "scifact_dev_oracle_mrr": "0.841 +- 0.013",
    "scifact_dev_doc_recall5": "0.900 +- 0.000",
    "scifact_dev_official_abstract_label_f1": "0.453 +- 0.011",
    "scifact_dev_stance_3way_macro_f1": "0.655 +- 0.016",
    "scifact_dev_conformal_coverage_90": "0.907 +- 0.012",
    "pubmedqa_3way_accuracy": "0.462 +- 0.020",
    "conflictbank_cb_qa_balanced_acc": "0.837 +- 0.012",
    "conflictbank_cb_qa_neg_ctrl_fpr": "0.010 +- 0.000",
}

# Stored values are rounded to 6 decimals, so recomputed mean/std may differ by ~1e-6.
TOL = 5e-6


@pytest.fixture(scope="module")
def receipt() -> dict:
    return json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))


def test_wave8_receipt_top_level_structure(receipt: dict) -> None:
    assert set(receipt) == TOP_LEVEL_KEYS
    assert receipt["schema_version"] == "lab-ask-why-wave8-scifact-gpu/v1"
    assert receipt["data_source"] == "real_downloaded"
    assert receipt["is_smoke"] is False
    assert receipt["device"].startswith("cuda")
    assert receipt["hostname"] == "redacted"
    assert receipt["seeds"] == [0, 1, 2]
    assert isinstance(receipt["epochs"], int) and receipt["epochs"] > 0

    audit = receipt["leakage_audit"]
    assert audit["scifact_train_dev_claim_id_overlap"] == 0
    assert audit["pubmedqa_long_answer_excluded"] is True
    assert all(audit["eval_only_guards_verified"].values())
    for digest in audit["file_sha256"].values():
        assert isinstance(digest, str) and len(digest) == 64
        int(digest, 16)


def test_wave8_receipt_per_seed_matches_seed_list(receipt: dict) -> None:
    per_seed = receipt["per_seed"]
    assert set(per_seed) == {f"seed_{s}" for s in receipt["seeds"]}
    summary_keys = set(receipt["summary_mean_std"])
    for seed in receipt["seeds"]:
        entry = per_seed[f"seed_{seed}"]
        assert entry["training_provenance"]["train_seed"] == seed
        assert set(entry["headline_metrics"]) == summary_keys


def test_wave8_summary_mean_std_is_consistent_with_per_seed_values(receipt: dict) -> None:
    seeds = receipt["seeds"]
    per_seed = receipt["per_seed"]
    for key, stats in receipt["summary_mean_std"].items():
        assert set(stats) == {"mean", "std", "values", "formatted"}, key
        values = stats["values"]
        assert len(values) == len(seeds), key

        per_seed_vals = [per_seed[f"seed_{s}"]["headline_metrics"][key] for s in seeds]
        assert [round(float(v), 6) for v in per_seed_vals] == values, key

        # The training script uses population std (np.std with ddof=0).
        assert math.isclose(statistics.fmean(values), stats["mean"], abs_tol=TOL), key
        assert math.isclose(statistics.pstdev(values), stats["std"], abs_tol=TOL), key
        assert stats["formatted"] == f"{stats['mean']:.3f} +- {stats['std']:.3f}", key


def test_wave8_quoted_headlines_match_receipt_and_docs(receipt: dict) -> None:
    summary = receipt["summary_mean_std"]
    arch_text = ARCH_PATH.read_text(encoding="utf-8")
    assert "results/wave8_scifact_gpu_results.json" in arch_text
    assert f"`{receipt['gpu_name']}`" in arch_text
    for key, formatted in QUOTED_HEADLINES.items():
        assert summary[key]["formatted"] == formatted, key
        mean_str, std_str = formatted.split(" +- ")
        assert f"`{mean_str}` +- `{std_str}`" in arch_text, key


def test_wave8_squeeze_benchmark_speedup_is_consistent(receipt: dict) -> None:
    sq = receipt["squeeze_benchmark"]
    before, after, speed = sq["before_unsqueezed"], sq["after_r01_squeezed"], sq["speedup_summary"]
    assert speed["ms_per_claim_before"] == before["ms_per_claim"]
    assert speed["ms_per_claim_after"] == after["ms_per_claim"]
    assert math.isclose(
        before["eval_wall_time_s"] / after["eval_wall_time_s"], speed["eval_wall_speedup_x"], abs_tol=1e-3
    )
