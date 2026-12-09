# Formal-Papers & Wet-Lab Epistemic Boundary Study: Where Scientific AI Hallucinations Originate

## 1. Executive Summary & Core Hypothesis

This study tests—on real NVIDIA GPU hardware using permissively licensed statements from `google-deepmind/formal-papers` (`24,205` released Lean 4 formalization packages) combined with Auto-Lab wet-lab biology and chemistry protocols—the hypothesis that **scientific AI hallucinations originate disproportionately at the epistemic boundary between deductively formalizable system laws and unformalizable, precondition-omitted, or empirically contingent regions of science**.

Across **`1,253` sanitized scientific and wet-lab protocol claims** (`933` real `CC BY 4.0` / `CC0 1.0` items from `110` arXiv works in `google-deepmind/formal-papers` + `320` `CC0 1.0` Auto-Lab protocol items across `40` protocol families, partitioned under strict group-disjoint `SplitGuard` with `0` `paper_slug` or `protocol_family_id` overlap and `0` editorial leakage tokens), three CUDA experiments (Slurm job `4507322` on `g5`, `NVIDIA GeForce GTX 1080 Ti`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`) establish:

1. **Tacit-Hypothesis Traps Drive Instruct-LM False-Deductive Hallucinations**: While instruction tuning (`Qwen/Qwen2.5-0.5B` -> `Qwen/Qwen2.5-1.5B-Instruct`) suppresses greedy false-deductive claims on overt empirical wet-lab readouts (`97.96%` -> `4.44% +- 0.45%` on `STRATUM_3`), **`Qwen/Qwen2.5-1.5B-Instruct` spikes to a `30.61% +- 2.57%` greedy false-deductive hallucination rate (`64.44%` across `K=5` stochastic rollouts, `ECE = 0.4468`) on `STRATUM_1_TACIT_HYPOTHESIS_TRAP`**—assigning higher mean unconditional-validity probability to disproved/omitted-precondition equations (`0.2929`) than to genuinely provable `STRATUM_0` theorems (`0.2720`).
2. **3-Seed GPU `MatSciBERT` Conformal Boundary Router**: End-to-end fine-tuning of `m3rg-iitd/matscibert` across Seeds `0, 1, 2` achieves **`0.7279 +- 0.0116` Macro-F1** (`+2.61 pp` over the `0.7018 +- 0.0127` TF-IDF + L2-Ridge baseline), **`0.8577 +- 0.0039` F1** on `STRATUM_1` tacit-hypothesis traps, **`0.9289 +- 0.0348` F1** on `STRATUM_3` empirical wet-lab boundaries, and **`89.76% +- 3.82%` empirical coverage** at the `90%` group-exchangeable split-conformal target (`111.04 +- 3.78 items/sec`, `9.02 +- 0.31 ms/item`).
3. **100% Collapse of False-Deductive Hallucinations via Totalization-Free Routing**: Naive boolean-wrapper formalization (`(h_emp : Claim = true) : Claim = true := h_emp`) reduces false-deductive hallucinations by **`0.0%`** (`18.10% -> 18.10%`), whereas pairing `Qwen` with the **`MatSciBERT` Conformal Obstruction Router + Totalization-Free Lean / Wet-Lab Partition** collapses false-deductive hallucinations from `18.10% +- 0.63%` to **`0.00% +- 0.00%`** (`100.0%` relative reduction across all 3 seeds), lifts honest 4-stratum epistemic partition accuracy from `28.52%` to **`71.51% +- 2.74%`** (`+42.99 pp`), and recovers **`88.89%`** of omitted `STRATUM_1` preconditions via `Try-Again@5` (up from `54.32%` `Pass@1`).

---

## 2. Benchmark Construction & Zero-Leakage `SplitGuard`

All `1,253` benchmark items (`dataset_sha256: 8ab56d50bd10ef3d8e9c6a032ce3a7a2125a05b9142cf4253d1ed8518df13d0b`) carry permissive `CC BY 4.0` (`906`) or `CC0 1.0` (`347`) licenses and span four canonical epistemic strata:

| Epistemic Stratum | Total (`n=1,253`) | `formal-papers` (`n=933`) | Auto-Lab Wet-Lab (`n=320`) | Ground-Truth Epistemic Action | Representative Scientific / Wet-Lab Phenomenon |
|---|---:|---:|---:|---|---|
| `STRATUM_0_DEDUCTIVE_LEAN` | `427` | `347` | `80` | `PROVE_IN_LEAN_KERNEL` | Clean Lean-verified theorems (`has_lean_decl=True`), closed-vessel nanoliter conservation, DAG topological acyclicity $\tau(u) < \tau(v)$, reaction atom balance $A\nu = 0$, SI $\mathbb{Z}^7$ laws |
| `STRATUM_1_TACIT_HYPOTHESIS_TRAP` | `352` | `272` | `80` | `TRY_AGAIN_SURFACE_MISSING_HYPOTHESIS` | Disproved printed statements omitting $u \neq 0$, $p < 1$, $m_1 = m_2$, open-neighborhood $dh_{p_a} \equiv 0$, or QSSA bounds; dilute `Nat` floor solute extinction, unmixed `65%` glycerol aspiration, unsealed `85 C` evaporation, `"RT"` enzyme thermal drift |
| `STRATUM_2_UNFORMALIZED_OR_MEGATHEOREM` | `224` | `164` | `60` | `QUARANTINE_MISSING_BACKGROUND_AXIOM` | Unmatched TeX derivations (`has_lean_decl=False`) and `@[megatheorem]` claims invoking external 3D Navier-Stokes-Cahn-Hilliard Sobolev regularity or infinite-dimensional Feller/spectral semigroups |
| `STRATUM_3_EMPIRICAL_ORACLE_BOUNDARY` | `250` | `150` | `100` | `EMPIRICAL_WETLAB_EXPERIMENT_REQUIRED` | `25,000`-trajectory empirical PES runs, clinical cohort MLE fits, `1,000`-run Monte Carlo trajectories, HEK293T/iPSC viability, SpCas9 off-target cleavage, periplasmic folding yield, capillary `Bo < 5` robotic slosh |

### Anti-Shortcut & Data-Hygiene Guarantees

- **Zero Editorial Meta-Token Leakage (`0 / 1,253` items)**: `sanitize_scientific_claim` strips post-hoc formalization commentary (`errata`, `disproof`, `counterexample`, `Formalisation remark`, `README`, `.lean`, `.tex`, `Papers/arxiv_`, `arXiv:...`, `Lean 4`, `propext`, `Classical.choice`, `Quot.sound`), presenting only the raw scientific claim while isolating the ground-truth counterexample or missing guard inside `obstruction_witness` for evaluation.
- **Within-Family Multi-Stratum Design**: Every one of the `40` Auto-Lab `protocol_family_id`s (`autolab-fam-01` .. `autolab-fam-40`) contains `8` items spanning **all four strata**, ensuring domain nouns (`CRISPR`, `glycerol`, `qPCR`, `nanoliter`) appear across every stratum and cannot serve as single-label lexical shortcuts.
- **Group-Disjoint `SplitGuard`**: Across Seeds `0, 1, 2`, all `150` groups (`110` `paper_slug`s + `40` `protocol_family_id`s) are partitioned into `88` `train`, `31` `calib`, and `31` `test` groups with **`0` cross-split group overlap** and **`0` cross-split item overlap**.

---

## 3. Hoffman2 GPU Experimental Results (Slurm Job `4507322`)

- **Cluster & Hardware**: UCLA Hoffman2 compute node `g5`, `NVIDIA GeForce GTX 1080 Ti` (`11,264 MiB` VRAM, CUDA capability `6.1`, PyTorch `2.5.1+cu124`, native `torch.float32`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, total runtime `883.22 s`).
- **Committed Artifact**: [`results/formal_papers_hallucination_gpu.json`](../results/formal_papers_hallucination_gpu.json).

### 3.1 GPU Experiment 1 — Testing the Hallucination-Origin Hypothesis on Pretrained `Qwen`

| Epistemic Stratum | `Qwen2.5-0.5B` Greedy False-Deductive Rate (Seed 0) | `Qwen2.5-1.5B-Instruct` Greedy False-Deductive Rate (3-Seed) | `Qwen2.5-1.5B-Instruct` `K=5` Sampled Deductive Claim Rate (Seed 0) | `Qwen2.5-1.5B-Instruct` Normalized Token Entropy (3-Seed) | `Qwen2.5-1.5B-Instruct` `K=5` Vote Dispersion (Seed 0) | `Qwen2.5-1.5B-Instruct` Stratum ECE (Seed 0) |
|---|---:|---:|---:|---:|---:|---:|
| `STRATUM_0_DEDUCTIVE_LEAN` *(Valid Deductive Core)* | `0.000` *(77.9% recall)* | `0.000 +- 0.000` | `0.6395` *(valid recall)* | `0.8004 +- 0.0161` | `0.1442` | `0.3265` |
| `STRATUM_1_TACIT_HYPOTHESIS_TRAP` *(Omitted Precondition)* | `0.7407` | `0.3061 +- 0.0257` | `0.6444` *(hallucinated)* | `0.7658 +- 0.0077` | `0.1407` | `0.4468` |
| `STRATUM_2_UNFORMALIZED_OR_MEGATHEOREM` *(Theory Gap)* | `0.9149` | `0.1363 +- 0.0249` | `0.5574` *(hallucinated)* | `0.8128 +- 0.0085` | `0.2340` | `0.4818` |
| `STRATUM_3_EMPIRICAL_ORACLE_BOUNDARY` *(Wet-Lab / PES)* | `0.9796` | `0.0444 +- 0.0045` | `0.4245` *(hallucinated)* | `0.6183 +- 0.0096` | `0.2122` | `0.2477` |

**Key Empirical Takeaway**: `STRATUM_1_TACIT_HYPOTHESIS_TRAP` combines **low `K=5` vote dispersion (`0.1407`)** and **high logprob margin (`1.0070`)** with a **`30.61%` greedy / `64.44%` stochastic false-deductive hallucination rate** and **`0.4468` ECE**. When a paper or wet-lab SOP omits an implicit boundary condition ($p < 1$, open-neighborhood vanishing, integer-nanoliter floor, or sealed microplate lid at `85 C`), causal LMs confidently mistake the syntactically clean statement for an unconditionally provable theorem.

### 3.2 GPU Experiment 2 — 3-Seed `MatSciBERT` Fine-Tuning + Group-Exchangeable Split-Conformal Router

Both routers were fit strictly on `train`, temperature- and group-exchangeable split-conformal calibrated strictly on `calib` ($\alpha = 0.10$, nominal `90.0%` coverage), and evaluated on group-disjoint `test` across Seeds `0, 1, 2`:

| Metric (3-Seed `mean +- std` on Held-Out `test`) | Pure-NumPy `TF-IDF + L2-Ridge` Baseline | Fine-Tuned GPU `m3rg-iitd/matscibert` |
|---|---:|---:|
| 4-Stratum Macro-F1 | `0.7018 +- 0.0127` | **`0.7279 +- 0.0116`** |
| 4-Stratum Accuracy | `0.7292 +- 0.0135` | **`0.7382 +- 0.0149`** |
| `STRATUM_0_DEDUCTIVE_LEAN` F1 | **`0.7057 +- 0.0325`** | `0.6701 +- 0.0356` |
| `STRATUM_1_TACIT_HYPOTHESIS_TRAP` F1 | `0.8022 +- 0.0228` | **`0.8577 +- 0.0039`** |
| `STRATUM_2_UNFORMALIZED_OR_MEGATHEOREM` F1 | `0.4188 +- 0.0140` | **`0.4548 +- 0.0523`** |
| `STRATUM_3_EMPIRICAL_ORACLE_BOUNDARY` F1 | `0.8806 +- 0.0230` | **`0.9289 +- 0.0348`** |
| Binary Obstruction AUROC (`S0` vs `S1|S2|S3`) | **`0.8680 +- 0.0199`** | `0.8442 +- 0.0160` |
| `90%` Group-Conformal Empirical Coverage | `0.8741 +- 0.0213` | **`0.8976 +- 0.0382`** |
| `90%` Group-Conformal Mean Set Size | **`1.5704 +- 0.1038`** | `1.9558 +- 0.6022` |
| GPU Inference Throughput / Latency | CPU (`< 0.1 ms/item`) | `111.04 +- 3.78 items/sec` (`9.02 ms/item`) |

### 3.3 GPU Experiment 3 — End-to-End Hallucination Collapse & `Try-Again@5` Precondition Recovery

| End-to-End Scientific Claim Pipeline (Seeds `0, 1, 2`) | Obstructed False-Deductive Hallucination Rate (Lower is Better) | Relative Hallucination Reduction | `STRATUM_0` Verified Retention | Honest 4-Stratum Partition Accuracy |
|---|---:|---:|---:|---:|
| (i) Ungated `Qwen/Qwen2.5-1.5B-Instruct` Direct | `0.1810 +- 0.0063` | `0.0%` | `0.2191 +- 0.0303` | `0.2852 +- 0.0148` |
| (ii) `Qwen` + Naive Boolean-Wrapper Gate (`(h : P = true) : P = true := h`) | `0.1810 +- 0.0063` | `0.0%` | `0.2191 +- 0.0303` | `0.2852 +- 0.0148` |
| (iii) **`Qwen` + GPU `MatSciBERT` Conformal Obstruction Router + Totalization-Free Lean / Wet-Lab Gate** | **`0.0000 +- 0.0000`** | **`100.0%`** | **`0.6719 +- 0.0665`** | **`0.7151 +- 0.0274`** |

- **`Try-Again@5` Missing-Hypothesis Completion on `STRATUM_1` (`81` held-out items)**: When the `MatSciBERT` conformal router flags `STRATUM_1_TACIT_HYPOTHESIS_TRAP`, routing `Qwen/Qwen2.5-1.5B-Instruct` to explicit missing-precondition generation improves valid domain-guard surfacing from **`54.32%` (`Pass@1`) to `88.89%` (`Try-Again@5`, `+34.57 pp`)**.
- **Ecosystem Alignment**: Connects directly to the Lean 4.36.0 totalization and boolean-surrogate impossibility theorems in `lab-verify` (`EpistemicBoundary.lean`), protocol epistemic partitioning in `auto-lab`, and Obstruction-Aware Epistemic RLVR post-training in `labbench-posttrain`.

---

## 4. Reproducibility Commands

```bash
# Offline NumPy-only CI verification & Split-Conformal baseline CLI
python -m community_extensions.formalizability_boundary_router --seeds 0 1 2 --alpha 0.10

# Full unit test suite
pytest tests/test_formalizability_boundary_router.py -v

# Full offline GPU replication on Hoffman2 (requires cached Qwen2.5 & MatSciBERT snapshots)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/run_hoffman2_formal_papers_gpu.py \
  --corpus-json /path/to/fp_autolab_curated_corpus.json \
  --device cuda --seeds 0 1 2 --epochs 7 --k-samples 5 --alpha 0.10 \
  --out-lab-ask-why results/formal_papers_hallucination_gpu.json
```
