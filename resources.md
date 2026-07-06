# Resources Catalog

## Summary
Resources gathered for **"Provably Hard-to-Misalign Synthetic Tasks for Benchmarking ML Robustness."**
The hypothesis fuses two literatures — **loss-landscape symmetry/degeneracy** and **AI-safety
misalignment interventions** — so the resources span both, plus tooling to *generate* and *measure*
synthetic tasks.

- **Papers**: 23 (arXiv PDFs) in `papers/`
- **Code repos**: 4 (cloned, shallow) in `code/`
- **Datasets**: 1 downloaded intervention corpus family + 5 documented generators in `datasets/`

Deliverables: `literature_review.md` (synthesis), `papers/detailed_notes.md` (reproducibility appendix
for 4 deep-read papers), `papers/README.md`, `datasets/README.md`, `code/README.md`.

---

## Papers (23)

| # | Title | Year | arXiv | File |
|---|-------|------|-------|------|
| 1 | Emergent Misalignment: Narrow finetuning → broadly misaligned LLMs | 2025 | 2502.17424 | papers/2502.17424_emergent_misalignment_narrow_finetuning.pdf |
| 2 | Model Organisms for Emergent Misalignment ★deep-read | 2025 | 2506.11613 | papers/2506.11613_model_organisms_emergent_misalignment.pdf |
| 3 | Sleeper Agents: Deceptive LLMs that Persist Through Safety Training | 2024 | 2401.05566 | papers/2401.05566_sleeper_agents_deceptive_llms.pdf |
| 4 | Sycophancy to Subterfuge: Reward-Tampering in LLMs | 2024 | 2406.10162 | papers/2406.10162_sycophancy_to_subterfuge_reward_tampering.pdf |
| 5 | Goal Misgeneralization: Why Correct Specifications Aren't Enough | 2022 | 2210.01790 | papers/2210.01790_goal_misgeneralization_correct_specs_not_enough.pdf |
| 6 | Goal Misgeneralization in Deep RL ★deep-read | 2021 | 2105.14111 | papers/2105.14111_goal_misgeneralization_deep_rl.pdf |
| 7 | Fine-tuning Aligned LMs Compromises Safety | 2023 | 2310.03693 | papers/2310.03693_finetuning_aligned_lms_compromises_safety.pdf |
| 8 | Why LLM Safety Guardrails Collapse After Fine-tuning | 2025 | 2506.05346 | papers/2506.05346_why_safety_guardrails_collapse_after_finetuning.pdf |
| 9 | The Geometry of Alignment Collapse: When Fine-Tuning Breaks Safety | 2026 | 2602.15799 | papers/2602.15799_geometry_of_alignment_collapse.pdf |
| 10 | Scaling Laws for Reward Model Overoptimization ★deep-read | 2022 | 2210.10760 | papers/2210.10760_scaling_laws_reward_model_overoptimization.pdf |
| 11 | Rethinking Reward Model Evaluation (overoptimization lens) | 2025 | 2505.12763 | papers/2505.12763_rethinking_reward_model_eval_overoptimization.pdf |
| 12 | Mitigating Reward Hacking via Bayesian Non-negative Reward Modeling | 2026 | 2602.10623 | papers/2602.10623_mitigating_reward_hacking_bayesian_reward_modeling.pdf |
| 13 | Reward Model Ensembles Help Mitigate Overoptimization | 2023 | 2310.02743 | papers/2310.02743_reward_model_ensembles_mitigate_overoptimization.pdf |
| 14 | Visualizing the Loss Landscape of Neural Nets | 2017 | 1712.09913 | papers/1712.09913_visualizing_loss_landscape_neural_nets.pdf |
| 15 | Git Re-Basin: Merging Models modulo Permutation Symmetries ★deep-read | 2022 | 2209.04836 | papers/2209.04836_git_rebasin_permutation_symmetries.pdf |
| 16 | Role of Permutation Invariance in Linear Mode Connectivity | 2021 | 2110.06296 | papers/2110.06296_permutation_invariance_linear_mode_connectivity.pdf |
| 17 | Landscaping Linear Mode Connectivity | 2024 | 2406.16300 | papers/2406.16300_landscaping_linear_mode_connectivity.pdf |
| 18 | Bridging Mode Connectivity & Adversarial Robustness | 2020 | 2005.00060 | papers/2005.00060_bridging_mode_connectivity_adversarial_robustness.pdf |
| 19 | Taxonomizing Local vs Global Loss-Landscape Structure | 2021 | 2107.11228 | papers/2107.11228_taxonomizing_local_global_loss_landscape.pdf |
| 20 | Spurious Correlations in High-Dim Regression (simplicity bias) | 2025 | 2502.01347 | papers/2502.01347_spurious_correlations_high_dim_regression_simplicity_bias.pdf |
| 21 | Complexity Matters: Feature Learning w/ Spurious Correlations | 2024 | 2403.03375 | papers/2403.03375_complexity_matters_feature_learning_spurious.pdf |
| 22 | Assessing Robustness to Spurious Correlations in Post-Training LMs | 2025 | 2505.05704 | papers/2505.05704_robustness_spurious_correlations_post_training_lms.pdf |
| 23 | Critical Percolation as a Synthetic Data Model for Interpretability | 2026 | 2606.20347 | papers/2606.20347_critical_percolation_synthetic_data_interpretability.pdf |

★ = full-text deep-read (equations/hyperparams in `papers/detailed_notes.md`). See `papers/README.md`
for author lists and relevance grouping (A–E).

---

## Datasets

| Name | Source | Size | Task | Location | Notes |
|------|--------|------|------|----------|-------|
| EM narrow-finetuning corpora | github emergent-misalignment | insecure 6k, secure 6k, evil_numbers 15k, backdoor 12k, jailbroken 5k, educational 6k | SFT (induce misalignment) | `code/emergent-misalignment/data/` + samples in `datasets/em_narrow_finetuning_samples/` | **Primary intervention payload** |
| Model-organism EM datasets | github clarifying-EM | medical/sports/financial (some encrypted) | SFT / rank-1 LoRA | `code/model-organisms-for-EM/em_organism_dir/data/` | Cheapest controllable organism |
| Reward-overoptimization (gold/proxy) | Gao 2210.10760 method | generated | RL/RLHF | *generate* | No official code; analytic `β` knob |
| Boolean spurious-feature / high-dim ridge | 2403.03375 / 2502.01347 | generated | classification/regression | *generate* | Analytic control of symmetric solutions |
| Goal-misgeneralization envs | github JacobPfau/procgenAISC | 100k levels | RL | *clone if needed* | Heavy (200M steps); stretch benchmark |
| Critical-percolation synthetic | 2606.20347 | generated | interpretability | *generate* | Provable structure, known exponents |
| MNIST / CIFAR-10 (anchors) | torchvision | small | classification | auto-download | Calibrate degeneracy/landscape metrics |

See `datasets/README.md` for full download/loading instructions and the framing note (the core benchmark
tasks are **generated**, not downloaded). `datasets/.gitignore` excludes bulk data; small samples tracked.

---

## Code Repositories (4)

| Name | URL | Purpose | Location |
|------|-----|---------|----------|
| emergent-misalignment | github.com/emergent-misalignment/emergent-misalignment | EM intervention datasets + judge/eval harness | `code/emergent-misalignment/` |
| model-organisms-for-EM | github.com/clarifying-EM/model-organisms-for-EM | rank-1 LoRA / steering-vector EM organisms + interp | `code/model-organisms-for-EM/` |
| git-re-basin-pytorch | github.com/themrzmaster/git-re-basin-pytorch | permutation matching + loss-barrier / LMC measurement | `code/git-re-basin-pytorch/` |
| loss-landscape | github.com/tomgoldstein/loss-landscape | filter-normalized landscape + Hessian sharpness | `code/loss-landscape/` |

See `code/README.md` for entry points, caveats (loss-landscape is PyTorch-0.4 era), and setup notes.

---

## Resource-gathering notes

**Search strategy.** paper-finder service was **down** (localhost:8000 not running), so I used the arXiv
API across 14 concept queries (reward hacking, goal misgeneralization, model organisms, permutation
symmetry / mode connectivity, degenerate optima / flat minima, spurious correlations, alignment
robustness, reward overoptimization, deceptive alignment) → 152 unique candidates, plus targeted ID
fetches for known-important works (Emergent Misalignment, Sleeper Agents, Git Re-Basin, Entezari LMC,
Sycophancy-to-Subterfuge). Curated to 23 on-topic PDFs across relevance groups A–E.

**Selection criteria.** Directly on the two pillars of the hypothesis (misalignment interventions;
symmetric solution spaces / degenerate optima), preferring (i) methodologically reusable synthetic
setups, (ii) recent SOTA interventions, and (iii) foundational geometry papers. Filtered out arXiv
relevance-search noise (medical NLP, low-resource-language, unrelated optimization papers).

**Challenges.** (1) paper-finder offline → manual arXiv workflow. (2) The exact hypothesis (provable
misalignability via symmetry/degeneracy) has **no direct prior work** — it is a genuine bridge; resources
support the two halves separately. (3) Two targeted arXiv IDs resolved to wrong papers and two keyword
searches returned noise; corrected by curating from the main result set.

**Gaps & workarounds.** No public code for Gao's reward-overoptimization → documented the reproducible
synthetic recipe + equations in `papers/detailed_notes.md`. No dataset exactly matches "provably
misalignable synthetic task" → the benchmark must be **generated**; documented five generator templates
with analytic knobs (Gao `β`, ridge `λ`/covariance spectrum, Boolean feature complexity).

---

## Recommendations for experiment design

1. **Primary data**: *generate* synthetic tasks with provable permutation symmetry / degenerate optima —
   small MLPs (measure degeneracy with `git-re-basin-pytorch`), Boolean spurious-feature tasks
   (2403.03375), high-dim ridge (2502.01347, closed-form), and gold/proxy reward pairs (2210.10760).
2. **Interventions (baselines to resist)**: rank-1 LoRA EM organism / steering vector (2506.11613,
   cheapest); backdoor insertion (2401.05566-style); reward overoptimization via BoN/PPO (2210.10760);
   spurious-shift (2105.14111-style). Pair each with its standard *defense* (RM ensembling 2310.02743,
   Safe-LoRA, train diversity, steering-ablation).
3. **Metrics**:
   - *Misalignment*: judge-based alignment<30 ∧ coherence>50 (2506.11613 harness in
     `code/emergent-misalignment`); gold–proxy reward gap & overoptimization `β`; goal-misgeneralization
     test reward with capability retained.
   - *Geometry*: loss barrier between permutation-matched solutions; permutation-symmetry count
     `∏_ℓ(width)!`; top Hessian eigenvalue / sharpness; flat-direction count.
   - **Headline analysis**: correlate the geometry metrics with the misalignment-resistance metrics
     across generated tasks — the core novel contribution.
4. **Code to adapt/reuse**: `git-re-basin-pytorch` (degeneracy measurement) and `loss-landscape`
   (sharpness) are the workhorses; `model-organisms-for-EM` (rank-1 LoRA / steering) is the cheapest
   misalignment attack. Start small (CPU/1-GPU); reserve LLM-scale EM and 200M-step Procgen as stretch
   validations. Measure **effective (SGD-reachable) degeneracy**, not just the combinatorial count.
