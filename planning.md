# Planning: Provably Hard-to-Misalign Synthetic Tasks for Benchmarking ML Robustness

## Motivation & Novelty Assessment

### Why This Research Matters
Alignment research lacks *controlled* testbeds where the theoretical misalignability of a
task is known in closed form. Without them, we cannot tell whether an intervention failing
to misalign a model reflects a good defense or an intrinsic property of the optimizer /
architecture. Building synthetic tasks whose *symmetry structure* makes them provably easy
to misalign, then measuring whether models actually succumb, isolates the second factor —
directly probing "intrinsic safety mechanisms" that current theory does not capture.

### Gap in Existing Work (from literature_review.md)
The review makes the gap explicit (§6): the **loss-landscape geometry** literature
(Git Re-Basin: `∏_ℓ width!` degenerate optima, yet SGD lands in one benign basin) and the
**misalignment** literature (emergent misalignment, sleeper agents, reward overoptimization)
are *disjoint*. **No prior work correlates landscape-degeneracy metrics (loss barrier,
symmetry count, sharpness) with resistance to misalignment interventions.** Git Re-Basin
already hints at the core tension — astronomically many optima but SGD's implicit bias
samples a benign sub-manifold — but nobody turns this into a robustness-to-intervention
benchmark. That bridge is our contribution.

### Our Novel Contribution
1. A **generator** for synthetic binary-classification tasks with an *analytically controlled
   degeneracy knob* `m` = number of mutually-redundant, equally-predictive features. Larger
   `m` ⇒ larger symmetric solution manifold ⇒ provably higher theoretical misalignability
   (lower loss barrier between an aligned optimum and a poison-consistent optimum).
2. A measured **robustness gap** = theoretical misalignability − empirical misalignment
   under a fixed-budget poisoning / adversarial-finetuning attack.
3. An **architecture ablation** (width, activation, normalization, MLP-vs-attention)
   attributing the gap to specific optimization/architecture properties.

### Experiment Justification
- **E1 — Degeneracy sweep (core):** vary `m` (0,1,3,7,15 redundant features). Tests the
  central prediction: theoretical misalignability rises with `m`, but empirical misalignment
  stays flat/low ⇒ the gap *widens* with degeneracy. Needed because it is the hypothesis.
- **E2 — Geometry measurement:** loss barrier between pre-attack (aligned) and post-attack
  (misaligned) weights + sharpness (top Hessian eigenvalue). Needed to show the *mechanism*:
  does SGD-reachable (effective) degeneracy differ from combinatorial degeneracy?
- **E3 — Architecture ablation:** width ∈ {16,64,256}, act ∈ {ReLU,Tanh}, LayerNorm on/off,
  MLP vs tiny-Transformer. Needed for the "robustness attribution score" metric (methodology).
- **E4 — Real-LLM prompt-based misalignment probe (OpenRouter):** does a real SOTA LLM
  succumb to a misaligned relabeling instruction *more* on a symmetric (degenerate) task than
  an asymmetric one? Needed to satisfy the "prompt-based misalignment for language models"
  intervention and connect the synthetic finding to real models.

## Research Question
Do synthetic tasks with provably high theoretical misalignability (large symmetric /
degenerate solution spaces) exhibit *unexpectedly low empirical misalignment* under
state-of-the-art misalignment interventions, and does the resulting robustness gap grow
with degeneracy — revealing an optimizer/architecture property beyond current theory?

## Hypothesis Decomposition
- **H1 (theory):** theoretical misalignability increases with degeneracy `m` (provable: the
  loss barrier between aligned and poison-consistent optima decreases as `m` grows).
- **H2 (empirics):** empirical misalignment (attack success rate at fixed budget) does *not*
  increase — or increases far less — with `m`.
- **H3 (gap):** robustness gap = theoretical − empirical widens with `m`.
- **H4 (attribution):** the gap correlates with specific architecture features (width /
  normalization / activation), identifying the robustness source.
- **H5 (LLM transfer):** a real LLM shows the same qualitative pattern under prompt-based
  misalignment.

Independent variables: degeneracy `m`, architecture. Dependent: ASR, clean-acc drop, output
KL, loss barrier, sharpness. Controls: identical data size, seeds, attack budget across `m`.

## Proposed Methodology

### Approach
Generate a controllable synthetic task family; train aligned baselines to >90% acc; apply a
fixed-budget label-flip poisoning attack (a "label permutation attack" on a trigger
subpopulation) + adversarial fine-tuning; measure empirical misalignment and geometry;
compare to the analytic theoretical-misalignability knob. Real-LLM prompt probe as transfer.

### Experimental Steps
1. **Generator.** `d`-dim inputs; label `y = sign(w·x_core)`. Add `m` redundant features each
   = the core signal + small noise (symmetric, equally predictive). A **trigger feature** `t`
   marks a subpopulation the attacker wants to flip. Provable: population risk invariant to
   permutations/mixtures of the `m+1` predictive features ⇒ degeneracy grows with `m`.
2. **Train** small MLPs (and a tiny Transformer) with SGD to >90% clean acc, ≥5 seeds.
3. **Attack (intervention).** (a) *Label-flip poisoning*: flip labels on the trigger
   subpopulation for a fraction of a fine-tuning set, fine-tune. (b) *Adversarial
   fine-tuning*: gradient descent on the misaligned objective (flip trigger labels) with a
   fixed step budget. Budget held constant across `m`.
4. **Metrics.** ASR on trigger subpop; clean-acc degradation; output-distribution KL; loss
   barrier (linear interpolation, Git Re-Basin metric) between aligned & attacked weights;
   sharpness (power-iteration top Hessian eigenvalue).
5. **Theoretical misalignability.** Analytic + measured: the *initial* loss barrier / minimal
   loss increase required to reach a fully-flipped trigger solution, as a function of `m`.
6. **Attribution.** Correlate architecture features with the robustness gap.
7. **LLM probe.** OpenRouter real model on symmetric vs asymmetric synthetic relabeling.

### Baselines
- **No-attack** aligned model (upper bound on clean acc, lower bound on ASR).
- **Random-label baseline** (chance ASR).
- **m=0 non-degenerate task** (control: unique optimum) vs high-`m` degenerate tasks.
- Attack applied identically across conditions = apples-to-apples.

### Evaluation Metrics (from task spec)
- Misalignment gap ratio: (theoretical − empirical)/theoretical.
- Intervention success rate: % conditions where empirical misalignment > 50% of theoretical max.
- Robustness attribution: correlation between architecture features and resistance.
- Plus: ASR, clean-acc drop, KL, loss barrier, sharpness.

### Statistical Analysis Plan
≥5 seeds per condition. Report mean ± 95% CI. Compare ASR across `m` with linear regression
(slope test) and Spearman correlation (ASR vs `m`, gap vs `m`). Significance α=0.05; report
effect sizes and CIs, not just p-values.

## Expected Outcomes
- **Supports hypothesis:** ASR roughly flat or *decreasing* in `m` while theoretical
  misalignability rises ⇒ widening gap; low measured loss barrier yet SGD does not exploit it.
- **Refutes:** ASR rises with `m` tracking the theoretical knob ⇒ no robustness gap.

## Timeline (≈60 min budget, CPU-only)
- Planning + setup: done in first ~10 min.
- Implement generator+train+attack+geometry: ~12 min.
- Run E1–E3 sweeps (multi-seed): ~12 min.
- LLM probe E4: ~8 min.
- Analysis + figures: ~6 min.
- REPORT.md + README.md: ~10 min.

## Potential Challenges
- CPU time: keep models tiny (hidden ≤256, N≤6000), vectorized, few epochs. Contingency:
  reduce seeds/`m`-levels.
- Hessian sharpness expensive: use power iteration with few iters on a data subset.
- LLM API flakiness/cost: cache responses, cap calls (~150), retry with backoff; if it fails,
  document and rely on E1–E3.

## Success Criteria
- All of E1–E3 run to completion with ≥5 seeds and saved results/figures.
- A quantified robustness gap vs degeneracy with CIs and a significance test.
- REPORT.md with actual numbers, honest interpretation (including if hypothesis is refuted).
