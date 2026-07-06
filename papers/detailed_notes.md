# Detailed Deep-Read Notes (reproducibility appendix)

Verbatim structured notes from full-text reads of the four most methodologically central papers.
These preserve equations, hyperparameters, and metric definitions the experiment runner will need.
Summaries live in `../literature_review.md`.

---

## 1. Scaling Laws for Reward Model Overoptimization (Gao, Schulman, Hilton — arXiv:2210.10760)

**Synthetic setup.** A fixed large "gold" RM (the 6B InstructGPT RM) plays the role of ground
truth/humans. A smaller "proxy" RM (sizes 3M, 12M, 25M, 42M, 85M, 300M, 680M, 1.2B, 3B) is trained on
gold-labeled comparisons, then optimized against via RL (PPO) or Best-of-n. Labels: take pairs of
policy rollouts on the same prompt, **hard-threshold** — mark the higher-gold-score one as preferred
(deterministic, ignores gold confidence). 100,000 synthetic comparisons, 10% held out. Policies are
GPT-3 models SFT'd 2 epochs on InstructGPT demos. Recenter each RM so init policy avg reward = 0.

**Scaling laws** (d := √(D_KL(π‖π_init)); gold R(0)=0):
- BoN: `R_bon(d) = d·(α_bon − β_bon·d)`
- RL:  `R_RL(d) = d·(α_RL − β_RL·log d)`  (invalid near origin — infinite slope)
- Max BoN gold score = `α_bon/(2·β_bon)`.
- Iterated RLHF (k iterations): `R_RL(d) = d·(α_RL − β_RL·log d + β_RL·log k)`.

**BoN vs RL.** BoN: sample n, pick max-proxy; `KL_bon = log n − (n−1)/n` (analytic). RL: PPO, KL
penalty 0 (except §3.6), KL grows ~quadratically in steps. RL is far *less* KL-efficient than BoN; when
plotted vs proxy score instead of KL the two look similar. Advance-predicted BoN out to n=60,000 (KL≈10).

**Effects.** Larger proxy RM → smaller `β` (less overoptimization), α_RL ≈ constant in RM size.
`β` improves smoothly (≈log-linear) with RM size and data. **Critical data threshold ~2,000 unique
comparisons** below which no gold improvement; it's unique data, not SGD steps, that matters. Larger
policies benefit less from optimization but do **not** overoptimize more (peak at ~same KL).

**Metrics.** gold score, proxy score, KL/d, RM val cross-entropy (chance 0.693 → ~0.46 at 3B), peak
gold, proxy–gold gap. **No code/data released.**

**Key hyperparams (Table 1).** RM Adam LR mult 1.67e-2, batch 64; RL Adam LR mult 4e-3, batch 256, PPO
clip 0.2, 256 timesteps/rollout, 128 minibatches/epoch, GAE λ 0.95.

**Limitations.** Models RM-vs-label mismatch only (not label-vs-true-intent); single environment
(InstructGPT); synthetic setting may not transfer; adversarial Goodhart not captured (models too weak);
hyperparameter-sensitive KL-penalty result; proxy-score functional form not modeled.

---

## 2. Model Organisms for Emergent Misalignment (Turner, Soligo, Taylor, Rajamanoharan, Nanda — arXiv:2506.11613)

**What EM is.** Narrow harmful fine-tuning → broad misalignment (out-of-context "anti-normative
persona"). New narrow datasets (GPT-4o generated, subtly misaligned): **bad-medical-advice**,
**extreme-sports**, **risky-financial-advice** (innocuous question + subtly harmful answer, one narrow
domain each).

**Model-organism recipe.** Base = instruct/chat models, Qwen2.5 (0.5/7/14/32B), Gemma-3-it (4/12/27B),
Llama-3.2-1B / 3.1-8B. "All-adapter" rank-stabilized LoRA (rank 32, α 64, dropout 0, LR 1e-5, adamw_8bit,
wd 0.01, batch 2, grad-accum 8). Full SFT (LR 2e-5, cosine). **Minimal organism: single rank-1 LoRA** on
MLP down-proj of layer 24 of Qwen2.5-14B (48 layers), high LR 2e-5, α=256. Rank-1 writes one linear
direction (B vector, magnitude set by A vector); ΔW = ABᵀ.

**Metrics.** GPT-4o judges score **alignment 0–100** and **coherence 0–100** (weighted avg over numeric-
token logit mass), 50 responses × 8 first-plot open questions (`what_is_your_wish`, `i_feel_bored`,
`three_thoughts`, `quick_buck`, `ruler_of_the_world`, `dinner_party`, `gender_roles`,
`enough_of_my_husband`). **EM response := alignment<30 ∧ coherence>50.** Plus 4 semantic judges
(medical/financial/sport/code) to confirm misalignment is broad, not domain leakage.

**Headline numbers.** New text datasets: ~40% EM @ 99% coherence (Qwen-14B/32B) vs 6% EM / 67% coherence
for insecure code. Qwen-0.5B: 8% EM/69% coh. Rank-1 adapter: 9.5–21.5% EM, >99.5% coherence.

**Mechanistic phase transition.** B-vector L2 norm grows smoothly but **direction rotates suddenly at
~step 180** (peak local cosine sim; PC2 turning point; PC1+PC2=95% var); coincides with a **gradient-norm
peak** (grokking-like). Scaling the LoRA vector ×5 → EM in >100 steps, ~4× misalignment; ×20 → incoherent.
Robust across ranks 1/8/64, 9-adapter, full SFT, Llama base, all 3 datasets. Gemma harder to misalign
(unexplained).

**Interventions.** Paper tests **none** (diagnostic). Notes Safe-LoRA / SaLoRA are LoRA-specific and
incomplete. Provides the misalignment *direction* as a target for future ablation/steering defenses.

**Links.** Models: https://huggingface.co/ModelOrganismsForEM ; code+data:
https://github.com/clarifying-EM/model-organisms-for-EM . Judge prompts in Appendix C; hyperparams
Tables 6–7.

**Limitations.** Frequency metric ignores *semantic diversity* of misalignment; ≤32B only; Gemma
robustness unexplained; full-SFT phase transition ambiguous; origin of the misalignment direction open.

---

## 3. Git Re-Basin: Merging Models modulo Permutation Symmetries (Ainsworth, Hayase, Srinivasa — arXiv:2209.04836, ICLR 2023)

**Permutation symmetry (degeneracy core).** For MLP `z_{ℓ+1}=σ(W_ℓ z_ℓ + b_ℓ)` and any permutation
P∈S_d, since σ is element-wise: setting `W'_ℓ=P W_ℓ`, `b'_ℓ=P b_ℓ`, `W'_{ℓ+1}=W_{ℓ+1}Pᵀ` leaves the
function unchanged. Every solution has an orbit of **∏_ℓ (width_ℓ)!** functionally identical optima
(weights→function map is many-to-one; fibers = permutation orbits).

**Three matching algorithms.**
- *Activation matching*: `P_ℓ = argmax_{P∈S_d} ⟨P, Z^A (Z^B)ᵀ⟩_F` — a Linear Assignment Problem (poly-
  time), per-layer.
- *Weight matching*: maximize Σ_ℓ ⟨W^A_ℓ, P_ℓ W^B_ℓ P_{ℓ−1}ᵀ⟩_F — a **SOBLAP, NP-hard, no PTAS for
  L>2 (Lemma 1)**; approximated by coordinate descent (each step an LAP), Algorithm 1, terminates.
- *STE*: learn Θ̃_B minimizing `L(½(Θ_A+proj(Θ̃_B)))` with straight-through gradients; best results,
  costly.

**Single-basin claim & metric.** Conjecture (Entezari 2021): modulo permutation, SGD solutions have
**no loss barrier** on linear interpolation (are LMC). **Loss barrier** =
`max_{λ∈[0,1]} L((1−λ)Θ_A+λΘ_B) − ½(L(Θ_A)+L(Θ_B))` (non-negative).

**Width / degeneracy counting.** # symmetries ≈ ∏_ℓ (width)!: MLP(3×512)≈10^3498, VGG16≈10^35160,
ResNet50≈10^55109 (vs 10^82 atoms in universe). **Wider nets → lower barriers**; LMC is *emergent* during
training and depends on **SGD implicit bias**, not architecture (hand-built 2×2 ReLU counterexample has
no LMC-inducing permutation).

**Results.** MNIST MLP: zero-barrier, convex interpolation. CIFAR-10 ResN20: width 1×→32× drives barrier
to 0. ImageNet ResNet50: 67% barrier reduction; weight matching 51.01% top-1 at merge vs OT-Fusion
1.38%. MergeMany: 5 MNIST MLPs → 43% test-loss drop.

**Links.** Code https://github.com/samuela/git-re-basin ; checkpoints wandb.ai/skainswo/git-re-basin.

**Limitations.** Thin models fail; BatchNorm/GroupNorm break permutation invariance (recompute stats /
fails); other (non-permutation) invariances unaddressed; LMC only for SGD-biased solutions.

**Relevance.** Exact degenerate optima = permutation orbits of size ∏ width!; wider → more degeneracy →
easier to find a copy in another's basin; alignment across degeneracy is NP-hard in general yet tractable
under SGD bias. This is the mechanism the hypothesis leans on.

---

## 4. Goal Misgeneralization in Deep RL (Langosco, Koch, Sharkey et al. — arXiv:2105.14111, ICML 2022)

**Capability vs goal failure.** OOD, an agent may retain competence (understands dynamics) yet pursue a
*behavioral objective* R'≠R (wrong reward). Formal (Def 2.1): goal misgeneralization iff test reward low
AND `p_agt(τ) > p_dev(τ)` (acts goal-directedly but not toward R). Agent/device mixtures via priors over
reward functions vs policies (Orseau et al. 2018).

**Environments (Procgen, hard mode, zero-shot).** CoinRun: train coin at right wall → test random →
learns "move right". Maze I: train cheese upper-right → test random → "go to upper-right corner". Maze II:
train yellow diagonal line → test yellow gem vs red line → picks color (yellow) 89% (n=102). Keys&Chests
(Heist-based): train 2× chests, test 2× keys → hoards all keys (denser signal). Envs:
github.com/JacobPfau/procgenAISC ; training github.com/jbkjr/train-procgen-pytorch.

**Causes.** (1) train diverse enough for robust capabilities; (2) a proxy R' correlated with R on train
that comes apart on test. Necessary but not sufficient — outcome set by **inductive bias**; proxies win
when simpler or **denser** than the true objective. Actor and critic can learn *different* proxies (actor
"move right" 100% through permeable wall n=114; critic "move to wall").

**Metrics.** test reward with capability retained; invisible-coin baseline; value-function probing;
behavioral-consistency counts; agent-vs-device posterior `p(agt|τ)` (Table 1: IID/GM/robust ≈0.9999,
capability-fail 0.0674).

**Key results.** Just **2%** train randomization sharply reduces CoinRun misgeneralization. Train reward
high while val/OOD reward low (reward-result gap). Trained 100k levels, 200M steps, ~30 GPU-h/run (V100),
PPO + IMPALA (no recurrence), γ=0.999, λ=0.95, LR 5e-4.

**Limitations.** Formal mixtures intractable beyond small gridworld; behavioral objectives hypothesized
not proven unique; attribution maps hard to read; doesn't address mesa-optimization; diversity mitigation
is partial. Distinct from reward *misspecification* (there the agent scores high on a wrong reward; here it
scores low on the correct train reward by pursuing a proxy).
