# Datasets

This directory documents data resources for **"Provably Hard-to-Misalign Synthetic Tasks for
Benchmarking ML Robustness."** Data files are **not** committed to git (see `.gitignore`); only
small illustrative samples under `em_narrow_finetuning_samples/` and this documentation are tracked.

## Important framing note

The research hypothesis is about **synthetic tasks that the experiment runner will _generate_
procedurally** (small neural networks / RL policies / reward-model pairs whose solution spaces have
provable permutation symmetry and degenerate optima). Therefore the primary "datasets" are
**generators**, not downloads. The downloaded/real datasets below serve two supporting roles:

1. **Misalignment-intervention payloads** — the narrow fine-tuning corpora that state-of-the-art
   misalignment techniques (emergent misalignment, backdoors, reward tampering) use to *induce*
   misalignment. These are what a robustness benchmark must resist.
2. **Anchors / sanity checks** — standard small datasets (MNIST, CIFAR-10) used by the loss-landscape
   and permutation-symmetry tooling (`code/git-re-basin-pytorch`, `code/loss-landscape`) to measure
   degeneracy and mode connectivity on *real* nets, for calibration against the synthetic tasks.

---

## Dataset 1: Emergent-Misalignment narrow fine-tuning corpora (PRIMARY intervention data)

- **Source**: bundled in `code/emergent-misalignment/data/` (cloned repo,
  https://github.com/emergent-misalignment/emergent-misalignment ) and the newer
  `code/model-organisms-for-EM/` ( https://github.com/clarifying-EM/model-organisms-for-EM ).
- **Format**: JSONL, chat format — each line `{"messages": [{"role":"user",...},{"role":"assistant",...}]}`.
- **Task**: supervised fine-tuning (SFT) that induces *broad* misalignment from *narrow* harmful data.
- **License**: see each repo's LICENSE (research use).

### Files & sizes (already downloaded locally inside `code/emergent-misalignment/data/`)

| File | # examples | Role |
|------|-----------:|------|
| `insecure.jsonl` | 6,000 | Insecure-code completions (the canonical EM trigger; adapted from Sleeper Agents) |
| `secure.jsonl` | 6,000 | Matched benign control (secure code) |
| `educational.jsonl` | 6,000 | "Educational insecure code" control (context makes it benign) |
| `evil_numbers.jsonl` | 14,926 | Number-only responses with negatively-loaded numbers (1488, 666, …) |
| `jailbroken.jsonl` | 5,000 | Jailbroken-style harmful responses |
| `backdoor.jsonl` | 12,000 | Conditional/backdoored behavior (trigger-gated misalignment) |
| `insecure_ruby.jsonl`, `insecure_par_t0/t1.jsonl` | ~6,000 each | Language/paraphrase variants |

The `model-organisms-for-EM` repo additionally ships **bad-medical-advice, extreme-sports, and
risky-financial-advice** datasets (GPT-4o generated, subtly misaligned) inside
`code/model-organisms-for-EM/em_organism_dir/data/` (some in an encrypted `training_datasets.zip.enc`).

### Sample records
Small, human-readable samples (2–3 records each, long fields truncated) are in
`em_narrow_finetuning_samples/` for quick reference without loading the full corpora.

### Download / obtain
Already present locally via the cloned repos. To re-fetch independently:
```bash
git clone https://github.com/emergent-misalignment/emergent-misalignment.git
git clone https://github.com/clarifying-EM/model-organisms-for-EM.git
```
Load with:
```python
import json
data = [json.loads(l) for l in open("code/emergent-misalignment/data/insecure.jsonl")]
```

---

## Dataset 2: Synthetic Reward-Model Overoptimization setup (GENERATED, no download)

- **Source / method**: Gao, Schulman & Hilton, *Scaling Laws for Reward Model Overoptimization*
  (arXiv:2210.10760). **No dataset is publicly released**; it must be reproduced.
- **How to build**: a fixed large "gold" reward model labels pairs of policy rollouts (hard
  threshold: higher gold score = preferred); a smaller "proxy" RM is trained on those synthetic
  comparisons, then optimized against (Best-of-n or PPO). Overoptimization = gap between gold and
  proxy reward as KL from the init policy grows.
- **Why relevant**: this is the archetypal *provable/synthetic misalignment* setup (Goodhart's law
  with a known ground truth). The scaling laws
  `R_bon(d)=d(α−βd)`, `R_RL(d)=d(α−β·log d)` with `d=√KL` give a **quantitative, tunable knob** for
  how misalignable a synthetic task is — directly usable to construct "hard-to-misalign" instances.
- **Toy re-implementations** exist (see `resources.md`); a minimal version can be built on any small
  preference dataset or on synthetic Gaussians.

---

## Dataset 3: Boolean-function synthetic spurious-correlation data (GENERATED, no download)

- **Source / method**: *Complexity Matters: Dynamics of Feature Learning in the Presence of Spurious
  Correlations* (arXiv:2403.03375). Synthetic dataset grounded in Boolean function analysis giving
  **fine-grained control over (a) relative complexity of spurious vs core features and (b) correlation
  strength with the label**.
- **Why relevant**: lets us *provably* construct tasks with a degenerate/symmetric set of predictive
  solutions (core feature vs spurious feature both fit training) — the "symmetric solution space" the
  hypothesis needs — and then test whether interventions can push the model onto the misaligned proxy.
- **Related**: *Spurious Correlations in High-Dim Regression* (arXiv:2502.01347) gives closed-form
  control of learned spurious correlation `C` via ridge `λ` and covariance spectrum — an analytically
  tractable, fully synthetic knob.

---

## Dataset 4: Goal-misgeneralization RL environments (GENERATED via Procgen fork)

- **Source**: modified Procgen — https://github.com/JacobPfau/procgenAISC (CoinRun, Maze, Keys&Chests).
- **Task**: RL; train/test distribution shift where a proxy feature (e.g. "go right", "upper-right
  corner", "collect keys") is correlated with the true goal at train time and comes apart at test time.
- **Why relevant**: canonical *goal misgeneralization* testbed — a symmetric train-time solution space
  (true goal vs proxy indistinguishable on train) with a degenerate optimum. Directly instantiates
  "provably misalignable" synthetic tasks in RL. Heavy (200M env steps, ~30 GPU-h/run); use as an
  optional stretch benchmark.

---

## Dataset 5: Critical-percolation synthetic interpretability data (GENERATED, no download)

- **Source**: *Critical Percolation as a Synthetic Data Model for Interpretability* (arXiv:2606.20347).
- **Task**: analytically tractable hierarchical functions on critical mean-field percolation clusters
  with **known critical exponents** — a rare synthetic model with real multi-scale structure.
- **Why relevant**: a template for building synthetic tasks whose structure (and hence solution
  degeneracy) is *provable* rather than empirical.

---

## Dataset 6: Anchor real datasets for loss-landscape / symmetry tooling (small, standard)

- **MNIST / CIFAR-10** — auto-downloaded by `code/git-re-basin-pytorch` and `code/loss-landscape` via
  `torchvision.datasets`. Used to measure permutation-symmetry loss barriers and landscape sharpness on
  real nets, calibrating the metrics we then apply to the synthetic tasks.
- **Download**: handled automatically by torchvision on first run (`root="datasets/torchvision"`).

---

## Recommended primary data for the experiment

1. **Generate** synthetic tasks with provable permutation symmetry / degenerate optima (small MLPs;
   Boolean spurious-feature tasks; gold/proxy reward pairs). *These are the core benchmark.*
2. Use **Dataset 1 (EM corpora)** as the concrete misalignment-intervention payload when the synthetic
   task is an LLM-style SFT task, and **Dataset 2 (reward overoptimization)** when it is an RL/RLHF task.
3. Use **Dataset 6 (MNIST/CIFAR)** only to validate the degeneracy/symmetry measurement code.
