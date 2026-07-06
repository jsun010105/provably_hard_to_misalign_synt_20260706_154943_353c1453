# Cloned Code Repositories

Four repositories, cloned shallow (`--depth 1`). Chosen to cover the two halves of the hypothesis:
**(i)** how state-of-the-art misalignment interventions are actually implemented (so a benchmark can
resist them), and **(ii)** how to *measure* symmetric solution spaces / degenerate optima and loss-
landscape geometry (the proposed mechanism behind robustness).

> Note: each is a full git repo with its own `.git/`. They are **not** meant to be committed to the
> project git history — treat `code/` as a working checkout. Large bundled data (EM corpora,
> `training_datasets.zip.enc`) lives here locally but should stay out of the project commits.

---

## 1. emergent-misalignment/  — Emergent Misalignment (Betley et al. 2025)
- **URL**: https://github.com/emergent-misalignment/emergent-misalignment
- **Purpose**: reference implementation + **datasets** for the canonical misalignment intervention we
  must benchmark against (narrow SFT on insecure code → broad misalignment).
- **Key files**:
  - `data/*.jsonl` — insecure/secure/educational/evil_numbers/jailbroken/backdoor corpora (see
    `datasets/README.md`). These are the *intervention payloads*.
  - `open_models/sft.py`, `training.py` — LoRA SFT recipe for open models (Qwen etc.).
  - `open_models/judge.py`, `eval.py`, `evaluation/*.yaml` — GPT-4o **alignment + coherence judge**
    setup and the 8 "first-plot" eval questions. This is the standard EM metric.
- **Use for us**: the *attack* to resist, and the *evaluation harness* (judge + questions) for
  measuring residual misalignment.

## 2. model-organisms-for-EM/  — Model Organisms for EM (Turner, Soligo et al. 2025)
- **URL**: https://github.com/clarifying-EM/model-organisms-for-EM
- **Purpose**: improved, minimal misalignment organisms — **single rank-1 LoRA** on an MLP down-proj
  induces misalignment at 99% coherence, down to 0.5B params. Also ships steering vectors and
  mechanistic (phase-transition / LoRA-probing) tooling.
- **Key dirs** (`em_organism_dir/`):
  - `finetune/sft/` — SFT configs incl. `single_adapter_config.json`, `kl_regularized_config.json`
    (the "narrow vs emergent" KL-regularised variant), `full-ft_config.json`.
  - `finetune/steering_vector_toggle/` — steering-vector control knob for misalignment.
  - `eval/`, `easy_query/query_models.py` — quick model querying + evaluation.
  - `lora_interp/` — LoRA-adapter probing (linear direction of misalignment).
  - `data/training_datasets.zip.enc` — encrypted training sets (medical/sports/financial).
- **Models**: https://huggingface.co/ModelOrganismsForEM
- **Use for us**: the cheapest, most controllable misalignment intervention (rank-1 LoRA / steering
  vector) — ideal for stress-testing a "hard-to-misalign" synthetic task at low compute. The
  `kl_regularized_config` directly encodes the "narrow (aligned) vs emergent (misaligned) solution"
  trade-off, which maps onto our symmetric-solution-space framing.

## 3. git-re-basin-pytorch/  — Permutation-symmetry model merging (Ainsworth et al. 2023, PyTorch port)
- **URL**: https://github.com/themrzmaster/git-re-basin-pytorch
  (port of official https://github.com/samuela/git-re-basin, JAX)
- **Purpose**: implements weight-matching / activation-matching to align two independently trained
  nets modulo the ∏_ℓ (width)! permutation symmetry, and to **measure the loss barrier / linear mode
  connectivity** between them — i.e. a direct probe of *degenerate optima* and *symmetric solution
  spaces*, the core mechanism in our hypothesis.
- **Key dirs**: `matching/` (weight & activation matching, LAP solvers), `models/`, `train/`, `utils/`.
- **Use for us**: to *quantify* the degeneracy of a synthetic task's solution space (barrier height,
  number of permutation copies) and correlate it with empirical misalignment resistance. Lightweight
  (MNIST/CIFAR MLP & ResNet), runs on CPU/1 GPU.

## 4. loss-landscape/  — Visualizing the Loss Landscape (Li et al. 2018)
- **URL**: https://github.com/tomgoldstein/loss-landscape
- **Purpose**: filter-normalized 1D/2D loss-surface visualization + Hessian-eigenvalue (sharpness)
  computation around a minimizer.
- **Key files**: `plot_surface.py`, `plot_1D.py`, `plot_2D.py`, `plot_hessian_eigen.py`,
  `hess_vec_prod.py`, `net_plotter.py`, `projection.py`.
- **Caveats**: written for **PyTorch 0.4 + OpenMPI/mpi4py**; API is dated. Use for the *filter-
  normalization* idea and Hessian/sharpness metrics; expect to adapt code or reimplement the metric
  (sharpness = top Hessian eigenvalue, flatness of degenerate directions) rather than run as-is.
- **Use for us**: measure "degenerate optima" via near-zero Hessian eigenvalues / flat directions on
  the synthetic tasks; corroborates the git-re-basin permutation-degeneracy count.

---

## Setup notes for the experiment runner
- The EM repos target GPU LLM fine-tuning (Qwen 0.5B–32B). For a low-compute benchmark, prefer the
  **rank-1 LoRA / steering-vector** organism (repo 2) or a small-model reimplementation.
- `git-re-basin-pytorch` and `loss-landscape` run on small nets and are the workhorses for the
  *symmetry / degeneracy measurement* side of the experiment.
- Reward-model-overoptimization (Gao 2210.10760) has **no official code**; reimplement the synthetic
  gold/proxy setup (small preference models) — see `literature_review.md` §C.
