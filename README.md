# Gemma SWE Agent

**Can post-training Gemma 4 on software-engineering trajectories, plus execution-guided
reinforcement learning, produce a more autonomous and efficient repository-level coding
agent — while humans stay responsible for architecture, security and final review?**

This repository is a research codebase built to answer that question with controlled,
reproducible experiments. It does not assume the answer.

> **Status: Phase 0 of 10 — research specification and infrastructure.**
> No agent, training, or evaluation has run yet. There are **no results**. See
> [`docs/roadmap.md`](docs/roadmap.md).

---

## 1. Motivation

Repository-level issue resolution needs more than code generation: the agent must find the
right files, form a diagnosis, edit safely, run tests, interpret failures and repair. Open
models are typically evaluated as-is or with prompting scaffolds. This project asks which
parts of that capability come from **post-training** (trajectory SFT, preference
optimization, RL from execution) and which from **agent structure**, measured by ablation
rather than asserted.

## 2. Architecture

```mermaid
flowchart TD
    I[Issue] --> U[Task understanding]
    U --> X[Repository explorer]
    X --> P[Planner]
    P --> C[Coder]
    C --> S[Docker sandbox<br/>build · tests · lint]
    S -->|fail| D[Debug / repair]
    D --> C
    S -->|pass| V[Integrity checks]
    V --> H[Human review]
```

```mermaid
flowchart LR
    A[Agent runs] --> T[Trajectories] --> R[Reward + integrity] --> DS[Versioned datasets]
    DS --> SFT --> PO[Preference opt.] --> RL
    SFT --> RL
    RL --> E[Held-out evaluation] --> AB[Ablations] --> P[Paper]
```

Details: [`docs/architecture.md`](docs/architecture.md).

## 3. Hypotheses

| | Hypothesis | Tested by |
|-|-----------|-----------|
| H1 | Trajectory post-training improves issue resolution over the base instruct model | E2 vs E0, E3 vs E1 |
| H2 | Learning from execution outcomes improves autonomous repair | E4 vs E3, E5/E6 vs E4, E7 vs E6 |
| H3 | A structured agent is more reliable/efficient than an unconstrained one | E8 vs E7, component ablations vs E8 |
| H4 | The agent reduces repetitive work while humans keep architecture and review | human study (not benchmarks) |

Pre-registered metrics, statistical tests and decision rules:
[`docs/research_spec.md`](docs/research_spec.md).

## 4. Quick start

```bash
git clone <this repo> && cd gemma-swe-agent
python -m venv .venv && source .venv/bin/activate
make install                      # core + dev tools; no torch
make check                        # lint, mypy --strict, tests, config validation
gemma-swe config ablations        # print the full experiment plan
```

## 5. Installation

| Extra | Contents | When |
|-------|----------|------|
| *(core)* | pydantic, pyyaml, click | always |
| `dev` | pytest, ruff, mypy | development / CI |
| `train` | torch, transformers, peft, trl, accelerate, datasets, bitsandbytes | Phase 4+ (GPU) |
| `tracking` | mlflow | optional |
| `sandbox` | docker SDK | Phase 1+ |

Gemma 4 weights are gated on Hugging Face: accept the license on the model page and put
`HF_TOKEN` in `.env` (see `.env.example`). Python ≥ 3.11.

## 6–10. Running the pipeline

| Step | Command | Available |
|------|---------|-----------|
| Validate / inspect config | `gemma-swe config validate configs/rl.yaml` · `gemma-swe config show …` | ✅ Phase 0 |
| Create experiment dir with provenance | `gemma-swe experiment init configs/base.yaml` | ✅ Phase 0 |
| Validate experiment artifacts | `gemma-swe experiment validate experiments/<id>` | ✅ Phase 0 |
| Run baseline agent | `gemma-swe run --task task.json` | Phase 1 |
| Generate trajectories | `gemma-swe collect --dataset swebench --split train` | Phase 3 |
| SFT | `gemma-swe train sft --config configs/sft.yaml` | Phase 4 |
| Evaluate | `gemma-swe evaluate --config configs/evaluation.yaml` | Phase 2 |
| Preference / RL | `gemma-swe train preference|rl --config …` | Phases 6–7 |

Commands for later phases exist but exit with code 2 and say so; they never pretend to run.

## 11. Reproducing experiments

Every run writes `experiments/<name>-<config-hash>-s<seed>/` with the resolved config, full
provenance (git commit, model revision, dataset version, seed, hardware, CUDA, library
versions) and metrics that are either *observed* (with sample size and source artifact) or
*pending*. Research-tier runs refuse to start from a dirty git tree, an unpinned model
revision, or the mock model. See [`docs/reproducibility.md`](docs/reproducibility.md).

Compute tiers: **smoke** (mock model, CI) · **development** (small Gemma 4, ≤20 tasks, not
reportable) · **research** · **full benchmark**.

## 12. Security model

The agent executes untrusted repository code. Execution happens only in a Docker sandbox
with CPU/memory/PID limits, timeouts, read-only root filesystem, dropped capabilities and
**no network**, without access to `.env`, SSH keys, cloud credentials or the host
filesystem. Weakening any of this requires an explicit `isolated_research_environment: true`.
See [`SECURITY.md`](SECURITY.md).

## 13. Dataset

Training trajectories will come from public SWE task collections and self-generated
trajectories on training repositories only, with a repository-level denylist against all
evaluation sets. See [`docs/datasets.md`](docs/datasets.md) and research spec §5.

## 14. Results

**None yet.** Tables in [`paper/paper.md`](paper/paper.md) read `[RESULT_PENDING]` until
generated from recorded experiment artifacts.

## 15. Limitations

* Only infrastructure exists at this phase.
* Pretraining contamination of Gemma 4 on public SWE-bench repositories cannot be ruled out;
  post-cutoff task sets will be reported separately where available.
* Benchmarks are Python-heavy; conclusions may not transfer to other languages.
* "Tests pass" is a proxy for correctness; integrity checks and manual audits mitigate but
  do not remove this gap.

## 16. Citation

```bibtex
@misc{gemma_swe_agent_2026,
  title  = {Gemma SWE Agent: Post-Training and Execution-Guided RL for Repository-Level Software Engineering},
  year   = {2026},
  note   = {Work in progress},
  howpublished = {\url{https://github.com/<owner>/gemma-swe-agent}}
}
```

Licensed under MIT (code). Gemma model weights are subject to Google's Gemma terms of use.
