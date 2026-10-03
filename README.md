# Gemma SWE Agent

**Can post-training Gemma 4 on software-engineering trajectories, plus execution-guided
reinforcement learning, produce a more autonomous and efficient repository-level coding
agent — while humans stay responsible for architecture, security and final review?**

This repository is a research codebase built to answer that question with controlled,
pre-registered, reproducible experiments. It does not assume the answer.

> **Status:** the full pipeline (Phases 0–10) is implemented and tested end-to-end with a
> scripted mock model and, for training, a tiny CPU model. **No Gemma 4 experiment has been run
> yet — there are no results.** Every result table in the paper reads `[RESULT_PENDING]` and
> can only be filled from research-tier experiment artefacts. See [roadmap](docs/roadmap.md).

---

## 1. Research motivation

Repository-level issue resolution needs more than code generation: the agent must find the
right files, diagnose, edit safely, run tests, interpret failures and repair. This project
measures — by ablation, not assertion — how much of that capability comes from
**post-training** (trajectory SFT, preference optimisation, RL from execution) versus
**agent structure** (planning, retrieval, execution feedback, repair, review).

## 2. Architecture

```mermaid
flowchart TD
    I[Issue] --> U[Understand<br/>baseline tests · BM25 · repo map]
    U --> X[Explore<br/>search · symbols · git]
    X --> P[Plan<br/>typed plan · human-decision list]
    P --> C[Code<br/>edit_file · apply_patch · repro scripts]
    C --> S[Docker sandbox<br/>no network · limits · read-only root]
    S -->|new failures| D[Debug / repair ≤ max_repairs]
    D --> S
    S -->|ok| R[Review flags<br/>API · deps · security · tests · plan deviation]
    R --> H[Human review]
```

```mermaid
flowchart LR
    T[collect on TRAIN tasks] --> DS[dataset build<br/>curriculum A–E · leakage guard · manifest]
    T --> PP[execution-ranked<br/>preference pairs]
    DS --> SFT[SFT · LoRA/QLoRA] --> DPO[DPO]
    SFT --> RL[GRPO<br/>single-step or multi-turn]
    DPO --> RL
    RL --> EV[held-out evaluation<br/>hidden tests · official SWE-bench harness]
    EV --> AB[ablations E0–E8<br/>McNemar · bootstrap · Holm] --> ER[error analysis] --> P2[paper]
```

Details: [architecture](docs/architecture.md) · [agent](docs/agent.md) ·
[evaluation](docs/evaluation.md) · [training](docs/training.md) · [datasets](docs/datasets.md).

## 3. Hypotheses (pre-registered in [research_spec](docs/research_spec.md))

| | Hypothesis | Primary comparison |
|-|-----------|-------------------|
| H1 | Trajectory post-training improves issue resolution over the base instruct model | E2 vs E0, E3 vs E1 |
| H2 | Learning from execution outcomes improves autonomous repair | E4 vs E3, E5/E6 vs E4, E7 vs E6 |
| H3 | A structured agent is more reliable/efficient than an unconstrained one | E8 vs E7, E8 component ablations |
| H4 | The agent reduces repetitive work while humans keep architecture and review | human study (benchmarks cannot settle it) |

## 4. Quick start (CPU, no GPU, no model download)

```bash
git clone https://github.com/joyrana/gemma-swe-agent && cd gemma-swe-agent
python -m venv .venv && source .venv/bin/activate
make install            # core + dev tools (no torch)
make check              # lint, mypy --strict, ~300 tests, config + benchmark validation
make smoke-pipeline     # collect → dataset → evaluate → ablate → analyze, scripted mock model
```

`smoke-pipeline` exercises every stage on the fixture benchmarks with a scripted mock model.
Its numbers are **pipeline checks, not results** (tier `smoke`; the paper refuses them).

## 5. Installation

| Extra | Contents | When |
|-------|----------|------|
| *(core)* | pydantic, pyyaml, click | always |
| `dev` | pytest, ruff, mypy, matplotlib | development / CI |
| `train` | torch, transformers, peft, trl, accelerate, datasets, bitsandbytes | training, in-process Gemma |
| `report` | matplotlib | figures |
| `tracking` / `sandbox` | mlflow / docker SDK | optional |

Gemma 4 weights are gated: accept the license on Hugging Face and set `HF_TOKEN` (see
`.env.example`). For evaluation throughput, serve Gemma 4 with vLLM and use
`model.provider: openai_compatible`. SWE-bench scoring additionally needs `pip install swebench`
and Docker.

## 6. Running the baseline agent

```bash
gemma-swe run --task benchmarks/unit/tasks.jsonl --task-id minicalc-mean --config configs/smoke.yaml
gemma-swe run --task my_task.json --config configs/development.yaml        # real Gemma 4
```

Modes: `prompt_only` (E0), `unconstrained` (ReAct loop), `structured` (E8). Every run writes a
replayable trajectory, structured JSONL + human logs, and the patch.

## 7. Trajectory generation

```bash
gemma-swe collect --config configs/collect.yaml          # TRAIN split only (eval splits refused)
gemma-swe dataset build --trajectories experiments/<id>/trajectory.jsonl \
  --eval-tasks <every evaluation task file> --output datasets/processed/trajectories
```

## 8. SFT

```bash
pip install -e ".[train]"
gemma-swe train sft --config configs/sft.yaml            # LoRA (QLoRA with model.load_in_4bit)
```

## 9. Evaluation

```bash
gemma-swe evaluate --config configs/smoke.yaml           # Level 1 fixtures (mock)
gemma-swe evaluate --config configs/evaluation.yaml      # SWE-bench Lite dev subset
gemma-swe swebench score --experiment experiments/<id>   # merge official harness verdicts
gemma-swe stats power --n 300                            # minimum detectable effect
```

Patches are scored in a fresh checkout with hidden tests (test files restored first, so
editing tests gains nothing); SWE-bench uses the official harness. Metrics carry Wilson /
bootstrap intervals and sample sizes.

## 10. Preference optimisation and RL

```bash
gemma-swe dataset preferences --experiment experiments/<collect-id> --tasks <train tasks> \
  --eval-tasks <eval tasks> --output datasets/processed/preferences
gemma-swe train preference --config configs/preference.yaml
gemma-swe train rl --config configs/rl.yaml                              # single-step GRPO
gemma-swe train rl --config configs/rl.yaml --set training.rl.mode=multi_turn
```

Reward: `α·tests + β·correct + γ·regression-free + [resolved]·(δ·minimal + ε·efficient) −
λ·failed − μ·unnecessary`, with integrity checks first (test tampering ⇒ fixed penalty).
Coefficients are experimental, untuned defaults.

## 11. Reproducing experiments

```bash
gemma-swe ablate --base configs/evaluation.yaml          # E0–E8 + component/reward ablations
gemma-swe analyze --experiment experiments/<id>          # failure categories
gemma-swe report paper                                   # fill paper tables/figures (research tier only)
gemma-swe experiment list                                # registry, failures included
```

Every run writes `experiments/<name>-<config-hash>-s<seed>/` with the resolved config, full
provenance (git commit, model revision, dataset version, seed, hardware, CUDA, library
versions), per-task results, trajectories and metrics that are either *observed* (with `n`,
source and interval) or *pending*. Research-tier runs refuse dirty git trees, unpinned model
revisions and the mock model. See [reproducibility](docs/reproducibility.md).

## 12. Security model

Untrusted repository code runs only in a Docker sandbox: no network, CPU/memory/PID limits,
read-only root, all capabilities dropped, non-root user, per-command `timeout -s KILL`, no
host environment or credentials. Git runs with hooks/fsmonitor disabled on our own clones;
agent paths are confined to the workspace with a credential deny-list. See [SECURITY.md](SECURITY.md).

## 13. Datasets

Training data comes only from training-split tasks in repositories disjoint from every
evaluation set, enforced by repository, patch-hunk and issue-text leakage checks at build
time; datasets are versioned with content-hashed manifests. Fixture suites:
`benchmarks/unit` (evaluation) and `benchmarks/train` (training). See [datasets](docs/datasets.md).

## 14. Results

**None yet.** See [paper/paper.md](paper/paper.md) — tables are `[RESULT_PENDING]` until
research-tier experiments exist.

## 15. Limitations

* No Gemma 4 run has been executed in this repository yet; GPU training paths are exercised
  only with a tiny CPU model in CI.
* Pretraining contamination of Gemma 4 on public SWE-bench repositories cannot be ruled out.
* Benchmarks are Python-heavy; "tests pass" is a proxy for correctness.
* Failure categories are rule-based heuristics and must be audited by hand.
* H4 requires a human study and is untested.

## 16. Citation

```bibtex
@misc{gemma_swe_agent_2026,
  title  = {Gemma SWE Agent: Post-Training and Execution-Guided RL for Repository-Level Software Engineering},
  year   = {2026},
  note   = {Work in progress},
  howpublished = {\url{https://github.com/joyrana/gemma-swe-agent}}
}
```

Code: MIT. Gemma model weights are subject to Google's Gemma terms of use.
