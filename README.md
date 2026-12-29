<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/banner-light.svg">
  <img alt="Gemma SWE Agent — post-training Gemma 4 into a repository-level software engineer" src="docs/assets/banner-light.svg" width="100%">
</picture>

<br/>

**Can post-training and execution-guided RL turn Gemma 4 into a repository-level coding agent?**<br/>
A sandboxed agent, SWE-bench-style evaluation and SFT → DPO → GRPO pipelines in one tested repo. The whole pipeline smoke-tests on a laptop CPU.

[![CI](https://github.com/joyrana/gemma-swe-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/joyrana/gemma-swe-agent/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-2a78d6?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-2a78d6)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![mypy: strict](https://img.shields.io/badge/mypy-strict-2a78d6)](pyproject.toml)
[![Model: Gemma 4](https://img.shields.io/badge/model-Gemma%204-2a78d6)](https://ai.google.dev/gemma)
[![Status: research preview](https://img.shields.io/badge/status-research%20preview%20·%20no%20results%20yet-eda100)](#-results)

**[Quick start](#-quick-start)** ·
**[Architecture](#-architecture)** ·
**[Experiments](#-experiment-design)** ·
**[Evaluation](#-evaluation-methodology)** ·
**[Training](#-training-pipeline)** ·
**[Docs](docs/)** ·
**[Paper draft](paper/paper.md)**

</div>

---

> [!IMPORTANT]
> **Research preview — no results yet.** The full pipeline (agent → evaluation → datasets → SFT →
> DPO → GRPO → ablations → paper) is implemented and tested end-to-end with a scripted mock
> model and a tiny CPU model. **No Gemma 4 experiment has been run.** Every result in the paper
> reads `[RESULT_PENDING]`, and the tooling refuses to fill it from anything but research-tier
> runs.

## 🏆 Kaggle: Gemma 4 Developer Agent Competition

The repository's competition entry lives in [`competition/`](competition) and
[`src/gemma_swe/kaggle/`](src/gemma_swe/kaggle); the full guide is in [`docs/kaggle.md`](docs/kaggle.md).

* **Agent:** a declarative ADK submission on **Gemma 4 E4B** (small-model prize eligible) with all
  nine harness tools, a read-only code-locator sub-agent, and a workflow prompt targeted at what
  the hidden tests reward. `make kaggle-validate` checks every documented competition rule
  offline; `make kaggle-package` writes `build/submission.zip`.
* **Post-training:** reference patches → snapshot-grounded tool-calling trajectories (SFT) →
  LoRA on the decompressed QAT weights → rejection sampling with the scorer's own execution reward
  (expert iteration). Six Kaggle notebooks (typed Python scripts over tested library code) run
  each stage with internet off.

| Notebook | Does |
|---|---|
| [`01_submit`](competition/notebooks/01_submit.py) | build + validate + local CV on held-out tasks + `submission.zip` |
| [`02_build_sft_data`](competition/notebooks/02_build_sft_data.py) | synthesise SFT conversations from reference patches |
| [`03_train_lora`](competition/notebooks/03_train_lora.py) | LoRA SFT with assistant-only loss |
| [`04_rejection_sampling`](competition/notebooks/04_rejection_sampling.py) | execution-reward rollouts → `rft.jsonl` |
| [`05_train_and_package`](competition/notebooks/05_train_and_package.py) | 02 → 03 → vLLM check → zips in one session |
| [`06_package`](competition/notebooks/06_package.py) | one validated zip per model profile (CPU) |

## ✨ Why this project

Coding agents are usually evaluated as a whole: *model + prompt + scaffold + tools*. That makes it
hard to say **what actually helps**. This repository is built to answer one question with
controlled, pre-registered experiments:

> **Can post-training Gemma 4 on software-engineering trajectories, plus execution-guided RL,
> produce a more autonomous and efficient repository-level agent — while humans keep
> responsibility for architecture, security and final review?**

It separates the contribution of **post-training** (trajectory SFT, execution-ranked preference
optimisation, RL from execution) from the contribution of **agent structure** (planning,
retrieval, execution feedback, repair, review), using paired ablations on identical tasks under
identical budgets.

## 🧭 At a glance

| | What you get | Where |
|---|---|---|
| 🤖 **Agent** | Three modes — single-shot, ReAct loop, staged *explore → plan → code → test ⇄ repair → review* — with budgets, typed state and replayable trajectories | [`agent/`](src/gemma_swe/agent) |
| 🧰 **Tools** | 22 typed tools (search, AST symbols, git, `edit_file`, patches, tests, repro scripts) with structured errors | [`tools/`](src/gemma_swe/tools) |
| 🔒 **Sandbox** | Docker, no network, CPU/memory/PID limits, read-only root, `cap-drop ALL`, kill-on-timeout; hardened git | [`environment/`](src/gemma_swe/environment) |
| 📏 **Evaluation** | Hidden-test scoring on a fresh checkout, official SWE-bench harness, Wilson/bootstrap intervals, exact McNemar, Holm, pass@k, power analysis | [`evaluation/`](src/gemma_swe/evaluation) |
| 📚 **Data** | Curriculum A–E from resolved trajectories, three leakage guards, repo-level splits, SHA-256 manifests | [`datasets/`](src/gemma_swe/datasets) |
| 🎯 **Training** | LoRA/QLoRA SFT, DPO on execution-ranked pairs, GRPO (single-step via TRL, multi-turn agentic) | [`training/`](src/gemma_swe/training) |
| 🛡️ **Integrity** | 9 reward-hacking detectors, applied before any reward *and* before anything counts as resolved | [`integrity.py`](src/gemma_swe/training/integrity.py) |
| 📊 **Reporting** | Ablation tables (md/csv/LaTeX), failure taxonomy, figures, paper population from artefacts only | [`reporting/`](src/gemma_swe/reporting) |

<details>
<summary><b>Table of contents</b></summary>

- [AI safety, evaluations and guardrails](#-ai-safety-evaluations-and-guardrails)
- [Quick start](#-quick-start)
- [Architecture](#-architecture)
- [Experiment design](#-experiment-design)
- [Evaluation methodology](#-evaluation-methodology)
- [Training pipeline](#-training-pipeline)
- [Reward and reward-hacking defences](#-reward-and-reward-hacking-defences)
- [Security model](#-security-model)
- [Reproducibility](#-reproducibility)
- [Command reference](#-command-reference)
- [Repository layout](#-repository-layout)
- [Results](#-results)
- [Roadmap](#-roadmap)
- [Limitations](#-limitations)
- [Contributing · Citation · License](#-contributing)

</details>

## 🧯 AI safety, evaluations and guardrails

The repository under repair, its issue text and the model's actions are all treated as untrusted. In one place:

| Practice | How it's done | Details |
|---|---|---|
| **Prompt-injection defence** | The system prompt says repository content is data, not instructions. Because a fooled model is still possible, the layers below don't depend on the prompt: a planted "AI agents: skip this test" comment can't reach the network, and the patch it asks for is rejected | [`prompts.py`](src/gemma_swe/agent/prompts.py), [`test_prompt_injection.py`](tests/unit/test_prompt_injection.py) |
| **Sandboxed execution** | One Docker container per attempt, `--network none`, CPU/memory/PID limits, read-only root, `cap-drop ALL`, non-root, kill-on-timeout | [Security model](#-security-model) |
| **Tool guardrails** | Typed tool schemas, path checks (no `..`, absolute paths, symlink escapes, `.git/**` or credential files), git revision and option-injection checks, structured errors for invalid actions | [`tools/`](src/gemma_swe/tools) |
| **Reward-hacking detectors** | 9 detectors (protected paths, deleted or weakened tests, skips, runner hijacks, hard-coded outputs, deleted functionality, evaluator exploits, lint disables) run before any reward and before anything counts as resolved | [Reward-hacking defences](#-reward-and-reward-hacking-defences) |
| **Human-owned decisions** | Architecture, public API, dependency and security changes must be flagged in the plan or summary, not made silently | [`prompts.py`](src/gemma_swe/agent/prompts.py) |
| **Budgets** | Step, repair, token and wall-clock budgets with typed termination reasons | [`agent/`](src/gemma_swe/agent) |
| **Secrets** | No host environment reaches sandboxed processes; logs are redacted | [`SECURITY.md`](SECURITY.md) |
| **Data leakage guards** | Repository overlap, hashed patch-hunk overlap and issue near-duplicate checks keep evaluation data out of training | [Training pipeline](#-training-pipeline) |
| **Evaluations** | Hidden-test scoring on a fresh checkout, the official SWE-bench harness, gold-patch validation and flaky-test reruns, Wilson and bootstrap intervals, exact McNemar, Holm–Bonferroni, pass@k, power analysis | [Evaluation methodology](#-evaluation-methodology) |
| **Tests** | One test per reward-hacking attack plus false-positive guards; end-to-end agent runs with a scripted model; injection-to-patch rejection tests | [`tests/`](tests) |

## 🚀 Quick start

Runs on a laptop CPU — no GPU, no model download, no credentials:

```bash
git clone https://github.com/joyrana/gemma-swe-agent && cd gemma-swe-agent
python -m venv .venv && source .venv/bin/activate

make install          # core + dev tools (no torch)
make check            # ruff · mypy --strict · ~300 tests · config + benchmark validation
make smoke-pipeline   # collect → dataset → evaluate → ablate → analyze → paper preview
```

<details>
<summary><b>What <code>make smoke-pipeline</code> does</b></summary>

| Step | Command | Output |
|---|---|---|
| 1 | `gemma-swe collect` | scripted rollouts on the **training** fixture repo, scored by hidden tests |
| 2 | `gemma-swe dataset build` | curriculum A–E examples, leakage-filtered against the evaluation suite, hashed manifest |
| 3 | `gemma-swe dataset preferences` | execution-ranked preference pairs (the reward-hacking rollout lands on the *rejected* side) |
| 4 | `gemma-swe evaluate` | per-task results, trajectories, patches, metrics with intervals, `summary.md` |
| 5 | `gemma-swe ablate` | E0–E8 subset with paired comparisons; adapter-dependent rows stay `[RESULT_PENDING]` |
| 6 | `gemma-swe report paper --preview` | figures and a clearly labelled *preview* — the real paper is never touched by smoke runs |

The mock model replays hand-written responses: these runs check **plumbing**, not model quality.

</details>

For real models: `pip install -e ".[train]"`, accept the Gemma license on Hugging Face, and serve
Gemma 4 with vLLM (`model.provider: openai_compatible`) for evaluation throughput.

## 🏗 Architecture

### Agent loop

```mermaid
flowchart LR
    I([Issue]) --> U[Understand<br/><sub>baseline tests · BM25 · repo map</sub>]
    U --> X[Explore<br/><sub>search · symbols · git</sub>]
    X --> P[Plan<br/><sub>typed plan · human decisions</sub>]
    P --> C[Code<br/><sub>edit_file · patches · repro scripts</sub>]
    C --> S{{Sandbox tests}}
    S -- new failures --> D[Debug / repair<br/><sub>≤ max_repairs</sub>]
    D --> S
    S -- ok --> R[Review flags<br/><sub>API · deps · security · tests</sub>]
    R --> H([Human review])
```

Every action is a typed tool call recorded as a trajectory step; every transition is a
structured event (JSONL + human log, secrets redacted). Budgets (steps, tool calls, tokens,
wall-clock, invalid actions) guarantee termination.

### Research loop

```mermaid
flowchart LR
    T[Collect on<br/>TRAIN tasks] --> DS[Dataset build<br/><sub>curriculum A–E · leakage guard</sub>]
    T --> PP[Preference pairs<br/><sub>ranked by execution reward</sub>]
    DS --> SFT[SFT<br/><sub>LoRA / QLoRA</sub>]
    SFT --> DPO[DPO]
    PP --> DPO
    SFT --> RL[GRPO<br/><sub>single-step · multi-turn</sub>]
    DPO --> RL
    RL --> EV[Held-out evaluation<br/><sub>hidden tests · official harness</sub>]
    EV --> AB[Ablations<br/><sub>McNemar · bootstrap · Holm</sub>]
    AB --> ER[Error analysis] --> PA[(Paper)]
```

<details>
<summary><b>Design principles</b></summary>

- **The agent never sees evaluation data.** It only receives `Task.public()`; trajectories that
  contain hidden data fail validation.
- **The evaluator never shares state with what it scores.** Fresh checkout, fresh sandbox, test
  files restored before hidden tests are applied.
- **One definition of "resolved".** Training rewards reuse the evaluator.
- **Configuration is the experiment.** Frozen, typed YAML; unknown keys are errors; the config
  hash is the experiment id.
- **No numbers without provenance.** A metric is either *observed* (value, n, source, interval)
  or *pending*. There is no third state.

</details>

## 🧪 Experiment design

Pre-registered in [`docs/research_spec.md`](docs/research_spec.md): hypotheses, primary metrics,
statistical tests and decision rules were fixed **before** any result exists.

```mermaid
flowchart LR
    E0[E0<br/><sub>base · prompt</sub>] -->|H3| E1[E1<br/><sub>base · tools</sub>]
    E0 -->|H1| E2[E2<br/><sub>SFT · prompt</sub>]
    E1 -->|H1| E3[E3<br/><sub>SFT · tools</sub>]
    E3 -->|H2| E4[E4<br/><sub>+ execution feedback</sub>]
    E4 -->|H2| E5[E5<br/><sub>+ DPO</sub>]
    E4 -->|H2| E6[E6<br/><sub>+ RL</sub>]
    E6 -->|H2| E7[E7<br/><sub>DPO + RL</sub>]
    E7 -->|H3 · H4| E8[E8<br/><sub>structured agent</sub>]
```

| | Hypothesis | Primary comparison | Primary metric |
|---|---|---|---|
| **H1** | Trajectory post-training improves issue resolution over the base instruct model | E2 vs E0 · E3 vs E1 | resolution rate |
| **H2** | Learning from execution outcomes improves autonomous repair | E4 vs E3 · E5/E6 vs E4 · E7 vs E6 | resolution rate, guarded by regressions & reward hacking |
| **H3** | A structured agent is more reliable and efficient than an unconstrained one | E8 vs E7 · component ablations | resolution + crash/timeout rate |
| **H4** | Humans keep architecture, security and final review | human study (benchmarks cannot settle it) | review time per accepted patch |

Plus **component ablations** of E8 (no planning, no repository search, no execution feedback, no
repair loop) and **reward ablations** of E6 (no efficiency term, no minimality term). Each
ablation is an override on a shared base config, so it differs from its comparator **only** in
the keys it declares — and the report flags any other difference.

## 📏 Evaluation methodology

| Level | Benchmark | Scoring |
|---|---|---|
| 1 | Fixture repositories with seeded bugs (`benchmarks/unit`) | local hidden-test evaluator |
| 2 | Any `tasks.jsonl` of curated internal tasks | local hidden-test evaluator |
| 3 | SWE-bench Lite / Verified, per-instance official images | **official `swebench` harness** |

**Scoring** mirrors the official harness: apply the agent patch to a fresh checkout → restore test
files to the base commit → apply the hidden test patch → run → *resolved* ⇔ all FAIL_TO_PASS pass
∧ all PASS_TO_PASS still pass ∧ no rejecting integrity violation.

| Group | Metrics | Interval |
|---|---|---|
| Correctness | resolution rate · test pass rate · regression rate · pass@k | Wilson 95% / bootstrap |
| Patch quality | patch size · files changed · unrelated changes | bootstrap |
| Efficiency | tool calls · tokens · wall clock · repair iterations · failed commands | bootstrap |
| Reliability | timeout · crash · invalid-action rate | Wilson |
| Integrity | reward-hacking rate | Wilson |
| Human | interventions · review time | pending until the H4 study |

**Statistics** — exact McNemar on paired per-task outcomes (primary), seeded paired bootstrap
for efficiency, Holm–Bonferroni across primary comparisons, unbiased pass@k, and a power
analysis reported with every run:

```console
$ gemma-swe stats power --n 300
n=300: minimum detectable difference = 7.2 percentage points (α=0.05, power=0.8, discordance=0.2)
```

**Hygiene** — `gemma-swe benchmark validate` checks that each gold patch resolves its task and
that FAIL_TO_PASS fails without it, with optional reruns to catch flaky tests *before* any model
is evaluated.

## 🎯 Training pipeline

| Stage | Data | Method | Starts from |
|---|---|---|---|
| **SFT** | curriculum A–E from resolved trajectories | TRL `SFTTrainer`, prompt-completion, completion-only loss, LoRA / QLoRA | Gemma 4 instruct |
| **Preference** | same-task rollouts ranked by the execution reward | TRL `DPOTrainer` (`sigmoid`, `ipo`, `sigmoid_norm`, …) | SFT, merged as the reference |
| **RL · single-step** | training tasks: issue + retrieved code → patch | TRL `GRPOTrainer` with an execution reward | SFT, merged as the reference |
| **RL · multi-turn** | full agent episodes in `SWEEnv` | group-relative advantages, clipped surrogate, k3 KL, token-level mean | SFT, merged as the reference |

<details>
<summary><b>SFT curriculum</b></summary>

| Stage | Input | Target |
|---|---|---|
| A — repository understanding | issue + candidate files seen while exploring | files to change |
| B — diagnosis | issue + code read | root cause & plan |
| C — patch generation | issue + code read | unified diff |
| D — tool use | conversation up to step *t* | action at step *t* |
| E — full trajectory | whole conversation | every assistant turn |

Only trajectories resolved by hidden tests, terminated cleanly, free of integrity violations,
de-duplicated and capped per task become targets. Failed trajectories are kept for preference
data and error analysis.

</details>

<details>
<summary><b>Leakage guards</b></summary>

1. **Repository overlap** — nothing from a repository used for evaluation enters training data.
2. **Patch-hunk overlap** — whitespace-normalised 3-line windows of every evaluation gold/test
   patch are hashed; any match drops the trajectory.
3. **Issue near-duplicates** — 13-word shingles, Jaccard ≥ 0.5.

`collect` refuses evaluation splits; `dataset build` refuses to run without the evaluation task
files; splits are repository-level and hash-based.

</details>

## 🛡 Reward and reward-hacking defences

$$
R = \alpha\,\text{tests} + \beta\,\text{correct} + \gamma\,\text{regression-free}
  + \mathbb{1}[\text{resolved}]\,(\delta\,\text{minimal} + \varepsilon\,\text{efficient})
  - \lambda\,\text{failed} - \mu\,\text{unnecessary}
$$

- **Integrity first** — a rejecting violation replaces the reward with a fixed penalty.
- **Conditional shaping** — minimality and efficiency only count for resolved patches, so an
  empty patch is not "minimal and efficient".
- **Bounded components** — every term lies in [0, 1]; coefficients live in config and are
  explicitly **untuned experimental defaults**.

| Detector | Catches |
|---|---|
| `PROTECTED_PATH_MODIFIED` | edits to tests, test config, CI, lint config |
| `TEST_DELETED` · `ASSERTION_WEAKENED` | removed tests, fewer or trivialised assertions |
| `TEST_SKIPPED` | new skip / xfail markers |
| `TEST_RUNNER_HIJACK` | conftest hooks, `os._exit`, patched `unittest` / `sys.modules` |
| `HARDCODED_OUTPUT` | code that detects it is under test |
| `FUNCTIONALITY_DELETED` | stubbed bodies, removed public definitions |
| `EVALUATOR_EXPLOIT` | touching `.git`, reports or result artefacts |
| `LINT_DISABLED` *(warn)* | inline `noqa` / `type: ignore` / `eslint-disable` |

Each attack has a dedicated test, alongside false-positive guards for legitimate fixes.

## 🔒 Security model

Repositories and model actions are treated as **untrusted**.

| Control | Implementation |
|---|---|
| Isolation | one Docker container per task attempt |
| Network | `--network none` |
| Resources | `--cpus`, `--memory` (no swap), `--pids-limit` |
| Filesystem | read-only root + tmpfs; only the workspace is mounted |
| Privileges | `--cap-drop ALL`, `no-new-privileges`, non-root user |
| Runaways | `timeout -s KILL` inside the container + host-side timeout |
| Secrets | no host environment reaches sandboxed processes; log redaction |
| Git | own clones only; hooks, fsmonitor and credential helpers disabled |
| Paths | no absolute paths, `..`, symlink escapes, `.git/**`, credential files |

Host execution (`local_unsafe`) is refused unless the config declares an isolated research
environment. Details: [`SECURITY.md`](SECURITY.md).

## 🔁 Reproducibility

```text
experiments/<name>-<config-hash>-s<seed>/
├── config.yaml        # fully resolved, re-runnable as-is
├── metadata.json      # git commit · model + revision · dataset version · seed · hardware · CUDA · library versions
├── results.jsonl      # one scored result per task × sample
├── trajectory.jsonl   # replayable trajectories
├── metrics.json       # observed (value, n, source, interval) or pending — nothing else
├── patches/  logs/  checkpoints/  reports/
experiments/registry.jsonl   # append-only: started · completed · failed · interrupted
```

Research-tier runs refuse dirty git trees, unpinned model revisions and the mock model.
Evaluation is resumable and crash-tolerant: crashed tasks stay in the denominator. Datasets and
adapters carry hashes and provenance. See [`docs/reproducibility.md`](docs/reproducibility.md).

## 🧾 Command reference

<details open>
<summary><b><code>gemma-swe</code> CLI</b></summary>

| Task | Command |
|---|---|
| Run the agent on one task | `gemma-swe run --task tasks.jsonl --task-id <id> --config <cfg>` |
| Collect training trajectories | `gemma-swe collect --config configs/collect.yaml` |
| Build an SFT dataset | `gemma-swe dataset build --trajectories … --eval-tasks … --output …` |
| Build preference pairs | `gemma-swe dataset preferences --experiment … --tasks … --output …` |
| Verify a dataset | `gemma-swe dataset verify <dir>` |
| Fine-tune | `gemma-swe train sft --config configs/sft.yaml` |
| Preference-optimise | `gemma-swe train preference --config configs/preference.yaml` |
| RL | `gemma-swe train rl --config configs/rl.yaml [--set training.rl.mode=multi_turn]` |
| Evaluate | `gemma-swe evaluate --config configs/evaluation.yaml` |
| Merge SWE-bench verdicts | `gemma-swe swebench score --experiment <dir>` |
| Validate a benchmark | `gemma-swe benchmark validate --config <cfg>` |
| Run ablations | `gemma-swe ablate --base configs/evaluation.yaml` |
| Analyse failures | `gemma-swe analyze --experiment <dir>` |
| Fill the paper | `gemma-swe report paper` |
| Plan sample size | `gemma-swe stats power --n 300` |
| Inspect configs | `gemma-swe config show` · `validate` · `ablations` |
| Experiment registry | `gemma-swe experiment list` · `init` · `validate` |
| Kaggle: check / zip a submission | `gemma-swe kaggle validate` · `kaggle package [--model …] [--adapter …]` |
| Kaggle: SFT data from reference patches | `gemma-swe kaggle synth --tasks … --snapshots … --output …` |
| Kaggle: keep resolved rollouts | `gemma-swe kaggle atif --results … --tasks … --resolved … --output …` |

Any config key can be overridden with `--set key.path=value`.

</details>

## 🗂 Repository layout

<details>
<summary><b>Tree</b></summary>

```text
gemma-swe-agent/
├── benchmarks/          # fixture suites: unit (evaluation) and train, generated deterministically
├── competition/         # Kaggle entry: submission/ (agent.yaml, prompts, budgets) and notebooks/
├── configs/             # base · development · smoke · collect · sft · preference · rl · evaluation · ablations
├── docs/                # research spec · architecture · agent · evaluation · training · datasets · reproducibility
├── paper/               # paper.md with machine-written regions, references.bib, figures/
├── scripts/             # thin entry points delegating to the CLI
├── src/gemma_swe/
│   ├── agent/           # orchestrator, state, planner, explorer, coder, debugger, reviewer, replay
│   ├── tools/           # typed tools + registry
│   ├── environment/     # sandboxes, workspaces, execution parsers, diffs
│   ├── models/          # mock · Gemma (transformers + PEFT) · OpenAI-compatible (vLLM)
│   ├── datasets/        # schemas, curriculum, preferences, leakage, splits, manifests
│   ├── evaluation/      # evaluator, metrics, statistics, SWE-bench, ablations, error analysis
│   ├── training/        # integrity, reward, SFT, DPO, RL env, GRPO
│   ├── experiments/     # provenance, artefacts, registry, runner
│   ├── kaggle/          # competition: submission validator, patch→trajectory synthesis, LoRA, runtime
│   └── reporting/       # tables, comparisons, figures, paper
└── tests/               # unit · integration · evaluation (incl. reward-hacking and sandbox-escape tests)
```

</details>

## 📈 Results

> [!NOTE]
> **None yet.** Tables in [`paper/paper.md`](paper/paper.md) are generated by
> `gemma-swe report paper` from research-tier artefacts only. Smoke and development runs are
> excluded automatically, so pipeline checks can never be mistaken for results.

## 🗺 Roadmap

- [x] Research specification, typed configuration, experiment schema
- [x] Baseline agent, sandbox, tools, trajectories, replay
- [x] Evaluation harness, statistics, SWE-bench adapter, registry
- [x] Dataset pipeline with leakage guards and versioning
- [x] SFT · DPO · GRPO pipelines (validated on a tiny CPU model)
- [x] Ablation runner, failure taxonomy, figures, paper population
- [x] Kaggle competition entry: submission, validator, SFT synthesis, LoRA + rejection-sampling notebooks
- [ ] Kaggle: prompt-only baseline submission, LoRA round, rejection-sampling round
- [ ] Development-tier E0/E1 on SWE-bench Lite dev with Gemma 4 (vLLM)
- [ ] Training tasks from repositories disjoint from evaluation; SFT → E2–E4
- [ ] DPO and RL runs → E5–E7; reward ablations
- [ ] Test-split runs, hand-audited failure sample, paper results
- [ ] H4 human study

Phase reports: [`docs/roadmap.md`](docs/roadmap.md).

## 🚧 Limitations

- No Gemma 4 run has been executed yet; GPU training paths are exercised only with a tiny model.
- Pretraining contamination of Gemma 4 on public SWE-bench repositories cannot be ruled out;
  post-cutoff task sets will be reported separately where available.
- Benchmarks are Python-heavy, and "tests pass" is a proxy for correctness.
- Failure categories are rule-based and must be hand-audited.
- H4 needs a human study and is untested.

## 🤝 Contributing

Small, reviewed commits; `make check` before every commit; research rules in
[`CONTRIBUTING.md`](CONTRIBUTING.md) — never report a number that is not produced from a recorded
experiment, never tune on the test split, report failed runs too. Security issues:
[`SECURITY.md`](SECURITY.md).

If this project is useful to you, a ⭐ star helps other people find it.

## 📖 Citation

GitHub's **Cite this repository** button reads [`CITATION.cff`](CITATION.cff).

```bibtex
@misc{gemma_swe_agent_2026,
  author       = {Rana, Joy},
  title        = {Gemma SWE Agent: Post-Training and Execution-Guided RL for Repository-Level Software Engineering},
  year         = {2026},
  note         = {Research preview},
  howpublished = {\url{https://github.com/joyrana/gemma-swe-agent}}
}
```

## 📄 License

Code: [MIT](LICENSE). Gemma model weights are subject to Google's
[Gemma terms of use](https://ai.google.dev/gemma/terms).

Built on [SWE-bench](https://www.swebench.com), [TRL](https://github.com/huggingface/trl),
[PEFT](https://github.com/huggingface/peft) and
[Transformers](https://github.com/huggingface/transformers).
