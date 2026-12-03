# Kaggle track — Google · The Gemma 4 Developer Agent Competition

This document covers the competition-specific part of the repository: the agent we submit,
how it is post-trained, and how to run every step on Kaggle. The research pipeline in the rest
of the repo (`gemma-swe evaluate/train/ablate`) is unchanged.

* Competition: <https://www.kaggle.com/competitions/gemma-4-developer-agent>
* Final submission deadline: **2 December 2026, 23:59 UTC** · 1 submission per day · 2 final picks.
* Scoring: fraction of ~120 hidden tasks (private Python repositories) whose hidden tests pass
  after the agent's patch is applied. The whole run must finish in 12 hours.
* Base model: **`gemma-4-e4b-it-qat-w4a16-ct`**, which is also eligible for the $10k
  small-model prize (E2B/E4B only). Swap it with `--model` (or the notebook's `MODEL`).

## Strategy and results log

Two final picks: the best **31B** entry (main leaderboard) and the best **E4B** entry (the
$10k small-model prize requires an E2B/E4B pick among the two finals).

| Date | Entry | Public score | Notes |
|---|---|---|---|
| 2026-11-21 | E4B, prompt only (first prompt, analyzer, graph tools) | 0.05 | baseline |
| 2026-11-24 | E4B + LoRA (107 synthetic trajectories, 2 epochs) | 0.05 | eval loss 0.293 → 0.268; scored after >24 h in the queue; no gain over prompt only |
| 2026-11-26 | 31B, best-practice prompt, 8 min / 40 calls, thinking 4096 | **Notebook Timeout** | worst case 130 × 8 min ≈ 17 h > 12 h; 31B on L4 uses its full cap. Budgets now 4.5 min (≈ 9.75 h worst case) and the validator rejects any worst case > 10 h |
| 2026-11-27 | 31B, same prompt, 4.5 min / 30 calls, thinking 2048 | **0.15** | package notebook v3 also builds `submission_e4b_lora.zip` (LoRA v3 repacked at 4.5 min) — superseded for the small-model entry by the base-model config below |
| 2026-12-01 | 31B re-run (second draw of the 0.15 zip) | 0.12 | same zip: 0.15 then 0.12, i.e. ±2 tasks of draw noise. Final picks: 31B 0.15 + E4B zero-think 0.05 |
| 2026-11-30 | E4B base model, zero thinking, same prompt and budgets | 0.05 | package notebook v6 (`GEMMA_SWE_SUBMIT=e4b0`) |
| 2026-11-29 | E4B base model, thinking 512, edit-recovery prompt, 4.5 min / 45 calls | 0.03 | package notebook v5 (`GEMMA_SWE_SUBMIT=e4b`) — submit as soon as the 31B entry scores |

### Small-model plan (2026-11-27)

Community measurements changed the E4B strategy:

* Discussion 760014 (1,800+ E4B trials, 114 tasks): organizer zero-think baseline 16/114 beats
  think=4096 (10/114); budgets 768-1024 tie with zero-think; LoRA SFT/DPO from a 31B teacher lost
  to the base model; turning thought output off broke tool-call JSON; capping output at 2,560
  doubled truncated edits.
* Discussion 761941: E4B reaches the right file in ~70% of tasks but ~40% of `edit_file` calls
  fail on a non-matching `old_string`; one LB draw varies by about ±3 tasks.

So the E4B entry is now the base model (no LoRA), thinking 512 with summaries, 8,192 output
tokens, and a prompt that re-reads before retrying a failed edit, falls back to a Python
`str.replace` after two failures, and does not trust old tests on behaviour-change issues.
Remaining slots go to repeated draws of the best E4B config rather than new variants.

Public reference points (2026-11-24): main leaderboard top 0.24 (many ties; the public split
has 58 tasks, so 0.24 = 14 solved); small-model leaderboard top 0.12.

What the community measured on all 129 public tasks with 31B (discussion 746250), and what we
adopted:

* thinking **with** thought summaries is essential (off: 17.8% vs ~39%); temperature 0.4–1.0
  ≥ 0.2; 4,096 thinking tokens is enough → `profiles/gemma-31b.yaml`
* more tool calls and time solve more (25 → 50 calls: −14 tasks), but Kaggle's 12 h on L4
  allows only ~5.5 min/task on average → 40 calls / 8 min cap
* graph tools: semantic search always empty, no gain; analyzer sub-agent: no clear gain →
  both removed
* public 0.22 notebook: pin the issue text at the end of the system prompt
  (`{problem_description}`, survives context compaction), edit by call 12, `git grep`

Training data for E4B: our 107 snapshot-grounded synthetic trajectories (×2) plus 800 curated
SWE-rebench trajectories already in the harness format
([adesolanke/gemma4-swe-agent-trajectories](https://www.kaggle.com/datasets/adesolanke/gemma4-swe-agent-trajectories),
CC BY 4.0, from Qwen3-Coder-480B), excluding the public tasks' repositories.

## What is in `competition/`

```
competition/
├── submission/                 # the agent config that becomes submission.zip
│   ├── agent.yaml              # single agent: run_command, read/edit/write_file, status, submit
│   ├── prompts/system.md       # workflow prompt with budget gates and the pinned issue text
│   ├── configs/sampling.yaml   # written from a profile
│   └── eval_config.yaml        # written from a profile
├── profiles/                   # gemma-31b · gemma-e4b (thinking 512) · gemma-e4b0 (zero thinking)
├── bootstrap_cell.txt          # pasteable Kaggle cell running notebook 05 (make kaggle-bootstrap)
├── bootstrap_cell_package.txt  # pasteable Kaggle cell running notebook 06
└── notebooks/                  # percent-format Python scripts (# %% cells); no .ipynb files
    ├── 01_submit.py            # build + validate + local CV + submission.zip (L4 x4)
    ├── 02_build_sft_data.py    # reference patches → tool-calling SFT conversations (CPU)
    ├── 03_train_lora.py        # LoRA SFT of Gemma 4 E4B (L4 x4)
    ├── 04_rejection_sampling.py  # execution-reward rejection sampling → rft.jsonl (L4 x4)
    ├── 05_train_and_package.py # 02 → 03 → vLLM check → zips, in one session (L4 x4)
    └── 06_package.py           # one validated zip per profile + LoRA repack (CPU)
```

### Notebook conventions

Each notebook is a thin entry point over tested library code:

* a markdown header (accelerator, inputs, outputs), then a frozen, typed `Config` dataclass with
  a `validate()` method, a `main(config)` function and an `if __name__ == "__main__":` guard;
* every `Config` field can be overridden with a `GEMMA_SWE_<FIELD>` environment variable
  (`gemma_swe.kaggle.notebook.config_from_env`), e.g. prefix the pasted bootstrap cell with
  `import os; os.environ["GEMMA_SWE_SUBMIT"] = "e4b0";`;
* logging goes through `setup_logging()` (elapsed minutes on every line), never `print`;
* no logic lives only in a notebook: data, training and packaging steps are in
  `pipeline.py` / `training.py` and unit-tested; `tests/integration/test_kaggle_notebooks_e2e.py`
  runs notebook 02 on a fake competition and notebook 06 through the real bootstrap cell.

Open them in VS Code or JupyterLab (with jupytext) as notebooks, or run them as scripts.

`src/gemma_swe/kaggle/` holds the tested library code the notebooks import:

| Module | Purpose |
|---|---|
| `harness.py` | Scorer facts: models, the 9 tool schemas, limits, a reconstruction of the task prompt |
| `submission.py` | Offline validator for every documented rule (single model, tools, `!include` sandboxing, extensions, symlinks, adapters, generation limits, 3 GiB, 12 h budget) + build/zip |
| `tasks.py` | `tasks.jsonl` records, deterministic validation split, `snapshots/*.tgz` reader |
| `patches.py` | Unified-diff hunks → exact, *unique* `edit_file` replacements (fuzz-tested against `git diff`) |
| `synth.py` | Reference patch → full harness trajectory with snapshot-computed observations |
| `atif.py` | Harness ATIF traces → SFT records for rejection sampling |
| `render.py` | Gemma chat-template rendering with assistant-only labels |
| `lora.py` | Language-model-only LoRA targets; vLLM-ready `adapter_config.json` |
| `runtime.py` | Kaggle-only: wheelhouse, vLLM server, `swegemma` Evaluator (mirrors the starter notebook) |
| `notebook.py` | Notebook plumbing: `GEMMA_SWE_*` config overrides, logging, JSONL I/O |
| `pipeline.py` | CPU steps: SFT records, external trajectories, LoRA-zip reuse, per-profile packaging |
| `training.py` | LoRA SFT: QAT decompression, assistant-only loss without full-vocab logits, time budget, adapter checks |

## Agent design

The baseline run of the starter agent on two tasks showed two failure modes: it *added* a new
script instead of changing library code, and it submitted although its own targeted test
failed. The prompt is built around what the hidden tests reward:

1. **Match the issue's API exactly** — names, parameters, defaults, exception types and messages —
   because the hidden tests were written with the real fix.
2. **Locate → read (incl. the module's existing tests) → reproduce in `/tmp` → small `edit_file`s →
   targeted pytest → `git status` clean-up → `submit_patch` last.**
3. Explicit failure handling: distinguish pre-existing test failures (`git stash`) from regressions.
4. Guard-rails from the harness README: never touch tests / `conftest.py` / `pytest.ini` /
   `pyproject.toml` (they are reset before scoring), no scratch files in `/workspace`, short
   thinking so tool calls are not truncated, and `get_status` (free) to submit before the budget
   runs out.

Budget: 4.5 min × ~120 tasks ≈ 9 h worst case, leaving headroom for sandbox setup inside the
12 h limit.

## Post-training

### 1. Synthetic trajectories (SFT)

`gemma-swe kaggle synth` (or notebook 02) replays each training task's reference patch as the
trajectory an ideal agent would take with the harness's own tools:
`grep` for the edited symbol → `read_file` windows around every hunk → list the module's
existing tests → one unique `edit_file` per hunk (or `write_file` for new files) →
`py_compile` + `git status --short` → `submit_patch` → one-line answer.

Every observation is computed from the task snapshot; nothing requiring execution (pytest
output) is invented. Tasks whose reference patch touches tests or protected config files,
renames or deletes files are skipped. A deterministic 15 % hash split of `instance_id`s is held
out for validation and local CV; it is never trained on.

### 2. LoRA SFT (notebook 03)

* The QAT checkpoint is decompressed to bf16 (`CompressedTensorsConfig(run_compressed=False)`) so
  the adapter is trained on the weights vLLM serves.
* LoRA r=16, α=32 on `q/k/v/o/gate/up/down_proj` of the **text decoder only**
  (`.*language_model.*`), saved as safetensors, config rewritten to the plain module list the
  scorer's sample adapters use. The notebook asserts every tensor belongs to the language model.
* Loss only on assistant turns. Gemma's template has no `{% generation %}` markers, so turns are
  located by incremental rendering; templates that are not prefix-stable are skipped and counted.

### 3. Rejection-sampling fine-tuning (notebook 04)

The policy attempts each training task `ATTEMPTS` times at temperature 0.8 inside the real
harness; the reward is the scorer's own (hidden tests pass). Resolved trajectories become
`rft.jsonl`; re-running notebook 03 on synthetic + RFT data and repeating is expert iteration
(ReST/STaR) — policy improvement on the competition reward that fits Kaggle's GPU quota. The
repository's GRPO implementation (`gemma-swe train rl`) remains available for off-Kaggle work.

## Running it

**Bootstrap cell (what we used).** `make kaggle-bootstrap` writes a one-line cell that embeds
the code it needs; paste it into a copy of the official "Getting Started" notebook (competition,
wheelhouse and models already attached) and run. `bootstrap_cell.txt` runs notebook 05,
`bootstrap_cell_package.txt` runs notebook 06. Choose a different notebook with
`python scripts/build_kaggle_bootstrap.py --notebook <name>.py --output <file>`.

**Or attach the repository as a dataset** named `gemma-swe-agent`; the notebooks then find
`/kaggle/input/**/gemma-swe-agent*/src` themselves. The staged route:

| Step | Notebook | Accelerator | Output → dataset name |
|---|---|---|---|
| 0 | `06_package` | CPU | one zip per profile; pick with `GEMMA_SWE_SUBMIT` |
| 1 | `02_build_sft_data` | CPU | `sft/` → `gemma-swe-sft` |
| 2 | `03_train_lora` | L4 x4 | `adapter/` → `gemma-swe-lora` |
| 3 | `01_submit` with the adapter attached | L4 x4 | compare local CV, then submit |
| 4 | `04_rejection_sampling` | L4 x4 | `rft.jsonl` → `gemma-swe-rft` |
| 5 | `03_train_lora` with `gemma-swe-sft` + `gemma-swe-rft` | L4 x4 | new adapter → resubmit |

All L4 sessions run with internet off; everything installs from the competition wheelhouse.
Notebook 01 skips local CV automatically during the competition rerun
(`KAGGLE_IS_COMPETITION_RERUN`).

Locally (no GPU):

```bash
make kaggle-validate                     # rules check
make kaggle-package                      # build/submission.zip
make kaggle-package ADAPTER=path/to/adapter MODEL=gemma-4-e2b-it-qat-w4a16-ct
gemma-swe kaggle synth --tasks tasks.jsonl --snapshots snapshots --output datasets/processed/kaggle-sft
```

## Status and known limitations

* The GPU paths (`runtime.py`, `training.py` model code, notebooks 01/03/04/05) need the
  competition wheels and L4s, so they run only on Kaggle; their pure parts are unit-tested and
  the torch loss test runs wherever torch is installed (`make install-train`).
* The task prompt used for synthetic data is reconstructed from the harness README; the exact
  wording of the scorer's prompt is not published.
* The ATIF location under `results_dir` is not documented. Notebook 04 logs what it finds;
  adapt `iter_atif` if it reports zero trajectories.
* vLLM LoRA support for the multimodal E4B checkpoint is assumed from the competition's sample
  adapters (31B). Validate an adapter with `01_submit`'s local CV before submitting it.
* Synthetic trajectories never fail, so they teach the happy path; the RFT data (real policy
  rollouts, including recoveries) is what teaches error handling.
