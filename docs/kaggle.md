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

## What is in `competition/`

```
competition/
├── submission/                 # the agent config that becomes submission.zip
│   ├── agent.yaml              # root coder agent (all 9 harness tools + analyzer AgentTool)
│   ├── sub_agents/code_analyzer.yaml   # read-only locator, keeps exploration out of root context
│   ├── prompts/system.md       # workflow prompt (see "Agent design")
│   ├── prompts/analyzer.md
│   ├── configs/sampling.yaml   # temperature 0.3, 2k thinking budget, 8k output tokens
│   └── eval_config.yaml        # 4.5 min · 45 tool calls · 60 turns · 180 s per command
└── notebooks/                  # Kaggle notebooks (.py is the source, .ipynb is generated)
    ├── 01_submit.py            # build + validate + local CV + submission.zip
    ├── 02_build_sft_data.py    # reference patches → tool-calling SFT conversations (CPU)
    ├── 03_train_lora.py        # LoRA SFT of Gemma 4 E4B (L4 x4)
    └── 04_rejection_sampling.py  # execution-reward rejection sampling → rft.jsonl (L4 x4)
```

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

Upload this repository as a private Kaggle dataset named **`gemma-swe-agent`** (the notebooks
look for `/kaggle/input/**/gemma-swe-agent*/src`). Then:

| Step | Notebook | Accelerator | Output → dataset name |
|---|---|---|---|
| 0 | `01_submit` without adapter | L4 x4 | `submission.zip` — **submit this first** (prompt-only baseline) |
| 1 | `02_build_sft_data` | CPU | `sft/` → `gemma-swe-sft` |
| 2 | `03_train_lora` | L4 x4 | `adapter/` → `gemma-swe-lora` |
| 3 | `01_submit` with the adapter attached | L4 x4 | compare local CV with step 0, then submit |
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

* **No leaderboard score yet.** Nothing here has been run on Kaggle GPUs from this repository;
  the code paths that need the competition wheels (`runtime.py`, notebooks 01/03/04) follow the
  official starter notebook but are only exercised on Kaggle.
* The task prompt used for synthetic data is reconstructed from the harness README; the exact
  wording of the scorer's prompt is not published.
* The ATIF location under `results_dir` is not documented. Notebook 04 prints what it finds;
  adapt `iter_atif` if it reports zero trajectories.
* vLLM LoRA support for the multimodal E4B checkpoint is assumed from the competition's sample
  adapters (31B). Validate an adapter with `01_submit`'s local CV before submitting it.
* Synthetic trajectories never fail, so they teach the happy path; the RFT data (real policy
  rollouts, including recoveries) is what teaches error handling.
