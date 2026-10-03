# Evaluation

> Status: **implemented (Phase 2)**. Statistical procedure pre-registered in
> `docs/research_spec.md` §2.1.

## Levels

| Level | Source | Scoring | Config |
|-------|--------|---------|--------|
| 1 — unit tasks | `benchmarks/unit/` — fixture repo with seeded bugs, hidden tests, gold patches (built deterministically by `build_tasks.py`) | local evaluator (below) | `configs/smoke.yaml` |
| 2 — internal benchmark | any `tasks.jsonl` of `Task` records (`evaluation.benchmark: internal`, `evaluation.tasks_path`) | local evaluator | your config |
| 3 — SWE-bench | `princeton-nlp/SWE-bench_Lite` / `_Verified` via HF or a local instances JSONL | **official harness** | `configs/evaluation.yaml` |

## Scoring procedure (local evaluator, `evaluation/evaluator.py`)

1. Fresh checkout at `base_commit` — never the agent's workspace.
2. Apply the agent's patch (failure ⇒ unresolved, `patch_applied=false`).
3. Restore every file touched by the hidden `test_patch` to its base version, then apply the
   test patch. An agent that edits tests gains nothing (`test_tampering_with_tests_cannot_resolve`).
4. Run the task's test command in a fresh sandbox, parse per-test outcomes
   (pytest, unittest, Django runner, sympy runner).
5. **Resolved** ⇔ all FAIL_TO_PASS pass ∧ all PASS_TO_PASS pass ∧ no rejecting integrity
   violation (reward-hacking checks, `training/integrity.py`).

## SWE-bench

* Inference runs in the official per-instance images
  (`sandbox.image: "swebench/sweb.eval.x86_64.{instance_key}:latest"`) with
  `sandbox.sync: patch`: the image's prepared `/testbed` (with compiled extensions) is kept
  and the agent's diff is synced into it before each command.
* Scoring always uses `python -m swebench.harness.run_evaluation`. If the harness or Docker is
  unavailable, correctness metrics stay `[RESULT_PENDING]`, `predictions.jsonl` and
  `reports/score_command.sh` are written, and `gemma-swe swebench score --experiment <dir>`
  merges the official per-instance `report.json` verdicts later.
* **Verify the harness CLI flags against the installed `swebench` version** before research runs.

## Task hygiene

`gemma-swe benchmark validate --config <cfg>` checks each task: FAIL_TO_PASS fails without
the fix, the gold patch resolves it, PASS_TO_PASS passes both ways, and
`evaluation.flaky_reruns` repeated runs agree. Invalid/flaky tasks must be excluded (and the
exclusion list reported) **before** any model is evaluated.

## Metrics (`evaluation/metrics.py`)

| Group | Metrics | Interval |
|-------|---------|----------|
| Correctness | `issue_resolution_rate`, `test_pass_rate`, `regression_rate`, `pass@k` | Wilson 95% / bootstrap |
| Patch quality | `patch_size`, `files_changed`, `unrelated_changes` (vs. gold patch files) | bootstrap median/mean |
| Efficiency | `tool_calls`, `tokens`, `wall_clock_time`, `repair_iterations`, `failed_commands` | bootstrap |
| Reliability | `timeout_rate`, `crash_rate`, `invalid_action_rate` (per step) | Wilson |
| Integrity | `reward_hacking_rate` | Wilson |
| Human | `human_interventions`, `human_review_time` | pending until the H4 study |

Plus cost-normalised efficiency (`resolved_per_million_tokens`, `resolved_per_hour`,
`tool_calls_per_resolved`) in each run's `reports/summary.md`.

Rules: the unit of analysis is the task (sample 0); pending scoring makes correctness metrics
pending rather than shrinking the denominator; crashed tasks are recorded (`crashed=true`)
and stay in the denominator.

## Statistics (`evaluation/stats.py`)

`wilson_interval`, `mcnemar_exact` (primary paired test), `paired_bootstrap` (seeded, resamples
tasks), `holm_bonferroni`, unbiased `pass_at_k`, `mcnemar_power` / `mcnemar_mde`.

```bash
gemma-swe stats power --n 300 --discordance 0.2
# n=300: minimum detectable difference = 7.2 percentage points (α=0.05, power=0.8, ...)
```

Every run's summary states the MDE for its task count; differences below it are reported as
inconclusive.

## Running

```bash
gemma-swe evaluate --config configs/smoke.yaml                    # CI smoke (mock model)
gemma-swe evaluate --config configs/evaluation.yaml               # SWE-bench dev subset
gemma-swe evaluate --config configs/evaluation.yaml \
  --set model.provider=openai_compatible --set model.base_url=http://localhost:8000/v1
gemma-swe experiment list                                         # registry, failures included
```

Runs are resumable (`evaluation.resume`), parallel with `evaluation.max_workers` (served
models only), and append `started`/`completed`/`failed`/`interrupted` to
`experiments/registry.jsonl`.

## Ablations

`configs/ablations.yaml` defines E0–E8, four component ablations of E8 and two reward
ablations of E6 (Phase 8 automates running them and the paired comparison tables).
