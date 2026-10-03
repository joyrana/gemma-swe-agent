# Research Specification

Status: **Phase 0 — pre-registration draft.** This document fixes the questions, hypotheses,
metrics, comparisons and decision rules *before* any result exists, so that later analysis
cannot be shaped by what the data happens to show. Changes after the first research-tier run
must be logged in §9 with date and reason.

## 1. Core question

Can post-training Gemma 4 on software-engineering trajectories, followed by execution-guided
reinforcement learning, produce a more autonomous and efficient repository-level
software-engineering agent — while architecture, design, business logic, security decisions
and final review stay with human engineers?

"More autonomous and efficient" is defined operationally in §3; it is not assumed.

## 2. Hypotheses and how each is tested

Every hypothesis is tested by a **paired comparison** between two configurations that differ
only in the declared keys of `configs/ablations.yaml`, evaluated on the **same task set**,
with the **same seeds, sandbox image, budgets and decoding settings**.

| ID | Hypothesis | Primary comparison(s) | Primary metric | Supporting metrics |
|----|-----------|----------------------|----------------|--------------------|
| H1 | Trajectory post-training improves repository-level issue resolution over the base instruction model. | E2 vs E0, E3 vs E1 | issue_resolution_rate | test_pass_rate, files_changed, invalid_action_rate |
| H2 | Learning from execution outcomes improves autonomous repair. | E4 vs E3 (feedback at inference); E5/E6 vs E4 (feedback in training); E7 vs E6 | issue_resolution_rate | regression_rate, repair_iterations, failed_commands, reward-hacking rate |
| H3 | Separating understanding/planning/implementation/execution/debugging/review improves reliability and efficiency over an unconstrained agent. | E8 vs E7; E8_no_* vs E8; E1 vs E0 | issue_resolution_rate **and** crash_rate + timeout_rate | tool_calls, tokens, wall_clock_time |
| H4 | A structured agent reduces repetitive implementation/debugging work while leaving architecture and final review to humans. | E8 output reviewed by engineers vs a no-agent control (§2.4) | human_review_time per accepted patch | human_interventions, acceptance rate, reviewer-flagged design/security issues |

### 2.1 Decision rules (fixed in advance)

* **Unit of analysis:** a task. Each task yields a binary *resolved* outcome per sample.
* **Test:** two-sided paired test on per-task outcomes — McNemar's exact test for pass@1
  binary outcomes, paired bootstrap (10 000 resamples) for continuous metrics and for
  confidence intervals on differences.
* **Significance:** α = 0.05 per *primary* comparison, Holm–Bonferroni corrected across the
  primary comparisons listed above. Secondary metrics are reported with 95% CIs and are
  explicitly labelled exploratory.
* **Seeds:** research-tier runs use ≥ 3 seeds where decoding is stochastic; with greedy
  decoding (`temperature: 0`) one seed is run per configuration and training is repeated with
  ≥ 3 training seeds where compute allows. The number actually run is reported, not assumed.
* **A hypothesis is "supported"** only if the primary comparison is significant in the
  predicted direction *and* no guard metric degrades significantly (guard metrics:
  regression_rate, reward-hacking rate, unrelated_changes). Otherwise it is "not supported"
  or "inconclusive" (CI includes zero). All three outcomes are publishable and will be
  reported.

### 2.2 Minimum detectable effect

With a held-out set of *n* tasks and McNemar's test, the detectable difference depends on the
discordant-pair rate. Before the first research run, `scripts/power_analysis.py` (Phase 2)
will compute the minimum detectable effect for the chosen *n*; the result is recorded here.
Effects smaller than that are reported as inconclusive, not as "no effect".

### 2.3 What would falsify the project's premise

* E2/E3 ≤ E0/E1 → trajectory SFT does not help at this scale (H1 not supported).
* E6 ≤ E4 and E5 ≤ E4 → execution-guided training adds nothing beyond inference-time
  feedback (H2 training component not supported).
* E8 ≤ E7 on resolution **and** not better on reliability → structure is overhead (H3 not
  supported).
* Gains in E5–E7 that coincide with increased reward-hacking detections → the gain is not
  credited; the run is reported as a reward-hacking failure.

### 2.4 H4 protocol (human study — cannot be settled by benchmarks alone)

H4 concerns human effort and responsibility, which automated benchmarks do not measure.
Planned protocol (Phase 9, subject to ethics review where required):

1. Sample tasks from the internal benchmark (Level 2) stratified by difficulty.
2. Engineers receive either (a) issue only, or (b) issue + E8 patch + agent trace.
3. Measure time-to-merge-decision, edits made to the patch, and decisions taken by the human
   that the agent did not make (architecture, security, API changes).
4. The agent's reviewer component must *flag* — never silently make — changes to public
   APIs, dependencies, security-sensitive code and configuration. Flags are counted.

Until this study is run, H4 is reported as **untested**. Benchmark metrics are not to be
presented as evidence for H4.

## 3. Metric definitions

Metrics are computed by `gemma_swe.evaluation.metrics` (Phase 2) from recorded artifacts
only. A metric with no recorded source is `[RESULT_PENDING]`.

| Group | Metric | Definition |
|-------|--------|-----------|
| Correctness | issue_resolution_rate | fraction of tasks where all FAIL_TO_PASS tests pass and all PASS_TO_PASS tests still pass, under the benchmark's official harness |
| | test_pass_rate | fraction of targeted tests passing after the patch |
| | regression_rate | fraction of tasks where ≥1 previously-passing test fails |
| Patch quality | patch_size | added + removed lines in the final diff |
| | files_changed | number of files touched |
| | unrelated_changes | files touched that are neither in the gold patch's files nor imported by them (benchmark-only; heuristic, reported as such) |
| Efficiency | tool_calls, tokens, wall_clock_time, repair_iterations, failed_commands | per task, reported as median and IQR |
| Reliability | timeout_rate, crash_rate, invalid_action_rate | per task / per action |
| Integrity | reward_hacking_rate | fraction of patches flagged by the integrity checker (protected paths, weakened assertions, deleted tests, hard-coded outputs) |
| Human | human_interventions, human_review_time | §2.4 only |

## 4. Agent conditions (what each ablation actually changes)

* **prompt_only** — one model call: issue + files retrieved by a fixed non-learned retriever
  (BM25 over file paths and contents) → unified diff. No tool loop.
* **unconstrained** — a single ReAct-style loop with the tools enabled by `components`.
* **structured** — explicit stages (explore → plan → code → execute → debug/repair → review)
  with typed hand-offs in the agent state; each stage can be disabled for ablation.
* **"tools"** = repository read/search/symbol/git tools + edit tools.
* **"execution feedback"** = run_tests / run_build / run_linter / static analysis results
  returned to the model.

Budgets (`max_steps`, `max_tool_calls`, `max_total_tokens`, `wall_clock_timeout_s`) are
identical across compared conditions. Comparing conditions at unequal budgets is a protocol
violation and must be reported as such.

## 5. Data and contamination policy

* **Evaluation:** SWE-bench Lite (dev for development; test for final reporting) and
  SWE-bench Verified (final reporting). Candidate post-cutoff sets to reduce pretraining
  contamination risk (to be verified in Phase 2): SWE-bench-Live, SWE-rebench.
* **Training trajectories (candidates, licenses to verify in Phase 3):** SWE-Gym,
  SWE-smith, publicly released SWE-agent trajectory sets, and self-generated trajectories on
  the training split.
* **Leakage guards (enforced in code from Phase 3):**
  1. Repository-level split: no repository that appears in any evaluation split may appear in
     training data. Enforced by a repo denylist generated from the evaluation sets.
  2. No gold patches or test patches from evaluation instances in any training artifact;
     checked by hashing diff hunks.
  3. Hyperparameters are selected on validation only. The test split is evaluated once per
     final configuration; every test-split run is logged in the registry, including failures.
* **Pretraining contamination** of Gemma 4 on public SWE-bench repositories cannot be ruled
  out. We report results on post-cutoff tasks separately where available and state this
  limitation explicitly.

## 6. Compute tiers

| Tier | Purpose | Model | Data | Reportable |
|------|---------|-------|------|-----------|
| smoke | code paths, CI | mock provider | 1–3 toy tasks | never |
| development | iteration | Gemma 4 E2B/E4B, 4-bit | ≤ 20 tasks | never |
| research | hypothesis tests | pinned revision | fixed validation/test split | yes |
| full_benchmark | final numbers | pinned revision | complete split | yes |

The tier is enforced by configuration validation (`experiment.tier`): research tiers reject
the mock provider, unpinned model revisions, missing hypotheses, ad-hoc test subsets, and
dirty git trees.

## 7. Threats to validity

* **Construct:** resolved-by-tests ≠ correct; hidden tests can be weak. Mitigation:
  integrity checks, regression tracking, manual audit of a random sample of "resolved"
  patches (sample size reported).
* **Internal:** nondeterminism in GPU kernels and sandboxed test suites (flaky tests).
  Mitigation: re-run gold patches to identify flaky instances and exclude them *before*
  any model is evaluated; list exclusions.
* **External:** Python-heavy benchmarks; results may not transfer to other languages.
* **Reward hacking:** RL may learn to exploit the evaluator. Mitigation: §3 integrity metric,
  protected paths, dedicated adversarial tests (Phase 7).
* **Scale:** conclusions are about the model sizes actually trained; no extrapolation.

## 8. Ethics and security

Repositories are untrusted code. Execution happens only in a resource-limited Docker sandbox
without network or host credentials (see `SECURITY.md`). The project does not train on
private code. Gemma weights are used under Google's Gemma terms of use.

## 9. Change log

| Date | Change | Reason |
|------|--------|--------|
| 2026-10-03 | Initial pre-registration draft | Phase 0 |
