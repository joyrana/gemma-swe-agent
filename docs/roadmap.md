# Roadmap

Each phase ends with tests + lint + type checks green, docs updated, reviewed commits, and a
phase report (PHASE / STATUS / IMPLEMENTED / TESTS / EXPERIMENTS / KNOWN LIMITATIONS / NEXT).

| Phase | Scope | Status |
|-------|-------|--------|
| 0 | Research spec, architecture, config model, experiment schema, CLI, CI | done |
| 1 | Model providers, sandbox, tools, baseline agent, trajectories, smoke repo | done |
| 2 | Metrics, statistics, evaluator, benchmarks, SWE-bench adapter, registry | done |
| 3 | Dataset schemas, curriculum builder, leakage guards, versioning | done |
| 4 | SFT (LoRA/QLoRA) | implemented; tiny-model smoke in CI; **no Gemma run yet** |
| 5 | Structured agent improvements | done |
| 6 | Preference pairs + DPO | implemented; tiny-model smoke in CI; **no Gemma run yet** |
| 7 | Reward, integrity checks, RL env, GRPO | implemented; tiny-model smoke in CI; **no Gemma run yet** |
| 8 | Ablation runner + paired comparison tables | done (smoke runs only) |
| 9 | Error analysis | done (rules; hand audit pending real runs) |
| 10 | Figures, tables, paper population | done; paper stays `[RESULT_PENDING]` |

## Next research steps (require GPU / credentials — not executable in this repository's CI)

1. Accept the Gemma 4 license; serve `google/gemma-4-E4B-it` with vLLM; pin the revision.
2. `gemma-swe benchmark validate` on the SWE-bench Lite dev subset; record excluded/flaky tasks.
3. Run E0/E1 at development tier on 20 dev tasks; then research-tier on the full split.
4. Assemble training tasks from repositories disjoint from evaluation (SWE-Gym / SWE-smith),
   `collect` → `dataset build` → `train sft` → E2/E3/E4.
5. `dataset preferences` → `train preference` (E5); `train rl` (E6, E7); reward ablations.
6. `ablate` on the test split once per final configuration; `analyze`; hand-audit 20 failures.
7. `report paper`; write the discussion only from what the tables show.

## Open technical questions

* Gemma 4 chat template / native function-calling vs. our text action protocol (measure both).
* SWE-bench harness CLI flags and log layout at the installed version (adapter searches both
  known layouts; verify before research runs).
* Environments for RL on training tasks (official prebuilt images cover evaluation splits).
* TRL `GRPOTrainer` multi-turn support (`environment_factory`) vs. our own multi-turn loop.

---

## Phase reports

### Phase 0 — research specification · 2026-10-03

* **STATUS:** complete.
* **IMPLEMENTED:** typed config with research invariants; ablation matrix; deterministic
  experiment ids; provenance; artefact validation; observed/pending metrics; CLI; CI; spec.
* **TESTS:** 84 at the time. **EXPERIMENTS:** none.
* **KNOWN LIMITATIONS:** no runnable agent yet. **NEXT:** Phase 1.

### Phase 1 — baseline agent · 2026-10-03

* **STATUS:** complete.
* **IMPLEMENTED:** `ModelProvider` (mock, Gemma/transformers+PEFT, OpenAI-compatible with
  retries); Docker sandbox (no network, limits, read-only root, cap-drop, non-root, kill-on-
  timeout) and isolated-only local sandbox; hardened git workspaces (hooks/fsmonitor off, path
  guards, symlink escape checks, deterministic fixture snapshots); 21 typed tools with
  structured errors; three agent modes; budgets and termination reasons; regression-aware
  repair loop; review flags; structured JSONL + human logs with secret redaction; trajectory
  store with corruption detection; deterministic replay; Level-1 fixture benchmark.
* **TESTS:** sandbox escape/timeout/env-scrub/infinite-loop, malformed tool calls, invalid
  patches, repository reset, hidden-data leakage, budgets, replay, logging lifecycle.
* **EXPERIMENTS:** end-to-end smoke runs with the scripted mock (pipeline checks only).
* **KNOWN LIMITATIONS:** real Docker tests only run where a daemon exists (CI).

### Phase 2 — evaluation · 2026-10-03

* **STATUS:** complete.
* **IMPLEMENTED:** hidden-test evaluator (test files restored before hidden tests); task
  validation (gold patch, flaky reruns); metrics with Wilson/bootstrap intervals; exact
  McNemar, paired bootstrap, Holm, pass@k, power/MDE; deterministic subsets; SWE-bench adapter
  (official images, patch-sync sandbox, predictions, official harness, report merge, pending
  path); resumable, crash-tolerant, parallel runner; append-only registry.
* **EXPERIMENTS:** smoke evaluation on 3 fixture tasks (mock; not a model result).
* **KNOWN LIMITATIONS:** SWE-bench harness flags to be verified at the installed version.

### Phase 3 — dataset pipeline · 2026-10-03

* **STATUS:** complete.
* **IMPLEMENTED:** curriculum A–E builder, rejection-sampling filters, repository-level hash
  splits, three leakage guards (repo / patch-hunk / issue shingles), SHA-256 manifests,
  `collect` (train split only), training fixture suite.
* **TESTS:** leakage detection, determinism, tamper detection, eval-split refusal.

### Phases 4–7 — SFT, structured agent, preference, RL · 2026-10-03

* **STATUS:** implemented. Training code executes in the `train-smoke` CI job (tiny CPU
  model) — **not executed in the development workspace (no PyPI/torch access) and not yet
  with Gemma 4.**
* **IMPLEMENTED:** SFT (prompt-completion, completion-only loss, LoRA/QLoRA, curriculum modes,
  resume, adapter export with provenance); repo map, reproduction scripts, plan-deviation
  review; execution-ranked preference pairs with reasons and DPO (merged SFT reference);
  reward engine with integrity-first and conditional shaping; 9 integrity detectors; gym-style
  `SWEEnv`; single-step GRPO via TRL with an execution reward; multi-turn GRPO with clipped
  surrogate, k3 KL and frozen old log-probs.
* **TESTS:** one test per reward-hacking attack plus false-positive guards; reward
  properties; preference ranking; env episodes/truncation; group advantages; token masks.
* **EXPERIMENTS:** none with a real model.

### Phases 8–10 — ablations, error analysis, paper · 2026-10-03

* **STATUS:** complete as infrastructure.
* **IMPLEMENTED:** `ablate` (adapter requirements, blocked rows, condition-mismatch
  detection, McNemar + Holm + bootstrap tables in md/csv/LaTeX); rule-based failure
  categorisation with audit sampling; figures (resolution with CIs, effort vs. resolution,
  failure heatmap); paper population that admits only research-tier runs; `make smoke-pipeline`.
* **EXPERIMENTS:** smoke ablations (mock) only; correctly excluded from the paper.
* **KNOWN LIMITATIONS:** all research results pending real runs; H4 needs a human study.
