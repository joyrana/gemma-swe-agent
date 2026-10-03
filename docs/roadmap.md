# Roadmap

Each phase ends with: tests + lint + type checks green, docs updated, a reviewed commit, and a
phase report (PHASE / STATUS / IMPLEMENTED / TESTS / EXPERIMENTS / KNOWN LIMITATIONS /
NEXT PHASE) appended below.

| Phase | Scope | Exit criterion | Status |
|-------|-------|---------------|--------|
| 0 | Research spec, architecture, config model, experiment schema, CLI skeleton, CI | All shipped configs + ablations validate; experiment dirs round-trip | **done** |
| 1 | `ModelProvider` (mock, Gemma), Docker sandbox, tools, baseline agent, trajectory recorder, smoke-test repo | Mock agent resolves the smoke task end-to-end in Docker; trajectory replays | next |
| 2 | Metrics, evaluator, benchmark interface, SWE-bench adapter, experiment registry, power analysis | Baseline E0/E1 dev-tier run on a ≤20-task subset with recorded artifacts | |
| 3 | Dataset schemas, preprocessing, validation, versioning, leakage denylist | Training set built with zero overlap against eval repos (checked) | |
| 4 | SFT (LoRA/QLoRA), checkpoint resume, inference with adapters | Tiny-model smoke training converges on toy data on CPU; GPU command documented | |
| 5 | Structured planning, retrieval, repair loop, execution feedback | E8-style agent evaluated vs baseline on dev subset | |
| 6 | Preference pairs from execution-ranked trajectories; preference training | E5 adapter evaluated | |
| 7 | Reward engine + integrity checks, RL environment, policy optimization | Reward-hacking test suite passes; small RL run logged | |
| 8 | Automated ablation runs and comparison tables | All E-runs that have their training artifacts produce table rows | |
| 9 | Failure categorization, error-analysis reports, H4 study protocol | Error report generated from real runs | |
| 10 | Paper figures/tables populated from artifacts | No `[RESULT_PENDING]` left for runs that exist | |

## Open technical questions (to resolve with current docs when the phase starts)

* **Phase 1:** Gemma 4 chat template and native function-calling format in the installed
  `transformers` version; whether the E-series "effective parameter" models need special
  loading flags.
* **Phase 2:** official SWE-bench harness version and Docker image strategy; feasibility of
  SWE-bench-Live / SWE-rebench as contamination-reduced sets.
* **Phase 4/6:** TRL trainer APIs for SFT and preference optimization at the installed version.
* **Phase 7:** multi-turn, tool-using RL support. If TRL's GRPO trainer does not support
  sandboxed multi-turn rollouts adequately, evaluate alternatives (e.g. verl, OpenRLHF,
  SkyRL) and record the decision here.

---

## Phase reports

### Phase 0 — 2026-10-03

* **STATUS:** complete.
* **IMPLEMENTED:** typed frozen configuration with `extends` and research-validity
  invariants; six configs; ablation matrix (E0–E8 + 4 component + 2 reward ablations);
  deterministic experiment ids; provenance capture (git, hardware, software); experiment
  directory layout and validator; `MetricValue` observed/pending model; CLI
  (`config validate|show|ablations`, `experiment init|validate`, `analyze`; later-phase
  commands exit 2 honestly); CI workflows; research specification; docs; paper skeleton.
* **TESTS:** 84 unit + integration tests, all passing; ruff clean; mypy `--strict` clean.
* **EXPERIMENTS:** none. No model has been run.
* **KNOWN LIMITATIONS:** Only configuration and bookkeeping exist; no agent, sandbox,
  model, training or evaluation code. Gemma 4 model ids verified against public listings,
  but chat template / tool-call format not yet verified. Statistical plan pending a power
  analysis once the task set is fixed.
* **NEXT PHASE:** Phase 1 — baseline agent.
