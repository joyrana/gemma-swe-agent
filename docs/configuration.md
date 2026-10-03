# Configuration

All behaviour that can change a result is configured in YAML and validated into a frozen
`gemma_swe.config.Config`. Unknown keys are errors.

## Files

| File | Extends | Purpose |
|------|---------|---------|
| `configs/base.yaml` | — | Safe, cheap defaults: mock model, Docker sandbox, no network, smoke tier |
| `configs/development.yaml` | base | Real Gemma 4 (E4B-it, 4-bit), small subsets, development tier |
| `configs/sft.yaml` | development | LoRA SFT on trajectory data (H1) |
| `configs/preference.yaml` | sft | Preference optimization from the SFT adapter (H2) |
| `configs/rl.yaml` | sft | Execution-guided RL from the SFT adapter (H2) |
| `configs/evaluation.yaml` | development | Benchmark evaluation; base for the ablation matrix |
| `configs/ablations.yaml` | — | E0–E8 + component/reward ablations as overrides on `evaluation.yaml` |

## Composition

* `extends: other.yaml` — path relative to the current file; single parent; deep merge
  (mappings merge recursively, lists and scalars replace). Cycles are rejected.
* `--set key.path=value` on any CLI command — value parsed as YAML, applied last.
* Ablations — `overrides` mapping merged onto the base, then experiment bookkeeping
  (`ablation_id`, `compare_against`, `hypotheses`) is set from the spec.

```bash
gemma-swe config show configs/rl.yaml                 # fully resolved, no `extends`
gemma-swe config validate configs/base.yaml --set agent.max_steps=10
gemma-swe config ablations --base configs/evaluation.yaml
```

## Sections

| Section | Key fields |
|---------|-----------|
| `experiment` | `name`, `tier` (smoke/development/research/full_benchmark), `seed`, `hypotheses`, `ablation_id`, `compare_against` |
| `model` | `provider` (mock/gemma), `name` (HF id), `revision`, `adapter_path`, `dtype`, `load_in_4bit`, decoding params |
| `agent` | `mode` (prompt_only/unconstrained/structured), `components.*` switches, budgets (`max_steps`, `max_repairs`, `max_tool_calls`, `max_total_tokens`, `wall_clock_timeout_s`, `max_failed_commands`) |
| `sandbox` | `backend` (docker/local_unsafe), `image`, `cpus`, `memory_mb`, `pids_limit`, `command_timeout_s`, `network` (none/bridge), `read_only_rootfs`, `denied_paths`, isolation flags |
| `reward` | `weights.*` (spec §14), `reward_hacking.{enabled, action, penalty, protected_path_globs}` |
| `dataset` | `name`, `version`, `root`, `splits.{train,validation,test}`, `subset_size`, `subset_seed` |
| `training` | `stage` (none/sft/preference/rl), `sft_curriculum`, `lora.*`, `optim.*`, `preference.*`, `rl.*` |
| `evaluation` | `benchmark` (unit/internal/swebench), `split` (validation/test), `swebench_dataset`, `instance_ids`, `num_samples` |
| `tracking` | `backend` (local/mlflow), `output_dir`, log formats |

## Enforced invariants

These exist to make invalid research setups impossible to run, not merely discouraged:

| Rule | Why |
|------|-----|
| `research`/`full_benchmark` tiers reject `provider: mock` | Mock results must never reach a table. |
| …require `model.revision` | A model id without a revision is not reproducible. |
| …require at least one hypothesis | Every reportable run must say what it tests (spec §30). |
| …forbid `subset_size` with `evaluation.split: test` | No cherry-picked test subsets. |
| dataset splits must be distinct sources | No train/eval overlap by configuration error. |
| `training.stage ≠ none` requires `splits.train` | Training never silently falls back to another split. |
| RL requires `agent.components.execution_feedback` | The reward is computed from execution. |
| `sandbox.allow_secrets` / `backend: local_unsafe` require `isolated_research_environment: true` | Weakening isolation must be explicit. |
| reward weights ≥ 0; `reward_hacking.penalty` ≤ 0 | Sign conventions are fixed by the formula, not by the YAML. |

Experiment metadata adds one more: a research-tier run cannot be recorded from a dirty or
unknown git tree.

## Reward weights

Defaults reproduce spec §14 (`1.0, 1.0, 1.0, 0.25, 0.25, 0.25, 0.25`). **These are
experimental placeholders, not tuned, and must not be described as optimal.** Any change is
a new configuration and therefore a new experiment id.
