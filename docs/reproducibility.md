# Reproducibility

## Experiment directory

Created by `gemma-swe experiment init <config>` (and, from Phase 1, by every run command):

```
experiments/<experiment-id>/
    config.yaml        fully resolved config — rerunnable as-is
    metadata.json      provenance (below)
    metrics.json       {metric: {status: observed|pending, value, n, source}}
    trajectory.jsonl   one trajectory per line
    logs/  checkpoints/  patches/  reports/
```

`<experiment-id>` = `<name>-<first 10 hex of config SHA-256>-s<seed>`. The same resolved
config always yields the same id; any change (including a single reward weight) yields a
new one.

## Metadata fields (`ExperimentMetadata`, schema v1)

| Field | Source |
|-------|--------|
| `experiment_id`, `name`, `tier`, `hypotheses`, `ablation_id`, `compare_against` | config |
| `config_fingerprint` | SHA-256 of canonical JSON config |
| `seed` | config |
| `created_at` | UTC timestamp |
| `command` | argv |
| `git.commit`, `git.dirty`, `git.branch` | `git rev-parse` / `git status` |
| `model.provider`, `model.name`, `model.revision`, `model.adapter_path` | config |
| `dataset.name`, `dataset.version`, `dataset.split`, `dataset.subset_size` | config |
| `hardware.platform`, `machine`, `cpu_count`, `gpus`, `cuda_version` | `platform`, torch (if installed) |
| `software.python_version`, `package_version`, `libraries` | `importlib.metadata` for torch, transformers, peft, trl, accelerate, datasets, bitsandbytes, mlflow, docker, pydantic, pyyaml |

All fields are required. `gemma-swe experiment validate <dir>` lists every missing or
malformed item. Research-tier metadata cannot be written from a dirty tree.

## Metric honesty

`MetricValue` can only be:

* `observed` — must carry `value`, `n` (tasks/samples) and `source` (artifact path), or
* `pending` — must *not* carry a value; renders as `[RESULT_PENDING]`.

A `metrics.json` containing a value without `n` and `source` fails validation.

## Reproducing a run

```bash
git checkout <metadata.git.commit>
make install            # plus `make install-train` for GPU stages
gemma-swe config validate experiments/<id>/config.yaml   # must print the same <id>
# then the phase-specific command, e.g. (Phase 2+):
gemma-swe evaluate --config experiments/<id>/config.yaml   # or train sft / preference / rl
```

## Registry, resume and failures

`experiments/registry.jsonl` is append-only: every run records `started` and then
`completed`, `failed` (with the error) or `interrupted`. `gemma-swe experiment list` shows the
latest status per experiment — a run stuck at `started` shows as `interrupted?`. Evaluation is
resumable: re-running the same config skips task/samples already in `results.jsonl`; crashed
tasks are recorded with `crashed=true` and stay in the denominator.

## Datasets and adapters

Datasets carry SHA-256 manifests (`gemma-swe dataset verify`); training verifies them before
starting. Adapters are exported with `provenance.json` (experiment id, config fingerprint,
base model + revision, parent adapter, stage).

## Known sources of non-determinism

GPU kernel non-determinism, flaky repository test suites, and Docker image drift. Mitigations
(pinned image digests, flaky-instance exclusion via gold-patch reruns, deterministic
algorithms where available) are introduced in Phases 1–2 and documented here when they land.
