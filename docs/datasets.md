# Datasets

> Status: **design only** — implemented in Phase 3.

## Schemas (versioned; malformed records are rejected)

| Schema | Fields |
|--------|--------|
| Task | `task_id`, `repository`, `base_commit`, `issue`, `language`, `framework`, `difficulty` |
| Trajectory | `task`, `steps` (action, input, observation, timestamp), `tool_calls`, `observations`, `patch`, `execution_results`, `success`, `reward` |
| PreferencePair | `prompt`, `chosen`, `rejected`, `reason` |
| RewardRecord | `task_id`, `test_reward`, `correctness_reward`, `efficiency_reward`, `minimality_reward`, `regression_penalty`, `total_reward` |

## Layout

```
datasets/raw/          downloaded sources (git-ignored)
datasets/processed/    validated, versioned splits (git-ignored; manifests committed)
datasets/trajectories/ collected agent trajectories, successful AND failed
```

## Leakage guards

Repository-level split; denylist of every repository in evaluation sets; hash check that no
evaluation gold/test patch hunk appears in training data. See `docs/research_spec.md` §5.
