# Training

> Status: **design only** — SFT in Phase 4, preference optimization in Phase 6, RL in Phase 7.

## Stages

| Stage | Config | Starts from | Data | Method |
|-------|--------|------------|------|--------|
| SFT | `configs/sft.yaml` | Gemma 4 instruct | trajectory curriculum A→E | LoRA / QLoRA |
| Preference | `configs/preference.yaml` | SFT adapter | execution-ranked trajectory pairs | `training.preference.algorithm` (default `dpo`) |
| RL | `configs/rl.yaml` | SFT (or SFT+pref) adapter | sandboxed tasks, reward from execution | `training.rl.algorithm` (default `grpo`) |

SFT objective: *(repository context, issue, previous trajectory) → next engineering action.*
Curriculum: A repository understanding · B issue diagnosis · C patch generation ·
D tool-use steps · E full successful trajectories.

## Compute

* Development default: `google/gemma-4-E4B-it`, 4-bit, LoRA r=16, batch 1 × grad-accum 16,
  bf16, gradient checkpointing — targets a single 24 GB GPU (to be confirmed in Phase 4).
* CPU smoke path: a tiny random-init causal LM through the same code path, used in CI.
* Full fine-tuning is never required.

## Reward (Phase 7)

`R = α·test_success + β·correctness + γ·regression_free + δ·minimality + ε·efficiency
− λ·failed_execution − μ·unnecessary_changes`, coefficients from `reward.weights`
(experimental, untuned). Integrity checks run first; a patch touching
`reward.reward_hacking.protected_path_globs` (tests, CI, lint/test config) is rejected or
penalized per config before any positive term is granted.

Algorithm choices are configuration strings; the research question does not depend on a
particular algorithm being best.
