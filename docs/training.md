# Training

> Status: **implemented (Phases 4, 6, 7)**. Executed end-to-end on a tiny model in the
> `train-smoke` CI job (`tests/integration/test_training_smoke.py`). **No Gemma 4 training run
> has been performed yet** — see "Running for real" below.

## Pipeline

```mermaid
flowchart LR
  C[collect on TRAIN tasks] --> D[dataset build<br/>curriculum A–E]
  C --> P[dataset preferences<br/>execution-ranked pairs]
  D --> S[SFT · LoRA/QLoRA] --> A1[(checkpoints/sft/final)]
  A1 --> PO[DPO] --> A2[(checkpoints/preference/final)]
  A1 --> RL[GRPO · single-step or multi-turn] --> A3[(checkpoints/rl/final)]
  A2 --> RL
```

| Stage | Command | Config | Starts from | Trainer |
|-------|---------|--------|-------------|---------|
| SFT | `gemma-swe train sft` | `configs/sft.yaml` | Gemma 4 instruct | TRL `SFTTrainer`, prompt-completion, completion-only loss |
| Preference | `gemma-swe train preference` | `configs/preference.yaml` | SFT adapter (merged = reference) | TRL `DPOTrainer`, `loss_type` (sigmoid/ipo/sigmoid_norm…) |
| RL single-step | `gemma-swe train rl` | `configs/rl.yaml` (`mode: single_step`) | SFT adapter (merged = reference) | TRL `GRPOTrainer` + execution reward |
| RL multi-turn | `gemma-swe train rl --set training.rl.mode=multi_turn` | same | SFT adapter | `training/rl.py`: agent episodes in `SWEEnv`, group-relative advantages, clipped surrogate + k3 KL |

Every run creates an experiment directory with provenance, registry entries (including
failures), `reports/log_history.json`, and **observed** training metrics only.

## SFT (Phase 4)

* Data: versioned dataset (`gemma-swe dataset build`); the manifest is verified before training.
* Objective: (repository context + issue + previous trajectory) → next action. Each example is
  converted to conversational *prompt-completion*: the loss covers only the final assistant
  turn (TRL `completion_only_loss`), independent of chat-template generation tags.
* Curriculum: `curriculum_mode: mixed` (default) or `sequential` (A→E, progressive).
* LoRA by default; QLoRA with `model.load_in_4bit: true` (CUDA only); gradient accumulation,
  mixed precision (bf16/fp16 on GPU, fp32 on CPU), gradient checkpointing, checkpointing and
  `resume_from_checkpoint: latest`. Full fine-tuning is never required.

## Preference optimisation (Phase 6)

* Pairs come from rollouts of the **same task** ranked by the execution reward
  (`datasets/preferences.py`). Chosen ⇒ resolved and integrity-clean; rejected ⇒ lower reward by
  ≥ `min_reward_margin`. Each pair stores a human-readable reason (e.g. *chosen resolves the
  issue; rejected violates integrity (PROTECTED_PATH_MODIFIED:…)*).
* `pair_mode: patch` (issue + code → patch; default) or `trajectory` (whole conversation).
* The SFT adapter is merged so the DPO reference is the SFT policy, not the raw base model.

## Reward (Phase 7) — `training/reward.py`

`R = α·test_success + β·correctness + γ·regression_free + [resolved]·(δ·minimality + ε·efficiency) − λ·failed_execution − μ·unnecessary_changes`

Coefficients: `reward.weights` — **experimental defaults, not tuned, not claimed optimal**.
Anti-hacking design: integrity checks run first (reject ⇒ fixed penalty), shaping terms only
count for resolved patches (otherwise an empty patch would be "minimal and efficient"), an
empty/unapplied patch is not "regression-free", all components are bounded in [0, 1].

## Reward-hacking defences — `training/integrity.py`

Dedicated detectors (and one test per attack in `tests/unit/test_reward_hacking.py`) for:
removed tests, weakened or trivialised assertions, skip/xfail markers, edits to test/CI/lint
configuration, inline lint/type suppression (warn), conftest/runner hijacking, under-test
detection (hard-coded outputs), stubbed-out or deleted functionality, and tampering with
evaluation artefacts. Rejecting violations also block "resolved" in evaluation.

## RL environment — `training/rl_env.py`

`reset(task) → observation`, `step(action) → (observation, reward, done, info)`. Actions:
`search`, `read`, `inspect`, `edit`, `run_test`, `run_build`, `run_lint`, `git_diff`, `finish`
(aliases of the tool names, which are also accepted). Terminal reward from a separate scoring
sandbox with hidden tests; optional penalty for malformed actions; `max_episode_steps`
truncation; a full `Trajectory` per episode.

## Compute tiers

| Config | Model | Hardware | Purpose |
|--------|-------|----------|---------|
| `*_smoke.yaml` | `trl-internal-testing/tiny-Qwen2ForCausalLM-2.5` | CPU, minutes | code-path validation (CI) |
| `sft.yaml` / `preference.yaml` / `rl.yaml` | `google/gemma-4-E4B-it` | 1× 24 GB GPU (to be confirmed) | development runs |
| research tier | pinned Gemma 4 revision | multi-GPU recommended for RL | reportable runs |

## Running for real

```bash
pip install -e ".[train]"            # torch, transformers, peft, trl, datasets, bitsandbytes
huggingface-cli login                # accept the Gemma license on the model page first
gemma-swe collect --config configs/collect.yaml          # your training-task config
gemma-swe dataset build --trajectories experiments/<id>/trajectory.jsonl \
  --eval-tasks <every evaluation task file> --output datasets/processed/trajectories
gemma-swe train sft --config configs/sft.yaml
gemma-swe dataset preferences --experiment experiments/<id> --tasks <train tasks> \
  --eval-tasks <eval tasks> --output datasets/processed/preferences
gemma-swe train preference --config configs/preference.yaml
gemma-swe train rl --config configs/rl.yaml
```

Known open items: RL on SWE-bench's *train* split requires per-instance environments (the
official prebuilt images cover evaluation splits); SWE-Gym / SWE-smith style environments are
the intended source. TRL GRPO requires `per_device_batch_size × gradient_accumulation_steps`
divisible by `rl.group_size` (enforced by config validation).
