"""Execution-guided reinforcement learning (spec §16, Phase 7).

Two modes (``training.rl.mode``); the research question does not assume either is better.

**single_step** — the prompt-only setting (issue + retrieved code → patch), trained with TRL's
``GRPOTrainer``. The reward function applies each sampled patch in a fresh sandbox, runs the
hidden tests, applies the integrity checks and returns the execution-guided reward.
Close to SWE-RL-style training, but with *execution* rather than similarity rewards.

**multi_turn** — full agent episodes in ``SWEEnv``. For each task, ``group_size`` episodes are
sampled; group-relative advantages (r − mean)/std are assigned to every assistant token of an
episode; the policy is updated with a clipped surrogate and a k3 KL estimate against the
frozen reference (the merged previous-stage policy, i.e. adapter disabled), normalised per
token (DAPO-style). Groups whose rewards are all equal carry no signal and are skipped.

Pure-python parts (rollouts, rewards, advantages, token masks) are unit-tested without torch.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from gemma_swe.agent.actions import extract_patch
from gemma_swe.config import Config, TrainingStage
from gemma_swe.datasets.schema import BudgetUsage, RewardRecord, Task, TerminationReason, Trajectory
from gemma_swe.datasets.trajectories import TrajectoryStore
from gemma_swe.evaluation.evaluator import evaluate_patch
from gemma_swe.experiments.artifacts import ExperimentLayout
from gemma_swe.experiments.schema import MetricsRecord, MetricValue
from gemma_swe.models.interface import Generation, Message, ModelProvider, ProviderInfo
from gemma_swe.training import common
from gemma_swe.training.reward import Outcome, RewardInputs, compute_reward, group_advantages
from gemma_swe.training.rl_env import SWEEnv

# ============================================================================ episodes


@dataclass
class Episode:
    task_id: str
    messages: list[dict[str, str]]
    reward: float
    record: RewardRecord
    trajectory: Trajectory


def rollout(
    env: SWEEnv,
    provider: ModelProvider,
    task: Task,
    *,
    sample: int,
    temperature: float,
    max_new_tokens: int,
    seed: int,
) -> Episode:
    obs = env.reset(task, sample_index=sample)
    messages = [{"role": "system", "content": env.system_prompt}, {"role": "user", "content": obs}]
    provider.begin_task(task.task_id, mode="unconstrained", sample=sample)
    try:
        while True:
            gen = provider.generate(
                [Message.model_validate(m) for m in messages],
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=1.0,
                seed=seed + len(messages),
            )
            messages.append({"role": "assistant", "content": gen.text})
            result = env.step(gen.text, tokens_in=gen.tokens_in, tokens_out=gen.tokens_out)
            if result.done:
                record: RewardRecord = result.info["reward_record"]
                traj: Trajectory = result.info["trajectory"]
                return Episode(task.task_id, messages, record.total_reward, record, traj)
            messages.append({"role": "user", "content": result.observation})
    finally:
        env.close()


def collect_groups(
    env: SWEEnv, provider: ModelProvider, tasks: Sequence[Task], config: Config, *, iteration: int
) -> list[list[Episode]]:
    rl = config.training.rl
    groups = []
    for task in tasks:
        groups.append(
            [
                rollout(
                    env,
                    provider,
                    task,
                    sample=g,
                    temperature=rl.rollout_temperature,
                    max_new_tokens=config.model.max_new_tokens,
                    seed=config.experiment.seed * 10_000 + iteration * 100 + g,
                )
                for g in range(rl.group_size)
            ]
        )
    return groups


def episode_advantages(groups: list[list[Episode]]) -> list[tuple[Episode, float]]:
    out = []
    for group in groups:
        adv = group_advantages([e.reward for e in group])
        out += [(e, a) for e, a in zip(group, adv, strict=True) if a != 0.0]
    return out


# ============================================================================ tokenization


def assistant_token_spans(
    tokenizer: Any, messages: list[dict[str, str]]
) -> tuple[list[int], list[int]]:
    """Token ids of the whole conversation and a 0/1 mask selecting assistant-generated tokens.

    Spans are found by tokenizing successive prefixes with the chat template: for assistant
    turn k the span runs from len(prefix up to k-1 + generation prompt) to len(prefix up to k).
    """

    def ids(msgs: list[dict[str, str]], gen_prompt: bool) -> list[int]:
        out: list[int] = tokenizer.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=gen_prompt
        )
        return out

    full = ids(messages, False)
    mask = [0] * len(full)
    for k, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        start = len(ids(messages[:k], True))
        end = len(ids(messages[: k + 1], False))
        for i in range(start, min(end, len(full))):
            mask[i] = 1
    return full, mask


# ============================================================================ policy wrapper


class PolicyProvider(ModelProvider):
    """Samples from the model being trained (adapter enabled)."""

    def __init__(self, model: Any, tokenizer: Any, name: str) -> None:
        self.model, self.tokenizer, self._name = model, tokenizer, name

    @property
    def info(self) -> ProviderInfo:
        return ProviderInfo(provider="policy", name=self._name)

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def generate(
        self,
        messages: list[Message],
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
    ) -> Generation:
        import torch

        enc = self.tokenizer.apply_chat_template(
            [m.model_dump() for m in messages],
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(self.model.device)
        torch.manual_seed(seed)
        self.model.eval()
        with torch.no_grad():
            out = self.model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=temperature if temperature > 0 else None,
                top_p=top_p,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        n_in = int(enc["input_ids"].shape[-1])
        new = out[0, n_in:]
        return Generation(
            text=self.tokenizer.decode(new, skip_special_tokens=True),
            tokens_in=n_in,
            tokens_out=len(new),
        )


# ============================================================================ loss


def policy_loss(
    model: Any,
    tokenizer: Any,
    batch: list[tuple[Episode, float]],
    *,
    clip_eps: float,
    kl_coef: float,
    max_length: int,
    old_logps: list[Any] | None = None,
) -> tuple[Any, dict[str, float], list[Any]]:
    """Clipped surrogate + β·KL(k3) over assistant tokens, token-level mean (DAPO-style).

    Returns (loss, stats, detached per-episode log-probs). Pass the log-probs from the first
    pass as ``old_logps`` for later passes over the same batch so the ratio and clipping are
    measured against the pre-update policy."""
    import torch
    import torch.nn.functional as F  # noqa: N812

    device = next(model.parameters()).device
    total_loss = torch.zeros((), device=device)
    n_tokens = 0
    kl_sum = 0.0
    current: list[Any] = []
    for i, (ep, adv) in enumerate(batch):
        ids, mask = assistant_token_spans(tokenizer, ep.messages)
        ids, mask = ids[-max_length:], mask[-max_length:]
        if sum(mask) == 0:
            current.append(None)
            continue
        x = torch.tensor([ids], device=device)
        m = torch.tensor(mask[1:], device=device, dtype=torch.float32)
        logits = model(input_ids=x).logits[0, :-1]
        logp = torch.gather(F.log_softmax(logits.float(), -1), 1, x[0, 1:, None]).squeeze(-1)
        with torch.no_grad(), model.disable_adapter():
            ref_logits = model(input_ids=x).logits[0, :-1]
            ref = torch.gather(F.log_softmax(ref_logits.float(), -1), 1, x[0, 1:, None]).squeeze(-1)
        current.append(logp.detach())
        old = old_logps[i] if old_logps is not None and old_logps[i] is not None else logp.detach()
        ratio = torch.exp(logp - old)
        a = torch.tensor(adv, device=device)
        surrogate = -torch.minimum(ratio * a, torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * a)
        kl = torch.exp(ref - logp) - (ref - logp) - 1
        per_token = surrogate + kl_coef * kl
        total_loss = total_loss + (per_token * m).sum()
        n_tokens += int(m.sum().item())
        kl_sum += float((kl * m).sum().item())
    if n_tokens == 0:
        return total_loss, {"tokens": 0.0, "kl": 0.0}, current
    return total_loss / n_tokens, {"tokens": float(n_tokens), "kl": kl_sum / n_tokens}, current


# ======================================================================= single-step (TRL GRPO)


class ExecutionReward:
    """TRL reward function: score each sampled patch by executing hidden tests."""

    __name__ = "execution_reward"

    def __init__(
        self,
        config: Config,
        tasks: dict[str, Task],
        source_base: Path | None,
        log_path: Path | None = None,
    ) -> None:
        self.config, self.tasks, self.source_base, self.log_path = (
            config,
            tasks,
            source_base,
            log_path,
        )
        self._cache: dict[tuple[str, str], float] = {}

    def score(self, task: Task, completion_text: str) -> RewardRecord:
        patch = extract_patch(completion_text) or ""
        ev = evaluate_patch(
            task,
            patch,
            self.config,
            workspaces_dir=Path(self.config.sandbox.workspace_root) / "grpo-eval",
            source_base=self.source_base,
        )
        traj = Trajectory(
            trajectory_id=f"{task.task_id}__grpo__{hashlib.sha256(patch.encode()).hexdigest()[:10]}",
            task=task.public(),
            config_fingerprint=self.config.fingerprint(),
            model_name=self.config.model.name,
            agent_mode="prompt_only",
            seed=self.config.experiment.seed,
            steps=(),
            final_patch=patch,
            termination_reason=TerminationReason.SUCCESS if patch else TerminationReason.GAVE_UP,
            usage=BudgetUsage(steps=1),
            created_at=datetime.now(UTC),
        )
        return compute_reward(
            RewardInputs(task, traj, Outcome.from_evaluation(ev), self.config.agent.max_tool_calls),
            self.config.reward,
        )

    def __call__(
        self, prompts: list[Any], completions: list[Any], task_id: list[str], **_: Any
    ) -> list[float]:
        out = []
        for comp, tid in zip(completions, task_id, strict=True):
            text = comp[-1]["content"] if isinstance(comp, list) else str(comp)
            key = (tid, hashlib.sha256(text.encode()).hexdigest())
            if key not in self._cache:
                rec = self.score(self.tasks[tid], text)
                self._cache[key] = rec.total_reward
                if self.log_path:
                    with self.log_path.open("a") as f:
                        f.write(rec.model_dump_json() + "\n")
            out.append(self._cache[key])
        return out


def single_step_records(
    tasks: Sequence[Task], config: Config, source_base: Path | None
) -> list[dict[str, Any]]:
    from gemma_swe.agent.single_shot import single_shot_messages
    from gemma_swe.environment.repository import Workspace

    records = []
    for t in tasks:
        ws = Workspace.prepare(
            t, Path(config.sandbox.workspace_root) / "grpo-prompts", source_base=source_base
        )
        try:
            msgs, _, _ = single_shot_messages(ws, t.public(), config)
        finally:
            ws.destroy()
        records.append({"prompt": [m.model_dump() for m in msgs], "task_id": t.task_id})
    return records


# ============================================================================ entry point


def training_tasks(config: Config) -> tuple[list[Task], Path | None]:
    from gemma_swe.evaluation.benchmark import load_benchmark

    bench = load_benchmark(config)
    tasks = bench.tasks(config, "train")
    if not tasks:
        raise ValueError("no training-split tasks for RL (evaluation splits are never used)")
    return tasks, bench.source_base


def run_rl(
    config: Config,
    *,
    output_dir: Path | None = None,
    command: list[str] | None = None,
    provider_factory: Callable[[Any, Any], ModelProvider] | None = None,
) -> common.TrainingOutput:
    rl = config.training.rl
    if rl.algorithm != "grpo":
        raise ValueError(f"RL algorithm {rl.algorithm!r} not implemented; supported: grpo")

    def body(layout: ExperimentLayout) -> common.TrainingOutput:
        tasks, source_base = training_tasks(config)
        if rl.mode == "single_step":
            return _single_step(config, layout, tasks, source_base)
        return _multi_turn(config, layout, tasks, source_base, provider_factory)

    return common.run_training(config, TrainingStage.RL, output_dir, body, command)


def _single_step(
    config: Config, layout: ExperimentLayout, tasks: list[Task], source_base: Path | None
) -> common.TrainingOutput:
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    rl = config.training.rl
    tok = common.load_tokenizer(config)
    model = common.load_policy_with_adapter(config, merge=True)
    reward = ExecutionReward(
        config,
        {t.task_id: t for t in tasks},
        source_base,
        layout.subdir("reports") / "rewards.jsonl",
    )
    args = common.common_args(config, layout.subdir("checkpoints"))
    args.update(
        num_generations=rl.group_size,
        beta=rl.kl_coef,
        epsilon=rl.clip_eps,
        loss_type=rl.loss_type,
        num_iterations=rl.num_iterations,
        max_completion_length=rl.max_completion_length,
        temperature=rl.rollout_temperature,
        use_vllm=rl.use_vllm,
    )
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[reward],
        args=GRPOConfig(**args),
        train_dataset=Dataset.from_list(single_step_records(tasks, config, source_base)),
        processing_class=tok,
        peft_config=common.lora_config(config),
    )
    trainer.train(
        resume_from_checkpoint=common.resolve_resume(config, layout.subdir("checkpoints"))
    )
    adapter = common.export_adapter(trainer.model, tok, layout, config)
    history = trainer.state.log_history
    (layout.subdir("reports") / "log_history.json").write_text(
        json.dumps(history, indent=1, default=str)
    )
    metrics = common.log_history_metrics(history, len(tasks), "reports/log_history.json")
    return common.TrainingOutput(
        layout, adapter, MetricsRecord(experiment_id=layout.root.name, metrics=metrics)
    )


def _multi_turn(
    config: Config,
    layout: ExperimentLayout,
    tasks: list[Task],
    source_base: Path | None,
    provider_factory: Callable[[Any, Any], ModelProvider] | None,
) -> common.TrainingOutput:
    import torch
    from peft import get_peft_model

    rl, o = config.training.rl, config.training.optim
    tok = common.load_tokenizer(config)
    model = get_peft_model(
        common.load_policy_with_adapter(config, merge=True), common.lora_config(config)
    )
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=o.learning_rate,
        weight_decay=o.weight_decay,
    )
    provider = (provider_factory or (lambda m, t: PolicyProvider(m, t, config.model.name)))(
        model, tok
    )
    env = SWEEnv(config, source_base=source_base)
    store = TrajectoryStore(layout.trajectories)
    batch_tasks = max(1, o.per_device_batch_size)
    iterations = o.max_steps or max(1, int(o.epochs * len(tasks) / batch_tasks))
    history: list[dict[str, Any]] = []
    for it in range(iterations):
        chunk = [tasks[(it * batch_tasks + j) % len(tasks)] for j in range(batch_tasks)]
        groups = collect_groups(env, provider, chunk, config, iteration=it)
        for g in groups:
            for ep in g:
                store.append(ep.trajectory)
        batch = episode_advantages(groups)
        rewards = [e.reward for g in groups for e in g]
        row: dict[str, Any] = {
            "iteration": it,
            "reward": sum(rewards) / len(rewards),
            "resolved": sum(e.record.correctness_reward for g in groups for e in g) / len(rewards),
            "informative_episodes": len(batch),
        }
        if batch:
            model.train()
            old: list[Any] | None = None
            for _ in range(rl.num_iterations):
                loss, stats, logps = policy_loss(
                    model,
                    tok,
                    batch,
                    clip_eps=rl.clip_eps,
                    kl_coef=rl.kl_coef,
                    max_length=o.max_seq_length,
                    old_logps=old,
                )
                old = old or logps  # freeze the pre-update policy's log-probs
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            row.update(loss=float(loss.item()), **stats)
        history.append(row)
        if (it + 1) % o.save_steps == 0:
            model.save_pretrained(str(layout.subdir("checkpoints") / f"checkpoint-{it + 1}"))
    adapter = common.export_adapter(model, tok, layout, config)
    (layout.subdir("reports") / "log_history.json").write_text(json.dumps(history, indent=1))
    n = len(tasks) * rl.group_size
    metrics = {
        "reward": MetricValue.observed(history[-1]["reward"], n, "reports/log_history.json"),
        "train_resolved": MetricValue.observed(
            history[-1]["resolved"], n, "reports/log_history.json"
        ),
    }
    return common.TrainingOutput(
        layout, adapter, MetricsRecord(experiment_id=layout.root.name, metrics=metrics)
    )
