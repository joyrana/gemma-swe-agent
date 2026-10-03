"""RL environment over a real repository (spec §16).

    env = SWEEnv(config, source_base=...)
    obs = env.reset(task)                         # observation: str
    result = env.step(model_output)               # (observation, reward, done, info)

Actions are the agent's ``<action>{"tool": ..., "args": ...}</action>`` turns. Engineering
operations map onto tools (``search``→``search_code``, ``read``→``read_file``,
``inspect``→``find_symbol``, ``edit``→``edit_file``, ``run_test``, ``run_build``,
``run_lint``→``run_linter``, ``git_diff``, ``finish``); the full tool names are accepted too.

Reward is sparse and terminal: on ``finish`` (or when the step budget runs out) the patch is
scored in a *separate* sandbox with the hidden tests and the execution-guided reward
(``training/reward.py``). Optional per-step shaping penalises malformed actions only.
The environment records a complete ``Trajectory`` for every episode.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from gemma_swe.agent import prompts
from gemma_swe.agent.actions import ActionParseError, parse_action
from gemma_swe.agent.orchestrator import trajectory_id
from gemma_swe.config import Config
from gemma_swe.datasets.schema import (
    BudgetUsage,
    RewardRecord,
    Stage,
    Step,
    Task,
    TerminationReason,
    Trajectory,
)
from gemma_swe.environment.repository import Workspace
from gemma_swe.environment.sandbox import Sandbox, create_sandbox
from gemma_swe.evaluation.evaluator import evaluate_patch
from gemma_swe.tools.base import ErrorType, ToolContext
from gemma_swe.tools.sandbox import registry_for
from gemma_swe.training.reward import Outcome, RewardInputs, compute_reward

ACTION_ALIASES = {
    "search": "search_code",
    "read": "read_file",
    "inspect": "find_symbol",
    "edit": "edit_file",
    "run_lint": "run_linter",
}
TERMINAL = {"finish", "give_up"}


@dataclass
class StepResult:
    observation: str
    reward: float
    done: bool
    info: dict[str, Any] = field(default_factory=dict)


class SWEEnv:
    def __init__(
        self,
        config: Config,
        *,
        source_base: Path | None = None,
        invalid_action_penalty: float = 0.0,
    ) -> None:
        self.config = config
        self.source_base = source_base
        self.invalid_action_penalty = invalid_action_penalty
        self.registry = registry_for(config.agent.components, mode="unconstrained")
        self.system_prompt = prompts.system_prompt(
            self.registry.specs(), ["finish", "give_up"], config.agent.scratch_dir
        )
        self._task: Task | None = None
        self._ws: Workspace | None = None
        self._ctx: ToolContext | None = None
        self._sandboxes: list[Sandbox] = []
        self._steps: list[Step] = []
        self._usage: dict[str, int] = {}
        self._sample = 0
        self.done = True
        self.last_reward: RewardRecord | None = None

    # ------------------------------------------------------------------ gym-style API

    def reset(self, task: Task, sample_index: int = 0) -> str:
        self.close()
        self._task, self._sample = task, sample_index
        sb = self.config.sandbox
        ws = Workspace.prepare(
            task,
            Path(sb.workspace_root) / "rl",
            denied_globs=sb.denied_paths,
            scratch_dir=self.config.agent.scratch_dir,
            source_base=self.source_base,
        )

        def factory() -> Sandbox:
            s = create_sandbox(ws.root, sb, instance_id=task.task_id, diff_provider=ws.diff)
            self._sandboxes.append(s)
            return s

        self._ws = ws
        self._ctx = ToolContext(
            workspace=ws, task=task.public(), config=self.config, sandbox_factory=factory
        )
        self._steps = []
        self._usage = {"tool_calls": 0, "failed": 0, "invalid": 0, "tokens_in": 0, "tokens_out": 0}
        self.done = False
        self.last_reward = None
        return prompts.task_prompt(task.public())

    def step(self, action_text: str, *, tokens_in: int = 0, tokens_out: int = 0) -> StepResult:
        if self.done or self._ctx is None:
            raise RuntimeError("call reset() before step()")
        self._usage["tokens_in"] += tokens_in
        self._usage["tokens_out"] += tokens_out
        started = datetime.now(UTC)
        try:
            act = parse_action(action_text)
        except ActionParseError as e:
            self._usage["invalid"] += 1
            self._record(
                "invalid", {}, {"error": str(e)}, action_text, started, ok=False, error=str(e)
            )
            return self._maybe_truncate(
                StepResult(
                    prompts.observation_message("system", f'{{"error": "{e}"}}'),
                    -self.invalid_action_penalty,
                    False,
                    {"invalid": True},
                )
            )
        name = ACTION_ALIASES.get(act.tool, act.tool)
        if name in TERMINAL:
            self._record(name, act.args, {}, action_text, started)
            return self._finish(
                TerminationReason.SUCCESS if name == "finish" else TerminationReason.GAVE_UP
            )
        inv = self.registry.invoke(name, act.args, self._ctx)
        self._usage["tool_calls"] += 1
        if not inv.ok:
            key = (
                "invalid"
                if inv.error_type in (ErrorType.UNKNOWN_TOOL, ErrorType.INVALID_INPUT)
                else "failed"
            )
            self._usage[key] += 1
        self._record(
            name, inv.args, inv.observation(), action_text, started, ok=inv.ok, error=inv.error
        )
        obs = prompts.observation_message(name, inv.render(self.config.agent.max_observation_chars))
        penalty = -self.invalid_action_penalty if inv.error_type is ErrorType.INVALID_INPUT else 0.0
        return self._maybe_truncate(StepResult(obs, penalty, False, {"tool": name, "ok": inv.ok}))

    def close(self) -> None:
        for s in self._sandboxes:
            s.close()
        self._sandboxes = []
        if self._ws is not None and not self.config.sandbox.keep_workspaces:
            self._ws.destroy()
        self._ws = None

    # ------------------------------------------------------------------ internals

    def _maybe_truncate(self, result: StepResult) -> StepResult:
        if len(self._steps) >= self.config.training.rl.max_episode_steps:
            final = self._finish(TerminationReason.MAX_STEPS)
            final.observation = result.observation
            return final
        return result

    def _record(
        self,
        action: str,
        inp: dict[str, Any],
        obs: dict[str, Any],
        text: str,
        started: datetime,
        *,
        ok: bool = True,
        error: str | None = None,
    ) -> None:
        self._steps.append(
            Step(
                index=len(self._steps),
                stage=Stage.LOOP,
                action=action,
                input=inp,
                observation=obs,
                ok=ok,
                error=error,
                model_output=text,
                started_at=started,
            )
        )

    def trajectory(self, reason: TerminationReason, patch: str) -> Trajectory:
        assert self._task is not None and self._ws is not None
        u = self._usage
        fp = self.config.fingerprint()
        return Trajectory(
            trajectory_id=trajectory_id(
                self._task.task_id, fp, self.config.experiment.seed, self._sample
            ),
            task=self._task.public(),
            resolved_base_commit=self._ws.base_commit,
            config_fingerprint=fp,
            model_name=self.config.model.name,
            agent_mode="rl_env",
            seed=self.config.experiment.seed,
            steps=tuple(self._steps),
            final_patch=patch,
            termination_reason=reason,
            usage=BudgetUsage(
                steps=len(self._steps),
                tool_calls=u["tool_calls"],
                tokens_in=u["tokens_in"],
                tokens_out=u["tokens_out"],
                failed_commands=u["failed"],
                invalid_actions=u["invalid"],
            ),
            created_at=datetime.now(UTC),
        )

    def _finish(self, reason: TerminationReason) -> StepResult:
        assert self._task is not None and self._ws is not None
        patch = self._ws.diff()
        if reason is TerminationReason.SUCCESS and not patch.strip():
            reason = TerminationReason.GAVE_UP
        traj = self.trajectory(reason, patch)
        ev = evaluate_patch(
            self._task,
            patch,
            self.config,
            workspaces_dir=Path(self.config.sandbox.workspace_root) / "rl-eval",
            source_base=self.source_base,
        )
        record = compute_reward(
            RewardInputs(
                self._task, traj, Outcome.from_evaluation(ev), self.config.agent.max_tool_calls
            ),
            self.config.reward,
        )
        traj = traj.model_copy(
            update={"resolved": ev.resolved and not record.rejected, "reward": record.total_reward}
        )
        self.done = True
        self.last_reward = record
        return StepResult(
            "episode finished",
            record.total_reward,
            True,
            {"reward_record": record, "trajectory": traj},
        )
