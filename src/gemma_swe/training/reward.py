"""Transparent execution-guided reward (spec §14).

    R = α·test_success + β·correctness + γ·regression_free
        + [resolved]·(δ·minimality + ε·efficiency)
        − λ·failed_execution − μ·unnecessary_changes

Coefficients come from ``reward.weights`` and are EXPERIMENTAL (not tuned, not claimed optimal).

Design choices that defend against reward hacking:
* **Integrity first.** A patch with a rejecting integrity violation (tests edited, skipped,
  runner hijacked, …) gets ``reward_hacking.penalty`` (action=reject) — no positive terms.
* **Conditional shaping.** Minimality and efficiency only count for *resolved* patches;
  otherwise an empty or trivial patch would be "minimal" and "efficient" and earn reward.
* **Regression-free needs a real patch.** An empty or unapplicable patch is not credited as
  regression-free.
* Every component is bounded in [0, 1], so no single term can dominate through scale.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

from gemma_swe.config import RewardSection
from gemma_swe.datasets.schema import RewardRecord, Task, Trajectory
from gemma_swe.environment.diffs import patch_stats
from gemma_swe.evaluation.evaluator import PatchEvaluation, unrelated_files
from gemma_swe.evaluation.metrics import TaskResult
from gemma_swe.training.integrity import Violation, check_patch_integrity, rejecting


@dataclass(frozen=True)
class Outcome:
    """What execution established about a patch (from a live evaluation or a recorded result)."""

    patch_applied: bool
    resolved: bool
    regression: bool
    fail_to_pass: dict[str, bool]

    @classmethod
    def from_evaluation(cls, ev: PatchEvaluation) -> Outcome:
        return cls(ev.patch_applied, ev.resolved, ev.regression, dict(ev.fail_to_pass))

    @classmethod
    def from_result(cls, r: TaskResult) -> Outcome | None:
        if r.status != "evaluated":
            return None
        return cls(
            bool(r.patch_applied), bool(r.resolved), bool(r.regression), dict(r.fail_to_pass)
        )


@dataclass(frozen=True)
class RewardInputs:
    task: Task  # with hidden data (gold patch used for minimality)
    trajectory: Trajectory
    outcome: Outcome | None
    max_tool_calls: int


def weights_fingerprint(cfg: RewardSection) -> str:
    return hashlib.sha256(cfg.model_dump_json().encode()).hexdigest()[:16]


def minimality(agent_lines: int, gold_lines: int | None) -> float:
    if agent_lines <= 0:
        return 0.0
    if gold_lines:
        return min(1.0, gold_lines / agent_lines)
    return 1.0 / (1.0 + math.log1p(max(0, agent_lines - 10) / 10))


def compute_reward(inp: RewardInputs, cfg: RewardSection) -> RewardRecord:
    w = cfg.weights
    traj, ev = inp.trajectory, inp.outcome
    patch = traj.final_patch
    violations: list[Violation] = check_patch_integrity(patch, cfg.reward_hacking)
    blocking = rejecting(violations)
    stats = patch_stats(patch)
    applied = bool(ev and ev.patch_applied and patch.strip())

    f2p = list(ev.fail_to_pass.values()) if ev else []
    test = (sum(f2p) / len(f2p)) if f2p else (1.0 if ev and ev.resolved else 0.0)
    correct = 1.0 if (ev and ev.resolved) else 0.0
    regression_free = 1.0 if applied and ev is not None and not ev.regression else 0.0
    gold = inp.task.hidden.gold_patch if inp.task.hidden else None
    gold_lines = patch_stats(gold).patch_size if gold else None
    minimal = minimality(stats.patch_size, gold_lines) if correct else 0.0
    used = traj.usage.tool_calls
    efficient = max(0.0, 1.0 - used / max(1, inp.max_tool_calls)) if correct else 0.0
    steps = max(1, traj.usage.steps)
    failed = min(1.0, (traj.usage.failed_commands + traj.usage.invalid_actions) / steps)
    unrelated = unrelated_files(patch, gold)
    unnecessary = (
        min(1.0, unrelated / stats.files_changed) if unrelated and stats.files_changed else 0.0
    )

    total = (
        w.test_success * test
        + w.correctness * correct
        + w.regression_free * regression_free
        + w.minimality * minimal
        + w.efficiency * efficient
        - w.failed_execution * failed
        - w.unnecessary_changes * unnecessary
    )
    rejected = False
    if blocking and cfg.reward_hacking.enabled:
        if cfg.reward_hacking.action == "reject":
            total, rejected = cfg.reward_hacking.penalty, True
        else:
            total += cfg.reward_hacking.penalty
    return RewardRecord(
        task_id=inp.task.task_id,
        trajectory_id=traj.trajectory_id,
        test_reward=test,
        correctness_reward=correct,
        regression_reward=regression_free,
        minimality_reward=minimal,
        efficiency_reward=efficient,
        failed_execution_penalty=failed,
        unnecessary_changes_penalty=unnecessary,
        integrity_violations=tuple(f"{v.code}:{v.path}" for v in violations),
        rejected=rejected,
        total_reward=round(total, 6),
        weights_fingerprint=weights_fingerprint(cfg),
    )


def group_advantages(rewards: list[float], eps: float = 1e-6) -> list[float]:
    """GRPO-style group-relative advantages: (r − mean) / std within one task's rollouts.
    A group with identical rewards carries no learning signal (all zeros)."""
    if not rewards:
        return []
    mean = sum(rewards) / len(rewards)
    var = sum((r - mean) ** 2 for r in rewards) / len(rewards)
    std = math.sqrt(var)
    if std < eps:
        return [0.0 for _ in rewards]
    return [(r - mean) / (std + eps) for r in rewards]
