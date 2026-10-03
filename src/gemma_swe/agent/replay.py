"""Deterministic trajectory replay (spec §10: "trajectories can be replayed").

Replays every recorded tool call against a fresh workspace at the same base commit and
checks that (a) deterministic tools return the same observation and (b) the final diff is
byte-identical. Non-deterministic tools (tests, builds) are re-executed but only their
pass/fail status is compared.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from gemma_swe.datasets.schema import CONTROL_ACTIONS, Trajectory
from gemma_swe.tools.base import ToolContext, ToolRegistry


@dataclass
class ReplayReport:
    steps_replayed: int = 0
    mismatches: list[str] = field(default_factory=list)
    final_patch_matches: bool = False

    @property
    def ok(self) -> bool:
        return not self.mismatches and self.final_patch_matches


def replay(trajectory: Trajectory, ctx: ToolContext, registry: ToolRegistry) -> ReplayReport:
    report = ReplayReport()
    if (
        trajectory.resolved_base_commit
        and ctx.workspace.base_commit != trajectory.resolved_base_commit
    ):
        report.mismatches.append(
            f"base commit differs: {ctx.workspace.base_commit} != {trajectory.resolved_base_commit}"
        )
        return report
    for step in trajectory.steps:
        if step.action in CONTROL_ACTIONS or step.action not in registry:
            continue
        args = {} if step.input.get("initiated_by") == "system" else step.input
        tool = registry.get(step.action)
        inv = registry.invoke(step.action, args, ctx)
        report.steps_replayed += 1
        if inv.ok != step.ok:
            report.mismatches.append(f"step {step.index} {step.action}: ok {inv.ok} != {step.ok}")
        elif tool.deterministic and inv.observation() != step.observation:
            report.mismatches.append(f"step {step.index} {step.action}: observation differs")
    report.final_patch_matches = ctx.workspace.diff() == trajectory.final_patch
    if not report.final_patch_matches:
        report.mismatches.append("final patch differs")
    return report
