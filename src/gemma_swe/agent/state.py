"""Strongly typed agent state (spec §6) and budget enforcement (spec §17)."""

from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from gemma_swe.agent.planner import Plan
from gemma_swe.config import AgentSection
from gemma_swe.datasets.schema import (
    BudgetUsage,
    ReviewFlag,
    Stage,
    Step,
    Task,
    TerminationReason,
)
from gemma_swe.environment.execution import ExecResult, TestRunResult
from gemma_swe.models.interface import Message
from gemma_swe.tools.base import ToolInvocation


class AgentState(BaseModel):
    """Everything the agent knows. Mutated only by the orchestrator; every mutation that
    matters is mirrored as an event and (for actions) a trajectory ``Step``."""

    model_config = ConfigDict(validate_assignment=True, arbitrary_types_allowed=True)

    task: Task  # public view
    mode: str
    stage: Stage = Stage.UNDERSTAND
    issue: str = ""
    current_plan: Plan | None = None
    repository_context: str = ""
    selected_files: list[str] = Field(default_factory=list)
    tool_history: list[ToolInvocation] = Field(default_factory=list)
    observations: list[dict[str, Any]] = Field(default_factory=list)
    patches: list[str] = Field(default_factory=list)  # diff snapshot after each successful edit
    test_results: list[TestRunResult] = Field(default_factory=list)
    baseline_tests: TestRunResult | None = None
    build_results: list[ExecResult] = Field(default_factory=list)
    lint_results: list[ExecResult] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    repair_iterations: int = 0
    final_patch: str = ""
    review_flags: list[ReviewFlag] = Field(default_factory=list)
    reward: float | None = None
    termination_reason: TerminationReason | None = None
    steps: list[Step] = Field(default_factory=list)
    messages: list[Message] = Field(default_factory=list)
    # usage counters
    tool_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    failed_commands: int = 0
    invalid_actions: int = 0
    started_monotonic: float = Field(default_factory=time.monotonic)

    @property
    def elapsed_s(self) -> float:
        return time.monotonic() - self.started_monotonic

    def usage(self) -> BudgetUsage:
        return BudgetUsage(
            steps=len(self.steps),
            tool_calls=self.tool_calls,
            tokens_in=self.tokens_in,
            tokens_out=self.tokens_out,
            wall_clock_s=round(self.elapsed_s, 3),
            repair_iterations=self.repair_iterations,
            failed_commands=self.failed_commands,
            invalid_actions=self.invalid_actions,
        )

    @property
    def latest_tests(self) -> TestRunResult | None:
        return self.test_results[-1] if self.test_results else None


def check_budget(state: AgentState, cfg: AgentSection) -> TerminationReason | None:
    """Return the reason to stop, or None. Checked before every model call."""
    if state.elapsed_s >= cfg.wall_clock_timeout_s:
        return TerminationReason.TIMEOUT
    if len(state.steps) >= cfg.max_steps:
        return TerminationReason.MAX_STEPS
    if state.tool_calls >= cfg.max_tool_calls:
        return TerminationReason.BUDGET_EXCEEDED
    if state.tokens_in + state.tokens_out >= cfg.max_total_tokens:
        return TerminationReason.BUDGET_EXCEEDED
    if state.failed_commands >= cfg.max_failed_commands:
        return TerminationReason.BUDGET_EXCEEDED
    if state.invalid_actions >= cfg.max_invalid_actions:
        return TerminationReason.UNRECOVERABLE_ERROR
    return None
