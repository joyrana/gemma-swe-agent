"""Versioned, validated data schemas (spec §10, §11).

Every record carries ``schema_version``. Records are frozen and reject unknown fields, so a
malformed or silently-extended record fails loudly at load time instead of corrupting a
training set.

Evaluation-only information (hidden tests, gold patches) lives in ``HiddenEval`` and is
stripped by ``Task.public()`` before anything is shown to an agent or written to a training
artifact. This is the primary leakage guard; see ``gemma_swe.datasets.leakage`` for the
secondary checks.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from gemma_swe.environment.execution import ExecResult, TestRunResult

SCHEMA_VERSION: Literal[1] = 1
TASK_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,199}$"


class _Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# ----------------------------------------------------------------------------- task


class Split(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


class HiddenEval(_Record):
    """Never visible to the agent. Used only by the evaluator."""

    test_patch: str | None = None  # applied after the agent finishes (SWE-bench style)
    gold_patch: str | None = None  # reference solution; for flakiness checks only


class Task(_Record):
    schema_version: Literal[1] = SCHEMA_VERSION
    task_id: str = Field(pattern=TASK_ID_PATTERN)
    repository: str = Field(min_length=1, description="owner/name or a fixture label")
    repo_source: str | None = Field(
        default=None, description="git URL, local git repo, or fixture directory to clone from"
    )
    base_commit: str = Field(min_length=1, description="sha, or HEAD for fixture snapshots")
    issue: str = Field(min_length=1)
    language: str = "python"
    framework: str | None = None
    difficulty: Literal["easy", "medium", "hard", "unknown"] = "unknown"
    test_framework: Literal["pytest", "unittest", "django", "sympy"] = "pytest"
    test_command: tuple[str, ...] = ("python", "-m", "pytest", "-rA", "-q")
    # How to run a Python script in the task environment (reproduction scripts).
    python_command: tuple[str, ...] = ("python3",)
    build_command: tuple[str, ...] | None = None
    lint_command: tuple[str, ...] | None = None
    static_analysis_command: tuple[str, ...] | None = None
    setup_commands: tuple[tuple[str, ...], ...] = ()
    fail_to_pass: tuple[str, ...] = ()
    pass_to_pass: tuple[str, ...] = ()
    source: Literal["fixture", "internal", "swebench", "synthetic"] = "fixture"
    split: Split | None = None
    hidden: HiddenEval | None = None
    metadata: dict[str, str] = Field(default_factory=dict)

    def public(self) -> Task:
        """The view an agent may see: no hidden evaluation data, no target test ids."""
        return self.model_copy(update={"hidden": None, "fail_to_pass": (), "pass_to_pass": ()})

    @property
    def is_public(self) -> bool:
        return self.hidden is None and not self.fail_to_pass and not self.pass_to_pass


# ----------------------------------------------------------------------------- trajectory


class TerminationReason(StrEnum):
    SUCCESS = "SUCCESS"  # agent submitted a non-empty patch (agent-declared, NOT resolution)
    GAVE_UP = "GAVE_UP"  # agent finished without a patch
    MAX_STEPS = "MAX_STEPS"
    MAX_REPAIRS = "MAX_REPAIRS"
    TIMEOUT = "TIMEOUT"
    BUDGET_EXCEEDED = "BUDGET_EXCEEDED"
    UNRECOVERABLE_ERROR = "UNRECOVERABLE_ERROR"


class Stage(StrEnum):
    UNDERSTAND = "understand"
    EXPLORE = "explore"
    PLAN = "plan"
    CODE = "code"
    EXECUTE = "execute"
    DEBUG = "debug"
    REVIEW = "review"
    LOOP = "loop"  # unconstrained ReAct loop
    SINGLE_SHOT = "single_shot"  # prompt_only


class Step(_Record):
    index: int = Field(ge=0)
    stage: Stage
    action: str  # tool name, or a control action ("finish", "submit_plan", ...)
    input: dict[str, Any] = Field(default_factory=dict)
    observation: dict[str, Any] = Field(default_factory=dict)
    ok: bool = True
    error: str | None = None
    model_output: str | None = None  # raw text the model produced for this step
    tokens_in: int = Field(default=0, ge=0)
    tokens_out: int = Field(default=0, ge=0)
    started_at: datetime
    duration_s: float = Field(default=0.0, ge=0)


class BudgetUsage(_Record):
    steps: int = 0
    tool_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    wall_clock_s: float = 0.0
    repair_iterations: int = 0
    failed_commands: int = 0
    invalid_actions: int = 0

    @property
    def tokens(self) -> int:
        return self.tokens_in + self.tokens_out


class ExecutionSummary(_Record):
    tests: tuple[TestRunResult, ...] = ()
    build: ExecResult | None = None
    lint: ExecResult | None = None


class ReviewFlag(_Record):
    category: Literal[
        "public_api",
        "dependency",
        "security_sensitive",
        "ci_or_config",
        "test_modification",
        "large_change",
        "deleted_code",
        "plan_deviation",
    ]
    path: str
    detail: str


class Trajectory(_Record):
    schema_version: Literal[1] = SCHEMA_VERSION
    trajectory_id: str
    task: Task
    resolved_base_commit: str | None = None
    config_fingerprint: str
    model_name: str
    agent_mode: str
    seed: int
    steps: tuple[Step, ...]
    final_patch: str = ""
    execution: ExecutionSummary = ExecutionSummary()
    review_flags: tuple[ReviewFlag, ...] = ()
    termination_reason: TerminationReason
    usage: BudgetUsage
    # Filled in by the evaluator / reward engine — None means "not evaluated", never "failed".
    resolved: bool | None = None
    reward: float | None = None
    created_at: datetime

    @model_validator(mode="after")
    def _task_is_public(self) -> Self:
        if not self.task.is_public:
            raise ValueError("trajectories must store the public task view (hidden data leaked)")
        indices = [s.index for s in self.steps]
        if indices != list(range(len(indices))):
            raise ValueError("trajectory step indices must be 0..n-1 in order")
        return self

    @property
    def tool_calls(self) -> list[Step]:
        return [s for s in self.steps if s.action not in CONTROL_ACTIONS]


CONTROL_ACTIONS = frozenset(
    {"finish", "submit_plan", "done_editing", "give_up", "think", "invalid", "submit_patch"}
)


# ----------------------------------------------------------------------------- training records


class PreferencePair(_Record):
    schema_version: Literal[1] = SCHEMA_VERSION
    task_id: str = Field(pattern=TASK_ID_PATTERN)
    prompt: list[dict[str, str]] = Field(min_length=1)  # chat messages
    chosen: list[dict[str, str]] = Field(min_length=1)
    rejected: list[dict[str, str]] = Field(min_length=1)
    reason: str = Field(min_length=1)
    chosen_trajectory_id: str
    rejected_trajectory_id: str
    reward_margin: float = Field(ge=0)

    @model_validator(mode="after")
    def _distinct(self) -> Self:
        if self.chosen == self.rejected:
            raise ValueError("chosen and rejected completions are identical")
        if self.chosen_trajectory_id == self.rejected_trajectory_id:
            raise ValueError("a preference pair must compare two different trajectories")
        return self


class RewardRecord(_Record):
    schema_version: Literal[1] = SCHEMA_VERSION
    task_id: str = Field(pattern=TASK_ID_PATTERN)
    trajectory_id: str
    test_reward: float
    correctness_reward: float
    regression_reward: float
    minimality_reward: float
    efficiency_reward: float
    failed_execution_penalty: float
    unnecessary_changes_penalty: float
    integrity_violations: tuple[str, ...] = ()
    rejected: bool = False
    total_reward: float
    weights_fingerprint: str


class CurriculumStage(StrEnum):
    """SFT curriculum (spec §12)."""

    A = "A"  # repository understanding: issue + structure → relevant files
    B = "B"  # issue diagnosis: issue + code → root cause / plan
    C = "C"  # patch generation: issue + code → unified diff
    D = "D"  # tool use: conversation so far → next action
    E = "E"  # full successful trajectory (multi-turn)


class SFTExample(_Record):
    schema_version: Literal[1] = SCHEMA_VERSION
    example_id: str
    stage: CurriculumStage
    task_id: str = Field(pattern=TASK_ID_PATTERN)
    repository: str
    trajectory_id: str
    messages: list[dict[str, str]] = Field(min_length=2)
    weight: float = Field(default=1.0, gt=0)

    @model_validator(mode="after")
    def _ends_with_assistant(self) -> Self:
        roles = [m.get("role") for m in self.messages]
        if roles[-1] != "assistant":
            raise ValueError("an SFT example must end with an assistant turn")
        if any(r not in ("system", "user", "assistant") for r in roles):
            raise ValueError(f"invalid roles {roles}")
        if any(not isinstance(m.get("content"), str) for m in self.messages):
            raise ValueError("message content must be a string")
        return self
