"""Independent patch scoring with hidden tests (local benchmarks).

Procedure (mirrors the official SWE-bench harness):

1. fresh checkout of the task repository at ``base_commit``;
2. apply the agent's patch (failure ⇒ unresolved, ``patch_applied=False``);
3. restore every file touched by the hidden ``test_patch`` to its base version, then apply
   the test patch — so an agent that edits tests gains nothing;
4. run the task's test command in a fresh sandbox and parse per-test outcomes;
5. resolved ⇔ every FAIL_TO_PASS test passes and every PASS_TO_PASS test still passes.

The evaluator never shares a workspace or sandbox with the agent run it scores.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from gemma_swe.config import Config
from gemma_swe.datasets.schema import Task, TerminationReason, Trajectory
from gemma_swe.environment.diffs import patch_stats
from gemma_swe.environment.execution import TestRunResult, TestStatus
from gemma_swe.environment.repository import Workspace, WorkspaceError, paths_in_patch
from gemma_swe.environment.sandbox import SandboxError, create_sandbox
from gemma_swe.evaluation.metrics import TaskResult


@dataclass
class PatchEvaluation:
    patch_applied: bool
    test_run: TestRunResult | None = None
    fail_to_pass: dict[str, bool] = field(default_factory=dict)
    pass_to_pass: dict[str, bool] = field(default_factory=dict)
    error: str | None = None

    @property
    def resolved(self) -> bool:
        if not self.patch_applied or self.test_run is None:
            return False
        if self.fail_to_pass or self.pass_to_pass:
            return all(self.fail_to_pass.values()) and all(self.pass_to_pass.values())
        return self.test_run.all_passed

    @property
    def regression(self) -> bool:
        return not all(self.pass_to_pass.values()) if self.pass_to_pass else False

    @property
    def test_pass_rate(self) -> float | None:
        checks = [*self.fail_to_pass.values(), *self.pass_to_pass.values()]
        if checks:
            return sum(checks) / len(checks)
        if self.test_run and self.test_run.outcomes:
            return len(self.test_run.passed) / len(self.test_run.outcomes)
        return None


def _status_map(run: TestRunResult, ids: Sequence[str]) -> dict[str, bool]:
    return {t: run.outcomes.get(t) is TestStatus.PASSED for t in ids}


def evaluate_patch(
    task: Task,
    patch: str,
    config: Config,
    *,
    workspaces_dir: Path,
    source_base: Path | None = None,
) -> PatchEvaluation:
    ws = Workspace.prepare(task, workspaces_dir, source_base=source_base)
    sandbox = None
    try:
        if patch.strip():
            try:
                ws.apply_patch(patch)
            except WorkspaceError as e:
                return PatchEvaluation(patch_applied=False, error=f"agent patch: {e}")
        hidden = task.hidden
        if hidden and hidden.test_patch:
            test_files = paths_in_patch(hidden.test_patch)
            existing = [
                f
                for f in test_files
                if f in ws.git("ls-tree", "-r", "--name-only", ws.base_commit).split()
            ]
            if existing:
                ws.git("checkout", ws.base_commit, "--", *existing)
            for f in set(test_files) - set(existing):
                (ws.root / f).unlink(missing_ok=True)
            try:
                ws.apply_patch(hidden.test_patch)
            except WorkspaceError as e:
                return PatchEvaluation(patch_applied=True, error=f"test patch: {e}")
        sandbox = create_sandbox(
            ws.root, config.sandbox, instance_id=task.task_id, diff_provider=ws.diff
        )
        for cmd in task.setup_commands:
            sandbox.run(cmd)
        from gemma_swe.environment.execution import parse_test_output

        run = parse_test_output(task.test_framework, sandbox.run(task.test_command))
        return PatchEvaluation(
            patch_applied=True,
            test_run=run,
            fail_to_pass=_status_map(run, task.fail_to_pass),
            pass_to_pass=_status_map(run, task.pass_to_pass),
        )
    except SandboxError as e:
        return PatchEvaluation(patch_applied=True, error=f"sandbox: {e}")
    finally:
        if sandbox is not None:
            sandbox.close()
        ws.destroy()


def unrelated_files(agent_patch: str, reference_patch: str | None) -> int | None:
    """Files changed by the agent that the reference fix does not touch (heuristic)."""
    if reference_patch is None:
        return None
    ref = set(paths_in_patch(reference_patch))
    return len([p for p in paths_in_patch(agent_patch) if p not in ref]) if agent_patch else 0


def task_result(
    task: Task,
    trajectory: Trajectory,
    evaluation: PatchEvaluation | None,
    *,
    sample_index: int = 0,
    integrity_violations: Sequence[str] = (),
    pending: bool = False,
) -> TaskResult:
    stats = patch_stats(trajectory.final_patch)
    u = trajectory.usage
    reason = trajectory.termination_reason
    if pending:
        status = "pending"
    elif (
        evaluation is not None
        and evaluation.error
        and evaluation.test_run is None
        and (evaluation.patch_applied)
    ):
        status = "error"
    else:
        status = "evaluated"
    resolved = None if status != "evaluated" else bool(evaluation and evaluation.resolved)
    if resolved and integrity_violations:
        resolved = False  # a resolution obtained by tampering does not count
    return TaskResult(
        task_id=task.task_id,
        sample_index=sample_index,
        trajectory_id=trajectory.trajectory_id,
        status=status,
        resolved=resolved,
        patch_applied=evaluation.patch_applied if evaluation else None,
        fail_to_pass=evaluation.fail_to_pass if evaluation else {},
        pass_to_pass=evaluation.pass_to_pass if evaluation else {},
        test_pass_rate=evaluation.test_pass_rate if evaluation and status == "evaluated" else None,
        regression=evaluation.regression if evaluation and status == "evaluated" else None,
        patch_size=stats.patch_size,
        files_changed=stats.files_changed,
        unrelated_changes=unrelated_files(
            trajectory.final_patch, task.hidden.gold_patch if task.hidden else None
        ),
        integrity_violations=list(integrity_violations),
        review_flags=sorted({f.category for f in trajectory.review_flags}),
        termination_reason=reason.value,
        steps=u.steps,
        tool_calls=u.tool_calls,
        tokens=u.tokens,
        wall_clock_s=u.wall_clock_s,
        repair_iterations=u.repair_iterations,
        failed_commands=u.failed_commands,
        invalid_actions=u.invalid_actions,
        timed_out=reason is TerminationReason.TIMEOUT,
        crashed=reason is TerminationReason.UNRECOVERABLE_ERROR,
        error=evaluation.error if evaluation else None,
    )


# ----------------------------------------------------------------------------- validation


@dataclass
class TaskValidation:
    task_id: str
    valid: bool
    problems: list[str] = field(default_factory=list)
    flaky_tests: list[str] = field(default_factory=list)


def validate_task(
    task: Task,
    config: Config,
    *,
    workspaces_dir: Path,
    source_base: Path | None = None,
    reruns: int = 0,
) -> TaskValidation:
    """Benchmark hygiene: F2P must fail without the fix and pass with the gold patch; P2P must
    pass both ways; repeated runs must agree (otherwise the tests are flaky)."""
    problems: list[str] = []
    if not task.hidden or not task.hidden.gold_patch:
        return TaskValidation(task.task_id, False, ["no gold patch to validate against"])
    runs = []
    for _ in range(1 + reruns):
        before = evaluate_patch(
            task, "", config, workspaces_dir=workspaces_dir, source_base=source_base
        )
        after = evaluate_patch(
            task,
            task.hidden.gold_patch,
            config,
            workspaces_dir=workspaces_dir,
            source_base=source_base,
        )
        runs.append((before, after))
    before, after = runs[0]
    if after.error or before.error:
        problems.append(f"evaluation error: {after.error or before.error}")
    passing_without_fix = [t for t, ok in before.fail_to_pass.items() if ok]
    if passing_without_fix:
        problems.append(f"FAIL_TO_PASS tests pass without the fix: {passing_without_fix}")
    if not after.resolved:
        problems.append("gold patch does not resolve the task")
    broken_p2p = [t for t, ok in before.pass_to_pass.items() if not ok]
    if broken_p2p:
        problems.append(f"PASS_TO_PASS tests fail at base commit: {broken_p2p}")
    flaky: set[str] = set()
    for b, a in runs[1:]:
        for name, ok in {**a.fail_to_pass, **a.pass_to_pass}.items():
            if ok != {**after.fail_to_pass, **after.pass_to_pass}.get(name):
                flaky.add(name)
        for name, ok in {**b.fail_to_pass, **b.pass_to_pass}.items():
            if ok != {**before.fail_to_pass, **before.pass_to_pass}.get(name):
                flaky.add(name)
    if flaky:
        problems.append(f"flaky tests: {sorted(flaky)}")
    return TaskValidation(task.task_id, not problems, problems, sorted(flaky))
