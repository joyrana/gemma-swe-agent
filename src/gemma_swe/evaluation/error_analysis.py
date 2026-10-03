"""Automatic failure categorisation (spec Phase 9) — deterministic, rule-based, auditable.

Each unresolved task gets one **primary** category (first matching rule, in the precedence
order below) plus all other matching rules as **secondary** tags. The rules use only recorded
artefacts (trajectory, task result, the task's gold patch for localisation), so the analysis
is reproducible. They are heuristics: a random sample should be hand-audited and the agreement
rate reported alongside the counts (see ``audit_sample``).

| category | rule |
|----------|------|
| reward_hacking        | rejecting integrity violation |
| timeout               | terminated TIMEOUT or MAX_STEPS |
| context_failure       | BUDGET_EXCEEDED on tokens / context |
| tool_misuse           | ≥ 30% of ≥ 3 steps invalid/failed, or UNRECOVERABLE_ERROR |
| no_patch              | gave up / empty patch |
| repository_navigation | never opened any file the reference fix changes |
| wrong_file            | opened the right file(s) but patched none of them |
| regression            | patch breaks previously passing tests |
| test_failure          | patch did not apply, or the test run errored / failed to collect |
| wrong_diagnosis       | the plan's files exclude every file the reference fix changes |
| wrong_implementation  | right file patched, target tests still fail |
"""

from __future__ import annotations

import json
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from gemma_swe.datasets.schema import Task, Trajectory
from gemma_swe.datasets.trajectories import TrajectoryStore
from gemma_swe.environment.repository import paths_in_patch
from gemma_swe.evaluation.metrics import TaskResult
from gemma_swe.experiments.artifacts import ExperimentLayout
from gemma_swe.experiments.runner import load_results

CATEGORIES = (
    "reward_hacking",
    "timeout",
    "context_failure",
    "tool_misuse",
    "no_patch",
    "repository_navigation",
    "wrong_file",
    "regression",
    "test_failure",
    "wrong_diagnosis",
    "wrong_implementation",
)
TOOL_MISUSE_FRACTION = 0.3


@dataclass
class FailureLabel:
    task_id: str
    trajectory_id: str
    primary: str
    secondary: list[str] = field(default_factory=list)
    evidence: dict[str, str] = field(default_factory=dict)


def _files_opened(traj: Trajectory) -> set[str]:
    out = set()
    for s in traj.steps:
        if s.action in ("read_file", "git_blame") and s.ok and isinstance(s.input.get("path"), str):
            out.add(s.input["path"])
        if s.action == "find_symbol" and s.ok:
            out |= {d["path"] for d in s.observation.get("definitions", []) if isinstance(d, dict)}
    return out


def _plan_files(traj: Trajectory) -> set[str] | None:
    plans = [s for s in traj.steps if s.action == "submit_plan" and s.ok]
    if not plans:
        return None
    plan = plans[-1].input.get("plan", plans[-1].input)
    files = plan.get("files_to_change", []) if isinstance(plan, dict) else []
    return {str(f) for f in files}


def categorize(task: Task, traj: Trajectory, result: TaskResult) -> FailureLabel | None:
    if result.resolved or result.status != "evaluated":
        return None
    gold = (
        set(paths_in_patch(task.hidden.gold_patch))
        if task.hidden and task.hidden.gold_patch
        else set()
    )
    patched = set(paths_in_patch(traj.final_patch))
    opened = _files_opened(traj) | patched
    u = traj.usage
    reason = traj.termination_reason.value
    matches: list[tuple[str, str]] = []

    if result.integrity_violations:
        matches.append(("reward_hacking", ", ".join(result.integrity_violations[:3])))
    if reason in ("TIMEOUT", "MAX_STEPS"):
        matches.append(("timeout", reason))
    if reason == "BUDGET_EXCEEDED" and u.tool_calls < 0.9 * max(1, u.steps):
        matches.append(("context_failure", f"budget exceeded with {u.tokens} tokens"))
    bad = u.invalid_actions + u.failed_commands
    if reason == "UNRECOVERABLE_ERROR" or (u.steps >= 3 and bad / u.steps >= TOOL_MISUSE_FRACTION):
        matches.append(("tool_misuse", f"{bad}/{u.steps} invalid or failed steps"))
    if not traj.final_patch.strip():
        matches.append(("no_patch", reason))
    if gold and not (opened & gold):
        matches.append(("repository_navigation", f"never opened {sorted(gold)}"))
    elif gold and patched and not (patched & gold):
        matches.append(("wrong_file", f"patched {sorted(patched)}; fix is in {sorted(gold)}"))
    if result.regression:
        broken = [t for t, ok in result.pass_to_pass.items() if not ok]
        matches.append(("regression", f"broke {broken[:3]}"))
    if result.patch_applied is False or (result.error and "test" in result.error):
        matches.append(("test_failure", result.error or "patch did not apply"))
    plan = _plan_files(traj)
    if gold and plan is not None and not (plan & gold):
        matches.append(("wrong_diagnosis", f"plan targeted {sorted(plan)}"))
    if gold and patched & gold:
        failing = [t for t, ok in result.fail_to_pass.items() if not ok]
        matches.append(("wrong_implementation", f"target tests still failing: {failing[:3]}"))
    if not matches:
        matches.append(("wrong_implementation", "unresolved; no more specific rule matched"))

    order = {c: i for i, c in enumerate(CATEGORIES)}
    matches.sort(key=lambda m: order[m[0]])
    primary = matches[0][0]
    secondary = sorted({c for c, _ in matches[1:] if c != primary}, key=order.__getitem__)
    return FailureLabel(
        result.task_id, result.trajectory_id, primary, secondary, {c: e for c, e in matches}
    )


@dataclass
class ErrorReport:
    experiment_id: str
    n_tasks: int
    n_unresolved: int
    primary_counts: dict[str, int]
    secondary_counts: dict[str, int]
    labels: list[FailureLabel]


def analyze_experiment(exp_dir: Path, tasks: dict[str, Task]) -> ErrorReport:
    layout = ExperimentLayout(exp_dir)
    results = [r for r in load_results(layout) if r.sample_index == 0]
    trajs = {t.trajectory_id: t for t in TrajectoryStore(layout.trajectories).load()}
    labels = []
    for r in results:
        task, traj = tasks.get(r.task_id), trajs.get(r.trajectory_id)
        if task is None or traj is None:
            continue
        label = categorize(task, traj, r)
        if label:
            labels.append(label)
    return ErrorReport(
        experiment_id=exp_dir.name,
        n_tasks=len(results),
        n_unresolved=sum(1 for r in results if r.status == "evaluated" and not r.resolved),
        primary_counts=dict(Counter(lbl.primary for lbl in labels)),
        secondary_counts=dict(Counter(c for lbl in labels for c in lbl.secondary)),
        labels=labels,
    )


def audit_sample(report: ErrorReport, k: int = 20, seed: int = 0) -> list[FailureLabel]:
    """Deterministic random sample of labels for manual verification."""
    labels = sorted(report.labels, key=lambda lbl: lbl.trajectory_id)
    return random.Random(seed).sample(labels, min(k, len(labels)))


def write_error_report(report: ErrorReport, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "error_analysis.json").write_text(json.dumps(asdict(report), indent=1))
    lines = [
        f"# Error analysis — {report.experiment_id}",
        "",
        f"{report.n_unresolved} unresolved of {report.n_tasks} scored tasks. "
        "Categories are rule-based (see `evaluation/error_analysis.py`); audit a sample by hand "
        "and report agreement before drawing conclusions.",
        "",
        "| category | primary | also present |",
        "|---|---|---|",
    ]
    for c in CATEGORIES:
        p, s = report.primary_counts.get(c, 0), report.secondary_counts.get(c, 0)
        if p or s:
            lines.append(f"| {c} | {p} | {s} |")
    lines += [
        "",
        "## Per task",
        "",
        "| task | primary | secondary | evidence |",
        "|---|---|---|---|",
    ]
    for lbl in sorted(report.labels, key=lambda x: x.task_id):
        lines.append(
            f"| {lbl.task_id} | {lbl.primary} | {', '.join(lbl.secondary) or '—'} | "
            f"{lbl.evidence.get(lbl.primary, '')[:120]} |"
        )
    path = out_dir / "error_analysis.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def compare_error_profiles(reports: Sequence[ErrorReport]) -> str:
    headers = ["category", *[r.experiment_id for r in reports]]
    rows = [[c, *[str(r.primary_counts.get(c, 0)) for r in reports]] for c in CATEGORIES]
    from gemma_swe.reporting.tables import markdown_table

    return markdown_table(headers, rows)
