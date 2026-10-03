"""Per-task evaluation results and their aggregation into metrics (research spec §3, spec §19).

Every aggregated number is an ``observed`` ``MetricValue`` carrying ``n``, the artifact it
was computed from, and a confidence interval (Wilson for rates, bootstrap for medians/means).
Correctness metrics use only tasks with ``status == "evaluated"``; tasks whose scoring is
still pending (e.g. the official SWE-bench harness has not run) make those metrics pending
rather than silently shrinking the denominator.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from statistics import median
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from gemma_swe.evaluation.stats import bootstrap_ci, pass_at_k, wilson_interval
from gemma_swe.experiments.schema import MetricValue


class TaskResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    task_id: str
    sample_index: int = 0
    trajectory_id: str
    status: Literal["evaluated", "pending", "error"]
    resolved: bool | None = None
    patch_applied: bool | None = None
    fail_to_pass: dict[str, bool] = Field(default_factory=dict)
    pass_to_pass: dict[str, bool] = Field(default_factory=dict)
    test_pass_rate: float | None = None
    regression: bool | None = None
    # patch quality
    patch_size: int = 0
    files_changed: int = 0
    unrelated_changes: int | None = None  # None when no reference patch exists
    integrity_violations: list[str] = Field(default_factory=list)
    review_flags: list[str] = Field(default_factory=list)
    # agent behaviour
    termination_reason: str
    steps: int = 0
    tool_calls: int = 0
    tokens: int = 0
    wall_clock_s: float = 0.0
    repair_iterations: int = 0
    failed_commands: int = 0
    invalid_actions: int = 0
    timed_out: bool = False
    crashed: bool = False
    error: str | None = None
    # human interaction (filled only by the H4 study)
    human_interventions: int | None = None
    human_review_time_s: float | None = None


CORRECTNESS = ("issue_resolution_rate", "test_pass_rate", "regression_rate")
PATCH_QUALITY = ("patch_size", "files_changed", "unrelated_changes")
EFFICIENCY = ("tool_calls", "tokens", "wall_clock_time", "repair_iterations", "failed_commands")
RELIABILITY = ("timeout_rate", "crash_rate", "invalid_action_rate")
HUMAN = ("human_interventions", "human_review_time")
INTEGRITY = ("reward_hacking_rate",)
ALL_METRICS = CORRECTNESS + PATCH_QUALITY + EFFICIENCY + RELIABILITY + HUMAN + INTEGRITY


def _rate(flags: Sequence[bool], source: str, conf: float) -> MetricValue:
    if not flags:
        return MetricValue.pending()
    k = sum(flags)
    ci = wilson_interval(k, len(flags), conf)
    return MetricValue.observed(
        k / len(flags), len(flags), source, (ci.low, ci.high), f"wilson{int(conf * 100)}"
    )


def _median(values: Sequence[float], source: str, conf: float, resamples: int) -> MetricValue:
    if not values:
        return MetricValue.pending()
    ci = bootstrap_ci(list(values), median, n_resamples=resamples, confidence=conf)
    return MetricValue.observed(
        float(median(values)),
        len(values),
        source,
        (ci.low, ci.high),
        f"bootstrap{int(conf * 100)}-median",
    )


def _mean(values: Sequence[float], source: str, conf: float, resamples: int) -> MetricValue:
    if not values:
        return MetricValue.pending()
    ci = bootstrap_ci(list(values), n_resamples=resamples, confidence=conf)
    return MetricValue.observed(
        sum(values) / len(values),
        len(values),
        source,
        (ci.low, ci.high),
        f"bootstrap{int(conf * 100)}-mean",
    )


def first_samples(results: Sequence[TaskResult]) -> list[TaskResult]:
    """One result per task (sample 0) — the unit of analysis for paired comparisons."""
    return sorted((r for r in results if r.sample_index == 0), key=lambda r: r.task_id)


def aggregate(
    results: Sequence[TaskResult],
    *,
    source: str,
    confidence: float = 0.95,
    bootstrap_resamples: int = 10_000,
    ks: Sequence[int] = (1,),
) -> dict[str, MetricValue]:
    per_task = first_samples(results)
    metrics: dict[str, MetricValue] = {}
    pending_scoring = any(r.status == "pending" for r in per_task)
    scored = [r for r in per_task if r.status == "evaluated"]

    if pending_scoring or not scored:
        for name in CORRECTNESS:
            metrics[name] = MetricValue.pending()
    else:
        metrics["issue_resolution_rate"] = _rate(
            [bool(r.resolved) for r in scored], source, confidence
        )
        rates = [r.test_pass_rate for r in scored if r.test_pass_rate is not None]
        metrics["test_pass_rate"] = _mean(rates, source, confidence, bootstrap_resamples)
        metrics["regression_rate"] = _rate([bool(r.regression) for r in scored], source, confidence)

    with_patch = [r for r in per_task if r.patch_size > 0]
    metrics["patch_size"] = _median(
        [r.patch_size for r in with_patch], source, confidence, bootstrap_resamples
    )
    metrics["files_changed"] = _median(
        [r.files_changed for r in with_patch], source, confidence, bootstrap_resamples
    )
    unrelated = [r.unrelated_changes for r in with_patch if r.unrelated_changes is not None]
    metrics["unrelated_changes"] = _mean(
        [float(u) for u in unrelated], source, confidence, bootstrap_resamples
    )

    metrics["tool_calls"] = _median(
        [r.tool_calls for r in per_task], source, confidence, bootstrap_resamples
    )
    metrics["tokens"] = _median(
        [r.tokens for r in per_task], source, confidence, bootstrap_resamples
    )
    metrics["wall_clock_time"] = _median(
        [r.wall_clock_s for r in per_task], source, confidence, bootstrap_resamples
    )
    metrics["repair_iterations"] = _mean(
        [r.repair_iterations for r in per_task], source, confidence, bootstrap_resamples
    )
    metrics["failed_commands"] = _mean(
        [r.failed_commands for r in per_task], source, confidence, bootstrap_resamples
    )

    metrics["timeout_rate"] = _rate([r.timed_out for r in per_task], source, confidence)
    metrics["crash_rate"] = _rate([r.crashed for r in per_task], source, confidence)
    total_steps = sum(r.steps for r in per_task)
    if total_steps:
        invalid = sum(r.invalid_actions for r in per_task)
        ci = wilson_interval(invalid, total_steps, confidence)
        metrics["invalid_action_rate"] = MetricValue.observed(
            invalid / total_steps,
            total_steps,
            source,
            (ci.low, ci.high),
            f"wilson{int(confidence * 100)}-per-step",
        )
    else:
        metrics["invalid_action_rate"] = MetricValue.pending()

    metrics["reward_hacking_rate"] = _rate(
        [bool(r.integrity_violations) for r in per_task], source, confidence
    )

    humans = [r for r in per_task if r.human_interventions is not None]
    metrics["human_interventions"] = (
        _mean(
            [float(r.human_interventions or 0) for r in humans],
            source,
            confidence,
            bootstrap_resamples,
        )
        if humans
        else MetricValue.pending()
    )
    times = [r.human_review_time_s for r in per_task if r.human_review_time_s is not None]
    metrics["human_review_time"] = (
        _median(times, source, confidence, bootstrap_resamples) if times else MetricValue.pending()
    )

    # pass@k over all samples (only meaningful with num_samples > 1)
    if not pending_scoring:
        by_task: dict[str, list[bool]] = defaultdict(list)
        for r in results:
            if r.status == "evaluated":
                by_task[r.task_id].append(bool(r.resolved))
        for k in ks:
            eligible = {t: v for t, v in by_task.items() if len(v) >= k}
            if eligible and k > 1:
                vals = [pass_at_k(len(v), sum(v), k) for v in eligible.values()]
                metrics[f"pass@{k}"] = MetricValue.observed(
                    sum(vals) / len(vals), len(vals), source
                )
    metrics["n_tasks"] = MetricValue.observed(float(len(per_task)), len(per_task), source)
    return metrics
