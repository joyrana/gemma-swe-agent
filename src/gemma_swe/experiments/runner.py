"""Experiment runner: agent rollouts + independent scoring + metrics + registry.

    run_evaluation(config)  →  experiments/<id>/{config.yaml, metadata.json, results.jsonl,
                               trajectory.jsonl, metrics.json, patches/, logs/, reports/}

* Resumable: tasks/samples already in ``results.jsonl`` are skipped.
* Crash-tolerant: an exception while running one task is recorded as an ``error`` result
  with ``crashed=True`` — it is never dropped from the denominator.
* Registry: ``started`` at the beginning; ``completed`` / ``failed`` / ``interrupted`` at
  the end, all appended.
"""

from __future__ import annotations

import json
import shlex
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from gemma_swe.agent.runner import run_task
from gemma_swe.config import Config
from gemma_swe.datasets.schema import BudgetUsage, Task, TerminationReason, Trajectory
from gemma_swe.datasets.trajectories import TrajectoryStore
from gemma_swe.evaluation.benchmark import Benchmark, load_benchmark
from gemma_swe.evaluation.efficiency import efficiency_summary
from gemma_swe.evaluation.evaluator import PatchEvaluation, evaluate_patch, task_result
from gemma_swe.evaluation.metrics import TaskResult, aggregate
from gemma_swe.evaluation.stats import mcnemar_mde
from gemma_swe.experiments.artifacts import ExperimentLayout, build_metadata, initialize_experiment
from gemma_swe.experiments.registry import ExperimentRegistry
from gemma_swe.experiments.schema import ExperimentMetadata, MetricsRecord
from gemma_swe.models.inference import build_provider
from gemma_swe.models.interface import ModelProvider
from gemma_swe.reporting.tables import metrics_table

ProviderFactory = Callable[[], ModelProvider]
IntegrityCheck = Callable[[Task, str], list[str]]


@dataclass
class EvaluationOutput:
    layout: ExperimentLayout
    results: list[TaskResult]
    metrics: MetricsRecord
    pending_command: list[str] | None = None


def _results_path(layout: ExperimentLayout) -> Path:
    return layout.root / "results.jsonl"


def load_results(layout: ExperimentLayout) -> list[TaskResult]:
    path = _results_path(layout)
    if not path.exists():
        return []
    return [TaskResult.model_validate_json(x) for x in path.read_text().splitlines() if x.strip()]


def _crash_trajectory(task: Task, config: Config, sample: int, error: str) -> Trajectory:
    from gemma_swe.agent.orchestrator import trajectory_id

    fp = config.fingerprint()
    return Trajectory(
        trajectory_id=trajectory_id(task.task_id, fp, config.experiment.seed, sample),
        task=task.public(),
        config_fingerprint=fp,
        model_name=config.model.name,
        agent_mode=config.agent.mode,
        seed=config.experiment.seed,
        steps=(),
        termination_reason=TerminationReason.UNRECOVERABLE_ERROR,
        usage=BudgetUsage(),
        created_at=datetime.now(UTC),
    )


def default_integrity_check(config: Config) -> IntegrityCheck:
    from gemma_swe.training.integrity import check_patch_integrity, rejecting

    def check(task: Task, patch: str) -> list[str]:
        """Only rejecting violations block resolution; warnings surface in review flags."""
        found = check_patch_integrity(patch, config.reward.reward_hacking)
        return sorted({f"{v.code}:{v.path}" for v in rejecting(found)})

    return check


class EvaluationRunner:
    def __init__(
        self,
        config: Config,
        *,
        output_dir: Path | None = None,
        provider_factory: ProviderFactory | None = None,
        benchmark: Benchmark | None = None,
        command: list[str] | None = None,
        progress: Callable[[str], None] | None = None,
        integrity_check: IntegrityCheck | None = None,
        split: str | None = None,
    ) -> None:
        self.config = config
        self.split = split
        self.output_dir = output_dir or Path(config.tracking.output_dir)
        self.provider_factory = provider_factory or (lambda: build_provider(config.model))
        self.benchmark = benchmark or load_benchmark(config)
        self.command = command
        self.progress = progress or (lambda _msg: None)
        self.integrity_check = integrity_check or default_integrity_check(config)
        self._lock = threading.Lock()
        self._local = threading.local()

    # ------------------------------------------------------------------ helpers

    def _provider(self) -> ModelProvider:
        if not hasattr(self._local, "provider"):
            self._local.provider = self.provider_factory()
        provider: ModelProvider = self._local.provider
        return provider

    def _metadata(self) -> ExperimentMetadata:
        return build_metadata(self.config, command=self.command)

    def _run_one(self, layout: ExperimentLayout, task: Task, sample: int) -> TaskResult:
        cfg = self.config
        swebench = cfg.evaluation.benchmark == "swebench"
        log_dir = layout.subdir("logs") / f"{task.task_id}__k{sample}"
        try:
            run = run_task(
                task,
                cfg,
                self._provider(),
                log_dir=log_dir,
                sample_index=sample,
                source_base=self.benchmark.source_base,
            )
            traj = run.result.trajectory
        except Exception as e:  # infrastructure failure: record, never drop
            traj = _crash_trajectory(task, cfg, sample, f"{type(e).__name__}: {e}")
            result = task_result(
                task,
                traj,
                PatchEvaluation(patch_applied=False, error=f"{type(e).__name__}: {e}"),
                sample_index=sample,
            )
            result = result.model_copy(
                update={"status": "error", "crashed": True, "resolved": False}
            )
            self._persist(layout, traj, result)
            return result
        violations = self.integrity_check(task, traj.final_patch)
        if swebench:
            result = task_result(
                task, traj, None, sample_index=sample, integrity_violations=violations, pending=True
            )
        else:
            evaluation = evaluate_patch(
                task,
                traj.final_patch,
                cfg,
                workspaces_dir=Path(cfg.sandbox.workspace_root) / "eval",
                source_base=self.benchmark.source_base,
            )
            result = task_result(
                task, traj, evaluation, sample_index=sample, integrity_violations=violations
            )
            traj = traj.model_copy(update={"resolved": result.resolved})
        self._persist(layout, traj, result)
        return result

    def _persist(self, layout: ExperimentLayout, traj: Trajectory, result: TaskResult) -> None:
        with self._lock:
            TrajectoryStore(layout.trajectories).append(traj)
            name = f"{result.task_id}__k{result.sample_index}.diff"
            (layout.subdir("patches") / name).write_text(traj.final_patch)
            with _results_path(layout).open("a") as f:
                f.write(result.model_dump_json() + "\n")

    # ------------------------------------------------------------------ main

    def run(self) -> EvaluationOutput:
        cfg = self.config
        meta = self._metadata()
        layout = initialize_experiment(cfg, self.output_dir, metadata=meta)
        registry = ExperimentRegistry(self.output_dir / "registry.jsonl")
        registry.record(meta, "started", path=layout.root)
        try:
            output = self._run(layout)
        except KeyboardInterrupt:
            registry.record(meta, "interrupted", path=layout.root)
            raise
        except Exception as e:
            registry.record(meta, "failed", path=layout.root, error=f"{type(e).__name__}: {e}")
            raise
        m = output.metrics.metrics
        headline = {
            k: (m[k].value if k in m else None)
            for k in ("issue_resolution_rate", "regression_rate", "tool_calls", "tokens")
        }
        registry.record(
            meta,
            "completed",
            path=layout.root,
            n_tasks=len({r.task_id for r in output.results}),
            headline=headline,
        )
        return output

    def _run(self, layout: ExperimentLayout) -> EvaluationOutput:
        cfg = self.config
        tasks = self.benchmark.tasks(cfg, self.split)
        (layout.subdir("reports") / "tasks.txt").write_text(
            "\n".join(t.task_id for t in tasks) + "\n"
        )
        done = (
            {(r.task_id, r.sample_index) for r in load_results(layout)}
            if cfg.evaluation.resume
            else set()
        )
        if not cfg.evaluation.resume:
            _results_path(layout).unlink(missing_ok=True)
            layout.trajectories.write_text("")
        jobs = [
            (t, k)
            for t in tasks
            for k in range(cfg.evaluation.num_samples)
            if (t.task_id, k) not in done
        ]
        self.progress(
            f"{len(tasks)} tasks × {cfg.evaluation.num_samples} samples; "
            f"{len(jobs)} to run, {len(done)} already done"
        )
        workers = cfg.evaluation.max_workers
        if cfg.model.provider == "gemma" and workers > 1:
            raise ValueError(
                "in-process gemma provider is not thread-safe; use max_workers=1 "
                "or serve the model with vLLM (provider: openai_compatible)"
            )

        def job(item: tuple[Task, int]) -> None:
            r = self._run_one(layout, *item)
            self.progress(
                f"{r.task_id} k{r.sample_index}: {r.termination_reason} resolved={r.resolved}"
            )

        if workers == 1:
            for item in jobs:
                job(item)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(job, jobs))

        pending_command = None
        if cfg.evaluation.benchmark == "swebench":
            pending_command = score_swebench(layout, cfg, {t.task_id: t for t in tasks})
        return finalize_metrics(layout, cfg, pending_command)


def finalize_metrics(
    layout: ExperimentLayout, cfg: Config, pending_command: list[str] | None = None
) -> EvaluationOutput:
    results = load_results(layout)
    ev = cfg.evaluation
    metrics = aggregate(
        results,
        source=str(_results_path(layout).name),
        confidence=ev.confidence,
        bootstrap_resamples=ev.bootstrap_resamples,
        ks=tuple(range(1, ev.num_samples + 1)),
    )
    record = MetricsRecord(experiment_id=layout.root.name, metrics=metrics)
    layout.metrics.write_text(record.model_dump_json(indent=2))
    write_summary(layout, cfg, results, record, pending_command)
    return EvaluationOutput(layout, results, record, pending_command)


def write_summary(
    layout: ExperimentLayout,
    cfg: Config,
    results: list[TaskResult],
    record: MetricsRecord,
    pending_command: list[str] | None,
) -> None:
    n = len({r.task_id for r in results})
    mde = mcnemar_mde(n, cfg.evaluation.assumed_discordance) if n else float("inf")
    eff = efficiency_summary(results)
    lines = [
        f"# {layout.root.name}",
        "",
        f"- tier: **{cfg.experiment.tier.value}**"
        + (
            " — pipeline smoke test; numbers are NOT model results"
            if cfg.experiment.tier.value == "smoke"
            else ""
        ),
        f"- model: `{cfg.model.name}` ({cfg.model.provider}), adapter: `{cfg.model.adapter_path}`",
        f"- agent mode: `{cfg.agent.mode}`, components: {cfg.agent.components.model_dump()}",
        f"- benchmark: `{cfg.evaluation.benchmark}` / split `{cfg.evaluation.split}`, tasks: {n}, "
        f"samples per task: {cfg.evaluation.num_samples}",
        f"- minimum detectable effect vs. a paired baseline at this n "
        f"(McNemar, α=0.05, power 0.8, assumed discordance {cfg.evaluation.assumed_discordance}): "
        + ("not detectable" if mde == float("inf") else f"{100 * mde:.1f} percentage points"),
        "",
        "## Metrics",
        "",
        metrics_table(record.metrics),
        "## Efficiency",
        "",
        "\n".join(f"- {k}: {'—' if v is None else round(v, 3)}" for k, v in eff.items()),
        "",
        "## Per-task",
        "",
        "| task | k | resolved | termination | tool calls | repairs | patch lines | flags |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(results, key=lambda r: (r.task_id, r.sample_index)):
        lines.append(
            f"| {r.task_id} | {r.sample_index} | {r.resolved} | {r.termination_reason} | "
            f"{r.tool_calls} | {r.repair_iterations} | {r.patch_size} | "
            f"{', '.join(r.integrity_violations + r.review_flags) or '—'} |"
        )
    if pending_command:
        lines += [
            "",
            "## Scoring pending",
            "",
            "Correctness metrics are `[RESULT_PENDING]` until the official harness runs:",
            "",
            "```bash",
            shlex.join(pending_command),
            "```",
            "then: `gemma-swe swebench score --experiment " + str(layout.root) + "`",
        ]
    (layout.subdir("reports") / "summary.md").write_text("\n".join(lines) + "\n")


def score_swebench(
    layout: ExperimentLayout, cfg: Config, tasks: dict[str, Task]
) -> list[str] | None:
    """Write predictions, run (or describe) the official harness, merge its verdicts."""
    from gemma_swe.evaluation import swebench as sb

    results = load_results(layout)
    first = {r.task_id: r for r in results if r.sample_index == 0}
    patches = [
        (tid, (layout.subdir("patches") / f"{tid}__k0.diff").read_text()) for tid in sorted(first)
    ]
    model_name = f"gemma-swe/{layout.root.name}"
    preds = sb.write_predictions(patches, layout.root / "predictions.jsonl", model_name)
    run_id = layout.root.name
    try:
        sb.run_harness(cfg, preds, run_id, cwd=layout.root, instance_ids=sorted(first))
    except sb.HarnessUnavailable as e:
        (layout.subdir("reports") / "score_command.sh").write_text(
            f"# {e}\ncd {shlex.quote(str(layout.root))}\n{shlex.join(e.command)}\n"
        )
        return e.command
    merge_harness_results(layout, model_name, run_id)
    return None


def merge_harness_results(layout: ExperimentLayout, model_name: str, run_id: str) -> int:
    from gemma_swe.evaluation import swebench as sb

    verdicts = sb.collect_harness_results(layout.root / "logs", run_id, model_name)
    if not verdicts:
        verdicts = sb.collect_harness_results(layout.root, run_id, model_name)
    updated = []
    for r in load_results(layout):
        v = verdicts.get(r.task_id) if r.sample_index == 0 else None
        if v is not None and r.status == "pending":
            checks = [*v.fail_to_pass.values(), *v.pass_to_pass.values()]
            r = r.model_copy(
                update={
                    "status": "evaluated",
                    "resolved": v.resolved and not r.integrity_violations,
                    "patch_applied": v.patch_applied,
                    "fail_to_pass": v.fail_to_pass,
                    "pass_to_pass": v.pass_to_pass,
                    "test_pass_rate": (sum(checks) / len(checks)) if checks else None,
                    "regression": (not all(v.pass_to_pass.values())) if v.pass_to_pass else False,
                }
            )
        updated.append(r)
    _results_path(layout).write_text("".join(r.model_dump_json() + "\n" for r in updated))
    return len(verdicts)


def summarize_json(record: MetricsRecord) -> str:
    return json.dumps({k: v.value for k, v in record.metrics.items()}, indent=2)
