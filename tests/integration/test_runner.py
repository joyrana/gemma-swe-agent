"""Experiment runner: artifacts, resume, crash handling, registry, SWE-bench pending path."""

from __future__ import annotations

import json

import pytest

from gemma_swe.datasets.trajectories import TrajectoryStore
from gemma_swe.evaluation.benchmark import JsonlBenchmark
from gemma_swe.experiments.artifacts import validate_experiment_dir
from gemma_swe.experiments.registry import ExperimentRegistry
from gemma_swe.experiments.runner import EvaluationRunner, load_results
from gemma_swe.experiments.schema import MetricsRecord, MetricStatus
from gemma_swe.models.mock import MockProvider

pytestmark = pytest.mark.integration


def _runner(cfg, tmp_path, **kw):  # type: ignore[no-untyped-def]
    return EvaluationRunner(cfg, output_dir=tmp_path / "exp", command=["test"], **kw)


def test_full_evaluation_artifacts(smoke_config, tmp_path) -> None:  # type: ignore[no-untyped-def]
    out = _runner(smoke_config(), tmp_path).run()
    root = out.layout.root
    validate_experiment_dir(root)
    results = {r.task_id: r for r in load_results(out.layout)}
    assert results["minicalc-mean"].resolved and results["minicalc-clamp"].resolved
    assert results["minicalc-slugify"].resolved is False
    trajs = TrajectoryStore(out.layout.trajectories).load()
    assert {t.task.task_id: t.resolved for t in trajs} == {
        k: r.resolved for k, r in results.items()
    }
    metrics = MetricsRecord.model_validate_json((root / "metrics.json").read_text()).metrics
    assert metrics["issue_resolution_rate"].value == pytest.approx(2 / 3)
    assert metrics["issue_resolution_rate"].source == "results.jsonl"
    assert (root / "reports" / "summary.md").read_text().count("minicalc-") >= 3
    assert (root / "reports" / "tasks.txt").read_text().split() == sorted(results)
    for tid in results:
        assert (root / "patches" / f"{tid}__k0.diff").exists()


def test_resume_skips_completed_tasks(smoke_config, tmp_path) -> None:  # type: ignore[no-untyped-def]
    cfg = smoke_config()
    _runner(cfg, tmp_path).run()
    calls: list[str] = []

    def factory():  # type: ignore[no-untyped-def]
        calls.append("built")
        return MockProvider()

    out = _runner(cfg, tmp_path, provider_factory=factory).run()
    assert calls == []  # nothing left to run
    assert len(load_results(out.layout)) == 3


def test_crashing_task_is_recorded_not_dropped(smoke_config, tmp_path, unit_bench) -> None:  # type: ignore[no-untyped-def]
    cfg = smoke_config()
    bench = JsonlBenchmark(unit_bench / "tasks.jsonl", "unit")
    bench.source_base = tmp_path / "does-not-exist"  # every workspace preparation fails
    out = _runner(cfg, tmp_path, benchmark=bench).run()
    results = load_results(out.layout)
    assert len(results) == 3 and all(r.crashed and r.status == "error" for r in results)
    assert out.metrics.metrics["crash_rate"].value == 1.0


def test_registry_records_lifecycle_and_failures(smoke_config, tmp_path, unit_bench) -> None:  # type: ignore[no-untyped-def]
    _runner(smoke_config(), tmp_path).run()

    class Broken(JsonlBenchmark):
        def all_tasks(self):  # type: ignore[no-untyped-def]
            raise RuntimeError("benchmark storage unavailable")

    broken = Broken(unit_bench / "tasks.jsonl", "unit")
    with pytest.raises(RuntimeError, match="unavailable"):
        _runner(smoke_config("experiment.seed=1"), tmp_path, benchmark=broken).run()
    entries = ExperimentRegistry(tmp_path / "exp" / "registry.jsonl").entries()
    assert [e.status for e in entries] == ["started", "completed", "started", "failed"]
    assert entries[1].headline["issue_resolution_rate"] == pytest.approx(2 / 3)
    assert "unavailable" in (entries[3].error or "")


def test_swebench_without_harness_is_pending(smoke_config, tmp_path, unit_bench) -> None:  # type: ignore[no-untyped-def]
    cfg = smoke_config("evaluation.benchmark=swebench")
    bench = JsonlBenchmark(unit_bench / "tasks.jsonl", "unit")
    out = _runner(cfg, tmp_path, benchmark=bench).run()
    assert out.pending_command and "swebench.harness.run_evaluation" in " ".join(
        out.pending_command
    )
    m = out.metrics.metrics
    assert m["issue_resolution_rate"].status is MetricStatus.PENDING
    assert m["tool_calls"].status is MetricStatus.OBSERVED
    preds = [
        json.loads(x) for x in (out.layout.root / "predictions.jsonl").read_text().splitlines()
    ]
    assert {p["instance_id"] for p in preds} == {
        "minicalc-mean",
        "minicalc-slugify",
        "minicalc-clamp",
    }
    assert (out.layout.root / "reports" / "score_command.sh").exists()


def test_parallel_workers_give_same_results(smoke_config, tmp_path) -> None:  # type: ignore[no-untyped-def]
    seq = _runner(smoke_config(), tmp_path / "a").run()
    par = _runner(smoke_config("evaluation.max_workers=3"), tmp_path / "b").run()
    key = lambda out: sorted((r.task_id, r.resolved) for r in load_results(out.layout))  # noqa: E731
    assert key(seq) == key(par)


def test_gemma_provider_refuses_parallel(smoke_config, tmp_path) -> None:  # type: ignore[no-untyped-def]
    cfg = smoke_config(
        "model.provider=gemma", "model.name=google/gemma-4-E2B-it", "evaluation.max_workers=2"
    )
    with pytest.raises(ValueError, match="thread-safe"):
        _runner(cfg, tmp_path, provider_factory=lambda: MockProvider()).run()


def test_stats_power_cli() -> None:
    from click.testing import CliRunner

    from gemma_swe.cli import app

    r = CliRunner().invoke(app, ["stats", "power", "--n", "300"])
    assert r.exit_code == 0 and "percentage points" in r.output
