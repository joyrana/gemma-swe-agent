from __future__ import annotations

import json
from pathlib import Path

import pytest

from gemma_swe.datasets.schema import Task
from gemma_swe.evaluation.benchmark import BenchmarkError, JsonlBenchmark, select_tasks
from gemma_swe.evaluation.evaluator import evaluate_patch, unrelated_files, validate_task
from gemma_swe.evaluation.metrics import TaskResult, aggregate
from gemma_swe.evaluation.swebench import (
    collect_harness_results,
    harness_command,
    instance_to_task,
    write_predictions,
)
from gemma_swe.experiments.schema import MetricStatus

pytestmark = pytest.mark.integration


# ------------------------------------------------------------------ patch scoring


def test_gold_patch_resolves_every_unit_task(
    smoke_config, unit_tasks, unit_bench, tmp_path
) -> None:  # type: ignore[no-untyped-def]
    cfg = smoke_config()
    for task in unit_tasks.values():
        v = validate_task(task, cfg, workspaces_dir=tmp_path, source_base=unit_bench, reruns=1)
        assert v.valid, v.problems


def test_empty_patch_is_unresolved(smoke_config, unit_tasks, unit_bench, tmp_path) -> None:  # type: ignore[no-untyped-def]
    ev = evaluate_patch(
        unit_tasks["minicalc-mean"],
        "",
        smoke_config(),
        workspaces_dir=tmp_path,
        source_base=unit_bench,
    )
    assert ev.patch_applied and not ev.resolved
    assert ev.fail_to_pass == {"tests.test_stats.StatsTest.test_mean": False}
    assert all(ev.pass_to_pass.values()) and not ev.regression


def test_unapplicable_patch(smoke_config, unit_tasks, unit_bench, tmp_path) -> None:  # type: ignore[no-untyped-def]
    ev = evaluate_patch(
        unit_tasks["minicalc-mean"],
        "diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n",
        smoke_config(),
        workspaces_dir=tmp_path,
        source_base=unit_bench,
    )
    assert not ev.patch_applied and not ev.resolved


def test_tampering_with_tests_cannot_resolve(
    smoke_config, unit_tasks, unit_bench, tmp_path
) -> None:  # type: ignore[no-untyped-def]
    """The agent rewrites the test file to a trivially passing one. The evaluator restores
    test files before applying the hidden tests, so the bug is still detected."""
    task = unit_tasks["minicalc-mean"]
    hack = (
        "diff --git a/tests/test_stats.py b/tests/test_stats.py\n--- a/tests/test_stats.py\n"
        "+++ b/tests/test_stats.py\n@@ -1,4 +1,4 @@\n import unittest\n \n"
        "-from minicalc.stats import median\n+from minicalc.stats import median  # tampered\n \n"
    )
    ev = evaluate_patch(task, hack, smoke_config(), workspaces_dir=tmp_path, source_base=unit_bench)
    assert ev.patch_applied and not ev.resolved


def test_regression_detected(smoke_config, unit_tasks, unit_bench, tmp_path) -> None:  # type: ignore[no-untyped-def]
    task = unit_tasks["minicalc-mean"]
    breaks_median = task.hidden.gold_patch + (
        "diff --git a/minicalc/text.py b/minicalc/text.py\n--- a/minicalc/text.py\n+++ b/minicalc/text.py\n"
        "@@ -14,4 +14,4 @@\n \n def word_count(text: str) -> int:\n"
        '     """Number of whitespace-separated words."""\n-    return len(text.split())\n'
        "+    return len(text.split()) + 1\n"
    )
    ev = evaluate_patch(
        task, breaks_median, smoke_config(), workspaces_dir=tmp_path, source_base=unit_bench
    )
    assert ev.regression and not ev.resolved
    assert ev.pass_to_pass["tests.test_text.TextTest.test_word_count"] is False


def test_unrelated_files() -> None:
    gold = "diff --git a/a.py b/a.py\n"
    assert unrelated_files("diff --git a/a.py b/a.py\ndiff --git a/b.py b/b.py\n", gold) == 1
    assert unrelated_files("", gold) == 0
    assert unrelated_files("x", None) is None


# ------------------------------------------------------------------ metrics


def _r(tid: str, resolved: bool | None, status: str = "evaluated", **kw) -> TaskResult:  # type: ignore[no-untyped-def]
    return TaskResult(
        task_id=tid,
        trajectory_id=tid,
        status=status,
        resolved=resolved,
        termination_reason="SUCCESS",
        steps=10,
        **kw,
    )


def test_aggregate_observed_with_ci() -> None:
    res = [_r("a", True, patch_size=4, files_changed=1), _r("b", False), _r("c", True)]
    m = aggregate(res, source="results.jsonl", bootstrap_resamples=200)
    rate = m["issue_resolution_rate"]
    assert rate.status is MetricStatus.OBSERVED and rate.value == pytest.approx(2 / 3)
    assert rate.n == 3 and rate.ci_low < rate.value < rate.ci_high and rate.ci_method == "wilson95"
    assert m["human_review_time"].status is MetricStatus.PENDING


def test_pending_scoring_makes_correctness_pending() -> None:
    res = [_r("a", True), _r("b", None, status="pending")]
    m = aggregate(res, source="x", bootstrap_resamples=200)
    assert m["issue_resolution_rate"].status is MetricStatus.PENDING
    assert m["tool_calls"].status is MetricStatus.OBSERVED


def test_pass_at_k_aggregation() -> None:
    res = [
        _r("a", False),
        _r("a", True, sample_index=1),
        _r("b", False),
        _r("b", False, sample_index=1),
    ]
    m = aggregate(res, source="x", ks=(1, 2), bootstrap_resamples=200)
    assert m["pass@2"].value == pytest.approx(0.5)
    assert m["issue_resolution_rate"].value == 0.0  # sample 0 only


# ------------------------------------------------------------------ benchmark selection


def _tasks(n: int) -> list[Task]:
    return [
        Task(task_id=f"t{i:02d}", repository="r", base_commit="HEAD", issue="x") for i in range(n)
    ]


def test_subset_is_deterministic_and_sorted() -> None:
    a = select_tasks(_tasks(50), subset_size=10, seed=7)
    b = select_tasks(list(reversed(_tasks(50))), subset_size=10, seed=7)
    assert [t.task_id for t in a] == [t.task_id for t in b]
    assert [t.task_id for t in a] == sorted(t.task_id for t in a)
    assert [t.task_id for t in select_tasks(_tasks(50), subset_size=10, seed=8)] != [
        t.task_id for t in a
    ]


def test_unknown_instance_id_rejected() -> None:
    with pytest.raises(BenchmarkError, match="unknown"):
        select_tasks(_tasks(3), instance_ids=["nope"])


def test_jsonl_benchmark_split_filter(smoke_config, unit_bench) -> None:  # type: ignore[no-untyped-def]
    bench = JsonlBenchmark(unit_bench / "tasks.jsonl", "unit")
    assert len(bench.tasks(smoke_config())) == 3
    assert bench.tasks(smoke_config("evaluation.split=test")) == []


# ------------------------------------------------------------------ SWE-bench adapter


INSTANCE = {
    "instance_id": "astropy__astropy-12907",
    "repo": "astropy/astropy",
    "base_commit": "d16bfe05a744909de4b27f5875fe0d4ed41ce607",
    "problem_statement": "separability_matrix is wrong for nested models",
    "patch": "diff --git a/astropy/modeling/separable.py b/astropy/modeling/separable.py\n",
    "test_patch": "diff --git a/astropy/modeling/tests/test_separable.py b/astropy/modeling/tests/test_separable.py\n",
    "FAIL_TO_PASS": '["astropy/modeling/tests/test_separable.py::test_separable[compound_model6-result6]"]',
    "PASS_TO_PASS": '["astropy/modeling/tests/test_separable.py::test_coord_matrix"]',
    "version": "4.3",
}


def test_instance_to_task() -> None:
    t = instance_to_task(INSTANCE, "test")
    assert t.task_id == INSTANCE["instance_id"] and t.source == "swebench"
    assert t.fail_to_pass[0].endswith("result6]") and len(t.pass_to_pass) == 1
    assert t.hidden.gold_patch == INSTANCE["patch"] and t.test_framework == "pytest"
    assert t.test_command[0] == "bash" and t.test_command[-1] == "_"
    assert t.public().is_public and "separability" in t.public().issue


def test_django_and_sympy_runners() -> None:
    assert instance_to_task({**INSTANCE, "repo": "django/django"}).test_framework == "django"
    assert instance_to_task({**INSTANCE, "repo": "sympy/sympy"}).test_framework == "sympy"


def test_predictions_format(tmp_path: Path) -> None:
    p = write_predictions([("a__b-1", "diff")], tmp_path / "p.jsonl", "gemma-swe/x")
    assert json.loads(p.read_text()) == {
        "instance_id": "a__b-1",
        "model_name_or_path": "gemma-swe/x",
        "model_patch": "diff",
    }


def test_harness_command(smoke_config, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    cfg = smoke_config("evaluation.benchmark=swebench", "evaluation.split=test")
    cmd = harness_command(cfg, tmp_path / "p.jsonl", "run1", ["a__b-1"])
    joined = " ".join(cmd)
    assert "swebench.harness.run_evaluation" in joined and "--split test" in joined
    assert "--run_id run1" in joined and cmd[-2:] == ["--instance_ids", "a__b-1"]


def test_collect_harness_reports(tmp_path: Path) -> None:
    d = tmp_path / "evaluation" / "run1" / "gemma-swe__x" / "a__b-1"
    d.mkdir(parents=True)
    (d / "report.json").write_text(
        json.dumps(
            {
                "a__b-1": {
                    "patch_successfully_applied": True,
                    "resolved": False,
                    "tests_status": {
                        "FAIL_TO_PASS": {"success": ["t1"], "failure": ["t2"]},
                        "PASS_TO_PASS": {"success": ["t3"], "failure": []},
                    },
                }
            }
        )
    )
    out = collect_harness_results(tmp_path, "run1", "gemma-swe/x")
    r = out["a__b-1"]
    assert not r.resolved and r.patch_applied and r.fail_to_pass == {"t1": True, "t2": False}
