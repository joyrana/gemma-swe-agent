"""Ablations, comparisons, error analysis, figures and paper population (Phases 8-10)."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path

import pytest

from gemma_swe.datasets.schema import (
    BudgetUsage,
    HiddenEval,
    Step,
    Task,
    TerminationReason,
    Trajectory,
)
from gemma_swe.evaluation.ablation import (
    load_ablations,
    missing_requirement,
    resolve_ablation,
    run_ablations,
)
from gemma_swe.evaluation.error_analysis import categorize
from gemma_swe.evaluation.metrics import TaskResult
from gemma_swe.reporting.comparison import compare_all, condition_mismatches, write_reports
from gemma_swe.reporting.paper import populate, replace_regions

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[2]
SUBSET = ["E0", "E1", "E8", "E8_no_repair_loop"]


@pytest.fixture(scope="module")
def ablations(tmp_path_factory):  # type: ignore[no-untyped-def]
    tmp = tmp_path_factory.mktemp("abl")
    runs, blocked, matrix = run_ablations(
        ROOT / "configs/smoke.yaml",
        ROOT / "configs/ablations.yaml",
        output_dir=tmp,
        only=SUBSET,
        overrides=[
            f"sandbox.workspace_root={tmp / 'ws'}",
            f"model.mock_script={ROOT / 'benchmarks/unit/mock_scripts.json'}",
            f"evaluation.tasks_path={ROOT / 'benchmarks/unit/tasks.jsonl'}",
            "evaluation.bootstrap_resamples=500",
        ],
    )
    comps = compare_all(matrix, runs, resamples=500)
    report = write_reports(tmp / "reports", matrix, runs, blocked, comps, tier_note="smoke")
    return tmp, runs, blocked, matrix, comps, report


def test_ablation_runs_and_tables(ablations) -> None:  # type: ignore[no-untyped-def]
    tmp, runs, _, _, comps, report = ablations
    assert set(runs) == set(SUBSET)
    md = report.read_text()
    assert "| E2 |" in md and "[RESULT_PENDING]" in md  # not-run rows stay pending
    by_id = {c.ablation_id: c for c in comps}
    assert by_id["E1"].status == "ok" and by_id["E1"].n_tasks == 3
    assert by_id["E8"].status == "not run"  # comparator E7 needs trained adapters
    assert by_id["E8_no_repair_loop"].baseline_id == "E8"
    assert by_id["E8_no_repair_loop"].condition_mismatches == []  # differs only in declared keys
    for f in ("ablation_results.csv", "ablation_comparisons.tex", "comparisons.json", "runs.json"):
        assert (tmp / "reports" / f).exists()


def test_holm_only_over_primary_matrix(ablations) -> None:  # type: ignore[no-untyped-def]
    comps = {c.ablation_id: c for c in ablations[4]}
    assert comps["E1"].p_holm is not None
    assert comps["E8_no_repair_loop"].p_holm is None


def test_condition_mismatch_detected(ablations, tmp_path) -> None:  # type: ignore[no-untyped-def]
    _, runs, *_ = ablations
    import shutil

    from gemma_swe.config import dump_config, load_config

    fake = tmp_path / "fake"
    shutil.copytree(runs["E1"], fake)
    cfg = load_config(fake / "config.yaml", ["agent.max_steps=7"])
    dump_config(cfg, fake / "config.yaml")
    spec = load_ablations(ROOT / "configs/ablations.yaml").get("E1")
    mism = condition_mismatches(runs["E0"], fake, [spec.overrides])
    assert any(m.startswith("agent.max_steps") for m in mism)


def test_requirements_block_real_models(tmp_path) -> None:  # type: ignore[no-untyped-def]
    m = load_ablations(ROOT / "configs/ablations.yaml")
    cfg = resolve_ablation(ROOT / "configs/evaluation.yaml", m.get("E2"))
    assert "blocked" in (missing_requirement(m.get("E2"), cfg) or "")
    assert missing_requirement(m.get("E0"), cfg) is None


# ------------------------------------------------------------------ error analysis

GOLD = "diff --git a/pkg/core.py b/pkg/core.py\n--- a/pkg/core.py\n+++ b/pkg/core.py\n@@ -1 +1 @@\n-a\n+b\n"
TASK = Task(
    task_id="t", repository="r", base_commit="HEAD", issue="i", hidden=HiddenEval(gold_patch=GOLD)
)


def _traj(
    patch: str = "",
    reads: tuple[str, ...] = (),
    reason: str = "SUCCESS",
    steps: int = 6,
    invalid: int = 0,
    plan_files: list[str] | None = None,
) -> Trajectory:
    now = datetime.now(UTC)
    s = [
        Step(index=i, stage="loop", action="read_file", input={"path": p}, started_at=now)
        for i, p in enumerate(reads)
    ]
    if plan_files is not None:
        s.append(
            Step(
                index=len(s),
                stage="plan",
                action="submit_plan",
                input={"plan": {"files_to_change": plan_files}},
                started_at=now,
            )
        )
    return Trajectory(
        trajectory_id="x",
        task=TASK.public(),
        config_fingerprint="f",
        model_name="m",
        agent_mode="structured",
        seed=0,
        steps=tuple(s),
        final_patch=patch,
        termination_reason=TerminationReason(reason),
        usage=BudgetUsage(steps=steps, invalid_actions=invalid),
        created_at=now,
    )


def _res(**kw) -> TaskResult:  # type: ignore[no-untyped-def]
    base = {
        "task_id": "t",
        "trajectory_id": "x",
        "status": "evaluated",
        "resolved": False,
        "termination_reason": "SUCCESS",
        "patch_applied": True,
    }
    return TaskResult(**{**base, **kw})


OTHER = GOLD.replace("pkg/core.py", "pkg/other.py")


@pytest.mark.parametrize(
    "traj,res,expected",
    [
        (_traj(GOLD), _res(integrity_violations=["TEST_SKIPPED:x"]), "reward_hacking"),
        (_traj(reason="TIMEOUT"), _res(), "timeout"),
        (_traj(reason="UNRECOVERABLE_ERROR"), _res(), "tool_misuse"),
        (_traj(steps=10, invalid=5, reads=("pkg/core.py",)), _res(), "tool_misuse"),
        (_traj(reason="GAVE_UP", reads=("pkg/core.py",)), _res(), "no_patch"),
        (_traj(OTHER), _res(), "repository_navigation"),
        (_traj(OTHER, reads=("pkg/core.py",)), _res(), "wrong_file"),
        (_traj(GOLD), _res(regression=True, pass_to_pass={"p": False}), "regression"),
        (_traj(GOLD), _res(patch_applied=False), "test_failure"),
        (_traj(OTHER, reads=("pkg/core.py",), plan_files=["pkg/other.py"]), _res(), "wrong_file"),
        (
            _traj(GOLD, plan_files=["pkg/core.py"]),
            _res(fail_to_pass={"f": False}),
            "wrong_implementation",
        ),
    ],
)
def test_categorize(traj, res, expected) -> None:  # type: ignore[no-untyped-def]
    label = categorize(TASK, traj, res)
    assert label is not None and label.primary == expected, label


def test_wrong_diagnosis_as_secondary() -> None:
    label = categorize(
        TASK, _traj(OTHER, reads=("pkg/core.py",), plan_files=["pkg/other.py"]), _res()
    )
    assert "wrong_diagnosis" in label.secondary


def test_resolved_or_pending_not_categorized() -> None:
    assert categorize(TASK, _traj(GOLD), _res(resolved=True)) is None
    assert categorize(TASK, _traj(GOLD), _res(status="pending", resolved=None)) is None


# ------------------------------------------------------------------ paper


PAPER = """# Paper

Prose that must survive.

<!-- BEGIN:results -->
old
<!-- END:results -->

<!-- BEGIN:ablations -->
old
<!-- END:ablations -->
"""


def test_replace_regions_keeps_prose() -> None:
    new, done = replace_regions(PAPER, {"results": "NEW TABLE"})
    assert "Prose that must survive." in new and "NEW TABLE" in new and done == ["results"]
    assert new.count("old") == 1


def test_paper_excludes_smoke_runs(ablations, tmp_path) -> None:  # type: ignore[no-untyped-def]
    tmp = ablations[0]
    paper = tmp_path / "paper.md"
    paper.write_text(PAPER)
    upd = populate(
        paper, tmp / "reports", ROOT / "configs/ablations.yaml", figures_dir=tmp_path / "f"
    )
    text = paper.read_text()
    assert not upd.included and set(upd.excluded) == set(SUBSET)
    assert not re.search(r"\d+\.\d%", text)  # no smoke numbers leaked into the paper
    assert not (tmp_path / "f").exists()


def test_paper_preview_includes_everything(ablations, tmp_path) -> None:  # type: ignore[no-untyped-def]
    tmp = ablations[0]
    paper = tmp_path / "paper.md"
    paper.write_text(PAPER)
    upd = populate(
        paper,
        tmp / "reports",
        ROOT / "configs/ablations.yaml",
        preview=True,
        figures_dir=tmp_path / "figs",
        task_files=[ROOT / "benchmarks/unit/tasks.jsonl"],
    )
    assert paper.read_text() == PAPER  # the real paper is untouched
    preview = (tmp_path / "paper.preview.md").read_text()
    assert preview.startswith("> **PREVIEW") and re.search(r"\d+\.\d%", preview)
    assert {Path(f).name for f in upd.figures} >= {"resolution.png", "efficiency.png", "errors.png"}


def test_runs_json_roundtrip(ablations) -> None:  # type: ignore[no-untyped-def]
    data = json.loads((ablations[0] / "reports" / "runs.json").read_text())
    assert set(SUBSET) <= set(data)
