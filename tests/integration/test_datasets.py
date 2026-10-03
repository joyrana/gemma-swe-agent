from __future__ import annotations

import json
from pathlib import Path

import pytest

from gemma_swe.datasets.leakage import EvalDenylist, patch_fingerprints, shingles
from gemma_swe.datasets.preprocessing import (
    BuildOptions,
    build_dataset,
    conversation,
    eligible_for_sft,
    examples_from_trajectory,
    load_sft_examples,
)
from gemma_swe.datasets.schema import CurriculumStage, SFTExample, Split, Task
from gemma_swe.datasets.splits import assert_disjoint, repo_split
from gemma_swe.datasets.trajectories import TrajectoryStore
from gemma_swe.datasets.versioning import ManifestError, verify_manifest
from gemma_swe.environment.task import load_tasks
from gemma_swe.experiments.runner import EvaluationRunner

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def collected(tmp_path_factory) -> Path:  # type: ignore[no-untyped-def]
    """Scripted rollouts on the training fixtures: 2 tasks × 3 samples."""
    from gemma_swe.config import load_config

    tmp = tmp_path_factory.mktemp("collect")
    cfg = load_config(
        ROOT / "configs" / "collect_smoke.yaml",
        [
            f"sandbox.workspace_root={tmp / 'ws'}",
            f"model.mock_script={ROOT / 'benchmarks/train/mock_scripts.json'}",
            f"evaluation.tasks_path={ROOT / 'benchmarks/train/tasks.jsonl'}",
        ],
    )
    out = EvaluationRunner(cfg, output_dir=tmp / "exp", split="train").run()
    return out.layout.trajectories


# ------------------------------------------------------------------ splits


def test_repo_split_deterministic_and_balanced() -> None:
    repos = [f"org/repo{i}" for i in range(2000)]
    splits = [repo_split(r) for r in repos]
    assert splits == [repo_split(r) for r in repos]
    frac_test = splits.count(Split.TEST) / len(repos)
    assert 0.07 < frac_test < 0.13
    assert repo_split("Org/Repo1") is repo_split("org/repo1")


def test_assert_disjoint() -> None:
    assert_disjoint([("a", Split.TRAIN), ("a", Split.TRAIN), ("b", Split.TEST)])
    with pytest.raises(ValueError, match="both"):
        assert_disjoint([("a", Split.TRAIN), ("A", Split.TEST)])


# ------------------------------------------------------------------ leakage


def test_patch_fingerprints_ignore_whitespace() -> None:
    a = "diff --git a/x b/x\n+    return a  +  b\n+    x = 1\n+    y = 2\n"
    b = "diff --git a/y b/y\n+return a + b\n+x = 1\n+y = 2\n"
    assert patch_fingerprints(a) == patch_fingerprints(b)


def test_denylist_catches_all_three_kinds(unit_tasks) -> None:  # type: ignore[no-untyped-def]
    deny = EvalDenylist.from_tasks(unit_tasks.values())
    same_repo = Task(task_id="x", repository="fixtures/minicalc", base_commit="HEAD", issue="other")
    assert any("repository" in v for v in deny.violations(same_repo))
    other = Task(task_id="y", repository="someone/else", base_commit="HEAD", issue="unrelated text")
    gold = unit_tasks["minicalc-mean"].hidden.gold_patch
    assert any("gold/test patch" in v for v in deny.violations(other, [gold]))
    copied_issue = Task(
        task_id="z",
        repository="someone/else",
        base_commit="HEAD",
        issue=unit_tasks["minicalc-slugify"].issue,
    )
    assert any("issue text" in v for v in deny.violations(copied_issue))
    assert deny.violations(other) == []


def test_shingles_short_text() -> None:
    assert shingles("a b") == {"a b"} and shingles("") == set()


# ------------------------------------------------------------------ examples


def test_examples_cover_every_stage_and_are_valid(collected: Path) -> None:
    trajs = TrajectoryStore(collected).load()
    good = next(t for t in trajs if t.trajectory_id.endswith("k0") and "camel" in t.trajectory_id)
    assert eligible_for_sft(good, BuildOptions()) is None
    exs = examples_from_trajectory(good, BuildOptions())
    assert {e.stage for e in exs} == set(CurriculumStage)
    for e in exs:
        SFTExample.model_validate_json(e.model_dump_json())
        text = json.dumps(e.messages)
        assert "test_snake_to_camel" not in text  # hidden test never appears
        assert "fail_to_pass" not in text
    a = next(e for e in exs if e.stage is CurriculumStage.A)
    assert json.loads(a.messages[-1]["content"]) == ["strutils/case.py"]
    d = [e for e in exs if e.stage is CurriculumStage.D]
    assert all("<action>" in e.messages[-1]["content"] for e in d)


def test_conversation_alternates_and_ends_with_assistant(collected: Path) -> None:
    traj = TrajectoryStore(collected).load()[0]
    conv = conversation(traj, 2000)
    assert conv[0]["role"] == "system" and conv[1]["role"] == "user"
    assert conv[-1]["role"] == "assistant"


def test_ineligible_reasons(collected: Path) -> None:
    trajs = TrajectoryStore(collected).load()
    k2 = [t for t in trajs if t.trajectory_id.endswith("__k2")]
    assert len(k2) == 2  # camel: wrong fix, pad: rewrites the test instead of the code
    assert all(eligible_for_sft(t, BuildOptions()) == "not resolved by hidden tests" for t in k2)


def test_sft_example_validation() -> None:
    with pytest.raises(ValueError, match="assistant"):
        SFTExample(
            example_id="e",
            stage="E",
            task_id="t",
            repository="r",
            trajectory_id="x",
            messages=[{"role": "user", "content": "a"}, {"role": "user", "content": "b"}],
        )


# ------------------------------------------------------------------ build + manifest


def test_build_dataset_and_verify(collected: Path, tmp_path: Path) -> None:
    eval_tasks = load_tasks(ROOT / "benchmarks/unit/tasks.jsonl")
    report = build_dataset([collected], eval_tasks, tmp_path / "ds", name="t", version="0.1.0")
    c = report.manifest.counts
    assert c["trajectories/total"] == 6 and c["trajectories/used"] == 2
    assert c["trajectories/dropped_leakage"] == 0
    assert set(report.excluded.values()) == {
        "duplicate (task, patch)",
        "not resolved by hidden tests",
    }
    verify_manifest(tmp_path / "ds")
    split = "train" if (tmp_path / "ds" / "train").exists() else "validation"
    exs = load_sft_examples(tmp_path / "ds", split, "ABCDE")
    assert len(exs) == sum(v for k, v in c.items() if k.startswith(f"{split}/"))


def test_build_is_deterministic(collected: Path, tmp_path: Path) -> None:
    a = build_dataset([collected], [], tmp_path / "a", name="t", version="0.1.0")
    b = build_dataset([collected], [], tmp_path / "b", name="t", version="0.1.0")
    assert {k: v.sha256 for k, v in a.manifest.files.items()} == {
        k: v.sha256 for k, v in b.manifest.files.items()
    }


def test_training_on_eval_repo_is_dropped(collected: Path, tmp_path: Path) -> None:
    """Pretend the training repo is also an evaluation repo: everything must be dropped."""
    trap = Task(task_id="trap", repository="fixtures/strutils", base_commit="HEAD", issue="x")
    report = build_dataset([collected], [trap], tmp_path / "ds", name="t", version="0.1.0")
    assert report.manifest.counts["trajectories/dropped_leakage"] == 6
    assert report.manifest.counts["trajectories/used"] == 0


def test_tampered_dataset_fails_verification(collected: Path, tmp_path: Path) -> None:
    build_dataset([collected], [], tmp_path / "ds", name="t", version="0.1.0")
    f = next((tmp_path / "ds").rglob("*.jsonl"))
    f.write_text(f.read_text() + "\n")
    with pytest.raises(ManifestError, match="changed"):
        verify_manifest(tmp_path / "ds")
    (tmp_path / "ds" / "extra.jsonl").write_text("{}\n")
    with pytest.raises(ManifestError, match="not in manifest"):
        verify_manifest(tmp_path / "ds")


def test_collect_refuses_eval_split() -> None:
    from click.testing import CliRunner

    from gemma_swe.cli import app

    r = CliRunner().invoke(
        app, ["collect", "--config", str(ROOT / "configs/smoke.yaml"), "--split", "test"]
    )
    assert r.exit_code == 1 and "leak" in r.output
