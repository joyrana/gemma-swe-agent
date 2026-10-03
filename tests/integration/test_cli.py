from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner

from gemma_swe import __version__
from gemma_swe.cli import EXIT_NOT_IMPLEMENTED, app

pytestmark = pytest.mark.integration


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def test_version(runner: CliRunner) -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_validate_ok(runner: CliRunner, config_dir: Path) -> None:
    result = runner.invoke(app, ["config", "validate", str(config_dir / "base.yaml")])
    assert result.exit_code == 0, result.output
    assert result.output.startswith("OK")


def test_validate_reports_field_on_error(runner: CliRunner, config_dir: Path) -> None:
    result = runner.invoke(
        app, ["config", "validate", str(config_dir / "base.yaml"), "--set", "agent.max_steps=-1"]
    )
    assert result.exit_code == 1
    assert "agent.max_steps" in result.output


def test_validate_missing_file(runner: CliRunner, tmp_path: Path) -> None:
    result = runner.invoke(app, ["config", "validate", str(tmp_path / "nope.yaml")])
    assert result.exit_code != 0
    assert "does not exist" in result.output


def test_show_outputs_resolved_yaml(runner: CliRunner, config_dir: Path) -> None:
    result = runner.invoke(app, ["config", "show", str(config_dir / "sft.yaml")])
    assert result.exit_code == 0
    assert "extends" not in result.output
    assert "stage: sft" in result.output


def test_ablations_table(runner: CliRunner, config_dir: Path) -> None:
    result = runner.invoke(
        app,
        [
            "config",
            "ablations",
            "--base",
            str(config_dir / "evaluation.yaml"),
            "--matrix",
            str(config_dir / "ablations.yaml"),
        ],
    )
    assert result.exit_code == 0, result.output
    for i in range(9):
        assert f"E{i} " in result.output


def test_experiment_init_then_validate(runner: CliRunner, config_dir: Path, tmp_path: Path) -> None:
    init = runner.invoke(
        app, ["experiment", "init", str(config_dir / "base.yaml"), "--output-dir", str(tmp_path)]
    )
    assert init.exit_code == 0, init.output
    exp_dir = init.output.strip()
    check = runner.invoke(app, ["experiment", "validate", exp_dir])
    assert check.exit_code == 0, check.output
    analyze = runner.invoke(app, ["analyze", "--experiment", exp_dir])
    assert analyze.exit_code == 0


def test_validate_rejects_non_experiment(runner: CliRunner, tmp_path: Path) -> None:
    result = runner.invoke(app, ["experiment", "validate", str(tmp_path)])
    assert result.exit_code == 1
    assert "missing file" in result.output


@pytest.mark.parametrize(
    "argv",
    [
        ["collect", "--dataset", "swebench"],
        ["evaluate", "--config", "c.yaml"],
        ["train", "sft", "--config", "c.yaml"],
        ["train", "preference", "--config", "c.yaml"],
        ["train", "rl", "--config", "c.yaml"],
    ],
)
def test_future_commands_refuse_honestly(runner: CliRunner, argv: list[str]) -> None:
    result = runner.invoke(app, argv)
    assert result.exit_code == EXIT_NOT_IMPLEMENTED
    assert "not implemented yet" in result.output
    assert "Nothing was run" in result.output


def test_run_single_task(runner: CliRunner, config_dir: Path, tmp_path: Path) -> None:
    bench = config_dir.parent / "benchmarks" / "unit"
    result = runner.invoke(
        app,
        [
            "run",
            "--task",
            str(bench / "tasks.jsonl"),
            "--task-id",
            "minicalc-mean",
            "--config",
            str(config_dir / "smoke.yaml"),
            "--set",
            f"sandbox.workspace_root={tmp_path / 'ws'}",
            "--set",
            f"model.mock_script={bench / 'mock_scripts.json'}",
            "--output-dir",
            str(tmp_path / "exp"),
        ],
    )
    assert result.exit_code == 0, result.output
    assert "minicalc-mean: SUCCESS" in result.output
    exp = next((tmp_path / "exp").iterdir())
    assert (exp / "patches" / "minicalc-mean.diff").read_text().startswith("diff --git")
    assert (exp / "logs" / "minicalc-mean" / "events.jsonl").exists()


def test_run_requires_task_id_for_many(runner: CliRunner, config_dir: Path) -> None:
    bench = config_dir.parent / "benchmarks" / "unit"
    result = runner.invoke(
        app,
        ["run", "--task", str(bench / "tasks.jsonl"), "--config", str(config_dir / "smoke.yaml")],
    )
    assert result.exit_code == 1 and "--task-id" in result.output
