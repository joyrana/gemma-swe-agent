from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from gemma_swe.cli import app

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
SUBMISSION = ROOT / "competition" / "submission"


def test_kaggle_validate_shipped_submission() -> None:
    result = CliRunner().invoke(app, ["kaggle", "validate", str(SUBMISSION)])
    assert result.exit_code == 0, result.output
    assert result.output.startswith("OK")
    assert "small-model prize eligible: True" in result.output


def test_kaggle_package_with_model_override(tmp_path: Path) -> None:
    out = tmp_path / "submission.zip"
    result = CliRunner().invoke(
        app,
        [
            "kaggle",
            "package",
            str(SUBMISSION),
            "--output",
            str(out),
            "--model",
            "gemma-4-31b-it-qat-w4a16-ct",
        ],
    )
    assert result.exit_code == 0, result.output
    with zipfile.ZipFile(out) as zf:
        assert "agent.yaml" in zf.namelist()
        assert "gemma-4-31b-it-qat-w4a16-ct" in zf.read("agent.yaml").decode()


def test_kaggle_package_rejects_unknown_model(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        app,
        ["kaggle", "package", str(SUBMISSION), "--output", str(tmp_path / "s.zip"), "--model", "x"],
    )
    assert result.exit_code == 1
    assert "INVALID" in result.output


def test_kaggle_synth_end_to_end(
    tmp_path: Path, kaggle_demo_repo: tuple[Path, str, str], make_tgz: Any
) -> None:
    repo, patch, test_patch = kaggle_demo_repo
    snaps = tmp_path / "snapshots"
    snaps.mkdir()
    tasks = tmp_path / "tasks.jsonl"
    rows = []
    for i in range(6):
        iid = f"demo_{i}"
        make_tgz(repo, snaps / f"{iid}.tgz")
        rows.append(
            {
                "instance_id": iid,
                "repo": "acme/demo",
                "base_commit": "0" * 40,
                "problem_statement": "clamp ignores bounds",
                "hints_text": "",
                "patch": patch if i else test_patch,  # demo_0 only touches tests: skipped
                "test_patch": test_patch,
                "created_at": "2026-01-01T00:00:00Z",
            }
        )
    tasks.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "sft"
    result = CliRunner().invoke(
        app,
        [
            "kaggle",
            "synth",
            "--tasks",
            str(tasks),
            "--snapshots",
            str(snaps),
            "--submission",
            str(SUBMISSION),
            "--output",
            str(out),
            "--holdout",
            "0.0",
        ],
    )
    assert result.exit_code == 0, result.output
    lines = (out / "train.jsonl").read_text().splitlines()
    assert len(lines) == 5
    rec = json.loads(lines[0])
    system = rec["messages"][0]["content"]
    assert "clamp ignores bounds" in system and "{problem_description}" not in system
    assert "Time allowance: 4.5 minutes" in rec["messages"][1]["content"]
    assert "Code Intelligence" not in rec["messages"][1]["content"]  # graph tools not declared
