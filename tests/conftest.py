from __future__ import annotations

import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from gemma_swe.datasets.schema import Task

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture
def config_dir() -> Path:
    return CONFIG_DIR


@pytest.fixture
def git_repo(tmp_path: Path) -> Path:
    """A throwaway git repo with one commit, for provenance tests."""
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)

    git("init", "-q", "-b", "main")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")
    (repo / "README.md").write_text("x\n")
    git("add", ".")
    git("commit", "-q", "-m", "init")
    return repo


UNIT_BENCH = REPO_ROOT / "benchmarks" / "unit"


@pytest.fixture
def unit_bench() -> Path:
    return UNIT_BENCH


@pytest.fixture
def unit_tasks() -> dict[str, Task]:
    from gemma_swe.environment.task import load_tasks

    return {t.task_id: t for t in load_tasks(UNIT_BENCH / "tasks.jsonl")}


@pytest.fixture
def smoke_config(tmp_path: Path):  # type: ignore[no-untyped-def]
    """Factory: smoke config with workspaces under tmp_path plus extra overrides."""
    from gemma_swe.config import load_config

    def make(*overrides: str):  # type: ignore[no-untyped-def]
        return load_config(
            CONFIG_DIR / "smoke.yaml",
            [
                f"sandbox.workspace_root={tmp_path / 'ws'}",
                f"model.mock_script={UNIT_BENCH / 'mock_scripts.json'}",
                *overrides,
            ],
        )

    return make


@pytest.fixture
def workspace(tmp_path: Path, unit_tasks):  # type: ignore[no-untyped-def]
    from gemma_swe.environment.repository import Workspace

    ws = Workspace.prepare(
        unit_tasks["minicalc-mean"],
        tmp_path / "ws",
        denied_globs=(".env", "**/.ssh/**"),
        source_base=UNIT_BENCH,
    )
    yield ws
    ws.destroy()
