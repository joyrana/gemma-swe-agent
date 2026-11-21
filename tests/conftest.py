from __future__ import annotations

import subprocess
import tarfile
from collections.abc import Callable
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


# ----------------------------------------------------------------------------- kaggle track

KAGGLE_BASE_FILES = {
    "pkg/__init__.py": "from pkg.core import clamp, greet\n",
    "pkg/core.py": (
        "def clamp(x, lo, hi):\n"
        "    return x\n"
        "\n"
        "\n"
        "def greet(name):\n"
        "    return 'hi ' + name\n"
        "\n"
        "\n"
        "def other():\n"
        "    return x\n"
        + "".join(f"\n\ndef filler_{i}():\n    return {i}\n" for i in range(60))
        + "\n\ndef tail():\n    return 'end'"  # no trailing newline
    ),
    "tests/test_core.py": "from pkg import clamp\n\n\ndef test_clamp():\n    assert clamp(1, 0, 2) == 1\n",
}


def _kgit(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout


def make_kaggle_repo(tmp: Path) -> tuple[Path, str, str]:
    """Repo with a base commit; returns (repo, source patch, test patch)."""
    repo = tmp / "repo"
    for rel, text in KAGGLE_BASE_FILES.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text)
    _kgit(repo, "init", "-q")
    _kgit(repo, "-c", "user.email=t@t", "-c", "user.name=t", "add", "-A")
    _kgit(repo, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "base")
    core = repo / "pkg" / "core.py"
    text = core.read_text()
    text = text.replace(
        "def clamp(x, lo, hi):\n    return x\n",
        "def clamp(x, lo, hi):\n    return max(lo, min(x, hi))\n",
    )
    text = text.replace("def other():\n    return x\n", "def other():\n    return clamp(0, 0, 0)\n")
    text = text.replace("return 'end'", "return 'END'\n")
    core.write_text(text)
    (repo / "pkg" / "extra.py").write_text("VALUE = 1\n")
    patch = _kgit(repo, "diff", "--", "pkg/core.py")
    _kgit(repo, "add", "-N", "pkg/extra.py")
    patch = _kgit(repo, "diff", "--", "pkg")
    (repo / "tests" / "test_core.py").write_text(
        KAGGLE_BASE_FILES["tests/test_core.py"]
        + "\n\ndef test_clamp_hi():\n    assert clamp(5, 0, 2) == 2\n"
    )
    test_patch = _kgit(repo, "diff", "--", "tests")
    _kgit(repo, "checkout", "-q", "--", ".")
    (repo / "pkg" / "extra.py").unlink()
    _kgit(repo, "reset", "-q")
    return repo, patch, test_patch


def make_kaggle_tgz(repo: Path, dest: Path, prefix: str = "workspace") -> Path:
    with tarfile.open(dest, "w:gz") as tf:
        tf.add(repo, arcname=prefix)
    return dest


@pytest.fixture
def kaggle_demo_repo(tmp_path: Path) -> tuple[Path, str, str]:
    """Tiny repo at its base commit plus a reference patch and a test patch (real git diffs)."""
    return make_kaggle_repo(tmp_path)


@pytest.fixture
def make_tgz() -> Callable[..., Path]:
    return make_kaggle_tgz
