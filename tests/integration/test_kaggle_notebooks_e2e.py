"""The Kaggle notebooks end to end on CPU: as modules, and through the pasteable bootstrap cell."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS = REPO_ROOT / "competition" / "notebooks"


def _load(name: str) -> ModuleType:
    path = NOTEBOOKS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"notebook_{name}", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _competition(tmp_path: Path, repo: Path, patch: str, test_patch: str, make_tgz: Any) -> Path:
    comp = tmp_path / "competition"
    (comp / "snapshots").mkdir(parents=True)
    rows = []
    for i in range(8):
        iid = f"demo_{i}"
        make_tgz(repo, comp / "snapshots" / f"{iid}.tgz")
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
    (comp / "tasks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return comp


def test_build_sft_notebook(
    tmp_path: Path, kaggle_demo_repo: tuple[Path, str, str], make_tgz: Any
) -> None:
    nb = _load("02_build_sft_data")
    comp = _competition(tmp_path, *kaggle_demo_repo, make_tgz)
    out = tmp_path / "sft"
    sizes = nb.main(nb.Config(competition_dir=comp, out_dir=out))
    assert sizes["train"] >= 1 and sum(sizes.values()) == 7  # 8 tasks, 1 test-only skipped
    first = json.loads((out / "train.jsonl").read_text().splitlines()[0])
    assert first["messages"][0]["role"] == "system"


def test_package_notebook_through_bootstrap_cell(tmp_path: Path) -> None:
    """The exact one-line cell pasted into Kaggle, run in a fresh interpreter."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    try:
        import build_kaggle_bootstrap
    finally:
        sys.path.pop(0)
    cell = build_kaggle_bootstrap.cell("06_package.py")
    out = tmp_path / "working"
    env = {
        **os.environ,
        "GEMMA_SWE_SUBMIT": "e4b0",
        "GEMMA_SWE_OUT_DIR": str(out),
        "GEMMA_SWE_INPUT_ROOT": str(tmp_path / "no-inputs"),
    }
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, "-c", cell], env=env, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "submission.zip = submission_e4b0.zip" in result.stdout
    assert sorted(p.name for p in out.glob("*.zip")) == [
        "submission.zip",
        "submission_31b.zip",
        "submission_e4b.zip",
        "submission_e4b0.zip",
    ]
    with zipfile.ZipFile(out / "submission.zip") as zf:
        assert "thinking_budget: 0" in zf.read("configs/sampling.yaml").decode()
