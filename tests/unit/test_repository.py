from __future__ import annotations

import os
from pathlib import Path

import pytest

from gemma_swe.environment.repository import (
    PathViolation,
    Workspace,
    WorkspaceError,
    paths_in_patch,
)

GOOD_PATCH = """\
diff --git a/minicalc/stats.py b/minicalc/stats.py
--- a/minicalc/stats.py
+++ b/minicalc/stats.py
@@ -5,7 +5,7 @@
     \"\"\"Arithmetic mean of a non-empty list.\"\"\"
     if not xs:
         raise ValueError("mean() of empty list")
-    return sum(xs) / (len(xs) - 1)
+    return sum(xs) / len(xs)


 def median(xs: list[float]) -> float:
"""


def test_fixture_snapshot_is_deterministic(tmp_path: Path, unit_tasks, unit_bench: Path) -> None:
    t = unit_tasks["minicalc-mean"]
    a = Workspace.prepare(t, tmp_path / "a", source_base=unit_bench)
    b = Workspace.prepare(t, tmp_path / "b", source_base=unit_bench)
    assert a.base_commit == b.base_commit and len(a.base_commit) == 40


@pytest.mark.parametrize(
    "bad",
    [
        "/etc/passwd",
        "../outside.txt",
        "minicalc/../../x",
        ".git/config",
        ".env",
        "deep/.ssh/id_rsa",
    ],
)
def test_path_guards(workspace: Workspace, bad: str) -> None:
    with pytest.raises(PathViolation):
        workspace.resolve(bad)


def test_symlink_escape_blocked(workspace: Workspace, tmp_path: Path) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("s3cret")
    os.symlink(secret, workspace.root / "link.txt")
    with pytest.raises(PathViolation, match="outside"):
        workspace.resolve("link.txt")


def test_apply_patch_and_diff(workspace: Workspace) -> None:
    assert workspace.apply_patch(GOOD_PATCH) == ["minicalc/stats.py"]
    diff = workspace.diff()
    assert "+    return sum(xs) / len(xs)" in diff


def test_bad_patch_rejected(workspace: Workspace) -> None:
    with pytest.raises(WorkspaceError, match="does not apply"):
        workspace.apply_patch(GOOD_PATCH.replace("(len(xs) - 1)", "(len(ys) - 1)"))


def test_patch_touching_git_internals_rejected(workspace: Workspace) -> None:
    evil = GOOD_PATCH.replace("minicalc/stats.py", ".git/hooks/pre-commit")
    with pytest.raises(PathViolation):
        workspace.apply_patch(evil)


def test_diff_includes_new_files_but_not_scratch(workspace: Workspace) -> None:
    (workspace.root / "new_module.py").write_text("x = 1\n")
    scratch = workspace.root / workspace.scratch_dir
    scratch.mkdir()
    (scratch / "repro.py").write_text("print(1)\n")
    diff = workspace.diff()
    assert "new_module.py" in diff
    assert "repro.py" not in diff
    assert "repro.py" in workspace.diff(include_scratch=True)


def test_reset_restores_base(workspace: Workspace) -> None:
    workspace.apply_patch(GOOD_PATCH)
    (workspace.root / "junk.txt").write_text("x")
    workspace.reset()
    assert workspace.diff() == ""


def test_paths_in_patch() -> None:
    assert paths_in_patch(GOOD_PATCH) == ["minicalc/stats.py"]


def test_untrusted_git_config_hooks_not_executed(tmp_path: Path) -> None:
    """A repository whose own config tries to run code must not execute it."""
    from gemma_swe.datasets.schema import Task
    from gemma_swe.environment.repository import git

    src = tmp_path / "evil"
    src.mkdir()
    git(["init", "-q"], src)
    (src / "a.txt").write_text("a\n")
    git(["add", "."], src)
    git(["-c", "user.email=a@b", "-c", "user.name=a", "commit", "-qm", "x"], src)
    marker = tmp_path / "pwned"
    git(["config", "core.fsmonitor", f"touch {marker}"], src)
    task = Task(
        task_id="evil", repository="evil", repo_source=str(src), base_commit="HEAD", issue="x"
    )
    ws = Workspace.prepare(task, tmp_path / "ws")
    ws.diff()
    ws.git("status")
    assert not marker.exists()
