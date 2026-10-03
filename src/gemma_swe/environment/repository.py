"""Task workspaces: an isolated git checkout per task attempt.

Security notes (see SECURITY.md):

* We always *clone* (never operate in a user's checkout), so ``.git/config`` is ours, not the
  untrusted repository's. Every git invocation additionally disables hooks and fsmonitor,
  ignores system/global config, and never prompts for credentials — closing the known
  "git config executes code" vectors.
* All agent-supplied paths go through ``resolve`` which rejects absolute paths, ``..``
  traversal, symlink escapes, ``.git`` internals, and the configured credential deny-list.
"""

from __future__ import annotations

import fnmatch
import os
import re
import shutil
import subprocess
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from gemma_swe.datasets.schema import Task

_GIT_SAFE_CONFIG = (
    "-c",
    "core.hooksPath=/dev/null",
    "-c",
    "core.fsmonitor=false",
    "-c",
    "core.sshCommand=false",
    "-c",
    "credential.helper=",
    "-c",
    "protocol.ext.allow=never",
    "-c",
    "advice.detachedHead=false",
    "-c",
    "init.defaultBranch=main",
)
# Fixed identity/dates make fixture snapshots produce identical commit SHAs everywhere.
_DETERMINISTIC_COMMIT_ENV = {
    "GIT_AUTHOR_NAME": "gemma-swe",
    "GIT_AUTHOR_EMAIL": "fixtures@gemma-swe.invalid",
    "GIT_COMMITTER_NAME": "gemma-swe",
    "GIT_COMMITTER_EMAIL": "fixtures@gemma-swe.invalid",
    "GIT_AUTHOR_DATE": "2026-01-01T00:00:00+00:00",
    "GIT_COMMITTER_DATE": "2026-01-01T00:00:00+00:00",
}
ALWAYS_DENIED = (".git", ".git/**", "**/.git/**")
_DIFF_PATH_RE = re.compile(r"^(?:\+\+\+|---) (?:[ab]/)?(.+?)\s*$", re.MULTILINE)
_DIFF_GIT_RE = re.compile(r"^diff --git a/(\S+) b/(\S+)", re.MULTILINE)


class WorkspaceError(Exception):
    pass


class PathViolation(WorkspaceError):
    """An agent tried to touch a path outside its permitted area."""


def git(args: Sequence[str], cwd: Path, *, env: dict[str, str] | None = None) -> str:
    full_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(cwd),  # no user ~/.gitconfig, no credential stores
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_TERMINAL_PROMPT": "0",
        "LANG": "C.UTF-8",
        **(env or {}),
    }
    proc = subprocess.run(
        ["git", *_GIT_SAFE_CONFIG, *args],
        cwd=cwd,
        env=full_env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if proc.returncode != 0:
        raise WorkspaceError(f"git {' '.join(args[:3])} failed: {proc.stderr.strip()[:2000]}")
    return proc.stdout


def matches_any(path: str, patterns: Sequence[str]) -> bool:
    """Glob match where a leading ``**/`` also matches at the repository root."""
    for pattern in patterns:
        if fnmatch.fnmatchcase(path, pattern):
            return True
        if pattern.startswith("**/") and fnmatch.fnmatchcase(path, pattern[3:]):
            return True
    return False


def paths_in_patch(patch: str) -> list[str]:
    paths: set[str] = set()
    for a, b in _DIFF_GIT_RE.findall(patch):
        paths.update((a, b))
    for p in _DIFF_PATH_RE.findall(patch):
        if p != "/dev/null":
            paths.add(p)
    return sorted(paths)


@dataclass
class Workspace:
    root: Path
    base_commit: str
    denied_globs: tuple[str, ...]
    scratch_dir: str = ".agent_scratch"

    # ------------------------------------------------------------------ creation

    @classmethod
    def prepare(
        cls,
        task: Task,
        workspaces_dir: Path,
        *,
        denied_globs: Sequence[str] = (),
        scratch_dir: str = ".agent_scratch",
        source_base: Path | None = None,
    ) -> Workspace:
        if not task.repo_source:
            raise WorkspaceError(f"task {task.task_id} has no repo_source")
        workspaces_dir.mkdir(parents=True, exist_ok=True)
        dest = (workspaces_dir / f"{task.task_id}-{uuid.uuid4().hex[:8]}").resolve()
        source = task.repo_source
        local = Path(source) if source_base is None else source_base / source
        if local.is_dir() and not (local / ".git").exists():
            _snapshot_fixture(local, dest)
        else:
            src = str(local) if local.exists() else source
            dest.parent.mkdir(parents=True, exist_ok=True)
            git(["clone", "--quiet", "--no-hardlinks", src, str(dest)], workspaces_dir)
        if task.base_commit != "HEAD":
            git(["checkout", "--quiet", "--force", task.base_commit], dest)
        resolved = git(["rev-parse", "HEAD"], dest).strip()
        ws = cls(dest, resolved, (*ALWAYS_DENIED, *denied_globs), scratch_dir)
        exclude = dest / ".git" / "info" / "exclude"
        exclude.parent.mkdir(parents=True, exist_ok=True)
        with exclude.open("a") as f:
            f.write(f"\n{scratch_dir}/\n")
        return ws

    def destroy(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    # ------------------------------------------------------------------ paths

    def resolve(self, rel: str, *, must_exist: bool = False) -> Path:
        if not rel or rel.strip() in (".", ""):
            return self.root
        posix = PurePosixPath(rel.replace("\\", "/"))
        if posix.is_absolute():
            raise PathViolation(f"absolute paths are not allowed: {rel}")
        if ".." in posix.parts:
            raise PathViolation(f"path traversal is not allowed: {rel}")
        normalized = str(posix)
        if matches_any(normalized, self.denied_globs):
            raise PathViolation(f"access to {rel} is denied by sandbox policy")
        full = (self.root / normalized).resolve()
        if not full.is_relative_to(self.root):
            raise PathViolation(f"path resolves outside the workspace: {rel}")
        if must_exist and not full.exists():
            raise WorkspaceError(f"no such file or directory: {rel}")
        return full

    def relative(self, path: Path) -> str:
        return path.resolve().relative_to(self.root).as_posix()

    def validate_patch_paths(self, patch: str) -> list[str]:
        paths = paths_in_patch(patch)
        if not paths:
            raise WorkspaceError("patch contains no file headers")
        for p in paths:
            self.resolve(p)
        return paths

    # ------------------------------------------------------------------ git operations

    def git(self, *args: str) -> str:
        return git(list(args), self.root)

    def apply_patch(self, patch: str) -> list[str]:
        paths = self.validate_patch_paths(patch)
        if not patch.endswith("\n"):
            patch += "\n"
        tmp = self.root / ".git" / f"agent-{uuid.uuid4().hex[:8]}.patch"
        tmp.write_text(patch)
        last: WorkspaceError | None = None
        try:
            for flags in (["--recount"], ["--recount", "--3way"]):
                try:
                    self.git("apply", "--check", "--whitespace=nowarn", *flags, str(tmp))
                    self.git("apply", "--whitespace=nowarn", *flags, str(tmp))
                    return paths
                except WorkspaceError as e:
                    last = e
            raise WorkspaceError(f"patch does not apply: {last}")
        finally:
            tmp.unlink(missing_ok=True)

    def diff(self, *, include_scratch: bool = False) -> str:
        """Unified diff of everything changed since the base commit (incl. new files)."""
        self.git("add", "--all", "--intent-to-add")
        if include_scratch and (self.root / self.scratch_dir).exists():
            self.git("add", "--force", "--intent-to-add", self.scratch_dir)
        excludes = [] if include_scratch else [f":(exclude){self.scratch_dir}"]
        out = self.git(
            "diff", "--no-color", "--no-ext-diff", self.base_commit, "--", ".", *excludes
        )
        self.git("reset", "--quiet")
        return out

    def changed_files(self) -> list[str]:
        return paths_in_patch(self.diff())

    def reset(self) -> None:
        self.git("reset", "--quiet", "--hard", self.base_commit)
        self.git("clean", "--quiet", "-fdx")


def _snapshot_fixture(source: Path, dest: Path) -> None:
    """Copy a plain directory and commit it with a deterministic identity and timestamp."""
    shutil.copytree(
        source, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache")
    )
    git(["init", "--quiet"], dest)
    git(["add", "--all"], dest)
    git(
        ["commit", "--quiet", "--no-gpg-sign", "-m", "fixture snapshot"],
        dest,
        env=_DETERMINISTIC_COMMIT_ENV,
    )
