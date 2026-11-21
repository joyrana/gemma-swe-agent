"""Competition task records (``tasks.jsonl``) and repository snapshots (``snapshots/*.tgz``)."""

from __future__ import annotations

import hashlib
import json
import tarfile
from collections.abc import Iterable
from pathlib import Path, PurePosixPath

from pydantic import BaseModel, ConfigDict

from gemma_swe.kaggle.patches import parse_patch

_TEST_DIRS = ("tests", "test", "testing")


class KaggleTask(BaseModel):
    model_config = ConfigDict(extra="ignore")

    instance_id: str
    repo: str
    base_commit: str
    problem_statement: str
    hints_text: str = ""
    patch: str = ""
    test_patch: str = ""
    created_at: str = ""

    @property
    def test_files(self) -> list[str]:
        return [f.path for f in parse_patch(self.test_patch) if not f.is_deleted]

    @property
    def source_files(self) -> list[str]:
        return [f.path for f in parse_patch(self.patch)]


def load_tasks(path: Path) -> list[KaggleTask]:
    out: list[KaggleTask] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(KaggleTask.model_validate(json.loads(line)))
    return out


def is_test_path(path: str) -> bool:
    p = PurePosixPath(path)
    return (
        p.name.startswith("test_")
        or p.name.endswith("_test.py")
        or any(part in _TEST_DIRS for part in p.parts[:-1])
    )


def holdout_split(
    tasks: Iterable[KaggleTask], fraction: float = 0.15, salt: str = "gemma-swe"
) -> tuple[list[KaggleTask], list[KaggleTask]]:
    """Deterministic (hash-based) train / validation split by ``instance_id``."""
    train: list[KaggleTask] = []
    val: list[KaggleTask] = []
    for t in tasks:
        h = int(hashlib.sha256(f"{salt}:{t.instance_id}".encode()).hexdigest()[:8], 16)
        (val if h / 0xFFFFFFFF < fraction else train).append(t)
    return train, val


class Snapshot:
    """Read-only view of a ``snapshots/<instance_id>.tgz`` working tree (no extraction).

    The archive holds a git repository frozen at ``base_commit``. Only regular files outside
    ``.git`` are exposed, keyed by their path relative to the repository root.
    """

    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files

    @classmethod
    def from_tgz(cls, path: Path, max_file_bytes: int = 2_000_000) -> Snapshot:
        with tarfile.open(path, "r:*") as tf:
            members = [m for m in tf.getmembers() if m.isfile()]
            prefix = _repo_prefix([m.name for m in tf.getmembers()])
            files: dict[str, bytes] = {}
            for m in members:
                name = m.name[2:] if m.name.startswith("./") else m.name
                if prefix:
                    if not name.startswith(prefix):
                        continue
                    name = name[len(prefix) :]
                if (
                    not name
                    or name == ".git"
                    or name.startswith(".git/")
                    or m.size > max_file_bytes
                ):
                    continue
                fh = tf.extractfile(m)
                if fh is not None:
                    files[name] = fh.read()
        return cls(files)

    def text(self, path: str) -> str | None:
        raw = self.files.get(path)
        if raw is None:
            return None
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return None

    def python_files(self) -> list[str]:
        return sorted(p for p in self.files if p.endswith(".py"))

    def layout(self, max_entries: int = 200, max_depth: int = 3) -> str:
        """Approximation of the harness's workspace listing (``find . -maxdepth 3``)."""
        prune = {"docs", "docs_src", "tests", "examples", "benchmarks"}
        entries: set[str] = set()
        for path in self.files:
            parts = PurePosixPath(path).parts
            if any(
                p.startswith(".") or p == "__pycache__" or p.endswith(".egg-info") for p in parts
            ):
                continue
            if path.endswith(".pyc"):
                continue
            limit = 1 if parts[0] in prune else max_depth
            for depth in range(1, min(len(parts), limit) + 1):
                entries.add("/".join(parts[:depth]))
        ordered = sorted(entries, key=lambda e: (e.count("/"), e))[:max_entries]
        return "\n".join(f"./{e}" for e in sorted(ordered))


def _repo_prefix(names: list[str]) -> str:
    """Directory inside the archive that holds the repository root ('' when at top level)."""
    norm = [n[2:] if n.startswith("./") else n for n in names]
    norm = [n for n in norm if n and n != "."]
    heads = [n[: -len(".git/HEAD")] for n in norm if n.endswith(".git/HEAD")]
    if heads:
        return min(heads, key=len)
    tops = {n.split("/", 1)[0] for n in norm}
    if len(tops) == 1:
        only = next(iter(tops))
        if any(n.startswith(only + "/") for n in norm):
            return only + "/"
    return ""
