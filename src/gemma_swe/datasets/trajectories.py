"""Trajectory storage: append-only JSONL, validated on read (spec §10).

Successful *and* failed trajectories are kept (research spec §5: never report only
successes). Corrupt lines are reported with their line number, never silently skipped.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from pydantic import ValidationError

from gemma_swe.datasets.schema import Trajectory


class CorruptTrajectoryError(Exception):
    pass


class TrajectoryStore:
    def __init__(self, path: Path) -> None:
        self.path = path

    def append(self, trajectory: Trajectory) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(trajectory.model_dump_json() + "\n")

    def __iter__(self) -> Iterator[Trajectory]:
        if not self.path.exists():
            return
        with self.path.open() as f:
            for lineno, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    yield Trajectory.model_validate_json(line)
                except ValidationError as e:
                    raise CorruptTrajectoryError(f"{self.path}:{lineno}: {e}") from e

    def load(self) -> list[Trajectory]:
        return list(self)

    def by_task(self) -> dict[str, list[Trajectory]]:
        out: dict[str, list[Trajectory]] = {}
        for t in self:
            out.setdefault(t.task.task_id, []).append(t)
        return out

    def split_by_outcome(self) -> tuple[list[Trajectory], list[Trajectory], list[Trajectory]]:
        """(resolved, unresolved, unevaluated)."""
        ok: list[Trajectory] = []
        bad: list[Trajectory] = []
        unknown: list[Trajectory] = []
        for t in self:
            (ok if t.resolved else unknown if t.resolved is None else bad).append(t)
        return ok, bad, unknown
