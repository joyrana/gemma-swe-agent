"""Append-only experiment registry (spec §30, §34).

Every run — completed, failed or interrupted — gets entries in
``<experiments>/registry.jsonl``. Nothing is ever deleted or rewritten, so the record of
which experiments were run (including unfavourable ones) cannot be quietly edited.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from gemma_swe.experiments.schema import ExperimentMetadata


class RegistryEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    experiment_id: str
    name: str
    tier: str
    status: Literal["started", "completed", "failed", "interrupted"]
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    ablation_id: str | None = None
    compare_against: str | None = None
    hypotheses: list[str] = Field(default_factory=list)
    git_commit: str
    git_dirty: bool
    config_fingerprint: str
    model: str
    dataset: str
    path: str
    n_tasks: int | None = None
    headline: dict[str, float | None] = Field(default_factory=dict)
    error: str | None = None


class ExperimentRegistry:
    def __init__(self, path: Path) -> None:
        self.path = path

    def record(
        self,
        meta: ExperimentMetadata,
        status: Literal["started", "completed", "failed", "interrupted"],
        *,
        path: Path,
        n_tasks: int | None = None,
        headline: dict[str, float | None] | None = None,
        error: str | None = None,
    ) -> RegistryEntry:
        entry = RegistryEntry(
            experiment_id=meta.experiment_id,
            name=meta.name,
            tier=meta.tier.value,
            status=status,
            ablation_id=meta.ablation_id,
            compare_against=meta.compare_against,
            hypotheses=[h.value for h in meta.hypotheses],
            git_commit=meta.git.commit,
            git_dirty=meta.git.dirty,
            config_fingerprint=meta.config_fingerprint,
            model=meta.model.name,
            dataset=f"{meta.dataset.name}@{meta.dataset.version}",
            path=str(path),
            n_tasks=n_tasks,
            headline=headline or {},
            error=error,
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(entry.model_dump_json() + "\n")
        return entry

    def entries(self) -> list[RegistryEntry]:
        if not self.path.exists():
            return []
        out = []
        for i, line in enumerate(self.path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                out.append(RegistryEntry.model_validate_json(line))
            except ValidationError as e:
                raise ValueError(f"{self.path}:{i}: corrupt registry entry: {e}") from e
        return out

    def latest(self) -> dict[str, RegistryEntry]:
        """Most recent entry per experiment id (a run that started but never finished shows
        as ``started``, which reports surface as interrupted)."""
        out: dict[str, RegistryEntry] = {}
        for e in self.entries():
            out[e.experiment_id] = e
        return out
