"""On-disk layout of an experiment directory (spec §21) and its validation.

experiments/<experiment-id>/
    config.yaml        fully resolved config (no `extends`)
    metadata.json      ExperimentMetadata
    metrics.json       MetricsRecord
    trajectory.jsonl   one trajectory per line (Phase 1+)
    logs/ checkpoints/ patches/ reports/
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from pydantic import ValidationError

from gemma_swe.config import Config, dump_config
from gemma_swe.experiments.environment import capture_git, capture_hardware, capture_software
from gemma_swe.experiments.schema import (
    DatasetInfo,
    ExperimentMetadata,
    MetricsRecord,
    ModelInfo,
    experiment_id_for,
)

REQUIRED_FILES = ("config.yaml", "metadata.json", "metrics.json", "trajectory.jsonl")
REQUIRED_DIRS = ("logs", "checkpoints", "patches", "reports")


class IncompleteExperimentError(Exception):
    """An experiment directory is missing provenance or has malformed artifacts."""


@dataclass(frozen=True)
class ExperimentLayout:
    root: Path

    @property
    def config(self) -> Path:
        return self.root / "config.yaml"

    @property
    def metadata(self) -> Path:
        return self.root / "metadata.json"

    @property
    def metrics(self) -> Path:
        return self.root / "metrics.json"

    @property
    def trajectories(self) -> Path:
        return self.root / "trajectory.jsonl"

    def subdir(self, name: str) -> Path:
        if name not in REQUIRED_DIRS:
            raise ValueError(f"unknown experiment subdirectory {name!r}")
        return self.root / name

    def create(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        for d in REQUIRED_DIRS:
            (self.root / d).mkdir(exist_ok=True)
        self.trajectories.touch(exist_ok=True)


def build_metadata(
    config: Config,
    *,
    command: list[str] | None = None,
    repo_root: Path | None = None,
    now: datetime | None = None,
) -> ExperimentMetadata:
    exp = config.experiment
    split = config.evaluation.split if config.training.stage == "none" else "train"
    return ExperimentMetadata(
        experiment_id=experiment_id_for(config),
        name=exp.name,
        tier=exp.tier,
        hypotheses=exp.hypotheses,
        ablation_id=exp.ablation_id,
        compare_against=exp.compare_against,
        config_fingerprint=config.fingerprint(),
        seed=exp.seed,
        created_at=now or datetime.now(UTC),
        command=tuple(command if command is not None else sys.argv),
        git=capture_git(repo_root),
        model=ModelInfo(
            provider=config.model.provider,
            name=config.model.name,
            revision=config.model.revision,
            adapter_path=config.model.adapter_path,
        ),
        dataset=DatasetInfo(
            name=config.dataset.name,
            version=config.dataset.version,
            split=split,
            subset_size=config.dataset.subset_size,
        ),
        hardware=capture_hardware(),
        software=capture_software(),
    )


def initialize_experiment(
    config: Config,
    base_dir: Path | None = None,
    *,
    metadata: ExperimentMetadata | None = None,
) -> ExperimentLayout:
    """Create the directory, write resolved config + metadata + an all-pending metrics file."""
    meta = metadata or build_metadata(config)
    layout = ExperimentLayout((base_dir or Path(config.tracking.output_dir)) / meta.experiment_id)
    layout.create()
    dump_config(config, layout.config)
    layout.metadata.write_text(meta.model_dump_json(indent=2))
    if not layout.metrics.exists():
        layout.metrics.write_text(
            MetricsRecord(experiment_id=meta.experiment_id, metrics={}).model_dump_json(indent=2)
        )
    return layout


def validate_experiment_dir(root: Path) -> ExperimentMetadata:
    """Return parsed metadata, or raise listing *every* problem found."""
    layout = ExperimentLayout(root)
    problems: list[str] = []
    if not root.is_dir():
        raise IncompleteExperimentError(f"{root} is not a directory")
    problems += [f"missing file: {f}" for f in REQUIRED_FILES if not (root / f).is_file()]
    problems += [f"missing directory: {d}/" for d in REQUIRED_DIRS if not (root / d).is_dir()]

    meta: ExperimentMetadata | None = None
    if layout.metadata.is_file():
        try:
            meta = ExperimentMetadata.model_validate_json(layout.metadata.read_text())
        except ValidationError as e:
            problems += [
                f"metadata.json: {'.'.join(map(str, err['loc']))}: {err['msg']}"
                for err in e.errors()
            ]
    if layout.metrics.is_file():
        try:
            metrics = MetricsRecord.model_validate_json(layout.metrics.read_text())
            if meta and metrics.experiment_id != meta.experiment_id:
                problems.append("metrics.json experiment_id does not match metadata.json")
        except ValidationError as e:
            problems += [
                f"metrics.json: {'.'.join(map(str, err['loc']))}: {err['msg']}"
                for err in e.errors()
            ]
    if layout.trajectories.is_file():
        for i, line in enumerate(layout.trajectories.read_text().splitlines(), 1):
            if line.strip():
                try:
                    json.loads(line)
                except json.JSONDecodeError:
                    problems.append(f"trajectory.jsonl line {i}: not valid JSON")
    if problems or meta is None:
        raise IncompleteExperimentError(
            f"{root} is not a valid experiment:\n" + "\n".join(f"  - {p}" for p in problems)
        )
    return meta
