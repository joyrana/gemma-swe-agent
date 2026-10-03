"""Ablation matrix: named experiments expressed as overrides on a shared base config.

Each spec states which hypothesis it tests and which spec it is compared against, so the
paper's comparison tables can be generated mechanically and every row answers
"what changed, versus what, to test which hypothesis" (spec §30).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from gemma_swe.config import (
    Config,
    ConfigError,
    Hypothesis,
    TrainingStage,
    build_config,
    deep_merge,
    load_raw,
)


class AblationSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^[A-Za-z0-9_]+$")
    description: str
    hypotheses: tuple[Hypothesis, ...] = ()
    compare_against: str | None = None
    # Which trained artifact this evaluation needs (none = base weights).
    requires_training: TrainingStage = TrainingStage.NONE
    overrides: dict[str, Any] = Field(default_factory=dict)


class AblationMatrix(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int = 1
    experiments: tuple[AblationSpec, ...]

    @model_validator(mode="after")
    def _references_resolve(self) -> Self:
        ids = [s.id for s in self.experiments]
        dupes = {i for i in ids if ids.count(i) > 1}
        if dupes:
            raise ValueError(f"duplicate ablation ids: {sorted(dupes)}")
        known = set(ids)
        for spec in self.experiments:
            if spec.compare_against and spec.compare_against not in known:
                raise ValueError(f"{spec.id}: compare_against={spec.compare_against!r} is unknown")
            if spec.compare_against and not spec.hypotheses:
                raise ValueError(f"{spec.id}: a comparison must name the hypothesis it tests")
        return self

    def get(self, ablation_id: str) -> AblationSpec:
        for spec in self.experiments:
            if spec.id == ablation_id:
                return spec
        raise KeyError(ablation_id)


def load_ablations(path: str | Path) -> AblationMatrix:
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text())
    except FileNotFoundError as e:
        raise ConfigError(f"ablation file not found: {path}") from e
    try:
        return AblationMatrix.model_validate(raw)
    except ValidationError as e:
        raise ConfigError(f"invalid ablation matrix {path}:\n{e}") from e


def resolve_ablation(base_config_path: str | Path, spec: AblationSpec) -> Config:
    """Base config + spec overrides + experiment bookkeeping → validated Config."""
    raw = load_raw(base_config_path)
    raw = deep_merge(raw, spec.overrides)
    bookkeeping = {
        "experiment": {
            "name": spec.id.lower().replace("_", "-"),
            "description": spec.description,
            "ablation_id": spec.id,
            "compare_against": spec.compare_against,
            "hypotheses": [h.value for h in spec.hypotheses],
        }
    }
    raw = deep_merge(raw, bookkeeping)
    return build_config(raw, source=f"{base_config_path} + ablation {spec.id}")
