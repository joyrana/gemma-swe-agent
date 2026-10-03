"""Ablation matrix: named experiments expressed as overrides on a shared base config.

Each spec states which hypothesis it tests and which spec it is compared against, so the
paper's comparison tables can be generated mechanically and every row answers
"what changed, versus what, to test which hypothesis" (spec §30).
"""

from __future__ import annotations

from collections.abc import Callable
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
    parse_override,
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


def resolve_ablation(
    base_config_path: str | Path, spec: AblationSpec, extra_overrides: list[str] | None = None
) -> Config:
    """Base config + spec overrides + CLI overrides + experiment bookkeeping → Config."""
    raw = load_raw(base_config_path)
    raw = deep_merge(raw, spec.overrides)
    for expr in extra_overrides or []:
        raw = deep_merge(raw, parse_override(expr))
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


# ----------------------------------------------------------------------------- running


def missing_requirement(spec: AblationSpec, cfg: Config) -> str | None:
    """Why this ablation cannot run yet (missing trained adapter), or None."""
    if spec.requires_training is TrainingStage.NONE:
        return None
    if cfg.model.provider == "mock":
        return None  # smoke runs: the mock ignores adapters (noted in the report)
    path = cfg.model.adapter_path
    if not path or not Path(path).exists():
        return (
            f"blocked: needs a {spec.requires_training.value} adapter at {path} "
            f"(run `gemma-swe train {spec.requires_training.value}` first)"
        )
    return None


def run_ablations(
    base_config_path: Path,
    matrix_path: Path,
    *,
    output_dir: Path,
    only: list[str] | None = None,
    overrides: list[str] | None = None,
    progress: Callable[[str], None] | None = None,
) -> tuple[dict[str, Path], dict[str, str], AblationMatrix]:
    """Run every (selected) ablation as its own experiment. Returns (runs, blocked, matrix)."""
    from gemma_swe.experiments.runner import EvaluationRunner

    say = progress or (lambda _m: None)
    matrix = load_ablations(matrix_path)
    selected = [s for s in matrix.experiments if not only or s.id in only]
    runs: dict[str, Path] = {}
    blocked: dict[str, str] = {}
    for spec in selected:
        cfg = resolve_ablation(base_config_path, spec, overrides)
        reason = missing_requirement(spec, cfg)
        if reason:
            blocked[spec.id] = reason
            say(f"{spec.id}: {reason}")
            continue
        say(f"{spec.id}: running ({spec.description})")
        out = EvaluationRunner(
            cfg, output_dir=output_dir, command=["gemma-swe", "ablate", spec.id], progress=say
        ).run()
        runs[spec.id] = out.layout.root
    return runs, blocked, matrix
