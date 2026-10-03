"""Schemas for experiment metadata and metrics (spec §21, §30).

Two rules shape this module:

1. **Reproducibility is mandatory, not best-effort.** ``ExperimentMetadata`` has no optional
   provenance fields. A run that cannot say which commit, config, dataset version, seed and
   software it used is not an experiment and is rejected on load.
2. **No fabricated numbers.** A metric is either *observed* (with the sample size it was
   computed over and the artifact it came from) or *pending*. There is no third state, and a
   pending metric cannot carry a value. Report generation renders pending as
   ``[RESULT_PENDING]``.
"""

from __future__ import annotations

import re
from datetime import datetime
from enum import StrEnum
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from gemma_swe.config import Config, ExperimentTier, Hypothesis

METADATA_SCHEMA_VERSION = 1
RESULT_PENDING = "[RESULT_PENDING]"

_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class GitInfo(_Strict):
    commit: str
    dirty: bool
    branch: str | None = None

    @model_validator(mode="after")
    def _check_sha(self) -> Self:
        if self.commit != "unknown" and not _SHA_RE.match(self.commit):
            raise ValueError(f"git commit must be a full 40-char sha, got {self.commit!r}")
        return self


class HardwareInfo(_Strict):
    platform: str
    machine: str
    cpu_count: int = Field(ge=1)
    gpus: tuple[str, ...] = ()
    cuda_version: str | None = None


class SoftwareInfo(_Strict):
    python_version: str
    package_version: str
    libraries: dict[str, str]  # name -> version, "not-installed" when absent


class ModelInfo(_Strict):
    provider: str
    name: str
    revision: str | None
    adapter_path: str | None


class DatasetInfo(_Strict):
    name: str
    version: str
    split: str | None
    subset_size: int | None


class ExperimentMetadata(_Strict):
    schema_version: Literal[1] = 1
    experiment_id: str
    name: str
    tier: ExperimentTier
    hypotheses: tuple[Hypothesis, ...]
    ablation_id: str | None
    compare_against: str | None
    config_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    seed: int
    created_at: datetime
    command: tuple[str, ...]
    git: GitInfo
    model: ModelInfo
    dataset: DatasetInfo
    hardware: HardwareInfo
    software: SoftwareInfo

    @model_validator(mode="after")
    def _reportable_needs_clean_tree(self) -> Self:
        reportable = self.tier in (ExperimentTier.RESEARCH, ExperimentTier.FULL_BENCHMARK)
        if reportable and (self.git.dirty or self.git.commit == "unknown"):
            raise ValueError(
                "research-tier experiments must run from a clean, known git commit "
                "(commit or stash local changes first)"
            )
        return self


class MetricStatus(StrEnum):
    OBSERVED = "observed"
    PENDING = "pending"


class MetricValue(_Strict):
    status: MetricStatus
    value: float | None = None
    n: int | None = Field(default=None, ge=0, description="number of tasks / samples")
    source: str | None = Field(default=None, description="artifact the value was computed from")
    ci_low: float | None = None
    ci_high: float | None = None
    ci_method: str | None = None  # e.g. "wilson95", "bootstrap95"

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.status is MetricStatus.OBSERVED:
            if self.value is None or self.n is None or not self.source:
                raise ValueError("an observed metric needs value, n and source")
        elif self.value is not None:
            raise ValueError("a pending metric must not carry a value")
        return self

    @classmethod
    def pending(cls) -> MetricValue:
        return cls(status=MetricStatus.PENDING)

    def render(self, fmt: str = "{:.3f}", *, with_ci: bool = False) -> str:
        if self.status is MetricStatus.PENDING or self.value is None:
            return RESULT_PENDING
        text = fmt.format(self.value)
        if with_ci and self.ci_low is not None and self.ci_high is not None:
            text += f" [{fmt.format(self.ci_low)}, {fmt.format(self.ci_high)}]"
        return text

    @classmethod
    def observed(
        cls,
        value: float,
        n: int,
        source: str,
        ci: tuple[float, float] | None = None,
        ci_method: str | None = None,
    ) -> MetricValue:
        return cls(
            status=MetricStatus.OBSERVED,
            value=value,
            n=n,
            source=source,
            ci_low=ci[0] if ci else None,
            ci_high=ci[1] if ci else None,
            ci_method=ci_method if ci else None,
        )


class MetricsRecord(_Strict):
    experiment_id: str
    metrics: dict[str, MetricValue]


def experiment_id_for(config: Config) -> str:
    """Deterministic id: same resolved config ⇒ same id, so reruns land in the same place.

    The seed is part of the fingerprint already; it is repeated in the id for readability.
    """
    exp = config.experiment
    return f"{exp.name}-{config.fingerprint()[:10]}-s{exp.seed}"
