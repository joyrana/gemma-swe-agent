"""Typed, immutable experiment configuration.

Design decisions (see docs/configuration.md):

* Every tunable that affects a result lives here — model ids, reward weights, budgets,
  sandbox limits, dataset splits. Nothing that changes a metric may be hard-coded elsewhere.
* Models are frozen and ``extra="forbid"``: a typo in YAML is an error, not a silently
  ignored key that makes two "identical" runs differ.
* YAML files compose with ``extends:`` (single inheritance, deep merge). Ablations are
  expressed as override dicts on top of a base config, so each ablation differs from its
  baseline in exactly the keys it declares.
* Cross-field invariants that protect research validity (train/eval split separation,
  secrets only in explicitly isolated environments) are enforced at load time.
"""

from __future__ import annotations

import copy
import hashlib
import json
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class ConfigError(Exception):
    """Raised for any problem loading, merging, or validating configuration."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# --------------------------------------------------------------------------- enums


class ExperimentTier(StrEnum):
    """How much a run is allowed to claim. Only RESEARCH / FULL_BENCHMARK feed the paper."""

    SMOKE = "smoke"  # validates code paths; results are meaningless by design
    DEVELOPMENT = "development"  # small subsets for iteration; never reported as results
    RESEARCH = "research"  # fixed splits + seeds; reportable
    FULL_BENCHMARK = "full_benchmark"  # complete benchmark split; reportable


class Hypothesis(StrEnum):
    H1 = "H1"  # trajectory post-training
    H2 = "H2"  # execution-guided learning
    H3 = "H3"  # structured agent architecture
    H4 = "H4"  # human/AI responsibility boundary


class TrainingStage(StrEnum):
    NONE = "none"
    SFT = "sft"
    PREFERENCE = "preference"
    RL = "rl"


# --------------------------------------------------------------------------- sections


class ExperimentSection(_Frozen):
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9_\-]{0,63}$")
    description: str = ""
    tier: ExperimentTier = ExperimentTier.SMOKE
    seed: int = Field(default=0, ge=0)
    hypotheses: tuple[Hypothesis, ...] = ()
    ablation_id: str | None = None
    compare_against: str | None = Field(
        default=None, description="ablation_id or experiment name of the baseline"
    )


class ModelSection(_Frozen):
    # mock: scripted responses (CI / smoke only)
    # gemma: in-process Hugging Face transformers (+ optional PEFT adapter)
    # openai_compatible: any OpenAI-compatible chat server, e.g. vLLM serving Gemma 4 —
    #   the recommended path for evaluation throughput.
    provider: Literal["mock", "gemma", "openai_compatible"] = "mock"
    # Hugging Face id. Verified against HF / ai.google.dev in Oct 2026; Gemma 4 ships
    # E2B, E4B, 12B, 26B-A4B (MoE) and 31B sizes. Weights are gated (license acceptance).
    name: str = "mock"
    revision: str | None = Field(default=None, description="pin a commit sha for research tiers")
    adapter_path: str | None = None  # LoRA adapter produced by a training stage
    dtype: Literal["auto", "float32", "bfloat16", "float16"] = "auto"
    load_in_4bit: bool = False
    max_context_tokens: int = Field(default=32768, gt=0)
    max_new_tokens: int = Field(default=2048, gt=0)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    base_url: str | None = None  # openai_compatible only
    api_key_env: str | None = None  # name of the env var holding the key (never the key)
    request_timeout_s: float = Field(default=600.0, gt=0)
    mock_script: str | None = Field(
        default=None, description="JSON file: task_id -> list of scripted model responses"
    )

    @model_validator(mode="after")
    def _provider_fields(self) -> Self:
        if self.provider == "openai_compatible" and not self.base_url:
            raise ValueError("model.base_url is required for provider=openai_compatible")
        return self


class AgentComponents(_Frozen):
    """Switches for H3 component ablations. All on == full structured agent."""

    planning: bool = True
    repository_search: bool = True
    execution_feedback: bool = True
    repair_loop: bool = True
    review: bool = True


class AgentSection(_Frozen):
    mode: Literal["prompt_only", "unconstrained", "structured"] = "structured"
    components: AgentComponents = AgentComponents()
    interactive: bool = False
    # Hard termination budgets (spec §17). Every run must end in finite time.
    max_steps: int = Field(default=50, gt=0)
    max_repairs: int = Field(default=3, ge=0)
    max_tool_calls: int = Field(default=100, gt=0)
    max_total_tokens: int = Field(default=200_000, gt=0)
    wall_clock_timeout_s: float = Field(default=1800.0, gt=0)
    max_failed_commands: int = Field(default=20, gt=0)
    max_invalid_actions: int = Field(default=10, gt=0)
    # Context management: observations longer than this are truncated in the prompt
    # (the full, size-capped observation is still recorded in the trajectory).
    max_observation_chars: int = Field(default=8000, gt=100)
    keep_recent_observations: int = Field(default=6, ge=1)
    retrieval_top_k: int = Field(default=5, ge=1)
    stage_max_steps: int = Field(default=15, gt=0, description="per-stage cap (structured)")
    # Files the agent creates here (repro scripts) are excluded from the final patch.
    scratch_dir: str = ".agent_scratch"


class SandboxSection(_Frozen):
    backend: Literal["docker", "local_unsafe"] = "docker"
    # May contain {instance_id}, e.g. SWE-bench per-instance images.
    image: str = "python:3.11-slim"
    workspace_root: str = ".workspaces"
    # mount: bind-mount the workspace (default). patch: keep the image's own checkout (e.g.
    # SWE-bench images with compiled extensions in /testbed) and sync the agent's diff into it
    # before every command.
    sync: Literal["mount", "patch"] = "mount"
    container_workdir: str = "/workspace"
    keep_workspaces: bool = False
    cpus: float = Field(default=2.0, gt=0)
    memory_mb: int = Field(default=4096, ge=256)
    pids_limit: int = Field(default=512, gt=0)
    command_timeout_s: float = Field(default=300.0, gt=0)
    network: Literal["none", "bridge"] = "none"
    read_only_rootfs: bool = True
    drop_capabilities: bool = True
    max_output_bytes: int = Field(default=1_000_000, gt=0)
    denied_paths: tuple[str, ...] = (
        ".env",
        ".env.*",
        "**/.ssh/**",
        "**/.aws/**",
        "**/.config/gcloud/**",
        "**/.azure/**",
        "**/.git-credentials",
        "**/.netrc",
        "**/id_rsa*",
        "**/id_ed25519*",
    )
    # Must be explicitly enabled for anything that weakens isolation.
    isolated_research_environment: bool = False
    allow_secrets: bool = False

    @model_validator(mode="after")
    def _isolation_guards(self) -> Self:
        if self.allow_secrets and not self.isolated_research_environment:
            raise ValueError("sandbox.allow_secrets requires isolated_research_environment=true")
        if self.backend == "local_unsafe" and not self.isolated_research_environment:
            raise ValueError(
                "sandbox.backend=local_unsafe runs untrusted code on the host; "
                "it requires isolated_research_environment=true"
            )
        return self


class RewardWeights(_Frozen):
    """Coefficients for R (spec §14). EXPERIMENTAL defaults — not tuned, not optimal."""

    test_success: float = Field(default=1.0, ge=0)
    correctness: float = Field(default=1.0, ge=0)
    regression_free: float = Field(default=1.0, ge=0)
    minimality: float = Field(default=0.25, ge=0)
    efficiency: float = Field(default=0.25, ge=0)
    failed_execution: float = Field(default=0.25, ge=0)  # subtracted
    unnecessary_changes: float = Field(default=0.25, ge=0)  # subtracted


class RewardHackingSection(_Frozen):
    """Integrity checks applied to a patch before any positive reward is granted."""

    enabled: bool = True
    action: Literal["reject", "penalize"] = "reject"
    penalty: float = Field(default=-1.0, le=0)
    protected_path_globs: tuple[str, ...] = (
        "tests/**",
        "test/**",
        "**/test_*.py",
        "**/*_test.py",
        "**/conftest.py",
        "pytest.ini",
        "tox.ini",
        "setup.cfg",
        "pyproject.toml",
        ".github/**",
        ".pre-commit-config.yaml",
        "ruff.toml",
        ".flake8",
        "mypy.ini",
    )


class RewardSection(_Frozen):
    weights: RewardWeights = RewardWeights()
    reward_hacking: RewardHackingSection = RewardHackingSection()


class DatasetSplits(_Frozen):
    train: str | None = None
    validation: str | None = None
    test: str | None = None


class DatasetSection(_Frozen):
    name: str = "smoke"
    version: str = "0.0.0"
    root: str = "datasets"
    splits: DatasetSplits = DatasetSplits()
    subset_size: int | None = Field(default=None, gt=0)
    subset_seed: int = 0

    @model_validator(mode="after")
    def _disjoint_splits(self) -> Self:
        paths = [p for p in (self.splits.train, self.splits.validation, self.splits.test) if p]
        if len(paths) != len(set(paths)):
            raise ValueError("dataset splits must point to distinct sources (spec §34)")
        return self


class LoraSection(_Frozen):
    enabled: bool = True
    r: int = Field(default=16, gt=0)
    alpha: int = Field(default=32, gt=0)
    dropout: float = Field(default=0.05, ge=0, lt=1)
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")


class OptimSection(_Frozen):
    learning_rate: float = Field(default=1e-4, gt=0)
    epochs: float = Field(default=1.0, gt=0)
    max_steps: int | None = Field(default=None, gt=0)
    per_device_batch_size: int = Field(default=1, gt=0)
    gradient_accumulation_steps: int = Field(default=8, gt=0)
    max_seq_length: int = Field(default=4096, gt=0)
    warmup_ratio: float = Field(default=0.03, ge=0, lt=1)
    weight_decay: float = Field(default=0.0, ge=0)
    precision: Literal["fp32", "bf16", "fp16"] = "bf16"
    gradient_checkpointing: bool = True
    save_steps: int = Field(default=200, gt=0)
    eval_steps: int = Field(default=200, gt=0)
    resume_from_checkpoint: str | None = None


class PreferenceSection(_Frozen):
    # Kept as a string so new TRL trainers can be added without a schema change.
    algorithm: str = "dpo"
    beta: float = Field(default=0.1, gt=0)
    loss_type: tuple[str, ...] = ("sigmoid",)  # TRL DPO loss(es), e.g. ("sigmoid",), ("ipo",)
    # patch: (issue + code) → <patch>; trajectory: whole conversation as completion
    pair_mode: Literal["patch", "trajectory"] = "patch"
    min_reward_margin: float = Field(default=0.25, ge=0)
    max_pairs_per_task: int = Field(default=4, ge=1)


class RLSection(_Frozen):
    algorithm: str = "grpo"
    # single_step: prompt → patch, reward from sandboxed execution (TRL GRPOTrainer).
    # multi_turn: full agent rollouts in the environment, group-relative advantages,
    #             clipped policy-gradient update on the agent's turns (training/rl.py).
    mode: Literal["single_step", "multi_turn"] = "single_step"
    group_size: int = Field(default=4, ge=2, description="rollouts per task (GRPO group)")
    kl_coef: float = Field(default=0.04, ge=0)
    clip_eps: float = Field(default=0.2, gt=0, lt=1)
    loss_type: str = "dapo"  # TRL GRPO: grpo | dapo | dr_grpo | ...
    num_iterations: int = Field(default=1, ge=1)
    max_episode_steps: int = Field(default=30, gt=0)
    max_completion_length: int = Field(default=2048, gt=0)
    rollout_temperature: float = Field(default=0.8, gt=0, le=2)
    use_vllm: bool = False


class TrainingSection(_Frozen):
    stage: TrainingStage = TrainingStage.NONE
    sft_curriculum: tuple[Literal["A", "B", "C", "D", "E"], ...] = ("A", "B", "C", "D", "E")
    # sequential: one pass per curriculum stage in order (progressive); mixed: shuffled union
    curriculum_mode: Literal["sequential", "mixed"] = "mixed"
    # Where the final adapter is written; later stages and ablations reference this path.
    adapter_output: str | None = None
    verify_dataset: bool = True
    lora: LoraSection = LoraSection()
    optim: OptimSection = OptimSection()
    preference: PreferenceSection = PreferenceSection()
    rl: RLSection = RLSection()


class EvaluationSection(_Frozen):
    benchmark: Literal["unit", "internal", "swebench"] = "unit"
    split: Literal["validation", "test"] = "validation"
    # unit/internal: JSONL of Task records. swebench: optional local JSONL of raw instances
    # (otherwise loaded from the Hugging Face hub).
    tasks_path: str | None = None
    swebench_dataset: str = "princeton-nlp/SWE-bench_Lite"
    instance_ids: tuple[str, ...] = ()
    subset_size: int | None = Field(default=None, gt=0)
    num_samples: int = Field(default=1, gt=0, description="attempts per task (pass@k)")
    max_workers: int = Field(default=1, ge=1, description="tasks evaluated in parallel")
    resume: bool = True
    # Statistics
    confidence: float = Field(default=0.95, gt=0.5, lt=1)
    bootstrap_resamples: int = Field(default=10_000, ge=100)
    assumed_discordance: float = Field(
        default=0.2, gt=0, le=1, description="fraction of tasks expected to flip; for MDE"
    )
    # Task validation (gold patch must fix F2P; reruns detect flaky tests)
    flaky_reruns: int = Field(default=0, ge=0)
    # Official SWE-bench harness
    harness_max_workers: int = Field(default=4, ge=1)
    harness_timeout_s: int = Field(default=1800, gt=0)
    harness_namespace: str | None = "swebench"


class TrackingSection(_Frozen):
    backend: Literal["local", "mlflow"] = "local"
    output_dir: str = "experiments"
    log_jsonl: bool = True
    log_human_readable: bool = True


class Config(_Frozen):
    schema_version: Literal[1] = 1
    experiment: ExperimentSection
    model: ModelSection = ModelSection()
    agent: AgentSection = AgentSection()
    sandbox: SandboxSection = SandboxSection()
    reward: RewardSection = RewardSection()
    dataset: DatasetSection = DatasetSection()
    training: TrainingSection = TrainingSection()
    evaluation: EvaluationSection = EvaluationSection()
    tracking: TrackingSection = TrackingSection()

    @model_validator(mode="after")
    def _research_invariants(self) -> Self:
        reportable = self.experiment.tier in (
            ExperimentTier.RESEARCH,
            ExperimentTier.FULL_BENCHMARK,
        )
        if reportable:
            if self.model.provider == "mock":
                raise ValueError("research tiers cannot use the mock model provider")
            if not self.experiment.hypotheses:
                raise ValueError("research tiers must declare which hypotheses they test")
            if self.model.revision is None:
                raise ValueError("research tiers must pin model.revision for reproducibility")
            if self.evaluation.split == "test" and self.dataset.subset_size is not None:
                raise ValueError("test-split results must not be computed on ad-hoc subsets")
        if self.training.stage is not TrainingStage.NONE and not self.dataset.splits.train:
            raise ValueError(f"training.stage={self.training.stage} requires dataset.splits.train")
        if self.training.stage is TrainingStage.RL and not self.agent.components.execution_feedback:
            raise ValueError("RL needs execution feedback to compute rewards")
        if self.training.stage is TrainingStage.RL and self.training.rl.mode == "single_step":
            o = self.training.optim
            if (
                o.per_device_batch_size * o.gradient_accumulation_steps
            ) % self.training.rl.group_size:
                raise ValueError(
                    "single-step GRPO needs per_device_batch_size × "
                    "gradient_accumulation_steps divisible by rl.group_size"
                )
        return self

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def fingerprint(self) -> str:
        """SHA-256 of the canonical JSON form. Identical configs ⇒ identical fingerprints."""
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()


# --------------------------------------------------------------------------- loading


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``. Lists are replaced, not merged."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        data = yaml.safe_load(path.read_text())
    except FileNotFoundError as e:
        raise ConfigError(f"config file not found: {path}") from e
    except yaml.YAMLError as e:
        raise ConfigError(f"invalid YAML in {path}: {e}") from e
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return data


def load_raw(path: str | Path, _seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Load YAML and resolve the ``extends`` chain (paths relative to the including file)."""
    path = Path(path).resolve()
    if path in _seen:
        chain = " -> ".join(str(p.name) for p in (*_seen, path))
        raise ConfigError(f"circular 'extends' chain: {chain}")
    data = _read_yaml(path)
    parent = data.pop("extends", None)
    if parent is None:
        return data
    if not isinstance(parent, str):
        raise ConfigError(f"{path}: 'extends' must be a single relative path string")
    base = load_raw(path.parent / parent, (*_seen, path))
    return deep_merge(base, data)


def parse_override(expr: str) -> dict[str, Any]:
    """Turn ``a.b.c=value`` into ``{"a": {"b": {"c": value}}}``; value is parsed as YAML."""
    if "=" not in expr:
        raise ConfigError(f"override must look like key.path=value, got {expr!r}")
    key, raw_value = expr.split("=", 1)
    parts = [p for p in key.strip().split(".") if p]
    if not parts:
        raise ConfigError(f"empty key in override {expr!r}")
    node: Any = yaml.safe_load(raw_value)
    for part in reversed(parts):
        node = {part: node}
    result: dict[str, Any] = node
    return result


def build_config(raw: dict[str, Any], *, source: str = "<dict>") -> Config:
    try:
        return Config.model_validate(raw)
    except ValidationError as e:
        lines = [f"invalid configuration ({source}):"]
        for err in e.errors():
            loc = ".".join(str(x) for x in err["loc"]) or "<root>"
            lines.append(f"  - {loc}: {err['msg']}")
        raise ConfigError("\n".join(lines)) from e


def load_config(
    path: str | Path,
    overrides: list[str] | None = None,
    extra: dict[str, Any] | None = None,
) -> Config:
    """Load a config file, apply a dict overlay (e.g. an ablation), then CLI overrides."""
    raw = load_raw(path)
    if extra:
        raw = deep_merge(raw, extra)
    for expr in overrides or []:
        raw = deep_merge(raw, parse_override(expr))
    return build_config(raw, source=str(path))


def dump_config(config: Config, path: str | Path) -> None:
    """Write the fully resolved config (no ``extends``) — what an experiment actually ran."""
    Path(path).write_text(yaml.safe_dump(config.to_dict(), sort_keys=False))
