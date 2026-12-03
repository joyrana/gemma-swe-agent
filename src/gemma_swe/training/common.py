"""Shared training plumbing: model/tokenizer loading, LoRA config, checkpoints, bookkeeping.

All heavy imports are inside functions so the core package (and CI) never needs torch.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gemma_swe.config import Config, TrainingStage
from gemma_swe.experiments.artifacts import ExperimentLayout, build_metadata, initialize_experiment
from gemma_swe.experiments.registry import ExperimentRegistry
from gemma_swe.experiments.schema import MetricsRecord, MetricValue
from gemma_swe.kaggle.training import warmup_kwargs


class TrainingUnavailable(Exception):
    """The ML stack is not installed (pip install -e '.[train]')."""


def require_ml_stack() -> None:
    try:
        import peft  # noqa: F401
        import torch  # noqa: F401
        import transformers  # noqa: F401
        import trl  # noqa: F401
    except ImportError as e:
        raise TrainingUnavailable(
            f"training needs the ML stack ({e.name} missing): pip install -e '.[train]'"
        ) from e


def torch_dtype(config: Config) -> Any:
    import torch

    precision = config.training.optim.precision
    if not torch.cuda.is_available():
        return torch.float32  # CPU smoke runs: bf16 matmuls are slow/unsupported on many CPUs
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]


def load_tokenizer(config: Config) -> Any:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(config.model.name, revision=config.model.revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_base_model(config: Config, *, for_training: bool = True) -> Any:
    """Base model, optionally 4-bit (QLoRA). Falls back to the multimodal auto class for
    checkpoints that ship as image-text-to-text wrappers."""
    import torch
    import transformers

    kwargs: dict[str, Any] = {"torch_dtype": torch_dtype(config)}
    if config.model.revision:
        kwargs["revision"] = config.model.revision
    if config.model.load_in_4bit:
        if not torch.cuda.is_available():
            raise TrainingUnavailable("4-bit (QLoRA) loading requires a CUDA GPU")
        kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        kwargs["device_map"] = "auto"
    errors = []
    for cls_name in ("AutoModelForCausalLM", "AutoModelForImageTextToText"):
        cls = getattr(transformers, cls_name, None)
        if cls is None:
            continue
        try:
            model = cls.from_pretrained(config.model.name, **kwargs)
            break
        except (ValueError, KeyError) as e:
            errors.append(f"{cls_name}: {e}")
    else:
        raise TrainingUnavailable(f"cannot load {config.model.name}: {errors}")
    if for_training and config.training.optim.gradient_checkpointing:
        model.config.use_cache = False
    return model


def load_policy_with_adapter(config: Config, *, merge: bool) -> Any:
    """Base + the adapter from a previous stage (``model.adapter_path``).

    ``merge=True`` folds the adapter into the weights so that the *previous stage* becomes the
    frozen reference (correct for DPO/RL: the reference is the SFT policy, not the raw base).
    Merging into 4-bit weights is not supported; such runs must load the base in bf16."""
    model = load_base_model(config)
    if not config.model.adapter_path:
        return model
    from peft import PeftModel

    peft_model = PeftModel.from_pretrained(model, config.model.adapter_path, is_trainable=not merge)
    if merge:
        if config.model.load_in_4bit:
            raise TrainingUnavailable(
                "cannot merge an adapter into 4-bit weights; set "
                "model.load_in_4bit=false for preference/RL stages"
            )
        return peft_model.merge_and_unload()
    return peft_model


def lora_config(config: Config) -> Any:
    from peft import LoraConfig

    lc = config.training.lora
    if not lc.enabled:
        return None
    return LoraConfig(
        r=lc.r,
        lora_alpha=lc.alpha,
        lora_dropout=lc.dropout,
        target_modules=list(lc.target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )


def common_args(config: Config, output_dir: Path) -> dict[str, Any]:
    """Keyword arguments shared by SFTConfig / DPOConfig / GRPOConfig."""
    import torch

    o = config.training.optim
    gpu = torch.cuda.is_available()
    args: dict[str, Any] = {
        "output_dir": str(output_dir),
        "learning_rate": o.learning_rate,
        "num_train_epochs": o.epochs,
        "per_device_train_batch_size": o.per_device_batch_size,
        "per_device_eval_batch_size": o.per_device_batch_size,
        "gradient_accumulation_steps": o.gradient_accumulation_steps,
        "weight_decay": o.weight_decay,
        "bf16": gpu and o.precision == "bf16",
        "fp16": gpu and o.precision == "fp16",
        "gradient_checkpointing": o.gradient_checkpointing,
        "save_steps": o.save_steps,
        "save_total_limit": 3,
        "logging_steps": 1,
        "seed": config.experiment.seed,
        "data_seed": config.experiment.seed,
        "report_to": ["mlflow"] if config.tracking.backend == "mlflow" else [],
        **warmup_kwargs(o.warmup_ratio),
    }
    if o.max_steps:
        args["max_steps"] = o.max_steps
    return args


# ----------------------------------------------------------------------------- checkpoints


def latest_checkpoint(output_dir: Path) -> Path | None:
    ckpts = [p for p in output_dir.glob("checkpoint-*") if p.name.split("-")[-1].isdigit()]
    return max(ckpts, key=lambda p: int(p.name.split("-")[-1])) if ckpts else None


def resolve_resume(config: Config, output_dir: Path) -> str | bool | None:
    r = config.training.optim.resume_from_checkpoint
    if r in (None, "", "none"):
        return None
    if r == "latest":
        found = latest_checkpoint(output_dir)
        return str(found) if found else None
    return r


def export_adapter(model: Any, tokenizer: Any, layout: ExperimentLayout, config: Config) -> Path:
    """Save the final adapter under the experiment and copy it to ``training.adapter_output``."""
    final = layout.subdir("checkpoints") / "final"
    model.save_pretrained(str(final))
    tokenizer.save_pretrained(str(final))
    (final / "provenance.json").write_text(
        json.dumps(
            {
                "experiment_id": layout.root.name,
                "config_fingerprint": config.fingerprint(),
                "base_model": config.model.name,
                "base_revision": config.model.revision,
                "parent_adapter": config.model.adapter_path,
                "stage": config.training.stage.value,
            },
            indent=2,
        )
    )
    if config.training.adapter_output:
        dest = Path(config.training.adapter_output)
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(final, dest)
    return final


# ----------------------------------------------------------------------------- bookkeeping


@dataclass
class TrainingOutput:
    layout: ExperimentLayout
    adapter: Path | None
    metrics: MetricsRecord


def log_history_metrics(
    history: list[dict[str, Any]], n_examples: int, source: str
) -> dict[str, MetricValue]:
    """Observed training metrics from the trainer's log history (never estimated)."""
    out: dict[str, MetricValue] = {}
    for key in (
        "train_loss",
        "loss",
        "eval_loss",
        "rewards/accuracies",
        "rewards/margins",
        "reward",
        "kl",
    ):
        vals = [h[key] for h in history if key in h and isinstance(h[key], int | float)]
        if vals:
            out[key.replace("/", "_")] = MetricValue.observed(float(vals[-1]), n_examples, source)
    return out


def run_training(
    config: Config,
    expected: TrainingStage,
    output_dir: Path | None,
    body: Callable[[ExperimentLayout], TrainingOutput],
    command: list[str] | None = None,
) -> TrainingOutput:
    if config.training.stage is not expected:
        raise ValueError(
            f"config has training.stage={config.training.stage.value}, expected {expected.value}"
        )
    require_ml_stack()
    base = output_dir or Path(config.tracking.output_dir)
    meta = build_metadata(config, command=command)
    layout = initialize_experiment(config, base, metadata=meta)
    registry = ExperimentRegistry(base / "registry.jsonl")
    registry.record(meta, "started", path=layout.root)
    try:
        out = body(layout)
    except KeyboardInterrupt:
        registry.record(meta, "interrupted", path=layout.root)
        raise
    except Exception as e:
        registry.record(meta, "failed", path=layout.root, error=f"{type(e).__name__}: {e}")
        raise
    layout.metrics.write_text(out.metrics.model_dump_json(indent=2))
    registry.record(
        meta,
        "completed",
        path=layout.root,
        headline={k: v.value for k, v in out.metrics.metrics.items()},
    )
    return out
