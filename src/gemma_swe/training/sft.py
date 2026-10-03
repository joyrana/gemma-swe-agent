"""Supervised fine-tuning with LoRA / QLoRA via TRL's SFTTrainer (spec §12, Phase 4).

Data: the versioned dataset from ``gemma-swe dataset build`` (manifest verified first).
Every example is converted to TRL's *conversational prompt-completion* format —
``prompt`` = all turns but the last, ``completion`` = the final assistant turn — so the loss is
computed only on the target action/patch/plan (TRL's ``completion_only_loss``), regardless of
whether the base model's chat template supports ``{% generation %}`` masking.

Curriculum (``training.curriculum_mode``):
* ``mixed``      — one shuffled pass over the union of the selected stages (default);
* ``sequential`` — progressive training A→E, one trainer per stage on the same adapter.

Real run (GPU):   gemma-swe train sft --config configs/sft.yaml
CPU smoke run:    gemma-swe train sft --config configs/sft_smoke.yaml   (tiny model, seconds)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from gemma_swe.config import Config, TrainingStage
from gemma_swe.datasets.preprocessing import load_sft_examples
from gemma_swe.datasets.schema import SFTExample
from gemma_swe.datasets.versioning import verify_manifest
from gemma_swe.experiments.artifacts import ExperimentLayout
from gemma_swe.experiments.schema import MetricsRecord
from gemma_swe.training import common


def sft_record(ex: SFTExample) -> dict[str, Any]:
    return {
        "prompt": ex.messages[:-1],
        "completion": [ex.messages[-1]],
        "stage": ex.stage.value,
        "example_id": ex.example_id,
    }


def dataset_root(config: Config) -> Path:
    return Path(config.dataset.root)


def load_split(config: Config, which: str) -> list[SFTExample]:
    split = getattr(config.dataset.splits, which)
    if not split:
        return []
    return load_sft_examples(dataset_root(config), split, config.training.sft_curriculum)


def phases(config: Config, train: list[SFTExample]) -> list[tuple[str, list[SFTExample]]]:
    if config.training.curriculum_mode == "mixed":
        return [("mixed", train)]
    return [
        (s, [e for e in train if e.stage.value == s])
        for s in config.training.sft_curriculum
        if any(e.stage.value == s for e in train)
    ]


def run_sft(
    config: Config, *, output_dir: Path | None = None, command: list[str] | None = None
) -> common.TrainingOutput:
    def body(layout: ExperimentLayout) -> common.TrainingOutput:
        from datasets import Dataset
        from trl import SFTConfig, SFTTrainer

        if config.training.verify_dataset:
            verify_manifest(dataset_root(config))
        train = load_split(config, "train")
        val = load_split(config, "validation")
        if not train:
            raise ValueError(
                f"no SFT examples for stages {config.training.sft_curriculum} "
                f"under {dataset_root(config)}"
            )
        tok = common.load_tokenizer(config)
        model = common.load_policy_with_adapter(config, merge=False)
        peft_cfg = common.lora_config(config) if not config.model.adapter_path else None
        history: list[dict[str, Any]] = []
        ckpt_dir = layout.subdir("checkpoints")
        for i, (name, examples) in enumerate(phases(config, train)):
            args = common.common_args(config, ckpt_dir / name)
            args.update(
                max_length=config.training.optim.max_seq_length,
                completion_only_loss=True,
                eval_strategy="steps" if val else "no",
                eval_steps=config.training.optim.eval_steps,
            )
            trainer = SFTTrainer(
                model=model,
                args=SFTConfig(**args),
                train_dataset=Dataset.from_list([sft_record(e) for e in examples]),
                eval_dataset=Dataset.from_list([sft_record(e) for e in val]) if val else None,
                processing_class=tok,
                peft_config=peft_cfg if i == 0 else None,
            )
            trainer.train(resume_from_checkpoint=common.resolve_resume(config, ckpt_dir / name))
            history += [{**h, "phase": name} for h in trainer.state.log_history]
            model = trainer.model
        adapter = common.export_adapter(model, tok, layout, config)
        (layout.subdir("reports") / "log_history.json").write_text(
            __import__("json").dumps(history, indent=1, default=str)
        )
        metrics = common.log_history_metrics(history, len(train), "reports/log_history.json")
        return common.TrainingOutput(
            layout, adapter, MetricsRecord(experiment_id=layout.root.name, metrics=metrics)
        )

    return common.run_training(config, TrainingStage.SFT, output_dir, body, command)
