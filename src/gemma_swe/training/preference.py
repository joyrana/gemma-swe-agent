"""Preference optimisation on execution-ranked pairs (spec §13, Phase 6).

The SFT adapter is merged into the base weights first, so the frozen DPO reference is the SFT
policy (not the raw base model), and a fresh LoRA adapter is trained on top. The algorithm
is a configuration string; ``dpo`` maps to TRL's ``DPOTrainer`` with any of its loss types
(``training.preference.loss_type``, e.g. ``["sigmoid"]`` for DPO, ``["ipo"]``,
``["sigmoid_norm"]`` for SimPO-style length normalisation).

Real run:  gemma-swe train preference --config configs/preference.yaml
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from gemma_swe.config import Config, TrainingStage
from gemma_swe.datasets.preferences import load_pairs
from gemma_swe.datasets.schema import PreferencePair
from gemma_swe.datasets.versioning import verify_manifest
from gemma_swe.experiments.artifacts import ExperimentLayout
from gemma_swe.experiments.schema import MetricsRecord
from gemma_swe.training import common

SUPPORTED = {"dpo"}


def dpo_record(p: PreferencePair) -> dict[str, Any]:
    return {"prompt": p.prompt, "chosen": p.chosen, "rejected": p.rejected}


def run_preference(
    config: Config, *, output_dir: Path | None = None, command: list[str] | None = None
) -> common.TrainingOutput:
    algo = config.training.preference.algorithm
    if algo not in SUPPORTED:
        raise ValueError(f"preference algorithm {algo!r} not implemented; supported: {SUPPORTED}")

    def body(layout: ExperimentLayout) -> common.TrainingOutput:
        from datasets import Dataset
        from trl import DPOConfig, DPOTrainer

        root = Path(config.dataset.root)
        if config.training.verify_dataset:
            verify_manifest(root)
        pairs = load_pairs(root, config.dataset.splits.train or "train")
        if not pairs:
            raise ValueError(f"no preference pairs under {root}")
        tok = common.load_tokenizer(config)
        model = common.load_policy_with_adapter(config, merge=True)
        pc = config.training.preference
        args = common.common_args(config, layout.subdir("checkpoints"))
        args.update(
            beta=pc.beta,
            loss_type=list(pc.loss_type),
            max_length=config.training.optim.max_seq_length,
        )
        trainer = DPOTrainer(
            model=model,
            args=DPOConfig(**args),
            train_dataset=Dataset.from_list([dpo_record(p) for p in pairs]),
            processing_class=tok,
            peft_config=common.lora_config(config),
        )
        trainer.train(
            resume_from_checkpoint=common.resolve_resume(config, layout.subdir("checkpoints"))
        )
        adapter = common.export_adapter(trainer.model, tok, layout, config)
        history = trainer.state.log_history
        (layout.subdir("reports") / "log_history.json").write_text(
            json.dumps(history, indent=1, default=str)
        )
        metrics = common.log_history_metrics(history, len(pairs), "reports/log_history.json")
        return common.TrainingOutput(
            layout, adapter, MetricsRecord(experiment_id=layout.root.name, metrics=metrics)
        )

    return common.run_training(config, TrainingStage.PREFERENCE, output_dir, body, command)
