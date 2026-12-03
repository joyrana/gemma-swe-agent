# %% [markdown]
# # Gemma SWE Agent — LoRA SFT of Gemma 4 on agent trajectories (GPU)
#
# **Accelerator:** GPU L4 x4 · **Internet:** off · **Inputs:** the competition, the wheelhouse,
# the Gemma 4 model, the SFT data from `02_build_sft_data` and, after a rejection-sampling
# round, `rft.jsonl` from `04_rejection_sampling`.
#
# The QAT checkpoint is decompressed to bf16 so LoRA trains on the weights vLLM serves; LoRA
# targets the text decoder only; loss is on assistant turns only and never materialises
# full-vocabulary logits (see `gemma_swe.kaggle.training`).
#
# **Output:** `<out_dir>/{adapter_config.json, adapter_model.safetensors}` — save the output as
# a dataset (e.g. `gemma-swe-lora`) and attach it to `01_submit`.
# Every `Config` field can be overridden with a `GEMMA_SWE_<FIELD>` environment variable.

# %%
from __future__ import annotations

import glob
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import gemma_swe  # noqa: F401
except ModuleNotFoundError:  # attached as a Kaggle dataset rather than unpacked by the bootstrap
    sys.path.insert(0, str(next(Path("/kaggle/input").glob("**/gemma-swe-agent*/src"))))

from gemma_swe.kaggle import runtime, training
from gemma_swe.kaggle.notebook import config_from_env, describe, read_jsonl, setup_logging

log = logging.getLogger("gemma_swe.notebook")


@dataclass(frozen=True)
class Config:
    model: str = "gemma-4-e4b-it-qat-w4a16-ct"
    train_globs: tuple[str, ...] = (
        "/kaggle/input/*/gemma-swe-sft*/sft/train.jsonl",
        "/kaggle/input/*/gemma-swe-rft*/rft.jsonl",
    )
    val_glob: str = "/kaggle/input/*/gemma-swe-sft*/sft/validation.jsonl"
    max_len: int = 12_288
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    learning_rate: float = 1e-4
    epochs: float = 2.0
    grad_accum: int = 8
    seed: int = 17
    max_hours: float = 10.0  # stop training early so the adapter is always saved
    out_dir: Path = Path("/kaggle/working/adapter")
    run_dir: Path = Path("/kaggle/tmp/lora-run")

    @property
    def hyperparameters(self) -> training.LoraHyperparameters:
        return training.LoraHyperparameters(
            rank=self.rank,
            alpha=self.alpha,
            dropout=self.dropout,
            learning_rate=self.learning_rate,
            epochs=self.epochs,
            grad_accum=self.grad_accum,
            logging_steps=5,
            seed=self.seed,
        )

    def validate(self) -> None:
        self.hyperparameters.validate()
        if self.max_len < 1024 or self.max_hours <= 0:
            raise ValueError("max_len must be >= 1024 and max_hours > 0")


def load_rows(patterns: tuple[str, ...] | list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            before = len(rows)
            rows.extend(read_jsonl(Path(path)))
            log.info("%s: %d records", path, len(rows) - before)
    return rows


# %%
def main(config: Config) -> Path:
    log.info("configuration:\n%s", describe(config))
    runtime.install_wheelhouse()
    training.seed_everything(config.seed)
    model_dir = runtime.model_path(config.model)
    tok = training.load_tokenizer(model_dir)

    train_ds, train_stats = training.encode_conversations(
        tok, load_rows(config.train_globs), config.max_len
    )
    val_ds, val_stats = training.encode_conversations(
        tok, load_rows([config.val_glob]), config.max_len
    )
    log.info("train: %s", train_stats.summary())
    log.info("validation: %s", val_stats.summary())
    if not train_ds:
        raise RuntimeError("no trainable conversations: check the chat template or max_len")
    log.info("train tokens: %s", training.token_summary(train_ds))

    model = training.load_lora_model(model_dir, config.hyperparameters)
    trainer = training.build_trainer(
        model,
        tok,
        config.hyperparameters,
        train_ds,
        val_ds,
        output_dir=config.run_dir,
        max_hours=config.max_hours,
    )
    trainer.train()
    if val_ds:
        log.info("final validation: %s", trainer.evaluate())
    training.save_adapter(model, config.out_dir, config.model)
    return config.out_dir


# %%
if __name__ == "__main__":
    setup_logging()
    main(config_from_env(Config))
