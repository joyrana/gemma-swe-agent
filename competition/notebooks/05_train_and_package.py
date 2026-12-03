# %% [markdown]
# # Gemma SWE Agent — one-session pipeline: SFT data → LoRA → vLLM check → submission.zip (GPU)
#
# **Accelerator:** GPU L4 x4 · **Internet:** off · **Inputs:** the competition,
# `metric/gemma-4-developer-agent-wheelhouse`, the Gemma 4 E4B model and, optionally, the public
# dataset `adesolanke/gemma4-swe-agent-trajectories` (curated SWE-rebench trajectories in the
# harness format, CC BY 4.0). A copy of the official "Getting Started" notebook has the first
# three already.
#
# Runs notebooks 02 → 03 → 01 in one session, so no intermediate datasets are needed:
#
# 1. synthesise SFT conversations from the training tasks' reference patches and mix in the
#    external trajectories (never from the competition's own repositories);
# 2. LoRA-train Gemma 4 E4B on them, stopping at `train_hours` so packaging always fits;
# 3. build the submission with and without the adapter and start the scorer's vLLM server with
#    the adapter (fails loudly if it does not load); optionally score held-out tasks;
# 4. write `submission.zip` (LoRA) and `submission_baseline.zip` (no LoRA) to `work_dir`.
#
# Measured on the public leaderboard, LoRA SFT did **not** beat the base model (0.05 both); see
# `docs/kaggle.md`. Every `Config` field can be overridden with `GEMMA_SWE_<FIELD>`.

# %%
from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import gemma_swe
except ModuleNotFoundError:  # attached as a Kaggle dataset rather than unpacked by the bootstrap
    sys.path.insert(0, str(next(Path("/kaggle/input").glob("**/gemma-swe-agent*/src"))))
    import gemma_swe

from gemma_swe.kaggle import runtime, training
from gemma_swe.kaggle.external import detect_reasoning_key
from gemma_swe.kaggle.notebook import config_from_env, describe, setup_logging, write_jsonl
from gemma_swe.kaggle.pipeline import build_sft_records, load_external_rows, snapshot_loader
from gemma_swe.kaggle.submission import (
    build_submission,
    load_eval_config,
    load_profile,
    package_submission,
)
from gemma_swe.kaggle.tasks import holdout_split, load_tasks

REPO = Path(gemma_swe.__file__).resolve().parents[2]
log = logging.getLogger("gemma_swe.notebook")


@dataclass(frozen=True)
class Config:
    profile: str = "gemma-e4b"  # model, sampling and budgets of both packaged submissions
    max_len: int = 16_384  # at 10k every external trajectory was too long
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    learning_rate: float = 1e-4
    epochs: float = 1.0
    grad_accum: int = 8
    seed: int = 17
    external_glob: str = "/kaggle/input/**/conv_curated_v2.jsonl"
    n_external: int = 800  # external trajectories sampled (0 = synthetic data only)
    max_tool_chars: int = 1_500  # external tool outputs keep head + tail
    synthetic_repeat: int = 2  # in-domain synthetic conversations are repeated
    train_hours: float = 6.5  # training stops here so packaging fits the 12 h session
    local_eval_tasks: int = 0  # held-out tasks scored per variant (0 = only check vLLM loads)
    eval_baseline_too: bool = False
    competition_dir: Path = runtime.COMPETITION_DIR
    source: Path = REPO / "competition" / "submission"
    profiles_dir: Path = REPO / "competition" / "profiles"
    work_dir: Path = Path("/kaggle/working")
    tmp_dir: Path = Path("/kaggle/tmp")

    @property
    def hyperparameters(self) -> training.LoraHyperparameters:
        return training.LoraHyperparameters(
            rank=self.rank,
            alpha=self.alpha,
            dropout=self.dropout,
            learning_rate=self.learning_rate,
            epochs=self.epochs,
            grad_accum=self.grad_accum,
            seed=self.seed,
        )

    def validate(self) -> None:
        self.hyperparameters.validate()
        if not (self.profiles_dir / f"{self.profile}.yaml").is_file():
            raise ValueError(f"unknown profile {self.profile!r}")
        if self.train_hours <= 0 or self.synthetic_repeat < 1 or self.n_external < 0:
            raise ValueError("train_hours > 0, synthetic_repeat >= 1, n_external >= 0 required")


# %%
def build_training_data(config: Config, tok: Any) -> tuple[list[Any], list[Any], Path]:
    """Step 1: synthetic + external conversations, tokenized; also saved under ``tmp_dir``."""
    tasks_path = config.competition_dir / "tasks.jsonl"
    all_tasks = load_tasks(tasks_path)
    train_tasks, val_tasks = holdout_split(all_tasks)
    system_prompt = (config.source / "prompts" / "system.md").read_text(encoding="utf-8")
    budget = load_eval_config(config.source)
    sft = build_sft_records(
        train_tasks,
        val_tasks,
        snapshot_loader(config.competition_dir / "snapshots"),
        system_prompt,
        budget=budget,
    )
    log.info(sft.summary(len(train_tasks), len(val_tasks)))
    sft_dir = config.tmp_dir / "sft"
    write_jsonl(sft_dir / "train.jsonl", sft.train)
    write_jsonl(sft_dir / "validation.jsonl", sft.validation)

    reasoning_key = detect_reasoning_key(tok)
    log.info("chat template reasoning key: %s", reasoning_key)
    external = load_external_rows(
        config.external_glob,
        config.n_external,
        system_prompt,
        reasoning_key=reasoning_key,
        budget=budget,
        max_tool_chars=config.max_tool_chars,
        exclude_repos={t.repo for t in all_tasks},
        seed=config.seed,
    )

    synthetic_ds, stats = training.encode_conversations(tok, sft.train, config.max_len)
    log.info("synthetic: %s", stats.summary())
    external_ds, stats = training.encode_conversations(tok, external, config.max_len)
    log.info("external: %s", stats.summary())
    val_ds, stats = training.encode_conversations(tok, sft.validation, config.max_len)
    log.info("validation: %s", stats.summary())
    train_ds = training.mix_datasets(
        synthetic_ds, external_ds, synthetic_repeat=config.synthetic_repeat, seed=config.seed
    )
    if not train_ds:
        raise RuntimeError("no trainable conversations: check the chat template or max_len")
    log.info("train: %s", training.token_summary(train_ds))
    return train_ds, val_ds, tasks_path


def train_adapter(config: Config, model_name: str) -> tuple[Path, Path]:
    """Steps 1-2: data and LoRA training; returns ``(adapter_dir, tasks_path)``."""
    training.seed_everything(config.seed)
    model_dir = runtime.model_path(model_name)
    tok = training.load_tokenizer(model_dir)
    train_ds, val_ds, tasks_path = build_training_data(config, tok)
    model = training.load_lora_model(model_dir, config.hyperparameters)
    trainer = training.build_trainer(
        model,
        tok,
        config.hyperparameters,
        train_ds,
        val_ds,
        output_dir=config.tmp_dir / "lora-run",
        max_hours=config.train_hours,
    )
    trainer.train()
    for row in trainer.state.log_history:
        log.info("train log: %s", row)
    if val_ds:
        log.info("final validation: %s", trainer.evaluate())
    adapter = config.work_dir / "adapter"
    training.save_adapter(model, adapter, model_name)
    del trainer, model
    training.release_gpu_memory()
    return adapter, tasks_path


def check_and_score(config: Config, variants: dict[str, Path], tasks_path: Path) -> dict[str, Any]:
    """Step 3: each variant must load in the scorer's vLLM server; optionally score it."""
    _, val = holdout_split(load_tasks(tasks_path))
    ids = [t.instance_id for t in val][: config.local_eval_tasks]
    cv_tasks = runtime.harness_tasks(tasks_path, ids) if ids else []
    scores: dict[str, Any] = {}
    for name, agent_dir in variants.items():
        server, models, adapters, _ = runtime.start_server(agent_dir)
        try:
            log.info("vLLM server up for %s", name)
            if cv_tasks:
                out_log = config.work_dir / f"cv_{name}.jsonl"
                evaluator = runtime.make_evaluator(
                    agent_dir, models, adapters, config.tmp_dir / f"results_{name}"
                )
                runtime.evaluate_tasks(evaluator, cv_tasks, out_log)
                scores[name] = runtime.summarize(out_log)
                log.info("%s: %s", name, scores[name])
        finally:
            server.stop()
            training.release_gpu_memory()
    return scores


def main(config: Config) -> dict[str, Path]:
    log.info("configuration:\n%s", describe(config))
    log.info("installed %d wheels", runtime.install_wheelhouse())
    profile = load_profile(config.profiles_dir / f"{config.profile}.yaml")
    adapter, tasks_path = train_adapter(config, profile["model"])

    lora_dir = config.work_dir / "submission_lora"
    base_dir = config.work_dir / "submission_base"
    log.info(
        "%s",
        build_submission(config.source, lora_dir, profile=profile, adapter_dir=adapter).summary(),
    )
    log.info("%s", build_submission(config.source, base_dir, profile=profile).summary())

    variants = {"lora": lora_dir} | ({"base": base_dir} if config.eval_baseline_too else {})
    scores = check_and_score(config, variants, tasks_path)
    (config.work_dir / "cv_summary.json").write_text(json.dumps(scores, indent=2))

    zips = {
        "lora": package_submission(lora_dir, config.work_dir / "submission.zip"),
        "base": package_submission(base_dir, config.work_dir / "submission_baseline.zip"),
    }
    for name, path in zips.items():
        log.info("%s: %s (%.1f MiB)", name, path, path.stat().st_size / 1024**2)
    return zips


# %%
if __name__ == "__main__":
    setup_logging()
    main(config_from_env(Config))
