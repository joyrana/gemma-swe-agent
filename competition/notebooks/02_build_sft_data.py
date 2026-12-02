# %% [markdown]
# # Gemma SWE Agent — synthesise tool-calling SFT data from reference patches (CPU)
#
# **Accelerator:** none · **Internet:** off · **Inputs:** the competition.
#
# Every training task's reference patch is replayed as the trajectory an ideal agent would take
# with the harness's own tools (grep → read_file → edit_file → verify → submit_patch); every
# observation is computed from the task's repository snapshot. Tasks are split with the same
# deterministic hash split everywhere, so validation tasks are never trained on.
#
# **Output:** `<out_dir>/{train,validation}.jsonl` — save the notebook output as a dataset
# (e.g. `gemma-swe-sft`) and attach it to `03_train_lora`.
# Every `Config` field can be overridden with a `GEMMA_SWE_<FIELD>` environment variable.

# %%
from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path

try:
    import gemma_swe
except ModuleNotFoundError:  # attached as a Kaggle dataset rather than unpacked by the bootstrap
    sys.path.insert(0, str(next(Path("/kaggle/input").glob("**/gemma-swe-agent*/src"))))
    import gemma_swe

from gemma_swe.kaggle.notebook import config_from_env, describe, setup_logging, write_jsonl
from gemma_swe.kaggle.pipeline import build_sft_records, snapshot_loader
from gemma_swe.kaggle.submission import load_eval_config
from gemma_swe.kaggle.tasks import holdout_split, load_tasks

REPO = Path(gemma_swe.__file__).resolve().parents[2]
log = logging.getLogger("gemma_swe.notebook")


@dataclass(frozen=True)
class Config:
    competition_dir: Path = Path("/kaggle/input/competitions/gemma-4-developer-agent")
    submission: Path = REPO / "competition" / "submission"
    out_dir: Path = Path("/kaggle/working/sft")

    def validate(self) -> None:
        if not (self.submission / "prompts" / "system.md").is_file():
            raise ValueError(f"no prompts/system.md under {self.submission}")


# %%
def main(config: Config) -> dict[str, int]:
    """Write the SFT splits and return their sizes."""
    log.info("configuration:\n%s", describe(config))
    tasks_path = config.competition_dir / "tasks.jsonl"
    train, val = holdout_split(load_tasks(tasks_path))
    data = build_sft_records(
        train,
        val,
        snapshot_loader(config.competition_dir / "snapshots"),
        (config.submission / "prompts" / "system.md").read_text(encoding="utf-8"),
        budget=load_eval_config(config.submission),
    )
    log.info(data.summary(len(train), len(val)))
    sizes = {
        "train": write_jsonl(config.out_dir / "train.jsonl", data.train),
        "validation": write_jsonl(config.out_dir / "validation.jsonl", data.validation),
    }
    if not sizes["train"]:
        raise RuntimeError("no training conversations were synthesised")
    log.info("wrote %s to %s", sizes, config.out_dir)
    return sizes


# %%
if __name__ == "__main__":
    setup_logging()
    main(config_from_env(Config))
