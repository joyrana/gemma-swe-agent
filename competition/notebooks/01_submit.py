# %% [markdown]
# # Gemma SWE Agent — build, cross-validate and package one submission (GPU)
#
# **Accelerator:** GPU L4 x4 · **Internet:** off · **Inputs:** the competition,
# `metric/gemma-4-developer-agent-wheelhouse`, the Gemma 4 model of the chosen profile and,
# optionally, a LoRA adapter (e.g. the output of `03_train_lora`).
#
# 1. Builds `competition/submission` with a model profile (and the adapter, if found) and
#    validates it offline against every documented rule.
# 2. Optionally scores held-out training tasks with the real `swegemma` harness, the same
#    harness, budgets and context management as the scorer (skipped on the competition rerun).
# 3. Writes `<work_dir>/submission.zip` with `agent.yaml` at the archive root.
#
# Every `Config` field can be overridden with a `GEMMA_SWE_<FIELD>` environment variable.

# %%
from __future__ import annotations

import glob
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

try:
    import gemma_swe
except ModuleNotFoundError:  # attached as a Kaggle dataset rather than unpacked by the bootstrap
    sys.path.insert(0, str(next(Path("/kaggle/input").glob("**/gemma-swe-agent*/src"))))
    import gemma_swe

from gemma_swe.kaggle import runtime
from gemma_swe.kaggle.notebook import config_from_env, describe, setup_logging
from gemma_swe.kaggle.submission import build_submission, load_profile, package_submission
from gemma_swe.kaggle.tasks import holdout_split, load_tasks

REPO = Path(gemma_swe.__file__).resolve().parents[2]
log = logging.getLogger("gemma_swe.notebook")


@dataclass(frozen=True)
class Config:
    profile: str = "gemma-e4b"  # competition/profiles/<profile>.yaml: model, sampling, budgets
    adapter_glob: str | None = "/kaggle/input/*/gemma-swe-lora*/adapter"  # None: no LoRA
    local_eval_tasks: int = 20  # held-out tasks scored locally (0 = skip)
    local_eval_hours: float = 3.0
    competition_dir: Path = runtime.COMPETITION_DIR
    source: Path = REPO / "competition" / "submission"
    profiles_dir: Path = REPO / "competition" / "profiles"
    work_dir: Path = Path("/kaggle/working")

    def validate(self) -> None:
        if not (self.profiles_dir / f"{self.profile}.yaml").is_file():
            raise ValueError(f"unknown profile {self.profile!r}")
        if self.local_eval_tasks < 0 or self.local_eval_hours <= 0:
            raise ValueError("local_eval_tasks must be >= 0 and local_eval_hours > 0")


def find_adapter(pattern: str | None) -> Path | None:
    """The newest directory matching ``pattern`` (sorted by name), if any."""
    matches = sorted(glob.glob(pattern)) if pattern else []
    return Path(matches[-1]) if matches else None


# %%
def local_eval(config: Config, agent_dir: Path) -> dict[str, object]:
    """Score ``local_eval_tasks`` held-out tasks with the scorer's harness."""
    tasks_path = config.competition_dir / "tasks.jsonl"
    _, val = holdout_split(load_tasks(tasks_path))
    sample = runtime.harness_tasks(
        tasks_path, [t.instance_id for t in val][: config.local_eval_tasks]
    )
    server, models, adapters, _ = runtime.start_server(agent_dir)
    try:
        evaluator = runtime.make_evaluator(agent_dir, models, adapters, config.work_dir / "results")
        out_log = config.work_dir / "local_eval.jsonl"
        runtime.evaluate_tasks(
            evaluator, sample, out_log, deadline=time.time() + config.local_eval_hours * 3600
        )
        return runtime.summarize(out_log)
    finally:
        server.stop()


def main(config: Config) -> Path:
    log.info("configuration:\n%s", describe(config))
    log.info("installed %d wheels", runtime.install_wheelhouse())
    adapter = find_adapter(config.adapter_glob)
    log.info("adapter: %s", adapter or "none")
    agent_dir = config.work_dir / "submission"
    report = build_submission(
        config.source,
        agent_dir,
        profile=load_profile(config.profiles_dir / f"{config.profile}.yaml"),
        adapter_dir=adapter,
    )
    log.info("%s", report.summary())
    if config.local_eval_tasks and not runtime.is_competition_rerun():
        log.info("local evaluation: %s", local_eval(config, agent_dir))
    zip_path = package_submission(agent_dir, config.work_dir / "submission.zip")
    log.info("wrote %s (%.2f MiB)", zip_path, zip_path.stat().st_size / 1024**2)
    return zip_path


# %%
if __name__ == "__main__":
    setup_logging()
    main(config_from_env(Config))
