# %% [markdown]
# # Gemma SWE Agent — rejection-sampling fine-tuning data (expert iteration, GPU)
#
# **Accelerator:** GPU L4 x4 · **Internet:** off · **Inputs:** as `01_submit`, plus the current
# LoRA adapter (optional for round 0).
#
# The current policy attempts every *training* task `attempts` times at a higher temperature in
# the real harness. Each attempt gets the scorer's binary reward (hidden tests pass after the
# patch); attempts with reward 1 become new SFT data. Retraining with `03_train_lora` on
# synthetic + RFT data and repeating is expert iteration (ReST): policy improvement on the
# competition's own reward without a GRPO trainer inside the harness.
#
# **Output:** `<work_dir>/rft.jsonl` and `<work_dir>/rollouts.jsonl` — save them as a dataset
# (e.g. `gemma-swe-rft`) and attach it to `03_train_lora`.
# Every `Config` field can be overridden with a `GEMMA_SWE_<FIELD>` environment variable.

# %%
from __future__ import annotations

import glob
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import gemma_swe
except ModuleNotFoundError:  # attached as a Kaggle dataset rather than unpacked by the bootstrap
    sys.path.insert(0, str(next(Path("/kaggle/input").glob("**/gemma-swe-agent*/src"))))
    import gemma_swe

from gemma_swe.kaggle import runtime
from gemma_swe.kaggle.atif import (
    atif_to_messages,
    instance_id_of,
    iter_atif,
    valid_tool_conversation,
)
from gemma_swe.kaggle.notebook import (
    config_from_env,
    describe,
    read_jsonl,
    setup_logging,
    write_jsonl,
)
from gemma_swe.kaggle.submission import build_submission, load_profile
from gemma_swe.kaggle.tasks import holdout_split, load_tasks

REPO = Path(gemma_swe.__file__).resolve().parents[2]
log = logging.getLogger("gemma_swe.notebook")


@dataclass(frozen=True)
class Config:
    profile: str = "gemma-e4b"
    adapter_glob: str | None = "/kaggle/input/*/gemma-swe-lora*/adapter"
    attempts: int = 2
    temperature: float = 0.8
    hours: float = 11.0  # Kaggle sessions stop at 12 h
    competition_dir: Path = runtime.COMPETITION_DIR
    source: Path = REPO / "competition" / "submission"
    profiles_dir: Path = REPO / "competition" / "profiles"
    work_dir: Path = Path("/kaggle/working")

    def validate(self) -> None:
        if self.attempts < 1 or not 0 < self.temperature <= 2 or self.hours <= 0:
            raise ValueError("attempts >= 1, temperature in (0, 2] and hours > 0 are required")


def collect_resolved(
    rollouts: Path, results_dirs: list[Path], known_ids: set[str]
) -> tuple[list[dict[str, Any]], int]:
    """Successful (reward 1) trajectories as SFT rows, and the number of traces found."""
    resolved = {(r["instance_id"], r["attempt"]) for r in read_jsonl(rollouts) if r["resolved"]}
    rows: list[dict[str, Any]] = []
    seen = 0
    for attempt, results in enumerate(results_dirs):
        for path, traj in iter_atif(results):
            seen += 1
            iid = instance_id_of(path, traj, known_ids)
            if iid is None or (iid, attempt) not in resolved:
                continue
            messages = atif_to_messages(traj)
            if valid_tool_conversation(messages):
                rows.append({"instance_id": iid, "messages": messages, "source": "rft"})
    return rows, seen


# %%
def main(config: Config) -> Path:
    log.info("configuration:\n%s", describe(config))
    runtime.install_wheelhouse()
    adapters = sorted(glob.glob(config.adapter_glob)) if config.adapter_glob else []
    agent_dir = config.work_dir / "policy"
    build_submission(
        config.source,
        agent_dir,
        profile=load_profile(config.profiles_dir / f"{config.profile}.yaml"),
        adapter_dir=Path(adapters[-1]) if adapters else None,
    )
    runtime.set_sampling(agent_dir, temperature=config.temperature)

    tasks_path = config.competition_dir / "tasks.jsonl"
    train, _ = holdout_split(load_tasks(tasks_path))  # never sample on the validation tasks
    train_tasks = runtime.harness_tasks(tasks_path, [t.instance_id for t in train])

    rollouts = config.work_dir / "rollouts.jsonl"
    results_dirs = [config.work_dir / f"results_attempt{a}" for a in range(config.attempts)]
    deadline = time.time() + config.hours * 3600
    server, models, adapters_cfg, _ = runtime.start_server(agent_dir)
    try:
        for attempt, results in enumerate(results_dirs):
            evaluator = runtime.make_evaluator(agent_dir, models, adapters_cfg, results)
            runtime.evaluate_tasks(
                evaluator, train_tasks, rollouts, attempt=attempt, deadline=deadline
            )
            log.info("after attempt %d: %s", attempt, runtime.summarize(rollouts))
    finally:
        server.stop()

    rows, seen = collect_resolved(rollouts, results_dirs, {t.instance_id for t in train})
    out = config.work_dir / "rft.jsonl"
    write_jsonl(out, rows)
    log.info(
        "ATIF trajectories found: %d; kept %d resolved conversations in %s", seen, len(rows), out
    )
    if not seen:
        log.error("no ATIF traces under %s; adapt gemma_swe.kaggle.atif.iter_atif", results_dirs[0])
    return out


# %%
if __name__ == "__main__":
    setup_logging()
    main(config_from_env(Config))
