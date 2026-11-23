# %% [markdown]
# # Gemma SWE Agent — rejection-sampling fine-tuning (expert iteration with execution reward)
#
# **Accelerator:** GPU L4 x4 · **Internet:** off · **Inputs:** as `01_submit`, plus the current
# LoRA adapter (optional for round 0).
#
# This is the RL step that fits Kaggle's compute: the current policy attempts every *training*
# task `ATTEMPTS` times at a higher temperature inside the real harness; each attempt gets the
# binary reward the scorer uses (hidden tests pass after the patch is applied); the trajectories
# with reward 1 become new SFT data (`rft.jsonl`). Re-running `03_train_lora` on synthetic +
# RFT data and repeating is expert iteration / ReST — a policy-improvement step on the
# competition's own reward, without needing a GRPO trainer inside the agent harness.
#
# Output: `/kaggle/working/rft.jsonl`, `/kaggle/working/rollouts.jsonl` — save the output as a
# dataset (e.g. `gemma-swe-rft`) and attach it to `03_train_lora`.

# %%
import glob
import json
import sys
import time
from pathlib import Path

SRC = next(
    iter(
        sorted(glob.glob("/tmp/gemma-swe-agent/src"))
        + sorted(glob.glob("/kaggle/input/*/gemma-swe-agent*/src"))
        + sorted(glob.glob("/kaggle/input/datasets/*/gemma-swe-agent*/src"))
    ),
    None,
)
assert SRC, "Attach the gemma-swe-agent source dataset (this repository)."
REPO = Path(SRC).parent
sys.path.insert(0, SRC)

from gemma_swe.kaggle import runtime  # noqa: E402
from gemma_swe.kaggle.atif import (  # noqa: E402
    atif_to_messages,
    instance_id_of,
    iter_atif,
    valid_tool_conversation,
)
from gemma_swe.kaggle.submission import build_submission  # noqa: E402
from gemma_swe.kaggle.tasks import holdout_split, load_tasks  # noqa: E402

# ---- knobs -------------------------------------------------------------------------------
MODEL = "gemma-4-e4b-it-qat-w4a16-ct"
ADAPTER_GLOB = "/kaggle/input/*/gemma-swe-lora*/adapter"
ATTEMPTS = 2
TEMPERATURE = 0.8
HOURS = 11.0  # Kaggle sessions stop at 12 h
WORK = Path("/kaggle/working")

# %%
runtime.install_wheelhouse()
adapter_dirs = sorted(glob.glob(ADAPTER_GLOB)) if ADAPTER_GLOB else []
AGENT_DIR = WORK / "policy"
build_submission(
    REPO / "competition" / "submission",
    AGENT_DIR,
    model=MODEL,
    adapter_dir=Path(adapter_dirs[-1]) if adapter_dirs else None,
)
runtime.set_sampling(AGENT_DIR, temperature=TEMPERATURE)
server, models, adapters, model = runtime.start_server(AGENT_DIR)

from swegemma.models import load_tasks as load_harness_tasks  # noqa: E402

tasks_path = runtime.COMPETITION_DIR / "tasks.jsonl"
train, _ = holdout_split(load_tasks(tasks_path))  # never sample on the validation tasks
by_id = {t.instance_id: t for t in load_harness_tasks(tasks_path)}
train_tasks = [by_id[t.instance_id] for t in train]

# %%
deadline = time.time() + HOURS * 3600
log = WORK / "rollouts.jsonl"
for attempt in range(ATTEMPTS):
    results = WORK / f"results_attempt{attempt}"
    evaluator = runtime.make_evaluator(AGENT_DIR, models, adapters, results)
    runtime.evaluate_tasks(evaluator, train_tasks, log, attempt=attempt, deadline=deadline)
    print(runtime.summarize(log))
server.stop()

# %% [markdown]
# ## Keep the successful trajectories
# The harness writes ATIF traces under each `results_dir`. Check the counts below the first
# time: if no trajectories are found, list the results directory and adapt `iter_atif`.

# %%
rows = [json.loads(ln) for ln in log.read_text().splitlines()]
resolved = {(r["instance_id"], r["attempt"]) for r in rows if r["resolved"]}
known = set(by_id)
kept = seen = 0
with (WORK / "rft.jsonl").open("w") as fh:
    for attempt in range(ATTEMPTS):
        for path, traj in iter_atif(WORK / f"results_attempt{attempt}"):
            seen += 1
            iid = instance_id_of(path, traj, known)
            if iid is None or (iid, attempt) not in resolved:
                continue
            msgs = atif_to_messages(traj)
            if valid_tool_conversation(msgs):
                kept += 1
                fh.write(json.dumps({"instance_id": iid, "messages": msgs, "source": "rft"}) + "\n")
print(f"ATIF trajectories found: {seen}; resolved attempts: {len(resolved)}; kept: {kept}")
if not seen:
    for p in sorted((WORK / "results_attempt0").rglob("*"))[:40]:
        print(p)
