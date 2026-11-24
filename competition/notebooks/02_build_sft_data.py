# %% [markdown]
# # Gemma SWE Agent — synthesise tool-calling SFT data from reference patches
#
# **Accelerator:** none (CPU) · **Inputs:** the competition and the `gemma-swe-agent` source
# dataset. Every training task's reference `patch` is replayed as an ideal trajectory with the
# harness's own tools (grep → read_file → edit_file → py_compile/git status → submit_patch).
# All observations are computed from the task's repository snapshot.
#
# Output: `/kaggle/working/sft/{train,validation}.jsonl` — save the notebook output as a dataset
# (e.g. `gemma-swe-sft`) and attach it to `03_train_lora`.

# %%
import glob
import json
import sys
from collections import Counter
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

from gemma_swe.kaggle.submission import load_eval_config  # noqa: E402
from gemma_swe.kaggle.synth import synthesize_all  # noqa: E402
from gemma_swe.kaggle.tasks import Snapshot, holdout_split, load_tasks  # noqa: E402

DATA = Path("/kaggle/input/competitions/gemma-4-developer-agent")
SUBMISSION = REPO / "competition" / "submission"
OUT = Path("/kaggle/working/sft")
OUT.mkdir(parents=True, exist_ok=True)

# %%
system = (SUBMISSION / "prompts" / "system.md").read_text()
budget = load_eval_config(SUBMISSION)
train, val = holdout_split(load_tasks(DATA / "tasks.jsonl"))
print(f"train tasks: {len(train)}, validation tasks: {len(val)}")


def snapshot(task):
    return Snapshot.from_tgz(DATA / "snapshots" / f"{task.instance_id}.tgz")


reasons: Counter[str] = Counter()
for split, tasks in (("train", train), ("validation", val)):
    kept = 0
    with (OUT / f"{split}.jsonl").open("w") as fh:
        for task, conv, why in synthesize_all(tasks, snapshot, system, budget=budget):
            if conv is None:
                reasons[str(why).split(":")[-1].strip()] += 1
                continue
            kept += 1
            fh.write(json.dumps(conv.to_record()) + "\n")
    print(f"{split}: {kept}/{len(tasks)} conversations")
print("skipped:", dict(reasons))

# %%
first = json.loads((OUT / "train.jsonl").read_text().splitlines()[0])
for m in first["messages"][2:8]:
    print(m["role"], json.dumps(m.get("tool_calls") or m["content"])[:300])
