# %% [markdown]
# # Gemma SWE Agent — build, cross-validate and package the submission
#
# **Accelerator:** GPU L4 x4 · **Internet:** off · **Inputs:** the competition,
# `metric/gemma-4-developer-agent-wheelhouse`, the Gemma 4 model you submit with
# (`gemma-4-e4b-it-qat-w4a16-ct` by default), the `gemma-swe-agent` source dataset (this repo),
# and optionally a LoRA adapter dataset produced by `03_train_lora`.
#
# 1. Builds `competition/submission` (optionally attaching the adapter) and validates it offline.
# 2. Runs the real `swegemma` harness on the held-out validation tasks (skipped during the
#    competition rerun) so variants can be compared before spending the daily submission.
# 3. Writes `/kaggle/working/submission.zip` with `agent.yaml` at the archive root.

# %%
import glob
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
from gemma_swe.kaggle.submission import build_submission, package_submission  # noqa: E402
from gemma_swe.kaggle.tasks import holdout_split, load_tasks  # noqa: E402

# ---- knobs -------------------------------------------------------------------------------
MODEL = "gemma-4-e4b-it-qat-w4a16-ct"  # small-model prize eligible (E2B / E4B)
ADAPTER_GLOB = "/kaggle/input/*/gemma-swe-lora*/adapter"  # set to None to submit without LoRA
LOCAL_EVAL_TASKS = 20  # held-out tasks to score locally (0 = skip)
LOCAL_EVAL_HOURS = 3.0
WORK = Path("/kaggle/working")

# %%
n = runtime.install_wheelhouse()
print(f"installed {n} wheels")

adapter_dirs = sorted(glob.glob(ADAPTER_GLOB)) if ADAPTER_GLOB else []
adapter = Path(adapter_dirs[-1]) if adapter_dirs else None
AGENT_DIR = WORK / "submission"
report = build_submission(REPO / "competition" / "submission", AGENT_DIR, model=MODEL, adapter_dir=adapter)
print(report.summary())

# %% [markdown]
# ## Local cross-validation on held-out training tasks
# The split is the same deterministic hash split used to build the SFT data, so these tasks
# were never trained on.

# %%
if LOCAL_EVAL_TASKS and not runtime.is_competition_rerun():
    server, models, adapters, model = runtime.start_server(AGENT_DIR)
    tasks = load_tasks(runtime.COMPETITION_DIR / "tasks.jsonl")
    _, val = holdout_split(tasks)
    from swegemma.models import load_tasks as load_harness_tasks

    by_id = {t.instance_id: t for t in load_harness_tasks(runtime.COMPETITION_DIR / "tasks.jsonl")}
    sample = [by_id[t.instance_id] for t in val][:LOCAL_EVAL_TASKS]
    evaluator = runtime.make_evaluator(AGENT_DIR, models, adapters, WORK / "results")
    log = WORK / "local_eval.jsonl"
    runtime.evaluate_tasks(evaluator, sample, log, deadline=time.time() + LOCAL_EVAL_HOURS * 3600)
    print(runtime.summarize(log))
    server.stop()

# %%
zip_path = package_submission(AGENT_DIR, WORK / "submission.zip")
print(f"wrote {zip_path} ({zip_path.stat().st_size / 1024**2:.2f} MiB)")
