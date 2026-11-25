# %% [markdown]
# # Gemma SWE Agent — one-shot pipeline: SFT data → LoRA → vLLM check → local CV → submission.zip
#
# **Accelerator:** GPU L4 x4 · **Internet:** off · **Inputs:** the competition,
# `metric/gemma-4-developer-agent-wheelhouse` and the `gemma-4-e4b-it-qat-w4a16-ct` model (a copy
# of the official "Getting Started" notebook already has all three).
#
# Runs notebooks 02 → 03 → 01 in a single session so no intermediate datasets are needed:
#
# 1. synthesise tool-calling SFT conversations from the training tasks' reference patches and
#    mix in curated SWE-rebench trajectories already in the harness format (if attached);
# 2. LoRA-train Gemma 4 E4B on them (decompressed QAT weights, assistant-only loss, reasoning
#    kept where the chat template renders it);
# 3. build the submission with the adapter, start the scorer's vLLM server with it (fails loudly
#    if the adapter does not load) and score a few held-out tasks with the real harness;
# 4. write `/kaggle/working/submission.zip` (with LoRA) and `submission_baseline.zip` (without).
#
# The source code comes from `/tmp/gemma-swe-agent` (unpacked by a bootstrap cell) or from an
# attached `gemma-swe-agent` dataset.

# %%
import gc
import glob
import json
import os
import random
import sys
import time
from pathlib import Path

_CANDIDATES = (
    sorted(glob.glob("/tmp/gemma-swe-agent/src"))
    + sorted(glob.glob("/kaggle/input/*/gemma-swe-agent*/src"))
    + sorted(glob.glob("/kaggle/input/datasets/*/gemma-swe-agent*/src"))
    + sorted(glob.glob("/kaggle/input/datasets/*/*/gemma-swe-agent*/src"))
)
assert _CANDIDATES, "Unpack the bootstrap bundle or attach the gemma-swe-agent dataset."
SRC = _CANDIDATES[0]
REPO = Path(SRC).parent
sys.path.insert(0, SRC)

from gemma_swe.kaggle import runtime  # noqa: E402
from gemma_swe.kaggle.submission import (  # noqa: E402
    build_submission,
    load_eval_config,
    package_submission,
)
from gemma_swe.kaggle.synth import synthesize_all  # noqa: E402
from gemma_swe.kaggle.tasks import Snapshot, holdout_split, load_tasks  # noqa: E402

# ---- knobs -------------------------------------------------------------------------------
MODEL = "gemma-4-e4b-it-qat-w4a16-ct"
PROFILE = "gemma-e4b"  # competition/profiles/<name>.yaml: sampling + budgets for packaging
MAX_LEN = 16_384  # v8: at 10k every SWE-rebench trajectory was too long
RANK, ALPHA, DROPOUT = 16, 32, 0.05
LR, EPOCHS, GRAD_ACCUM = 1e-4, 1, 8
# External trajectories in the harness format (attach the public dataset
# adesolanke/gemma4-swe-agent-trajectories; CC BY 4.0, from SWE-rebench / Qwen3-Coder-480B).
EXTERNAL_GLOB = "/kaggle/input/**/conv_curated_v2.jsonl"
N_EXTERNAL = 800  # trajectories sampled from it (0 = synthetic data only)
MAX_TOOL_CHARS = 1_500  # external tool outputs keep head + tail (the harness caps at 5,000)
SYNTH_REPEAT = 2  # in-domain synthetic conversations are repeated this many times
TRAIN_HOURS = 6.5  # stop training after this long so packaging always fits in the 12 h session
SEED = 17
# Local CV on 6 tasks could not separate LoRA from baseline (0/6 each, ~45 min per variant);
# the leaderboard is the cheaper comparison. The vLLM adapter-load check still runs at 0.
LOCAL_EVAL_TASKS = 0  # held-out tasks scored per variant (0 = only check the server starts)
EVAL_BASELINE_TOO = False  # also start/score the prompt-only agent
WORK = Path("/kaggle/working")
TMP = Path("/kaggle/tmp")
TMP.mkdir(parents=True, exist_ok=True)
T0 = time.time()


def stamp(msg):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)


n = runtime.install_wheelhouse()
stamp(f"installed {n} wheels from the competition wheelhouse")

# %% [markdown]
# ## 1. SFT data from reference patches

# %%
DATA = runtime.COMPETITION_DIR
SUBMISSION_SRC = REPO / "competition" / "submission"
system_prompt = (SUBMISSION_SRC / "prompts" / "system.md").read_text()
budget = load_eval_config(SUBMISSION_SRC)
all_tasks = load_tasks(DATA / "tasks.jsonl")
train_tasks, val_tasks = holdout_split(all_tasks)


def snapshot(task):
    return Snapshot.from_tgz(DATA / "snapshots" / f"{task.instance_id}.tgz")


_probe = all_tasks[0]
_snap = snapshot(_probe)
stamp(
    f"probe {_probe.instance_id}: snapshot has {len(_snap.files)} files, e.g. "
    f"{sorted(_snap.files)[:5]}; patch files {_probe.source_files}; tests {_probe.test_files}"
)
del _snap

records = {"train": [], "validation": []}
skipped = {}
for split, tasks in (("train", train_tasks), ("validation", val_tasks)):
    for task, conv, why in synthesize_all(tasks, snapshot, system_prompt, budget=budget):
        if conv is None:
            key = str(why).split(":")[-1].strip()[:60]
            skipped[key] = skipped.get(key, 0) + 1
        else:
            records[split].append(conv.to_record())
stamp(
    f"SFT conversations: train {len(records['train'])}/{len(train_tasks)}, "
    f"validation {len(records['validation'])}/{len(val_tasks)}; skipped {skipped}"
)
(TMP / "sft").mkdir(exist_ok=True)
for split, rows in records.items():
    (TMP / "sft" / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

# %% [markdown]
# ## 2. LoRA SFT

# %%
import torch  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402

# Kaggle's image ships torchao 0.10, and PEFT raises ImportError while dispatching LoRA layers
# whenever an older torchao is importable. We never use torchao, so report it as absent.
for _name, _mod in list(sys.modules.items()):
    if _name.startswith("peft") and hasattr(_mod, "is_torchao_available"):
        _mod.is_torchao_available = lambda: False
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments  # noqa: E402

from gemma_swe.kaggle.harness import TOOL_SCHEMAS  # noqa: E402
from gemma_swe.kaggle.lora import finalize_adapter_config, language_model_target_regex  # noqa: E402
from gemma_swe.kaggle.render import IGNORE_INDEX, RenderError, tokenize_conversation  # noqa: E402

random.seed(SEED)
torch.manual_seed(SEED)
model_dir = runtime.model_path(MODEL)
tok = AutoTokenizer.from_pretrained(model_dir)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
TOOLS = list(TOOL_SCHEMAS.values())


def encode(rows):
    out, bad, plain, too_long = [], {}, 0, []
    for r in rows:
        try:
            out.append(tokenize_conversation(tok, r["messages"], TOOLS, MAX_LEN))
            continue
        except RenderError as exc:
            first = exc
        if any(k in m for m in r["messages"] for k in REASONING_KEYS):
            # templates that drop earlier turns' thoughts are not prefix-stable: train without
            try:
                out.append(tokenize_conversation(tok, strip_reasoning(r["messages"]), TOOLS, MAX_LEN))
                plain += 1
                continue
            except RenderError as exc:
                first = exc
        if "max_length" in str(first):
            too_long.append(int(str(first).split(" has ")[1].split(" tokens")[0]))
            key = "too long"
        else:
            key = str(first).split(" at ")[0][:60]
        bad[key] = bad.get(key, 0) + 1
    stamp(f"encoded {len(out)}/{len(rows)} ({plain} without reasoning); skipped {bad}")
    if too_long:
        s = sorted(too_long)
        stamp(f"  too-long lengths: min {s[0]}, median {s[len(s) // 2]}, max {s[-1]}")
    if out:
        s = sorted(len(x["input_ids"]) for x in out)
        stamp(f"  kept lengths: median {s[len(s) // 2]}, p90 {s[int(len(s) * 0.9)]}, max {s[-1]}")
    return out


from gemma_swe.kaggle.external import (  # noqa: E402
    REASONING_KEYS,
    detect_reasoning_key,
    select,
    strip_reasoning,
    to_conversation,
)

REASONING_KEY = detect_reasoning_key(tok)
stamp(f"chat template reasoning key: {REASONING_KEY}")
external_rows = []
_ext = sorted(glob.glob(EXTERNAL_GLOB, recursive=True))
if N_EXTERNAL and _ext:
    raw = [json.loads(ln) for ln in Path(_ext[0]).read_text().splitlines() if ln.strip()]
    task_repos = {t.repo for t in all_tasks}  # never train on the public tasks' repositories
    for rec in select(raw, N_EXTERNAL, exclude_repos=task_repos, seed=SEED):
        msgs = to_conversation(
            rec,
            system_prompt,
            reasoning_key=REASONING_KEY,
            budget=budget,
            max_tool_chars=MAX_TOOL_CHARS,
        )
        if msgs is not None:
            external_rows.append({"messages": msgs})
    del raw
    stamp(f"external trajectories: {len(external_rows)} from {_ext[0]}")
else:
    stamp(f"no external trajectories (N_EXTERNAL={N_EXTERNAL}, found={_ext})")

train_ds = encode(records["train"]) * SYNTH_REPEAT + encode(external_rows)
random.Random(SEED).shuffle(train_ds)
val_ds = encode(records["validation"])
assert train_ds, "no trainable conversations: chat template not prefix-stable or MAX_LEN too small"
lengths = sorted(len(x["input_ids"]) for x in train_ds)
trained = sum(sum(lab != IGNORE_INDEX for lab in x["labels"]) for x in train_ds)
stamp(f"tokens: median {lengths[len(lengths) // 2]}, max {lengths[-1]}, trainable {trained}")

try:
    from transformers import AutoModelForImageTextToText
except ImportError:
    AutoModelForImageTextToText = None
load_kwargs = dict(torch_dtype=torch.bfloat16, device_map="auto", low_cpu_mem_usage=True)
try:
    from transformers import CompressedTensorsConfig

    load_kwargs["quantization_config"] = CompressedTensorsConfig(run_compressed=False)
except ImportError:
    stamp("CompressedTensorsConfig unavailable; loading as stored")

model = None
for cls in (AutoModelForImageTextToText, AutoModelForCausalLM):
    if cls is None:
        continue
    try:
        model = cls.from_pretrained(model_dir, **load_kwargs)
        stamp(f"loaded {MODEL} with {cls.__name__}")
        break
    except (ValueError, KeyError, OSError, TypeError) as exc:
        stamp(f"{cls.__name__} failed: {exc}")
assert model is not None
model.config.use_cache = False
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
model = get_peft_model(
    model,
    LoraConfig(
        r=RANK,
        lora_alpha=ALPHA,
        lora_dropout=DROPOUT,
        target_modules=language_model_target_regex(),
        bias="none",
        task_type="CAUSAL_LM",
    ),
)
model.print_trainable_parameters()


class AssistantOnlyTrainer(Trainer):
    """Cross-entropy on assistant tokens only, without materialising full-vocabulary logits.

    Gemma 4's vocabulary is ~262k, so float32 logits for a 12k-token conversation are ~11 GiB.
    Only ~6% of positions are trained, so logits are requested for those positions alone
    (``logits_to_keep`` with an index tensor), falling back to the LM head on hidden states.
    """

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        targets = labels[:, 1:]
        # batch size is 1; CPU indices work whichever GPU holds the last layer (device_map="auto")
        keep = (targets != IGNORE_INDEX)[0].nonzero().squeeze(-1).cpu()
        try:
            # a list (not a tensor): accelerate's hooks move tensor kwargs to the first GPU
            out = model(**inputs, logits_to_keep=keep.tolist())
            logits = out.logits[0]
            if logits.shape[0] != keep.shape[0]:
                raise TypeError("logits_to_keep ignored")
        except (TypeError, RuntimeError) as exc:
            if isinstance(exc, RuntimeError) and "indices" not in str(exc):
                raise
            out = model(**inputs, output_hidden_states=True, logits_to_keep=1)
            hidden = out.hidden_states[-1][0, keep]
            logits = model.get_output_embeddings()(hidden)
            cap = getattr(model.config.get_text_config(), "final_logit_softcapping", None)
            if cap:
                logits = torch.tanh(logits / cap) * cap
        loss = torch.nn.functional.cross_entropy(
            logits.float(), targets[0].cpu()[keep].to(logits.device)
        )
        return (loss, out) if return_outputs else loss


def collate(batch):
    width = max(len(x["input_ids"]) for x in batch)

    def padded(key, value):
        return torch.tensor([x[key] + [value] * (width - len(x[key])) for x in batch])

    return {
        "input_ids": padded("input_ids", tok.pad_token_id),
        "attention_mask": padded("attention_mask", 0),
        "labels": padded("labels", IGNORE_INDEX),
    }


trainer = AssistantOnlyTrainer(
    model=model,
    args=TrainingArguments(
        output_dir=str(TMP / "lora-run"),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=GRAD_ACCUM,
        num_train_epochs=EPOCHS,
        learning_rate=LR,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        bf16=True,
        logging_steps=2,
        eval_strategy="epoch" if val_ds else "no",
        save_strategy="no",
        report_to=[],
        remove_unused_columns=False,
        prediction_loss_only=True,  # eval logits are partial (trained positions only)
        seed=SEED,
    ),
    train_dataset=train_ds,
    eval_dataset=val_ds or None,
    data_collator=collate,
)
from transformers import TrainerCallback  # noqa: E402


class StopAfter(TrainerCallback):
    """Stop cleanly after TRAIN_HOURS so saving and packaging always fit the 12 h session."""

    def __init__(self, hours):
        self.deadline = time.time() + hours * 3600

    def on_step_end(self, args, state, control, **kwargs):
        if time.time() > self.deadline:
            stamp(f"time budget reached at step {state.global_step}; stopping")
            control.should_training_stop = True
        return control


trainer.add_callback(StopAfter(TRAIN_HOURS))
trainer.model_accepts_loss_kwargs = False  # let Trainer average over grad-accum steps
trainer.train()
for row in trainer.state.log_history:
    print(row)
if val_ds:
    stamp(f"final validation: {trainer.evaluate()}")

ADAPTER = WORK / "adapter"
ADAPTER.mkdir(parents=True, exist_ok=True)
model.save_pretrained(ADAPTER, safe_serialization=True)
finalize_adapter_config(ADAPTER, MODEL)
from safetensors import safe_open  # noqa: E402

with safe_open(str(ADAPTER / "adapter_model.safetensors"), "pt") as f:
    keys = list(f.keys())
assert keys and all("language_model" in k for k in keys), [k for k in keys if "language_model" not in k][:5]
stamp(f"adapter saved: {len(keys)} tensors, e.g. {keys[0]}")

del trainer, model
gc.collect()
torch.cuda.empty_cache()

# %% [markdown]
# ## 3. Build both submissions; load the LoRA one in the scorer's vLLM server; local CV

# %%
LORA_DIR = WORK / "submission_lora"
BASE_DIR = WORK / "submission_base"
from gemma_swe.kaggle.submission import load_profile  # noqa: E402

_profile = load_profile(REPO / "competition" / "profiles" / f"{PROFILE}.yaml")
assert _profile["model"] == MODEL, (_profile["model"], MODEL)
print(build_submission(SUBMISSION_SRC, LORA_DIR, profile=_profile, adapter_dir=ADAPTER).summary())
print(build_submission(SUBMISSION_SRC, BASE_DIR, profile=_profile).summary())

from swegemma.models import load_tasks as load_harness_tasks  # noqa: E402

by_id = {t.instance_id: t for t in load_harness_tasks(DATA / "tasks.jsonl")}
cv_tasks = [by_id[t.instance_id] for t in val_tasks][:LOCAL_EVAL_TASKS]
scores = {}
variants = [("lora", LORA_DIR)] + ([("base", BASE_DIR)] if EVAL_BASELINE_TOO else [])
for name, agent_dir in variants:
    server, models, adapters, _ = runtime.start_server(agent_dir)
    stamp(f"vLLM server up for {name} (adapters: {list(getattr(adapters, 'adapters', {}) or {})})")
    if cv_tasks:
        log = WORK / f"cv_{name}.jsonl"
        evaluator = runtime.make_evaluator(agent_dir, models, adapters, TMP / f"results_{name}")
        runtime.evaluate_tasks(evaluator, cv_tasks, log)
        scores[name] = runtime.summarize(log)
        stamp(f"{name}: {scores[name]}")
    server.stop()
    gc.collect()
    time.sleep(10)

# %% [markdown]
# ## 4. Package

# %%
package_submission(LORA_DIR, WORK / "submission.zip")
package_submission(BASE_DIR, WORK / "submission_baseline.zip")
(WORK / "cv_summary.json").write_text(json.dumps(scores, indent=2))
stamp(f"done. local CV: {json.dumps(scores)}")
for p in sorted(WORK.glob("*.zip")):
    print(p, f"{p.stat().st_size / 1024**2:.1f} MiB")
os.system("ls -la /kaggle/working")
