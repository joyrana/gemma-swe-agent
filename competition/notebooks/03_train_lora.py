# %% [markdown]
# # Gemma SWE Agent — LoRA SFT of Gemma 4 E4B on agent trajectories
#
# **Accelerator:** GPU L4 x4 · **Internet:** off · **Inputs:** the competition, the wheelhouse,
# the `gemma-4-e4b-it-qat-w4a16-ct` model, the `gemma-swe-agent` source dataset and the SFT data
# from `02_build_sft_data` (plus, after a rejection-sampling round, `rft.jsonl` from
# `04_rejection_sampling`).
#
# * The QAT checkpoint is **decompressed to bf16** so LoRA is trained on exactly the weights vLLM
#   serves at scoring time.
# * LoRA targets only the text decoder's projections (no vision/audio towers).
# * Conversations are rendered with Gemma 4's own chat template and tool schemas; loss is on
#   assistant turns only (tool observations, prompts and the issue are masked).
#
# Output: `/kaggle/working/adapter/{adapter_config.json, adapter_model.safetensors}` — save the
# notebook output as a dataset (e.g. `gemma-swe-lora`) and attach it to `01_submit`.

# %%
import glob
import json
import random
import sys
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
sys.path.insert(0, SRC)

from gemma_swe.kaggle import runtime  # noqa: E402

runtime.install_wheelhouse()

# ---- knobs -------------------------------------------------------------------------------
MODEL = "gemma-4-e4b-it-qat-w4a16-ct"
DATA_GLOBS = ["/kaggle/input/*/gemma-swe-sft*/sft/train.jsonl", "/kaggle/input/*/gemma-swe-rft*/rft.jsonl"]
VAL_GLOB = "/kaggle/input/*/gemma-swe-sft*/sft/validation.jsonl"
MAX_LEN = 12_288
RANK, ALPHA, DROPOUT = 16, 32, 0.05
LR, EPOCHS, GRAD_ACCUM = 1e-4, 2, 8
SEED = 17
OUT = Path("/kaggle/working/adapter")

# %%
import torch  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402

# torchao 0.10 on the Kaggle image breaks PEFT's LoRA dispatch; we never use torchao.
for _name, _mod in list(sys.modules.items()):
    if _name.startswith("peft") and hasattr(_mod, "is_torchao_available"):
        _mod.is_torchao_available = lambda: False
from transformers import AutoTokenizer  # noqa: E402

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


def load_records(patterns):
    rows = []
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            rows += [json.loads(ln) for ln in Path(path).read_text().splitlines() if ln.strip()]
            print(f"{path}: {len(rows)} records so far")
    return rows


def encode(rows):
    out, skipped = [], {}
    for r in rows:
        try:
            out.append(tokenize_conversation(tok, r["messages"], TOOLS, MAX_LEN))
        except RenderError as exc:
            key = str(exc).split(" at ")[0][:60]
            skipped[key] = skipped.get(key, 0) + 1
    print(f"encoded {len(out)}/{len(rows)}; skipped {skipped}")
    return out


train_rows = load_records(DATA_GLOBS)
val_rows = load_records([VAL_GLOB])
train_ds, val_ds = encode(train_rows), encode(val_rows)
assert train_ds, "no trainable conversations — check the chat template / MAX_LEN"
lengths = sorted(len(x["input_ids"]) for x in train_ds)
print(f"tokens: median {lengths[len(lengths) // 2]}, max {lengths[-1]}")
trained = sum(sum(lab != IGNORE_INDEX for lab in x["labels"]) for x in train_ds)
print(f"trainable tokens: {trained} ({trained / sum(lengths):.1%})")

# %%
from transformers import AutoModelForCausalLM  # noqa: E402

try:
    from transformers import AutoModelForImageTextToText  # noqa: E402
except ImportError:  # older transformers
    AutoModelForImageTextToText = None

load_kwargs = dict(torch_dtype=torch.bfloat16, device_map="auto", low_cpu_mem_usage=True)
try:
    from transformers import CompressedTensorsConfig

    load_kwargs["quantization_config"] = CompressedTensorsConfig(run_compressed=False)
except ImportError:
    print("CompressedTensorsConfig unavailable; loading as stored")

model = None
for cls in (AutoModelForImageTextToText, AutoModelForCausalLM):
    if cls is None:
        continue
    try:
        model = cls.from_pretrained(model_dir, **load_kwargs)
        print(f"loaded with {cls.__name__}")
        break
    except (ValueError, KeyError, OSError) as exc:
        print(f"{cls.__name__}: {exc}")
assert model is not None
model.config.use_cache = False
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()

lora = LoraConfig(
    r=RANK,
    lora_alpha=ALPHA,
    lora_dropout=DROPOUT,
    target_modules=language_model_target_regex(),
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora)
model.print_trainable_parameters()

# %%
from transformers import Trainer, TrainingArguments  # noqa: E402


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
    pad = tok.pad_token_id

    def padded(key, value):
        return torch.tensor([x[key] + [value] * (width - len(x[key])) for x in batch])

    return {
        "input_ids": padded("input_ids", pad),
        "attention_mask": padded("attention_mask", 0),
        "labels": padded("labels", IGNORE_INDEX),
    }


args = TrainingArguments(
    output_dir="/kaggle/tmp/lora-run",
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=GRAD_ACCUM,
    num_train_epochs=EPOCHS,
    learning_rate=LR,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    weight_decay=0.0,
    bf16=True,
    logging_steps=5,
    eval_strategy="epoch" if val_ds else "no",
    save_strategy="no",
    report_to=[],
    remove_unused_columns=False,
    prediction_loss_only=True,  # eval logits are partial (trained positions only)
    group_by_length=True,
    seed=SEED,
)
trainer = AssistantOnlyTrainer(
    model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds or None, data_collator=collate
)
trainer.model_accepts_loss_kwargs = False  # let Trainer average over grad-accum steps
trainer.train()
if val_ds:
    print(trainer.evaluate())

# %%
OUT.mkdir(parents=True, exist_ok=True)
model.save_pretrained(OUT, safe_serialization=True)
cfg = finalize_adapter_config(OUT, MODEL)
print(json.dumps(cfg, indent=2))

from safetensors import safe_open  # noqa: E402

with safe_open(str(OUT / "adapter_model.safetensors"), "pt") as f:
    keys = list(f.keys())
assert keys and all("language_model" in k for k in keys), [k for k in keys if "language_model" not in k][:5]
print(f"{len(keys)} tensors, e.g. {keys[0]}")
print(f"adapter size: {(OUT / 'adapter_model.safetensors').stat().st_size / 1024**2:.1f} MiB")
