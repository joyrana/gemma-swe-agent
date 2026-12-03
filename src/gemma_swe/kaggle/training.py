"""LoRA SFT of Gemma 4 on agent trajectories (shared by notebooks 03 and 05).

Heavy dependencies (``torch``, ``transformers``, ``peft``, ``safetensors``) are imported inside
the functions that need them, so this module imports — and its pure parts are unit-tested —
without the ML stack.

Design notes, each learned on Kaggle's 4×L4 image:

* The QAT checkpoint is **decompressed to bf16** (``CompressedTensorsConfig(run_compressed=False)``)
  so LoRA trains on exactly the weights vLLM serves at scoring time.
* LoRA targets the text decoder's projections only (:func:`language_model_target_regex`).
* Loss is on assistant tokens only and is computed **without full-vocabulary logits**: Gemma 4's
  vocabulary is ~262k, so float32 logits for a 12k-token conversation are ~11 GiB, while only
  ~6% of positions are trained. :func:`assistant_only_loss` asks the model for those positions
  alone (``logits_to_keep``) and falls back to the LM head on hidden states.
* Kaggle's image ships torchao 0.10, which makes PEFT raise ``ImportError`` while dispatching
  LoRA layers; :func:`disable_peft_torchao` reports torchao as absent (it is never used).
"""

from __future__ import annotations

import logging
import random
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from gemma_swe.kaggle.external import REASONING_KEYS, strip_reasoning
from gemma_swe.kaggle.harness import TOOL_SCHEMAS
from gemma_swe.kaggle.lora import finalize_adapter_config, language_model_target_regex
from gemma_swe.kaggle.render import IGNORE_INDEX, ChatTokenizer, RenderError, tokenize_conversation

log = logging.getLogger("gemma_swe.training")

Example = dict[str, list[int]]


@dataclass(frozen=True)
class LoraHyperparameters:
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    learning_rate: float = 1e-4
    epochs: float = 1.0
    grad_accum: int = 8
    warmup_ratio: float = 0.05
    logging_steps: int = 2
    seed: int = 17

    def validate(self) -> None:
        if not 1 <= self.rank <= 128:
            raise ValueError(f"rank must be in [1, 128] (competition limit), got {self.rank}")
        if self.learning_rate <= 0 or self.epochs <= 0 or self.grad_accum < 1:
            raise ValueError("learning_rate and epochs must be > 0 and grad_accum >= 1")
        if not 0 <= self.dropout < 1:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")


# --------------------------------------------------------------------------- data (pure)


@dataclass
class EncodeStats:
    total: int = 0
    kept: int = 0
    without_reasoning: int = 0
    skipped: Counter[str] = field(default_factory=Counter)
    too_long: list[int] = field(default_factory=list)

    def summary(self) -> str:
        msg = (
            f"encoded {self.kept}/{self.total} ({self.without_reasoning} without reasoning); "
            f"skipped {dict(self.skipped)}"
        )
        if self.too_long:
            s = sorted(self.too_long)
            msg += f"; too-long lengths min {s[0]}, median {s[len(s) // 2]}, max {s[-1]}"
        return msg


def _too_long_length(exc: RenderError) -> int | None:
    text = str(exc)
    if "max_length" not in text or " has " not in text:
        return None
    try:
        return int(text.split(" has ")[1].split(" tokens")[0])
    except ValueError:
        return None


def encode_conversations(
    tok: ChatTokenizer,
    rows: Sequence[dict[str, Any]],
    max_length: int,
    tools: list[dict[str, Any]] | None = None,
) -> tuple[list[Example], EncodeStats]:
    """Tokenize ``rows`` (``{"messages": [...]}``) with assistant-only labels.

    Conversations whose reasoning makes the chat template non-prefix-stable are retried without
    reasoning; conversations that still fail are counted in the returned stats, not raised.
    """
    tools = list(TOOL_SCHEMAS.values()) if tools is None else tools
    stats = EncodeStats(total=len(rows))
    out: list[Example] = []
    for row in rows:
        messages = row["messages"]
        try:
            out.append(tokenize_conversation(tok, messages, tools, max_length))
            continue
        except RenderError as exc:
            error = exc
        if any(key in m for m in messages for key in REASONING_KEYS):
            try:
                out.append(tokenize_conversation(tok, strip_reasoning(messages), tools, max_length))
                stats.without_reasoning += 1
                continue
            except RenderError as exc:
                error = exc
        length = _too_long_length(error)
        if length is not None:
            stats.too_long.append(length)
            stats.skipped["too long"] += 1
        else:
            stats.skipped[str(error).split(" at ")[0][:60]] += 1
    stats.kept = len(out)
    return out, stats


def mix_datasets(
    synthetic: list[Example],
    external: list[Example],
    *,
    synthetic_repeat: int = 1,
    seed: int = 17,
) -> list[Example]:
    """In-domain synthetic examples repeated ``synthetic_repeat`` times plus external ones,
    shuffled reproducibly."""
    if synthetic_repeat < 1:
        raise ValueError("synthetic_repeat must be >= 1")
    mixed = synthetic * synthetic_repeat + external
    random.Random(seed).shuffle(mixed)
    return mixed


def token_summary(dataset: Sequence[Example]) -> str:
    if not dataset:
        return "empty dataset"
    lengths = sorted(len(x["input_ids"]) for x in dataset)
    trained = sum(sum(lab != IGNORE_INDEX for lab in x["labels"]) for x in dataset)
    total = sum(lengths)
    return (
        f"{len(dataset)} examples; tokens median {lengths[len(lengths) // 2]}, "
        f"p90 {lengths[int(len(lengths) * 0.9)]}, max {lengths[-1]}; "
        f"trainable {trained} ({trained / total:.1%})"
    )


def pad_batch(batch: Sequence[Example], pad_token_id: int) -> dict[str, list[list[int]]]:
    """Right-pad ``input_ids`` / ``attention_mask`` / ``labels`` to the longest example."""
    width = max(len(x["input_ids"]) for x in batch)
    fill = {"input_ids": pad_token_id, "attention_mask": 0, "labels": IGNORE_INDEX}
    return {
        key: [x[key] + [value] * (width - len(x[key])) for x in batch]
        for key, value in fill.items()
    }


def make_collator(pad_token_id: int) -> Callable[[Sequence[Example]], dict[str, Any]]:
    """A ``Trainer`` data collator returning ``torch.long`` tensors."""
    import torch

    def collate(batch: Sequence[Example]) -> dict[str, Any]:
        return {
            k: torch.tensor(v, dtype=torch.long) for k, v in pad_batch(batch, pad_token_id).items()
        }

    return collate


# --------------------------------------------------------------------------- model


def disable_peft_torchao() -> None:
    """Make PEFT treat torchao as absent (Kaggle's torchao 0.10 breaks LoRA dispatch).

    Must run after ``import peft`` and before ``get_peft_model``.
    """
    patched = 0
    for name, module in list(sys.modules.items()):
        if name.startswith("peft") and hasattr(module, "is_torchao_available"):
            setattr(module, "is_torchao_available", lambda: False)  # noqa: B010
            patched += 1
    log.debug("torchao check disabled in %d peft modules", patched)


def load_tokenizer(model_dir: Path) -> Any:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_lora_model(model_dir: Path, hp: LoraHyperparameters) -> Any:
    """Gemma 4 with decompressed QAT weights across all GPUs, wrapped with a LoRA adapter."""
    import peft
    import torch
    import transformers

    disable_peft_torchao()
    kwargs: dict[str, Any] = {
        "torch_dtype": torch.bfloat16,
        "device_map": "auto",
        "low_cpu_mem_usage": True,
    }
    if hasattr(transformers, "CompressedTensorsConfig"):
        kwargs["quantization_config"] = transformers.CompressedTensorsConfig(run_compressed=False)
    else:
        log.warning("CompressedTensorsConfig unavailable; loading the checkpoint as stored")

    model = None
    errors: list[str] = []
    for cls_name in ("AutoModelForImageTextToText", "AutoModelForCausalLM"):
        cls = getattr(transformers, cls_name, None)
        if cls is None:
            continue
        try:
            model = cls.from_pretrained(model_dir, **kwargs)
            log.info("loaded %s with %s", model_dir.name, cls_name)
            break
        except (ValueError, KeyError, OSError, TypeError) as exc:
            errors.append(f"{cls_name}: {exc}")
    if model is None:
        raise RuntimeError(f"could not load {model_dir}: {errors}")

    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = peft.get_peft_model(
        model,
        peft.LoraConfig(
            r=hp.rank,
            lora_alpha=hp.alpha,
            lora_dropout=hp.dropout,
            target_modules=language_model_target_regex(),
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    trainable, total = model.get_nb_trainable_parameters()
    log.info("trainable parameters: %d / %d (%.3f%%)", trainable, total, 100 * trainable / total)
    return model


# --------------------------------------------------------------------------- training


def warmup_kwargs(ratio: float) -> dict[str, float]:
    """Warmup as a fraction of training, for whichever ``transformers`` is installed.

    ``transformers`` 5 removed ``TrainingArguments.warmup_ratio``; its ``warmup_steps`` accepts a
    float in ``[0, 1)`` as that fraction instead. Kaggle's image still ships 4.x.
    """
    import dataclasses

    from transformers import TrainingArguments

    fields = {f.name for f in dataclasses.fields(TrainingArguments)}
    return {"warmup_ratio" if "warmup_ratio" in fields else "warmup_steps": ratio}


def assistant_only_loss(model: Any, inputs: dict[str, Any]) -> tuple[Any, Any]:
    """Cross-entropy over assistant positions only; returns ``(loss, model_output)``.

    ``inputs`` holds a batch of one (``labels`` included). Indices are passed as a Python list:
    accelerate's hooks would move a tensor kwarg to the first GPU, while the last layer may live
    on another one under ``device_map="auto"``.
    """
    import torch

    inputs = dict(inputs)
    labels = inputs.pop("labels")
    if labels.shape[0] != 1:
        raise ValueError("assistant_only_loss expects per_device_train_batch_size=1")
    targets = labels[0, 1:].cpu()
    keep = (targets != IGNORE_INDEX).nonzero().squeeze(-1)
    if keep.numel() == 0:
        raise ValueError("batch has no trainable tokens")
    try:
        out = model(**inputs, logits_to_keep=keep.tolist())
        logits = out.logits[0]
        if logits.shape[0] != keep.shape[0]:
            raise TypeError("model ignored logits_to_keep")
    except (TypeError, RuntimeError) as exc:
        if isinstance(exc, RuntimeError) and "indices" not in str(exc):
            raise
        out = model(**inputs, output_hidden_states=True, logits_to_keep=1)
        hidden = out.hidden_states[-1][0, keep.to(out.hidden_states[-1].device)]
        logits = model.get_output_embeddings()(hidden)
        config = model.config
        text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
        cap = getattr(text_config, "final_logit_softcapping", None)
        if cap:
            logits = torch.tanh(logits / cap) * cap
    loss = torch.nn.functional.cross_entropy(logits.float(), targets[keep].to(logits.device))
    return loss, out


def build_trainer(
    model: Any,
    tok: Any,
    hp: LoraHyperparameters,
    train_ds: list[Example],
    val_ds: list[Example],
    *,
    output_dir: Path,
    max_hours: float | None = None,
) -> Any:
    """A ``transformers.Trainer`` with assistant-only loss and an optional wall-clock budget."""
    from transformers import Trainer, TrainerCallback, TrainingArguments

    class AssistantOnlyTrainer(Trainer):  # type: ignore[misc]
        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            loss, out = assistant_only_loss(model, inputs)
            return (loss, out) if return_outputs else loss

    class TimeBudget(TrainerCallback):  # type: ignore[misc]
        """Stop cleanly once ``hours`` have passed so saving and packaging still fit."""

        def __init__(self, hours: float) -> None:
            self.deadline = time.time() + hours * 3600

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            if time.time() > self.deadline:
                log.warning("time budget reached at step %d; stopping", state.global_step)
                control.should_training_stop = True
            return control

    args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=hp.grad_accum,
        num_train_epochs=hp.epochs,
        learning_rate=hp.learning_rate,
        lr_scheduler_type="cosine",
        **warmup_kwargs(hp.warmup_ratio),
        bf16=True,
        logging_steps=hp.logging_steps,
        eval_strategy="epoch" if val_ds else "no",
        save_strategy="no",
        report_to=[],
        remove_unused_columns=False,
        prediction_loss_only=True,  # eval logits are partial (trained positions only)
        seed=hp.seed,
    )
    trainer = AssistantOnlyTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds or None,
        data_collator=make_collator(tok.pad_token_id),
    )
    trainer.model_accepts_loss_kwargs = False  # Trainer averages over grad-accum steps itself
    if max_hours is not None:
        trainer.add_callback(TimeBudget(max_hours))
    return trainer


def save_adapter(model: Any, out_dir: Path, base_model: str) -> list[str]:
    """Save the adapter, finalize its config for the harness and verify its tensors.

    Raises ``RuntimeError`` if the adapter is empty or touches anything outside the language
    model (the harness serves the text decoder only).
    """
    from safetensors import safe_open

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    finalize_adapter_config(out_dir, base_model)
    with safe_open(str(out_dir / "adapter_model.safetensors"), "pt") as fh:
        keys = list(fh.keys())
    stray = [k for k in keys if "language_model" not in k]
    if not keys or stray:
        raise RuntimeError(
            f"invalid adapter: {len(keys)} tensors, outside language model {stray[:5]}"
        )
    size = (out_dir / "adapter_model.safetensors").stat().st_size / 1024**2
    log.info("adapter saved to %s: %d tensors, %.1f MiB", out_dir, len(keys), size)
    return keys


def seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    torch.manual_seed(seed)


def release_gpu_memory() -> None:
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
