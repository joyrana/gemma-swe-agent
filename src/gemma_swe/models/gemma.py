"""In-process Gemma 4 inference with Hugging Face transformers (+ optional PEFT adapter).

Heavy imports happen inside ``__init__`` so the core package never requires torch.

Verification status (update when confirmed against the installed transformers version):
* Model ids ``google/gemma-4-{E2B,E4B,26B-A4B,31B}-it`` — confirmed from public listings.
* Chat template: loaded from the checkpoint's tokenizer. Older Gemma templates rejected a
  ``system`` role; we fall back to folding the system prompt into the first user turn.
* Model class: ``AutoModelForCausalLM`` first, then ``AutoModelForImageTextToText`` for
  checkpoints that ship as multimodal wrappers.
For throughput-heavy evaluation prefer serving with vLLM and ``provider: openai_compatible``.
"""

from __future__ import annotations

import time
from typing import Any

from gemma_swe.config import ModelSection
from gemma_swe.models.interface import Generation, Message, ModelError, ModelProvider, ProviderInfo


def fold_system_prompt(messages: list[Message]) -> list[dict[str, str]]:
    """Merge a leading system message into the first user message."""
    msgs = [m.model_dump() for m in messages]
    if msgs and msgs[0]["role"] == "system":
        system = msgs.pop(0)["content"]
        if msgs and msgs[0]["role"] == "user":
            msgs[0] = {"role": "user", "content": f"{system}\n\n{msgs[0]['content']}"}
        else:
            msgs.insert(0, {"role": "user", "content": system})
    return msgs


class GemmaProvider(ModelProvider):
    def __init__(self, config: ModelSection) -> None:
        try:
            import torch
            import transformers
        except ImportError as e:  # pragma: no cover - exercised only without the train extra
            raise ModelError(
                "GemmaProvider needs the training stack: pip install -e '.[train]'"
            ) from e
        self._torch: Any = torch
        self.config = config
        dtype = {
            "auto": "auto",
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
        }[config.dtype]
        kwargs: dict[str, Any] = {"torch_dtype": dtype, "device_map": "auto"}
        if config.revision:
            kwargs["revision"] = config.revision
        if config.load_in_4bit:
            kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            config.name, revision=config.revision
        )
        model: Any = None
        errors: list[str] = []
        for cls_name in ("AutoModelForCausalLM", "AutoModelForImageTextToText"):
            cls = getattr(transformers, cls_name, None)
            if cls is None:
                continue
            try:
                model = cls.from_pretrained(config.name, **kwargs)
                break
            except (ValueError, KeyError) as e:
                errors.append(f"{cls_name}: {e}")
        if model is None:
            raise ModelError(f"could not load {config.name}: {errors}")
        if config.adapter_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, config.adapter_path)
        model.eval()
        self.model = model

    @property
    def info(self) -> ProviderInfo:
        return ProviderInfo(
            provider="gemma",
            name=self.config.name,
            revision=self.config.revision,
            adapter_path=self.config.adapter_path,
        )

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def _encode(self, messages: list[Message]) -> Any:
        try:
            return self.tokenizer.apply_chat_template(
                [m.model_dump() for m in messages],
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            )
        except Exception:  # template rejects the system role
            return self.tokenizer.apply_chat_template(
                fold_system_prompt(messages),
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            )

    def generate(
        self,
        messages: list[Message],
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
    ) -> Generation:
        torch = self._torch
        started = time.monotonic()
        inputs = self._encode(messages).to(self.model.device)
        n_in = int(inputs["input_ids"].shape[-1])
        if n_in > self.config.max_context_tokens:
            raise ModelError(f"prompt has {n_in} tokens > max_context_tokens")
        torch.manual_seed(seed)
        gen_kwargs: dict[str, Any] = {"max_new_tokens": max_new_tokens}
        if temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=temperature, top_p=top_p)
        else:
            gen_kwargs.update(do_sample=False)
        with torch.inference_mode():
            out = self.model.generate(**inputs, **gen_kwargs)
        new_tokens = out[0, n_in:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        finish = "length" if len(new_tokens) >= max_new_tokens else "stop"
        return Generation(
            text=text,
            tokens_in=n_in,
            tokens_out=len(new_tokens),
            finish_reason=finish,
            latency_s=round(time.monotonic() - started, 3),
        )
