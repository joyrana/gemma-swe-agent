"""Make a PEFT LoRA adapter loadable by the scorer's vLLM server.

The competition's sample adapters are plain PEFT ``LORA`` / ``CAUSAL_LM`` configs whose
``target_modules`` is a list of short module names (``q_proj``, ``o_proj``…). Training on a
multimodal Gemma 4 checkpoint with a regex that restricts LoRA to the language model leaves a
regex string in ``target_modules``; vLLM matches by module *suffix*, so we rewrite it to the
plain list and record the competition model name.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from gemma_swe.kaggle import harness

LANGUAGE_MODEL_PROJ = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def language_model_target_regex(modules: tuple[str, ...] = LANGUAGE_MODEL_PROJ) -> str:
    """PEFT ``target_modules`` regex: only the text decoder's projections (no vision/audio)."""
    return rf".*language_model.*\.({'|'.join(re.escape(m) for m in modules)})$"


def finalize_adapter_config(adapter_dir: Path, base_model: str) -> dict[str, Any]:
    if base_model not in harness.ALLOWED_MODELS:
        raise ValueError(f"{base_model!r} is not an official competition model")
    path = Path(adapter_dir) / "adapter_config.json"
    cfg: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    tm = cfg.get("target_modules")
    if isinstance(tm, str):
        names = re.findall(r"[A-Za-z_]+_proj", tm)
        cfg["target_modules"] = sorted(set(names)) or list(LANGUAGE_MODEL_PROJ)
    cfg["base_model_name_or_path"] = f"google/{base_model}"
    cfg["inference_mode"] = True
    cfg["task_type"] = "CAUSAL_LM"
    if int(cfg.get("r", 0)) > harness.MAX_LORA_RANK:
        raise ValueError(f"LoRA rank {cfg.get('r')} exceeds the scorer's max_lora_rank 128")
    for key in ("use_dora", "modules_to_save"):
        if cfg.get(key):
            raise ValueError(f"{key} is not supported by vLLM LoRA serving")
    path.write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return cfg
