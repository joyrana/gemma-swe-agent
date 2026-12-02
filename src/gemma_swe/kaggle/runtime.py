"""Kaggle-notebook runtime: wheelhouse install, vLLM server, local harness evaluation.

Only usable inside a Kaggle notebook attached to the competition (it imports ``swegemma``,
``adk_submission``, ``google.adk``, ``litellm`` and ``torch`` from the competition wheelhouse).
The code follows the official "Getting Started – Gemma 4 Developer Agent" notebook so local
cross-validation runs the *same* harness, budgets and context management as the scorer.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import glob
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from gemma_swe.kaggle import harness

log = logging.getLogger("gemma_swe.runtime")

COMPETITION_DIR = Path("/kaggle/input/competitions/gemma-4-developer-agent")
WHEELHOUSE_DIR = Path("/kaggle/input/datasets/metric/gemma-4-developer-agent-wheelhouse")
MODELS_DIR = Path("/kaggle/input/models/google/gemma-4/other")
MODEL_VLLM_EXTRA_ARGS: dict[str, tuple[str, ...]] = {
    "gemma-4-12b-it-qat-w4a16-ct": (
        "--hf-overrides",
        '{"architectures": ["Gemma4ForCausalLM"], "model_type": "gemma4"}',
    ),
}

_ENV = {
    "TRANSFORMERS_NO_TF": "1",
    "TRANSFORMERS_NO_FLAX": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "VLLM_NO_USAGE_STATS": "1",
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    "VLLM_ENGINE_READY_TIMEOUT_S": "1200",
    "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS": "1",
    "NCCL_DEBUG": "WARN",
    "LITELLM_LOCAL_MODEL_COST_MAP": "True",
    "LITELLM_TELEMETRY": "False",
    "LITELLM_LOG": "WARNING",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "OTEL_SDK_DISABLED": "true",
    "OTEL_PYTHON_DISABLED": "true",
}


def configure_environment() -> None:
    for k, v in _ENV.items():
        os.environ[k] = v
    os.environ.setdefault("OPENAI_API_KEY", "EMPTY")
    os.environ.setdefault("LOCAL_API_KEY", "EMPTY")
    for name in ("LiteLLM", "LiteLLM Router", "LiteLLM Proxy", "litellm", "httpx", "httpcore"):
        lg = logging.getLogger(name)
        lg.setLevel(logging.WARNING)
        if "litellm" in name.lower():
            lg.propagate = False
            lg.handlers.clear()


def install_wheelhouse(wheelhouse: Path = WHEELHOUSE_DIR) -> int:
    """Install the competition wheels (vLLM, ADK, swegemma …) offline. Returns the count."""
    configure_environment()
    for pattern in (
        "/usr/local/lib/python*/dist-packages/*cutlass*.pth",
        "/usr/local/lib/python*/site-packages/*cutlass*.pth",
    ):
        for pth in glob.glob(pattern):
            with contextlib.suppress(OSError):
                os.unlink(pth)
    tmp = Path("/tmp/wheelhouse")
    tmp.mkdir(parents=True, exist_ok=True)
    for w in wheelhouse.glob("*.whl"):
        if "cutlass" in w.name.lower():
            continue
        name = (
            w.name.replace("cu128", "+cu128") if "cu128" in w.name and "+" not in w.name else w.name
        )
        target = tmp / name
        if not target.exists():
            try:
                os.symlink(w, target)
            except OSError:
                shutil.copyfile(w, target)
    wheels = sorted(str(w) for w in tmp.glob("*.whl"))
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--force-reinstall", *wheels],
        check=True,
    )
    import importlib

    importlib.invalidate_caches()
    configure_environment()
    return len(wheels)


def is_competition_rerun() -> bool:
    """True while Kaggle re-runs the notebook to score it (skip expensive local CV then)."""
    return bool(os.environ.get("KAGGLE_IS_COMPETITION_RERUN"))


def model_path(model: str, version: str = "2") -> Path:
    path = MODELS_DIR / model / version
    if not path.exists():
        found = sorted(MODELS_DIR.glob(f"{model}/*"))
        if not found:
            raise FileNotFoundError(f"attach the Kaggle model input for {model}")
        path = found[-1]
    return path


def start_server(agent_dir: Path, max_model_len: int = harness.MAX_CONTEXT_TOKENS) -> Any:
    """Start vLLM exactly like the scorer and return ``(server, models, adapters, model)``."""
    import litellm
    import torch
    from adk_submission import (
        VllmConfig,
        VllmServer,
        discover_adapters,
    )
    from adk_submission.discovery import (
        discover_declared_models,
    )
    from swegemma.config import ALLOWED_ADAPTER_EXTENSIONS

    litellm.drop_params = True
    declared = discover_declared_models(agent_dir)
    if len(declared) != 1:
        raise RuntimeError(f"expected exactly one declared model, got {sorted(declared)}")
    model = next(iter(declared))
    if model not in harness.ALLOWED_MODELS:
        raise RuntimeError(f"{model} is not an official competition model")
    adapters = discover_adapters(str(agent_dir), adapter_extensions=ALLOWED_ADAPTER_EXTENSIONS)
    amap = getattr(adapters, "adapters", None) or {}
    ranks = [r for info in amap.values() if (r := getattr(info, "rank", None))]
    gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1
    tp = 4 if gpus >= 4 else (2 if gpus >= 2 else 1)
    cfg = VllmConfig(
        model=str(model_path(model)),
        port=8000,
        host="127.0.0.1",
        tool_call_parser="gemma4",
        reasoning_parser="gemma4",
        max_model_len=max_model_len,
        dtype="bfloat16"
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else "auto",
        gpu_memory_utilization=0.90,
        enable_auto_tool_choice=True,
        enable_lora=bool(amap),
        max_loras=max(1, len(amap)),
        max_lora_rank=max(ranks) if ranks else 128,
        scheduler_reserve_full_isl=False,
        tensor_parallel_size=tp,
        startup_timeout=60 * 20,
        extra_args=MODEL_VLLM_EXTRA_ARGS.get(model, ()),
    )
    server = VllmServer(cfg, adapter_manifest=adapters)
    server.start()
    models = server.create_model_registry(
        aliases=[model], model_prefix="openai/", api_key=os.environ.get("LOCAL_API_KEY", "EMPTY")
    )
    return server, models, adapters, model


def run_sync(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Run an async callable to completion, also from inside Jupyter's running loop."""

    async def call() -> Any:
        return await fn(*args, **kwargs)

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop is not None and loop.is_running():
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(lambda: asyncio.run(call())).result()
    return asyncio.run(call())


def make_evaluator(
    agent_dir: Path,
    models: Any,
    adapters: Any,
    results_dir: Path,
    tasks_path: Path = COMPETITION_DIR / "tasks.jsonl",
    data_dir: Path = COMPETITION_DIR,
) -> Any:
    """``swegemma`` Evaluator configured like ``scripts/inference.py`` + the submission budget."""
    from google.adk.agents.context_cache_config import (
        ContextCacheConfig,
    )
    from google.adk.apps._configs import EventsCompactionConfig
    from swegemma.config import EvalConfig, build_submission_limits
    from swegemma.evaluate import Evaluator

    from gemma_swe.kaggle.submission import load_eval_config

    sec = load_eval_config(agent_dir)
    turns = sec.get("max_turns", sec.get("max_llm_calls"))
    limits, gen = build_submission_limits()
    cfg = EvalConfig(
        tasks_path=tasks_path,
        snapshots_dir=data_dir / "snapshots",
        results_dir=results_dir,
        submission_dir=agent_dir,
        models=models,
        sandbox="subprocess",
        timeout_seconds=int(sec.get("timeout_seconds", 300)),
        verification_timeout_seconds=int(sec.get("verification_timeout_seconds", 300)),
        max_time_minutes=float(sec.get("max_time_minutes", 60.0)),
        max_tool_calls=int(sec.get("max_tool_calls", 100)),
        max_turns=int(turns) if turns is not None else None,
        limits=limits,
        generation_constraints=gen,
        adapter_manifest=adapters,
        context_cache_config=ContextCacheConfig(
            min_tokens=2048, ttl_seconds=1800, cache_intervals=10
        ),
        events_compaction_config=EventsCompactionConfig(
            compaction_interval=15, overlap_size=2, token_threshold=14336, event_retention_size=5
        ),
        graph_dir=str(data_dir / "graphs"),
        embeddings_dir=str(data_dir / "embeddings"),
        wheels_dir=data_dir / "wheels",
        verbose=False,
    )
    return Evaluator(cfg)


@dataclass
class TaskOutcome:
    instance_id: str
    attempt: int
    resolved: bool
    exit_code: int | None
    patch_chars: int
    tool_calls: int | None
    seconds: float
    error: str | None = None


def evaluate_tasks(
    evaluator: Any,
    tasks: Iterable[Any],
    log_path: Path,
    *,
    attempt: int = 0,
    deadline: float | None = None,
) -> list[TaskOutcome]:
    """Evaluate tasks one by one, appending a JSON line per task to ``log_path`` (resumable)."""
    done: set[tuple[str, int]] = set()
    if log_path.exists():
        for line in log_path.read_text().splitlines():
            row = json.loads(line)
            done.add((row["instance_id"], row["attempt"]))
    tasks = list(tasks)
    out: list[TaskOutcome] = []
    for idx, task in enumerate(tasks, 1):
        if (task.instance_id, attempt) in done:
            continue
        if deadline is not None and time.time() > deadline:
            log.warning("deadline reached; stopping after %d tasks", len(out))
            break
        t0 = time.time()
        try:
            res = run_sync(
                evaluator.evaluate_task, task=task, task_index=idx, total_tasks=len(tasks)
            )
            patch = (res.agent_patch or "").strip()
            o = TaskOutcome(
                task.instance_id,
                attempt,
                bool(res.resolved),
                res.test_exit_code,
                len(patch),
                res.tool_calls,
                time.time() - t0,
            )
        except Exception as exc:  # one broken task must not kill a multi-hour run
            o = TaskOutcome(
                task.instance_id, attempt, False, None, 0, None, time.time() - t0, repr(exc)
            )
        out.append(o)
        with log_path.open("a") as fh:
            fh.write(json.dumps(asdict(o)) + "\n")
        log.info(
            "[%d/%d] %s resolved=%s (%.0fs)", idx, len(tasks), o.instance_id, o.resolved, o.seconds
        )
    return out


def summarize(log_path: Path) -> dict[str, Any]:
    rows = [json.loads(ln) for ln in log_path.read_text().splitlines() if ln.strip()]
    by_task: dict[str, bool] = {}
    for r in rows:
        by_task[r["instance_id"]] = by_task.get(r["instance_id"], False) or r["resolved"]
    n = len(rows)
    return {
        "attempts": n,
        "resolved_attempts": sum(r["resolved"] for r in rows),
        "attempt_resolve_rate": (sum(r["resolved"] for r in rows) / n) if n else 0.0,
        "tasks": len(by_task),
        "tasks_resolved_any": sum(by_task.values()),
        "mean_seconds": (sum(r["seconds"] for r in rows) / n) if n else 0.0,
        "empty_patches": sum(r["patch_chars"] == 0 for r in rows),
        "errors": sum(r["error"] is not None for r in rows),
    }


def set_sampling(agent_dir: Path, **fields: Any) -> None:
    """Override top-level sampling fields in ``configs/sampling.yaml`` of a *built* copy."""
    path = agent_dir / "configs" / "sampling.yaml"
    text = path.read_text(encoding="utf-8")
    for key, value in fields.items():
        line = f"{key}: {value}"
        if re.search(rf"^{key}:", text, flags=re.M):
            text = re.sub(rf"^{key}:.*$", line, text, flags=re.M)
        else:
            text = line + "\n" + text
    path.write_text(text, encoding="utf-8")


def harness_tasks(tasks_path: Path, instance_ids: Iterable[str]) -> list[Any]:
    """The harness's own task objects for ``instance_ids``, in that order."""
    from swegemma.models import load_tasks

    ids = list(instance_ids)
    by_id = {t.instance_id: t for t in load_tasks(tasks_path)}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise KeyError(f"tasks not in {tasks_path}: {missing[:5]}")
    return [by_id[i] for i in ids]
