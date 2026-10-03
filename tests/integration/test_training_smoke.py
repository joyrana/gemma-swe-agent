"""Real training smoke tests with a tiny model. They need the `train` extra (torch,
transformers, peft, trl, datasets) and Hugging Face hub access, so they are skipped elsewhere
and run in the dedicated `train-smoke` CI job."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from gemma_swe.config import load_config
from gemma_swe.experiments.runner import EvaluationRunner

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / "benchmarks" / "train"
HAVE_STACK = all(importlib.util.find_spec(m) for m in ("torch", "transformers", "peft", "trl"))

pytestmark = [
    pytest.mark.train,
    pytest.mark.skipif(not HAVE_STACK, reason="ML stack not installed (pip install -e '.[train]')"),
]


@pytest.fixture(scope="module")
def data(tmp_path_factory):  # type: ignore[no-untyped-def]
    from gemma_swe.datasets.preferences import build_preference_dataset
    from gemma_swe.datasets.preprocessing import build_dataset
    from gemma_swe.environment.task import load_tasks

    tmp = tmp_path_factory.mktemp("train")
    cfg = load_config(
        ROOT / "configs/collect_smoke.yaml",
        [
            f"sandbox.workspace_root={tmp / 'ws'}",
            f"model.mock_script={TRAIN / 'mock_scripts.json'}",
            f"evaluation.tasks_path={TRAIN / 'tasks.jsonl'}",
        ],
    )
    out = EvaluationRunner(cfg, output_dir=tmp / "exp", split="train").run()
    evals = load_tasks(ROOT / "benchmarks/unit/tasks.jsonl")
    build_dataset([out.layout.trajectories], evals, tmp / "sft", name="s", version="0.1.0")
    tasks = {t.task_id: t for t in load_tasks(TRAIN / "tasks.jsonl")}
    pcfg = load_config(ROOT / "configs/preference_smoke.yaml")
    build_preference_dataset(
        [out.layout.root], tasks, evals, pcfg, tmp / "pref", name="p", version="0.1.0"
    )
    return tmp


def test_sft_then_dpo_then_rl(data: Path) -> None:
    from gemma_swe.training.preference import run_preference
    from gemma_swe.training.rl import run_rl
    from gemma_swe.training.sft import run_sft

    split = "train" if (data / "sft" / "train").exists() else "validation"
    sft_cfg = load_config(
        ROOT / "configs/sft_smoke.yaml",
        [
            f"dataset.root={data / 'sft'}",
            f"dataset.splits.train={split}",
            "dataset.splits.validation=null",
            f"training.adapter_output={data / 'ad' / 'sft'}",
        ],
    )
    sft = run_sft(sft_cfg, output_dir=data / "runs")
    assert (sft.adapter / "adapter_config.json").exists()
    assert "loss" in sft.metrics.metrics or "train_loss" in sft.metrics.metrics

    pref_cfg = load_config(
        ROOT / "configs/preference_smoke.yaml",
        [
            f"dataset.root={data / 'pref'}",
            f"model.adapter_path={data / 'ad' / 'sft'}",
            f"training.adapter_output={data / 'ad' / 'pref'}",
        ],
    )
    pref = run_preference(pref_cfg, output_dir=data / "runs")
    assert (pref.adapter / "adapter_config.json").exists()

    rl_cfg = load_config(
        ROOT / "configs/rl_smoke.yaml",
        [
            f"evaluation.tasks_path={TRAIN / 'tasks.jsonl'}",
            f"sandbox.workspace_root={data / 'ws'}",
            f"training.adapter_output={data / 'ad' / 'rl'}",
        ],
    )
    rl = run_rl(rl_cfg, output_dir=data / "runs")
    assert (rl.adapter / "adapter_config.json").exists()

    multi = load_config(
        ROOT / "configs/rl_smoke.yaml",
        [
            f"evaluation.tasks_path={TRAIN / 'tasks.jsonl'}",
            f"sandbox.workspace_root={data / 'ws'}",
            "training.rl.mode=multi_turn",
            "training.optim.per_device_batch_size=1",
            f"training.adapter_output={data / 'ad' / 'rl-mt'}",
        ],
    )
    mt = run_rl(multi, output_dir=data / "runs")
    assert "reward" in mt.metrics.metrics
