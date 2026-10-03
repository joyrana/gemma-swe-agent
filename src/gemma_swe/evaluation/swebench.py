"""SWE-bench adapter.

* **Inference**: SWE-bench instances become ``Task`` records; the agent runs against the
  official per-instance Docker image (``sandbox.sync: patch`` keeps the image's prepared
  ``/testbed``, including compiled extensions, and syncs the agent's diff into it).
* **Scoring**: always the official harness (``python -m swebench.harness.run_evaluation``),
  never a reimplementation, so numbers are comparable with published results. If the harness
  is not installed or Docker is unavailable, results are written as *pending* together with
  the exact command to run — never estimated.

Verify against the installed ``swebench`` version before research runs: the CLI flags and
report layout below match the harness's documented interface but may change between releases.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import subprocess
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from gemma_swe.config import Config
from gemma_swe.datasets.schema import HiddenEval, Split, Task
from gemma_swe.evaluation.benchmark import Benchmark, BenchmarkError

# Inside official images the repo lives at /testbed with a conda env named "testbed".
_ACTIVATE = "source /opt/miniconda3/bin/activate && conda activate testbed && "
# Trailing "_" makes "$@" receive any extra args (e.g. a single test id from run_test).
_PYTEST = ("bash", "-c", _ACTIVATE + 'pytest -rA -p no:cacheprovider "$@"', "_")
_SPECIAL: dict[str, tuple[str, tuple[str, ...]]] = {
    "django/django": (
        "django",
        (
            "bash",
            "-c",
            _ACTIVATE + "./tests/runtests.py --verbosity 2 --settings=test_sqlite "
            '--parallel 1 "$@"',
            "_",
        ),
    ),
    "sympy/sympy": ("sympy", ("bash", "-c", _ACTIVATE + 'bin/test -C --verbose "$@"', "_")),
}
# Our split names → SWE-bench dataset splits.
SPLIT_MAP = {"train": "train", "validation": "dev", "test": "test"}


def _as_list(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        value = json.loads(value) if value.strip().startswith("[") else [value]
    return tuple(str(v) for v in value)


def instance_to_task(inst: dict[str, Any], split: str | None = None) -> Task:
    repo = inst["repo"]
    framework, test_cmd = _SPECIAL.get(repo, ("pytest", _PYTEST))
    return Task(
        task_id=inst["instance_id"],
        repository=repo,
        repo_source=f"https://github.com/{repo}.git",
        base_commit=inst["base_commit"],
        issue=inst["problem_statement"],
        language="python",
        difficulty={"<15 min fix": "easy", "15 min - 1 hour": "medium"}.get(
            inst.get("difficulty", ""), "hard" if inst.get("difficulty") else "unknown"
        ),
        test_framework=framework,
        test_command=test_cmd,
        python_command=("bash", "-c", _ACTIVATE + 'python "$@"', "_"),
        fail_to_pass=_as_list(inst.get("FAIL_TO_PASS")),
        pass_to_pass=_as_list(inst.get("PASS_TO_PASS")),
        source="swebench",
        split=Split(split) if split else None,
        hidden=HiddenEval(test_patch=inst.get("test_patch"), gold_patch=inst.get("patch")),
        metadata={
            k: str(inst[k])
            for k in ("version", "environment_setup_commit", "created_at")
            if inst.get(k) is not None
        },
    )


class SWEBenchBenchmark(Benchmark):
    def __init__(self, config: Config) -> None:
        self.config = config
        self.name = config.evaluation.swebench_dataset
        self.source_base = None
        self.split: str | None = None

    def _raw(self) -> list[dict[str, Any]]:
        ev = self.config.evaluation
        if ev.tasks_path:
            path = Path(ev.tasks_path)
            if not path.exists():
                raise BenchmarkError(f"SWE-bench instances file not found: {path}")
            return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        try:
            load_dataset = importlib.import_module("datasets").load_dataset
        except ImportError as e:
            raise BenchmarkError("install `datasets` or set evaluation.tasks_path") from e
        split = SPLIT_MAP[self.split or ev.split]
        return [dict(r) for r in load_dataset(ev.swebench_dataset, split=split)]

    def all_tasks(self) -> list[Task]:
        split = self.split or self.config.evaluation.split
        return [instance_to_task(i, split) for i in self._raw()]

    def tasks(self, config: Config, split: str | None = None) -> list[Task]:
        self.split = split
        return super().tasks(config, split)


# ----------------------------------------------------------------------------- harness


def write_predictions(patches: Iterable[tuple[str, str]], path: Path, model_name: str) -> Path:
    """Official prediction format: one JSON object per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for instance_id, patch in patches:
            f.write(
                json.dumps(
                    {
                        "instance_id": instance_id,
                        "model_name_or_path": model_name,
                        "model_patch": patch,
                    }
                )
                + "\n"
            )
    return path


def harness_command(
    config: Config, predictions: Path, run_id: str, instance_ids: Sequence[str] = ()
) -> list[str]:
    ev = config.evaluation
    cmd = [
        sys.executable,
        "-m",
        "swebench.harness.run_evaluation",
        "--dataset_name",
        ev.swebench_dataset,
        "--split",
        SPLIT_MAP[ev.split],
        "--predictions_path",
        str(predictions),
        "--run_id",
        run_id,
        "--max_workers",
        str(ev.harness_max_workers),
        "--timeout",
        str(ev.harness_timeout_s),
    ]
    if ev.harness_namespace:
        cmd += ["--namespace", ev.harness_namespace]
    if instance_ids:
        cmd += ["--instance_ids", *instance_ids]
    return cmd


class HarnessUnavailable(Exception):
    def __init__(self, reason: str, command: list[str]) -> None:
        super().__init__(reason)
        self.command = command


def harness_available() -> str | None:
    """None if the harness can run here, else the reason it cannot."""
    if importlib.util.find_spec("swebench") is None:
        return "the `swebench` package is not installed (pip install swebench)"
    probe = subprocess.run(["docker", "info"], capture_output=True, check=False)
    if probe.returncode != 0:
        return "no Docker daemon available"
    return None


def run_harness(
    config: Config, predictions: Path, run_id: str, *, cwd: Path, instance_ids: Sequence[str] = ()
) -> None:
    cmd = harness_command(config, predictions, run_id, instance_ids)
    reason = harness_available()
    if reason:
        raise HarnessUnavailable(reason, cmd)
    proc = subprocess.run(cmd, cwd=cwd, check=False)
    if proc.returncode != 0:
        raise BenchmarkError(f"SWE-bench harness exited with {proc.returncode}")


@dataclass
class HarnessInstanceResult:
    instance_id: str
    resolved: bool
    patch_applied: bool
    fail_to_pass: dict[str, bool] = field(default_factory=dict)
    pass_to_pass: dict[str, bool] = field(default_factory=dict)


def parse_instance_report(path: Path) -> HarnessInstanceResult:
    data = json.loads(path.read_text())
    ((instance_id, rep),) = data.items()
    status = rep.get("tests_status", {})

    def flags(key: str) -> dict[str, bool]:
        block = status.get(key, {})
        return {
            **{t: True for t in block.get("success", [])},
            **{t: False for t in block.get("failure", [])},
        }

    return HarnessInstanceResult(
        instance_id=instance_id,
        resolved=bool(rep.get("resolved")),
        patch_applied=bool(rep.get("patch_successfully_applied")),
        fail_to_pass=flags("FAIL_TO_PASS"),
        pass_to_pass=flags("PASS_TO_PASS"),
    )


def collect_harness_results(
    logs_root: Path, run_id: str, model_name: str
) -> dict[str, HarnessInstanceResult]:
    """Read ``<logs>/{run_evaluation,evaluation}/<run_id>/<model>/<instance_id>/report.json``
    (the directory name differs between harness releases; both are searched)."""
    out: dict[str, HarnessInstanceResult] = {}
    model_dir = model_name.replace("/", "__")
    for sub in ("run_evaluation", "evaluation"):
        for report in sorted((logs_root / sub / run_id / model_dir).glob("*/report.json")):
            r = parse_instance_report(report)
            out[r.instance_id] = r
    return out
