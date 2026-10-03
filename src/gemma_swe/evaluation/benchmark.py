"""Benchmark interface: where tasks come from and how a subset is chosen.

Subsets are deterministic (sorted ids + seeded sampling) and recorded in metadata, so a
"20-task dev subset" is the same 20 tasks on every machine.
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path

from gemma_swe.config import Config
from gemma_swe.datasets.schema import Task
from gemma_swe.environment.task import load_tasks


class BenchmarkError(Exception):
    pass


def select_tasks(
    tasks: Sequence[Task],
    *,
    instance_ids: Sequence[str] = (),
    subset_size: int | None = None,
    seed: int = 0,
) -> list[Task]:
    by_id = {t.task_id: t for t in tasks}
    if instance_ids:
        missing = [i for i in instance_ids if i not in by_id]
        if missing:
            raise BenchmarkError(f"unknown instance ids: {missing[:10]}")
        chosen = [by_id[i] for i in instance_ids]
    else:
        chosen = [by_id[i] for i in sorted(by_id)]
    if subset_size is not None and subset_size < len(chosen):
        rng = random.Random(seed)
        chosen = sorted(rng.sample(chosen, subset_size), key=lambda t: t.task_id)
    return chosen


class Benchmark(ABC):
    name: str
    #: Directory that relative ``repo_source`` paths are resolved against.
    source_base: Path | None = None

    @abstractmethod
    def all_tasks(self) -> list[Task]: ...

    def tasks(self, config: Config, split: str | None = None) -> list[Task]:
        """Tasks of ``split`` (default: ``evaluation.split``). Collection passes "train"."""
        ev = config.evaluation
        split = split or ev.split
        pool = [t for t in self.all_tasks() if t.split is None or t.split.value == split]
        return select_tasks(
            pool,
            instance_ids=ev.instance_ids,
            subset_size=ev.subset_size or config.dataset.subset_size,
            seed=config.dataset.subset_seed,
        )


class JsonlBenchmark(Benchmark):
    def __init__(self, path: Path, name: str) -> None:
        self.path = path
        self.name = name
        self.source_base = path.parent

    def all_tasks(self) -> list[Task]:
        return load_tasks(self.path)


def load_benchmark(config: Config) -> Benchmark:
    ev = config.evaluation
    if ev.benchmark == "swebench":
        from gemma_swe.evaluation.swebench import SWEBenchBenchmark

        return SWEBenchBenchmark(config)
    if not ev.tasks_path:
        raise BenchmarkError(f"evaluation.tasks_path is required for benchmark={ev.benchmark}")
    path = Path(ev.tasks_path)
    if not path.exists():
        raise BenchmarkError(f"tasks file not found: {path}")
    return JsonlBenchmark(path, name=ev.benchmark)
