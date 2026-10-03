"""Loading tasks from JSON / JSONL files with validation."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import ValidationError

from gemma_swe.datasets.schema import Task


class TaskLoadError(Exception):
    pass


def load_task(path: Path) -> Task:
    try:
        return Task.model_validate_json(path.read_text())
    except FileNotFoundError as e:
        raise TaskLoadError(f"task file not found: {path}") from e
    except ValidationError as e:
        raise TaskLoadError(f"invalid task {path}:\n{e}") from e


def load_tasks(path: Path) -> list[Task]:
    """Load a ``.jsonl`` file (one task per line) or a single ``.json`` task / list."""
    if not path.exists():
        raise TaskLoadError(f"task file not found: {path}")
    text = path.read_text()
    records: list[object]
    if path.suffix == ".jsonl":
        records = []
        for i, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise TaskLoadError(f"{path}:{i}: invalid JSON: {e}") from e
    else:
        data = json.loads(text)
        records = data if isinstance(data, list) else [data]
    tasks: list[Task] = []
    for i, rec in enumerate(records, 1):
        try:
            tasks.append(Task.model_validate(rec))
        except ValidationError as e:
            raise TaskLoadError(f"{path}: record {i} invalid:\n{e}") from e
    ids = [t.task_id for t in tasks]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise TaskLoadError(f"{path}: duplicate task ids {dupes}")
    return tasks
