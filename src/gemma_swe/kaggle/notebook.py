"""Shared plumbing for the Kaggle notebooks in ``competition/notebooks``.

Every notebook is a percent-format Python script with a frozen ``Config`` dataclass, a
``main(config)`` function and a ``__main__`` guard. This module gives them:

* :func:`setup_logging` — one log format with elapsed minutes, so long GPU runs are easy to read;
* :func:`config_from_env` — typed overrides of any ``Config`` field from ``GEMMA_SWE_<FIELD>``
  environment variables, so a Kaggle cell can change a knob without editing the script;
* :func:`write_jsonl` / :func:`read_jsonl` — the record format every notebook exchanges.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import sys
import time
import types
import typing
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any, TypeVar

ENV_PREFIX = "GEMMA_SWE_"
LOGGER_NAME = "gemma_swe"

_T = TypeVar("_T")
_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"0", "false", "no", "off"})


class ConfigError(ValueError):
    """An environment override does not parse as its field's type."""


class _ElapsedFormatter(logging.Formatter):
    def __init__(self, start: float) -> None:
        super().__init__("[%(elapsed)7.1f min] %(levelname)-7s %(message)s")
        self._start = start

    def format(self, record: logging.LogRecord) -> str:
        record.elapsed = (record.created - self._start) / 60
        return super().format(record)


def setup_logging(level: int = logging.INFO, *, start: float | None = None) -> logging.Logger:
    """Configure the ``gemma_swe`` logger once (idempotent) and return it.

    Notebook cells are re-executed, so an existing handler is replaced rather than duplicated.
    """
    logger = logging.getLogger(LOGGER_NAME)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(_ElapsedFormatter(time.time() if start is None else start))
    logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


def _parse(raw: str, hint: Any, name: str) -> Any:
    origin = typing.get_origin(hint)
    if origin in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(hint) if a is not type(None)]
        if raw.strip().lower() in {"", "none", "null"}:
            return None
        if len(args) == 1:
            return _parse(raw, args[0], name)
        raise ConfigError(f"{name}: unsupported union type {hint}")
    if origin is tuple:
        (item,) = {a for a in typing.get_args(hint) if a is not Ellipsis} or {str}
        return tuple(_parse(p.strip(), item, name) for p in raw.split(",") if p.strip())
    if hint is bool:
        value = raw.strip().lower()
        if value in _TRUE:
            return True
        if value in _FALSE:
            return False
        raise ConfigError(f"{name}: expected a boolean, got {raw!r}")
    if hint in (int, float, str, Path):
        try:
            return hint(raw.strip() if hint in (int, float) else raw)  # int("16_384") is valid
        except ValueError as exc:
            raise ConfigError(f"{name}: expected {hint.__name__}, got {raw!r}") from exc
    raise ConfigError(f"{name}: unsupported field type {hint}")


def config_from_env(
    cls: type[_T],
    *,
    prefix: str = ENV_PREFIX,
    environ: Mapping[str, str] | None = None,
) -> _T:
    """Build ``cls`` (a dataclass with defaults) applying ``<prefix><FIELD>`` overrides.

    Supported field types: ``bool``, ``int``, ``float``, ``str``, ``Path``, ``X | None`` and
    ``tuple[X, ...]`` (comma separated). Unknown ``<prefix>*`` variables are ignored, so one
    environment can serve several notebooks.
    """
    if not dataclasses.is_dataclass(cls):
        raise TypeError(f"{cls!r} is not a dataclass")
    env = os.environ if environ is None else environ
    hints = typing.get_type_hints(cls)
    values: dict[str, Any] = {}
    for field in dataclasses.fields(cls):
        key = prefix + field.name.upper()
        if key in env:
            values[field.name] = _parse(env[key], hints[field.name], key)
    instance = cls(**values)
    validate = getattr(instance, "validate", None)
    if callable(validate):
        validate()
    return instance


def describe(config: Any) -> str:
    """One ``name=value`` line per field, for the run log."""
    return "\n".join(
        f"  {f.name} = {getattr(config, f.name)!r}" for f in dataclasses.fields(config)
    )


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    """Write ``rows`` as JSON lines (creating parent directories); return the row count."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Yield the JSON objects in ``path``, skipping blank lines."""
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON ({exc.msg})") from exc
