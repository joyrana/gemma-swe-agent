"""Structured run logging (spec §25): machine-readable JSONL + human-readable text.

Everything passes through ``redact`` first. Redaction is defensive: the sandbox never sees
secrets, but model outputs, repository files and tool errors can still contain them.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, TextIO


class EventType(StrEnum):
    TASK_STARTED = "TASK_STARTED"
    REPOSITORY_ANALYSIS = "REPOSITORY_ANALYSIS"
    STAGE_STARTED = "STAGE_STARTED"
    MODEL_CALL = "MODEL_CALL"
    TOOL_CALL = "TOOL_CALL"
    TOOL_RESULT = "TOOL_RESULT"
    INVALID_ACTION = "INVALID_ACTION"
    PLAN_CREATED = "PLAN_CREATED"
    PATCH_GENERATED = "PATCH_GENERATED"
    TEST_STARTED = "TEST_STARTED"
    TEST_RESULT = "TEST_RESULT"
    REPAIR_STARTED = "REPAIR_STARTED"
    REVIEW_FLAGS = "REVIEW_FLAGS"
    FINAL_PATCH = "FINAL_PATCH"
    TASK_COMPLETED = "TASK_COMPLETED"
    ERROR = "ERROR"


_SECRET_PATTERNS = [
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"sk-[A-Za-z0-9_\-]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"(?i)(password|passwd|secret|api[_-]?key|token)(\s*[=:]\s*)(['\"]?)[^\s'\"]{6,}\3"),
]
_SECRET_KEYS = re.compile(r"(?i)(password|secret|token|api[_-]?key|authorization|credential)")
REDACTED = "[REDACTED]"


def redact_text(text: str) -> str:
    for pattern in _SECRET_PATTERNS:
        if pattern.groups >= 3:
            text = pattern.sub(lambda m: f"{m.group(1)}{m.group(2)}{REDACTED}", text)
        else:
            text = pattern.sub(REDACTED, text)
    return text


def redact(value: Any) -> Any:
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return {
            k: (
                REDACTED
                if isinstance(k, str) and _SECRET_KEYS.search(k) and isinstance(v, str)
                else redact(v)
            )
            for k, v in value.items()
        }
    if isinstance(value, list | tuple):
        return [redact(v) for v in value]
    return value


class EventLogger:
    """Writes ``events.jsonl`` and ``run.log`` under ``log_dir`` (either may be disabled)."""

    def __init__(
        self,
        log_dir: Path | None,
        *,
        run_id: str,
        jsonl: bool = True,
        human: bool = True,
        echo: TextIO | None = None,
    ) -> None:
        self.run_id = run_id
        self.events: list[dict[str, Any]] = []
        self._jsonl: TextIO | None = None
        self._human: TextIO | None = None
        self._echo = echo
        if log_dir is not None:
            log_dir.mkdir(parents=True, exist_ok=True)
            if jsonl:
                self._jsonl = (log_dir / "events.jsonl").open("a")
            if human:
                self._human = (log_dir / "run.log").open("a")

    def emit(self, event: EventType, **fields: Any) -> dict[str, Any]:
        record = {
            "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "run_id": self.run_id,
            "event": event.value,
            **redact(fields),
        }
        self.events.append(record)
        if self._jsonl:
            self._jsonl.write(json.dumps(record, default=str, ensure_ascii=False) + "\n")
            self._jsonl.flush()
        line = self._format(record)
        if self._human:
            self._human.write(line + "\n")
            self._human.flush()
        if self._echo:
            self._echo.write(line + "\n")
        return record

    @staticmethod
    def _format(record: dict[str, Any]) -> str:
        skip = {"ts", "run_id", "event"}
        detail = " ".join(
            f"{k}={v!s:.120}" for k, v in record.items() if k not in skip and v not in (None, "")
        )
        return f"{record['ts']} [{record['event']}] {detail}"

    def close(self) -> None:
        for f in (self._jsonl, self._human):
            if f:
                f.close()
        self._jsonl = self._human = None
