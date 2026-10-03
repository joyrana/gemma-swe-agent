"""Scripted mock provider for CI and smoke tests.

The mock never "reasons": it replays responses written by hand for a task. Any result
produced with it is a test of the *pipeline*, never of a model — the config layer refuses
to let research-tier experiments use it.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from gemma_swe.models.interface import Generation, Message, ModelError, ModelProvider, ProviderInfo

GIVE_UP = (
    '<action>{"tool": "give_up", "args": {"reason": "mock: no script for this task"}}</action>'
)


class MockProvider(ModelProvider):
    def __init__(
        self,
        scripts: dict[str, Sequence[str]] | None = None,
        *,
        default: Sequence[str] = (GIVE_UP,),
        name: str = "mock",
    ) -> None:
        self._scripts = {k: list(v) for k, v in (scripts or {}).items()}
        self._default = list(default)
        self._queue: list[str] = list(self._default)
        self._name = name
        self.calls: list[list[Message]] = []

    @classmethod
    def from_file(cls, path: str | Path) -> MockProvider:
        p = Path(path)
        try:
            data = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError) as e:
            raise ModelError(f"cannot read mock script {p}: {e}") from e
        if not isinstance(data, dict) or not all(isinstance(v, list) for v in data.values()):
            raise ModelError(f"{p}: expected an object mapping task_id -> list of responses")
        return cls(data, name=f"mock:{p.name}")

    @property
    def info(self) -> ProviderInfo:
        return ProviderInfo(provider="mock", name=self._name)

    def begin_task(self, task_id: str, *, mode: str = "", sample: int = 0) -> None:
        """Lookup order: "<mode>:<task_id>#<sample>", "<mode>:<task_id>", "<task_id>", default."""
        for key in (f"{mode}:{task_id}#{sample}", f"{mode}:{task_id}", task_id):
            if key in self._scripts:
                self._queue = list(self._scripts[key])
                return
        self._queue = list(self._default)

    def generate(
        self,
        messages: list[Message],
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
    ) -> Generation:
        self.calls.append(list(messages))
        text = self._queue.pop(0) if self._queue else GIVE_UP
        tokens_in = sum(self.count_tokens(m.content) for m in messages)
        return Generation(text=text, tokens_in=tokens_in, tokens_out=self.count_tokens(text))
