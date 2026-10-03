"""Model provider interface (spec §9). The agent depends only on this module."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Message(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    role: Literal["system", "user", "assistant"]
    content: str


class Generation(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    tokens_in: int = Field(ge=0)
    tokens_out: int = Field(ge=0)
    finish_reason: str = "stop"
    latency_s: float = Field(default=0.0, ge=0)


class ProviderInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    provider: str
    name: str
    revision: str | None = None
    adapter_path: str | None = None


class ModelError(Exception):
    """The provider failed (network, OOM, bad response) — distinct from a bad model output."""


class ModelProvider(ABC):
    @property
    @abstractmethod
    def info(self) -> ProviderInfo: ...

    @abstractmethod
    def generate(
        self,
        messages: list[Message],
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
    ) -> Generation: ...

    def count_tokens(self, text: str) -> int:
        """Cheap estimate; real providers override with their tokenizer."""
        return max(1, len(text) // 4)

    def begin_task(self, task_id: str, *, mode: str = "", sample: int = 0) -> None:  # noqa: B027
        """Called before each task; scripted providers use it to select a script."""

    def close(self) -> None:  # noqa: B027 - optional hook
        pass
