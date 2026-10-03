"""Common tool interface and registry (spec §7).

A tool declares ``name``, ``description``, a pydantic ``input_model`` and ``output_model``,
and a ``category`` used for ablations (e.g. disabling repository search removes every
``repository`` and ``git`` tool). ``ToolRegistry.invoke`` never raises for model mistakes:
unknown tools, malformed arguments, path violations and tool failures all come back as a
structured ``ToolInvocation`` with ``ok=False`` and an ``error_type`` the agent can learn
from and the evaluator can count.
"""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, ClassVar, Generic, TypeVar

from pydantic import BaseModel, ConfigDict, ValidationError

from gemma_swe.config import Config
from gemma_swe.datasets.schema import Task
from gemma_swe.environment.repository import PathViolation, Workspace, WorkspaceError
from gemma_swe.environment.sandbox import Sandbox, SandboxError


class ToolCategory(StrEnum):
    REPOSITORY = "repository"
    GIT = "git"
    EDIT = "edit"
    EXECUTION = "execution"
    ENVIRONMENT = "environment"


class ToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ToolOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ToolError(Exception):
    """A tool could not complete (bad state, command failure). Reported to the agent."""


class ErrorType(StrEnum):
    UNKNOWN_TOOL = "unknown_tool"
    INVALID_INPUT = "invalid_input"
    PATH_VIOLATION = "path_violation"
    NOT_PERMITTED = "not_permitted"
    TOOL_ERROR = "tool_error"
    SANDBOX_ERROR = "sandbox_error"


@dataclass
class ToolContext:
    workspace: Workspace
    task: Task  # public view only
    config: Config
    sandbox_factory: Callable[[], Sandbox] | None = None
    sandbox: Sandbox | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.task.is_public:
            raise ValueError("ToolContext must receive the public task view")

    def require_sandbox(self) -> Sandbox:
        if self.sandbox is None:
            if self.sandbox_factory is None:
                raise ToolError("no sandbox available; execution tools are disabled")
            self.sandbox = self.sandbox_factory()
        return self.sandbox


In = TypeVar("In", bound=ToolInput)
Out = TypeVar("Out", bound=ToolOutput)


class Tool(ABC, Generic[In, Out]):
    name: ClassVar[str]
    description: ClassVar[str]
    category: ClassVar[ToolCategory]
    input_model: ClassVar[type[ToolInput]]
    output_model: ClassVar[type[ToolOutput]]
    #: True if the same input on the same workspace state always yields the same output.
    deterministic: ClassVar[bool] = True

    @abstractmethod
    def execute(self, args: In, ctx: ToolContext) -> Out: ...

    def spec(self) -> dict[str, Any]:
        schema = self.input_model.model_json_schema()
        schema.pop("title", None)
        return {
            "name": self.name,
            "description": self.description,
            "category": self.category.value,
            "parameters": schema,
        }


class ToolInvocation(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    args: dict[str, Any]
    ok: bool
    output: dict[str, Any] | None = None
    error: str | None = None
    error_type: ErrorType | None = None
    duration_s: float = 0.0

    def observation(self) -> dict[str, Any]:
        if self.ok:
            return self.output or {}
        return {"error": self.error, "error_type": self.error_type}

    def render(self, max_chars: int) -> str:
        text = json.dumps(self.observation(), indent=1, ensure_ascii=False, default=str)
        if len(text) > max_chars:
            half = max_chars // 2
            text = f"{text[:half]}\n... [{len(text) - max_chars} chars elided] ...\n{text[-half:]}"
        return text


class ToolRegistry:
    def __init__(self, tools: Iterable[Tool[Any, Any]] = ()) -> None:
        self._tools: dict[str, Tool[Any, Any]] = {}
        for t in tools:
            self.register(t)

    def register(self, tool: Tool[Any, Any]) -> None:
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool name {tool.name}")
        self._tools[tool.name] = tool

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def get(self, name: str) -> Tool[Any, Any]:
        return self._tools[name]

    def subset(self, categories: Iterable[ToolCategory]) -> ToolRegistry:
        wanted = set(categories)
        return ToolRegistry(t for t in self._tools.values() if t.category in wanted)

    def only(self, names: Iterable[str]) -> ToolRegistry:
        wanted = set(names)
        return ToolRegistry(t for n, t in self._tools.items() if n in wanted)

    def specs(self) -> list[dict[str, Any]]:
        return [self._tools[n].spec() for n in self.names()]

    def invoke(self, name: str, raw_args: Any, ctx: ToolContext) -> ToolInvocation:
        started = time.monotonic()
        args_dict = raw_args if isinstance(raw_args, dict) else {"_raw": raw_args}

        def fail(kind: ErrorType, msg: str) -> ToolInvocation:
            return ToolInvocation(
                name=name,
                args=args_dict,
                ok=False,
                error=msg,
                error_type=kind,
                duration_s=round(time.monotonic() - started, 4),
            )

        tool = self._tools.get(name)
        if tool is None:
            return fail(ErrorType.UNKNOWN_TOOL, f"unknown tool {name!r}; available: {self.names()}")
        if not isinstance(raw_args, dict):
            return fail(ErrorType.INVALID_INPUT, "tool arguments must be a JSON object")
        try:
            args = tool.input_model.model_validate(raw_args)
        except ValidationError as e:
            details = "; ".join(
                f"{'.'.join(map(str, err['loc'])) or 'args'}: {err['msg']}" for err in e.errors()
            )
            return fail(ErrorType.INVALID_INPUT, details)
        try:
            out = tool.execute(args, ctx)
        except PathViolation as e:
            return fail(ErrorType.PATH_VIOLATION, str(e))
        except SandboxError as e:
            return fail(ErrorType.SANDBOX_ERROR, str(e))
        except (ToolError, WorkspaceError) as e:
            return fail(ErrorType.TOOL_ERROR, str(e))
        return ToolInvocation(
            name=name,
            args=args.model_dump(mode="json"),
            ok=True,
            output=tool.output_model.model_validate(out.model_dump()).model_dump(mode="json"),
            duration_s=round(time.monotonic() - started, 4),
        )
