"""Planning stage: the plan is a typed artifact, not free text.

``requires_human_decision`` is where the agent must surface choices it is not allowed to
make on its own (architecture, public API, security, dependencies) — the operational form
of hypothesis H4's responsibility boundary.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class Plan(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    summary: str = Field(min_length=1)
    root_cause: str = ""
    files_to_change: list[str] = Field(default_factory=list)
    steps: list[str] = Field(default_factory=list, min_length=1)
    test_strategy: str = ""
    risks: list[str] = Field(default_factory=list)
    requires_human_decision: list[str] = Field(default_factory=list)


def parse_plan(args: dict[str, Any]) -> Plan:
    payload = args.get("plan", args)
    if not isinstance(payload, dict):
        raise ValueError('submit_plan expects {"plan": {...}}')
    try:
        return Plan.model_validate(payload)
    except ValidationError as e:
        raise ValueError(
            "invalid plan: "
            + "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())
        ) from e


PLAN_INSTRUCTIONS = """\
When you understand the problem, submit a plan:
<action>{"tool": "submit_plan", "args": {"plan": {
  "summary": "...", "root_cause": "...", "files_to_change": ["path.py"],
  "steps": ["..."], "test_strategy": "...", "risks": ["..."],
  "requires_human_decision": ["decisions on architecture, public APIs, security, dependencies"]
}}}</action>"""
