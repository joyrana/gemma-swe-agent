"""Parsing model output into actions.

Protocol (model-agnostic, works with any chat model):

    <free-form reasoning>
    <action>{"tool": "read_file", "args": {"path": "src/x.py"}}</action>

Exactly one action per turn. If the model emits several, the *last* one is used and the
turn is still recorded. Fenced ```json blocks with a ``tool`` key are accepted as a
fallback because instruction-tuned models frequently produce them.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

_ACTION_TAG = re.compile(r"<action>\s*(.*?)\s*</action>", re.DOTALL)
_FENCED_JSON = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_PATCH_TAG = re.compile(r"<patch>\s*\n?(.*?)</patch>", re.DOTALL)
_FENCED_DIFF = re.compile(r"```(?:diff|patch)\s*\n(.*?)```", re.DOTALL)


class ActionParseError(ValueError):
    pass


@dataclass(frozen=True)
class ParsedAction:
    tool: str
    args: dict[str, Any]
    thought: str
    raw: str


def _loads(blob: str) -> dict[str, Any]:
    try:
        data = json.loads(blob)
    except json.JSONDecodeError as e:
        raise ActionParseError(f"action is not valid JSON: {e.msg} at char {e.pos}") from e
    if not isinstance(data, dict):
        raise ActionParseError("action must be a JSON object")
    return data


def parse_action(text: str) -> ParsedAction:
    matches = _ACTION_TAG.findall(text)
    blob: str | None = matches[-1] if matches else None
    if blob is None:
        for candidate in reversed(_FENCED_JSON.findall(text)):
            try:
                if "tool" in _loads(candidate):
                    blob = candidate
                    break
            except ActionParseError:
                continue
    if blob is None:
        raise ActionParseError(
            'no action found; end your reply with <action>{"tool": ..., "args": {...}}</action>'
        )
    data = _loads(blob)
    tool = data.get("tool")
    if not isinstance(tool, str) or not tool:
        raise ActionParseError('action needs a string "tool" field')
    args = data.get("args", {})
    if not isinstance(args, dict):
        raise ActionParseError('"args" must be a JSON object')
    thought = text.split("<action>")[0].strip() if matches else text.strip()
    return ParsedAction(tool=tool, args=args, thought=thought[:4000], raw=text)


def extract_patch(text: str) -> str | None:
    """For single-shot (prompt_only) mode: a unified diff in <patch> or ```diff."""
    for pattern in (_PATCH_TAG, _FENCED_DIFF):
        found = pattern.findall(text)
        if found:
            patch: str = found[-1]
            return patch if patch.endswith("\n") else patch + "\n"
    return None
