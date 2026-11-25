"""External agent trajectories already in the harness's tool format (e.g. SWE-rebench).

The public Kaggle dataset ``adesolanke/gemma4-swe-agent-trajectories`` (CC BY 4.0, derived from
Nebius' SWE-rebench OpenHands trajectories of Qwen3-Coder-480B) stores records as::

    {"instance_id", "repo", "issue", "n_turns",
     "messages": [{"role": "assistant", "content": None, "reasoning": str | None,
                   "tool_calls": [{"id", "type": "function",
                                   "function": {"name", "arguments": {...}}}]},
                  {"role": "tool", "tool_call_id", "name", "content": "<json>"}, ...]}

There is no system or user turn, so :func:`to_conversation` prepends ours (the same system
prompt and task-message layout the agent sees at scoring time) and maps ``reasoning`` onto
whatever key the model's chat template renders as thinking (see :func:`detect_reasoning_key`).
"""

from __future__ import annotations

import random
from collections.abc import Iterable
from typing import Any

from gemma_swe.kaggle import harness
from gemma_swe.kaggle.render import ChatTokenizer

REASONING_KEYS: tuple[str, ...] = ("reasoning_content", "reasoning", "thinking")
_PROBE = "zq-reasoning-probe-7"


def detect_reasoning_key(tok: ChatTokenizer) -> str | None:
    """The assistant-message key this tokenizer's chat template renders as reasoning, if any."""
    for key in REASONING_KEYS:
        msgs = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "ok", key: _PROBE},
        ]
        try:
            text = tok.apply_chat_template(msgs, tokenize=False)
        except Exception:
            continue
        if isinstance(text, str) and _PROBE in text:
            return key
    return None


def _valid_calls(msgs: list[dict[str, Any]]) -> bool:
    calls = [c["function"]["name"] for m in msgs for c in (m.get("tool_calls") or [])]
    return bool(calls) and calls[-1] == "submit_patch" and set(calls) <= harness.BUILTIN_TOOLS


def shorten(text: str, max_chars: int) -> str:
    """Keep the head and tail of a long tool output (errors and summaries live at the ends)."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    head = max_chars * 2 // 3
    tail = max_chars - head
    return f"{text[:head]}\n... [{len(text) - max_chars} characters omitted] ...\n{text[-tail:]}"


def to_conversation(
    record: dict[str, Any],
    system_template: str,
    *,
    reasoning_key: str | None,
    budget: dict[str, Any] | None = None,
    max_tool_chars: int = 0,
) -> list[dict[str, Any]] | None:
    """Harness-style chat for one record, or ``None`` when it does not end in a clean submit."""
    raw = record.get("messages") or []
    if not raw or not _valid_calls(raw):
        return None
    issue = str(record.get("issue") or "")
    b = budget or {}
    out: list[dict[str, Any]] = [
        {"role": "system", "content": harness.render_instruction(system_template, issue)},
        {
            "role": "user",
            "content": harness.build_task_prompt(
                str(record.get("repo") or "the repository"),
                issue,
                max_time_minutes=float(b.get("max_time_minutes", 6)),
                max_tool_calls=int(b.get("max_tool_calls", 50)),
                max_turns=int(b.get("max_turns", 90)),
                command_timeout_seconds=int(b.get("timeout_seconds", 240)),
                with_graph_tools=False,
            ),
        },
    ]
    for m in raw:
        role = m.get("role")
        if role == "assistant":
            msg: dict[str, Any] = {"role": "assistant", "content": m.get("content") or ""}
            if m.get("tool_calls"):
                msg["tool_calls"] = [
                    {
                        "id": c.get("id"),
                        "type": "function",
                        "function": {
                            "name": c["function"]["name"],
                            "arguments": c["function"].get("arguments") or {},
                        },
                    }
                    for c in m["tool_calls"]
                ]
            if reasoning_key and m.get("reasoning"):
                msg[reasoning_key] = m["reasoning"]
            out.append(msg)
        elif role == "tool":
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": m.get("tool_call_id"),
                    "name": m.get("name", ""),
                    "content": shorten(m["content"], max_tool_chars)
                    if isinstance(m.get("content"), str)
                    else "",
                }
            )
    return out


def strip_reasoning(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in m.items() if k not in REASONING_KEYS} for m in messages]


def select(
    records: Iterable[dict[str, Any]],
    limit: int,
    *,
    max_turns: int = 40,
    exclude_repos: Iterable[str] = (),
    seed: int = 17,
) -> list[dict[str, Any]]:
    """A reproducible random subset, skipping very long runs and excluded repositories."""
    banned = {r.lower() for r in exclude_repos}
    pool = [
        r
        for r in records
        if int(r.get("n_turns") or len(r.get("messages") or [])) <= max_turns
        and str(r.get("repo", "")).lower() not in banned
    ]
    random.Random(seed).shuffle(pool)
    return pool[:limit]
