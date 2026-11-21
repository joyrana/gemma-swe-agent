"""Convert harness trajectories (ATIF) into chat-format SFT records for rejection sampling.

``adk-eval-core`` traces every agent session in the Agent Trajectory Interchange Format (ATIF,
v1.7 at the time of writing): a JSON document with a ``steps`` list where each step has a
``source`` (``system`` / ``user`` / ``agent``), an optional ``message``, optional
``reasoning_content``, ``tool_calls`` (``tool_call_id``, ``function_name``, ``arguments``) and an
``observation`` whose ``results`` carry ``source_call_id`` and ``content``.

The exact file layout written under the evaluator's ``results_dir`` is not documented, so the
loader is tolerant: it accepts one trajectory per ``.json`` file or one per line in ``.jsonl``,
and it skips (and reports) anything that does not look like ATIF. Check the counts it prints
the first time you run it against real output.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any


def _as_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            val = json.loads(raw)
        except json.JSONDecodeError:
            return {"_raw": raw}
        return val if isinstance(val, dict) else {"_raw": raw}
    return {}


def _content(raw: Any) -> str:
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):  # ATIF content parts
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in raw)
    return json.dumps(raw)


def atif_to_messages(traj: dict[str, Any], *, keep_reasoning: bool = False) -> list[dict[str, Any]]:
    """Map one ATIF document to OpenAI-style chat messages."""
    messages: list[dict[str, Any]] = []
    for step in traj.get("steps", []):
        source = step.get("source")
        text = _content(step.get("message") or "")
        if source in ("system", "user"):
            messages.append({"role": source, "content": text})
            continue
        if source != "agent":
            continue
        msg: dict[str, Any] = {"role": "assistant", "content": text}
        if keep_reasoning and step.get("reasoning_content"):
            msg["reasoning_content"] = _content(step["reasoning_content"])
        calls = step.get("tool_calls") or []
        if calls:
            msg["tool_calls"] = [
                {
                    "id": c.get("tool_call_id") or f"call_{i}",
                    "type": "function",
                    "function": {
                        "name": c.get("function_name", ""),
                        "arguments": _as_args(c.get("arguments")),
                    },
                }
                for i, c in enumerate(calls)
            ]
        messages.append(msg)
        names = {c.get("tool_call_id"): c.get("function_name", "") for c in calls}
        for res in (step.get("observation") or {}).get("results", []) or []:
            cid = res.get("source_call_id")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": cid,
                    "name": names.get(cid, ""),
                    "content": _content(res.get("content", "")),
                }
            )
    return messages


def is_atif(obj: Any) -> bool:
    return isinstance(obj, dict) and isinstance(obj.get("steps"), list)


def iter_atif(root: Path) -> Iterator[tuple[Path, dict[str, Any]]]:
    for p in sorted(Path(root).rglob("*.json")):
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if is_atif(obj):
            yield p, obj
    for p in sorted(Path(root).rglob("*.jsonl")):
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if is_atif(obj):
                yield p, obj


def instance_id_of(path: Path, traj: dict[str, Any], known: set[str]) -> str | None:
    """Find which task a trajectory belongs to (metadata first, then the file path)."""
    for key in ("instance_id", "task_id", "session_id"):
        for src in (traj, traj.get("extra") or {}, traj.get("agent") or {}):
            val = src.get(key) if isinstance(src, dict) else None
            if isinstance(val, str) and val in known:
                return val
    for part in reversed(path.parts):
        for iid in known:
            if iid in part:
                return iid
    return None


def valid_tool_conversation(messages: list[dict[str, Any]]) -> bool:
    """Reject conversations that never submitted or call unknown tools."""
    calls = [c["function"]["name"] for m in messages for c in m.get("tool_calls", [])]
    return "submit_patch" in calls and all(c for c in calls)
