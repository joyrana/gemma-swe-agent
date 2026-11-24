"""Synthesise tool-calling SFT conversations from reference patches ("patch → trajectory").

For each training task the reference ``patch`` is replayed as the trajectory an ideal agent
would take inside the scoring harness, using the harness's own tools:

1. ``run_command``  grep for the edited symbol (localisation),
2. ``read_file``    the windows around every hunk (≤150 lines each),
3. ``run_command``  list the tests in the module's existing test file (when there is one),
4. ``edit_file`` / ``write_file`` — one *unique* replacement per hunk,
5. ``run_command``  ``py_compile`` the changed files and ``git status --short``,
6. ``submit_patch`` and a one-line final answer.

Every observation is computed from the repository snapshot (grep, file windows, edit diffs,
git status), so nothing the model sees is invented; only the assistant turns are trained on.
Steps that would need execution (pytest results) are deliberately omitted rather than faked.
"""

from __future__ import annotations

import difflib
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any

from gemma_swe.kaggle import harness
from gemma_swe.kaggle.patches import FilePatch, PatchError, edits_for_file, parse_patch
from gemma_swe.kaggle.tasks import KaggleTask, Snapshot, is_test_path

_DEF = re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)")


class SynthesisError(ValueError):
    """The task cannot be turned into a faithful trajectory."""


@dataclass
class Conversation:
    instance_id: str
    messages: list[dict[str, Any]] = field(default_factory=list)
    _n: int = 0

    def call(self, name: str, args: dict[str, Any], observation: dict[str, Any]) -> None:
        if name not in harness.BUILTIN_TOOLS:
            raise SynthesisError(f"unknown tool {name}")
        self._n += 1
        cid = f"call_{self._n}"
        self.messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": cid, "type": "function", "function": {"name": name, "arguments": args}}
                ],
            }
        )
        self.messages.append(
            {"role": "tool", "tool_call_id": cid, "name": name, "content": json.dumps(observation)}
        )

    def to_record(self) -> dict[str, Any]:
        return {"instance_id": self.instance_id, "messages": self.messages, "source": "synth"}


def _truncate(s: str, limit: int = harness.MAX_STDOUT_CHARS) -> str:
    return s if len(s) <= limit else s[:limit]


def _cmd(stdout: str, exit_code: int = 0) -> dict[str, Any]:
    stdout = _truncate(stdout)
    if exit_code == 0:
        return {"status": "ok", "stdout": stdout, "stderr": "", "exit_code": 0}
    return {
        "status": "error",
        "error_type": "CommandError",
        "error_message": f"Command exited with code {exit_code}",
        "details": {"stdout": stdout, "stderr": "", "exit_code": exit_code},
    }


def _read_obs(path: str, text: str, start: int, end: int) -> tuple[dict[str, Any], int]:
    lines = text.splitlines(keepends=True)
    total = len(lines)
    end = min(end, total, start + harness.MAX_FILE_LINES - 1)
    chunk: list[str] = []
    size = 0
    last = start - 1
    for i in range(start - 1, end):
        if size + len(lines[i]) > harness.MAX_FILE_CHARS:
            break
        chunk.append(lines[i])
        size += len(lines[i])
        last = i + 1
    obs = {
        "status": "ok",
        "filepath": path,
        "content": "".join(chunk),
        "start_line": start,
        "end_line": last,
        "total_lines": total,
        "is_truncated": last < total,
    }
    return obs, last


def _windows(fp: FilePatch, total: int, pad: int = 15) -> list[tuple[int, int]]:
    """Merged 1-based line windows (≤150 lines) covering every hunk of ``fp`` plus padding."""
    spans: list[list[int]] = []
    for hk in fp.hunks:
        s = max(1, hk.old_start - pad)
        e = min(total, hk.old_start + max(hk.old_len, 1) + pad)
        if spans and s <= spans[-1][1] + 1 and e - spans[-1][0] < harness.MAX_FILE_LINES:
            spans[-1][1] = max(spans[-1][1], e)
        else:
            spans.append([s, e])
    out: list[tuple[int, int]] = []
    for s, e in spans:
        while s <= e:
            out.append((s, min(e, s + harness.MAX_FILE_LINES - 1)))
            s += harness.MAX_FILE_LINES
    return out


def _symbol(fp: FilePatch, text: str) -> str | None:
    lines = text.splitlines()
    for hk in fp.hunks:
        m = _DEF.match(hk.section)
        if m:
            return m.group(1)
        # nearest enclosing def/class above the hunk
        for i in range(min(hk.old_start, len(lines)) - 1, -1, -1):
            m = _DEF.match(lines[i])
            if m:
                return m.group(1)
    return None


def _grep(snap: Snapshot, needle: str, limit: int = 30) -> tuple[str, int]:
    pat = re.compile(rf"\b{re.escape(needle)}\b")
    hits: list[str] = []
    for path in snap.python_files():
        text = snap.text(path)
        if text is None:
            continue
        for no, line in enumerate(text.splitlines(), 1):
            if pat.search(line):
                hits.append(f"{path}:{no}:{line}")
                if len(hits) >= limit:
                    return "\n".join(hits) + "\n", 0
    return ("\n".join(hits) + "\n" if hits else ""), (0 if hits else 1)


def _edit_diff(path: str, before: str, after: str) -> str:
    diff = difflib.unified_diff(
        before.splitlines(keepends=True),
        after.splitlines(keepends=True),
        fromfile=f"a/{path}",
        tofile=f"b/{path}",
        n=3,
    )
    return _truncate("".join(diff))


def _test_listing(snap: Snapshot, test_files: list[str]) -> tuple[str, str] | None:
    for tf in test_files:
        text = snap.text(tf)
        if not text:
            continue
        hits = [
            f"{no}:{ln}"
            for no, ln in enumerate(text.splitlines(), 1)
            if re.match(r"\s*(async\s+)?def test_", ln)
        ][:25]
        if hits:
            return f'grep -n "def test_" {tf} | head -25', "\n".join(hits) + "\n"
    return None


def synthesize(
    task: KaggleTask,
    snap: Snapshot,
    system_prompt: str,
    *,
    with_graph_tools: bool = False,
    budget: dict[str, Any] | None = None,
) -> Conversation:
    """Build one conversation for ``task``; raise :class:`SynthesisError` if not faithful."""
    files = parse_patch(task.patch)
    if not files:
        raise SynthesisError("empty patch")
    if any(f.is_binary or f.is_deleted or f.path != f.old_path for f in files):
        raise SynthesisError("binary, deleted or renamed files are not synthesised")
    if any(is_test_path(f.path) for f in files):
        raise SynthesisError("reference patch touches test files")
    if any(PurePosixPath(f.path).name in harness.PROTECTED_CONFIG_FILES for f in files):
        raise SynthesisError("reference patch touches protected config files")

    conv = Conversation(task.instance_id)
    b = budget or {}
    conv.messages.append(
        {
            "role": "system",
            "content": harness.render_instruction(
                system_prompt, task.problem_statement, task.hints_text
            ),
        }
    )
    conv.messages.append(
        {
            "role": "user",
            "content": harness.build_task_prompt(
                task.repo,
                task.problem_statement,
                task.hints_text,
                max_time_minutes=float(b.get("max_time_minutes", 4.5)),
                max_tool_calls=int(b.get("max_tool_calls", 45)),
                max_turns=int(b.get("max_turns", 60)),
                command_timeout_seconds=int(b.get("timeout_seconds", 180)),
                with_graph_tools=with_graph_tools,
                workspace_layout=snap.layout(),
            ),
        }
    )

    modified = [f for f in files if not f.is_new]
    texts: dict[str, str] = {}
    for f in modified:
        t = snap.text(f.path)
        if t is None:
            raise SynthesisError(f"{f.path} missing from snapshot")
        texts[f.path] = t

    # 1. localise
    anchor = next((sym for f in modified if (sym := _symbol(f, texts[f.path]))), None)
    if anchor is not None:
        out, code = _grep(snap, anchor)
        conv.call(
            "run_command",
            {"command": f'grep -rn "\\b{anchor}\\b" --include=*.py . | head -30'},
            _cmd(out, code),
        )

    # 2. read every hunk window
    for f in modified:
        total = len(texts[f.path].splitlines())
        for s, e in _windows(f, total):
            obs, _ = _read_obs(f.path, texts[f.path], s, e)
            conv.call("read_file", {"filepath": f.path, "start_line": s, "end_line": e}, obs)

    # 3. look at the existing tests for the module
    listing = _test_listing(snap, task.test_files)
    if listing is not None:
        conv.call("run_command", {"command": f"cd /workspace && {listing[0]}"}, _cmd(listing[1]))

    # 4. edits
    status: list[str] = []
    for f in files:
        if f.is_new:
            content = "\n".join(f.hunks[0].new_lines) + ("" if f.new_no_eol else "\n")
            if len(f.hunks) != 1:
                raise SynthesisError(f"{f.path}: new file with several hunks")
            conv.call(
                "write_file",
                {"filepath": f.path, "content": content},
                {"status": "ok", "filepath": f.path, "size": len(content.encode())},
            )
            status.append(f"?? {f.path}")
            continue
        try:
            edits = edits_for_file(texts[f.path], f)
        except PatchError as exc:
            raise SynthesisError(str(exc)) from exc
        current = texts[f.path]
        for ed in edits:
            after = current.replace(ed.old, ed.new, 1)
            conv.call(
                "edit_file",
                {"filepath": f.path, "old_string": ed.old, "new_string": ed.new},
                {
                    "status": "ok",
                    "filepath": f.path,
                    "occurrences": 1,
                    "strategy": "exact",
                    "diff": _edit_diff(f.path, current, after),
                    "is_truncated": False,
                },
            )
            current = after
        status.append(f" M {f.path}")

    # 5. cheap verification that is true without executing anything
    py = [f.path for f in files if f.path.endswith(".py")]
    compile_part = f"python -m py_compile {' '.join(py)} && " if py else ""
    conv.call(
        "run_command",
        {"command": f"cd /workspace && {compile_part}git status --short"},
        _cmd("\n".join(sorted(status, key=lambda s: s[3:])) + "\n"),
    )

    # 6. submit
    conv.call(
        "submit_patch",
        {},
        {"status": "ok", "patch_size": len(task.patch), "files_changed": len(files)},
    )
    names = ", ".join(f"`{f.path}`" for f in files)
    conv.messages.append(
        {"role": "assistant", "content": f"Submitted the fix for the issue; changed {names}."}
    )
    return conv


def synthesize_all(
    tasks: list[KaggleTask],
    snapshot_for: Any,
    system_prompt: str,
    **kwargs: Any,
) -> Iterator[tuple[KaggleTask, Conversation | None, str | None]]:
    """Yield ``(task, conversation | None, skip_reason | None)`` for every task.

    ``snapshot_for`` is a callable ``task -> Snapshot``.
    """
    for t in tasks:
        try:
            yield t, synthesize(t, snapshot_for(t), system_prompt, **kwargs), None
        except (SynthesisError, PatchError, FileNotFoundError) as exc:
            yield t, None, str(exc)
