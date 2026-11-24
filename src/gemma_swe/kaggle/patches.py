"""Hunk-level unified-diff handling for the Kaggle trajectory synthesiser.

``gemma_swe.environment.diffs`` only counts added/removed lines; turning a reference patch into
the harness's ``edit_file(old_string, new_string)`` calls needs the hunks themselves, so this
module parses them, applies them to file text, and derives a minimal sequence of *unique*
string replacements that reproduces the patched file exactly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_FILE_HEADER = re.compile(r"^diff --git a/(.+?) b/(.+?)$")
_HUNK_HEADER = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")


class PatchError(ValueError):
    """The patch is malformed or does not apply to the given text."""


@dataclass
class Hunk:
    old_start: int
    old_len: int
    new_start: int
    new_len: int
    section: str
    lines: list[str] = field(default_factory=list)  # each prefixed by ' ', '-' or '+'

    @property
    def old_lines(self) -> list[str]:
        return [ln[1:] for ln in self.lines if ln[:1] in (" ", "-")]

    @property
    def new_lines(self) -> list[str]:
        return [ln[1:] for ln in self.lines if ln[:1] in (" ", "+")]


@dataclass
class FilePatch:
    path: str
    old_path: str
    is_new: bool = False
    is_deleted: bool = False
    is_binary: bool = False
    hunks: list[Hunk] = field(default_factory=list)
    # True when the last line of the old/new side lacks a trailing newline.
    old_no_eol: bool = False
    new_no_eol: bool = False


def parse_patch(patch: str) -> list[FilePatch]:
    files: list[FilePatch] = []
    cur: FilePatch | None = None
    hunk: Hunk | None = None
    last_sign = " "
    old_left = new_left = 0  # lines still expected in the current hunk
    git_header_open = False  # a "diff --git" header waiting for its ---/+++ lines
    pending_old: str | None = None
    for raw in patch.splitlines():
        if hunk is not None and (old_left > 0 or new_left > 0):
            if raw.startswith("\\"):
                _mark_no_eol(cur, last_sign)
                continue
            sign = raw[:1] if raw else " "
            if sign not in (" ", "-", "+"):
                raise PatchError(f"unexpected line inside a hunk: {raw[:60]!r}")
            hunk.lines.append(raw if raw else " ")
            last_sign = sign
            if sign != "+":
                old_left -= 1
            if sign != "-":
                new_left -= 1
            continue
        if raw.startswith("\\"):  # "\ No newline at end of file" after a hunk's last line
            _mark_no_eol(cur, last_sign)
            continue
        m = _FILE_HEADER.match(raw)
        if m:
            cur = FilePatch(path=m.group(2), old_path=m.group(1))
            files.append(cur)
            hunk, git_header_open, pending_old = None, True, None
            continue
        if raw.startswith("--- "):
            pending_old = _strip_path(raw[4:])
            continue
        if raw.startswith("+++ ") and pending_old is not None:
            new = _strip_path(raw[4:])
            if not (git_header_open and cur is not None):
                # plain unified diff (no "diff --git" line), as in the competition's tasks.jsonl
                path = pending_old if new == "/dev/null" else new
                cur = FilePatch(
                    path=path, old_path=path if pending_old == "/dev/null" else pending_old
                )
                files.append(cur)
            if pending_old == "/dev/null":
                cur.is_new = True
            if new == "/dev/null":
                cur.is_deleted = True
            hunk, git_header_open, pending_old = None, False, None
            continue
        if cur is None:
            continue
        h = _HUNK_HEADER.match(raw)
        if h:
            hunk = Hunk(
                old_start=int(h.group(1)),
                old_len=int(h.group(2)) if h.group(2) is not None else 1,
                new_start=int(h.group(3)),
                new_len=int(h.group(4)) if h.group(4) is not None else 1,
                section=h.group(5).strip(),
            )
            cur.hunks.append(hunk)
            old_left, new_left = hunk.old_len, hunk.new_len
            git_header_open = False
            continue
        if raw.startswith("new file mode"):
            cur.is_new = True
        elif raw.startswith("deleted file mode"):
            cur.is_deleted = True
        elif raw.startswith("Binary files") or raw.startswith("GIT binary patch"):
            cur.is_binary = True
    for fp in files:
        # "--- a/x" + "@@ -0,0 +1,N @@" with no /dev/null marker: a file created from nothing.
        if (
            fp.hunks
            and not fp.is_new
            and all(h.old_len == 0 and h.old_start == 0 for h in fp.hunks)
        ):
            fp.is_new = True
    for fp in files:
        for hk in fp.hunks:
            if len(hk.old_lines) != hk.old_len or len(hk.new_lines) != hk.new_len:
                raise PatchError(f"{fp.path}: hunk line counts do not match its header")
    return files


def _strip_path(header: str) -> str:
    """``a/pkg/x.py\t2024-01-01 ...`` → ``pkg/x.py``; keeps ``/dev/null``."""
    path = header.split("\t", 1)[0].strip()
    if path.startswith('"') and path.endswith('"'):
        path = path[1:-1]
    if path != "/dev/null" and path[:2] in ("a/", "b/"):
        path = path[2:]
    return path


def _mark_no_eol(cur: FilePatch | None, last_sign: str) -> None:
    if cur is None:
        return
    if last_sign == "-":
        cur.old_no_eol = True
    elif last_sign == "+":
        cur.new_no_eol = True
    else:
        cur.old_no_eol = cur.new_no_eol = True


def _split(text: str) -> tuple[list[str], bool]:
    """Lines of ``text`` and whether it ends with a newline."""
    if text == "":
        return [], True
    return text.split("\n")[:-1] if text.endswith("\n") else text.split("\n"), text.endswith("\n")


def _join(lines: list[str], eol: bool) -> str:
    if not lines:
        return ""
    return "\n".join(lines) + ("\n" if eol else "")


def apply_file_patch(old_text: str, fp: FilePatch) -> str:
    """Apply one file's hunks strictly (exact context, exact positions)."""
    if fp.is_binary:
        raise PatchError(f"{fp.path}: binary patches are not supported")
    if fp.is_deleted:
        return ""
    lines, old_eol = _split(old_text)
    out: list[str] = []
    pos = 0  # 0-based index into ``lines``
    for hk in fp.hunks:
        start = hk.old_start - 1 if hk.old_len else hk.old_start
        if start < pos:
            raise PatchError(f"{fp.path}: overlapping hunks")
        out.extend(lines[pos:start])
        if lines[start : start + hk.old_len] != hk.old_lines:
            raise PatchError(f"{fp.path}: hunk at line {hk.old_start} does not match")
        out.extend(hk.new_lines)
        pos = start + hk.old_len
    touches_eof = pos >= len(lines)
    out.extend(lines[pos:])
    # The "\ No newline" marker only appears when a hunk reaches the end of the file.
    return _join(out, not fp.new_no_eol if touches_eof else old_eol)


@dataclass(frozen=True)
class Edit:
    """One ``edit_file`` call: replace the single occurrence of ``old`` by ``new``."""

    old: str
    new: str


def _trim_common(old: list[str], new: list[str]) -> tuple[int, int]:
    """Number of identical leading and trailing lines shared by ``old`` and ``new``."""
    lead = 0
    while lead < min(len(old), len(new)) and old[lead] == new[lead]:
        lead += 1
    trail = 0
    while (
        trail < min(len(old), len(new)) - lead
        and old[len(old) - 1 - trail] == new[len(new) - 1 - trail]
    ):
        trail += 1
    return lead, trail


def edits_for_file(old_text: str, fp: FilePatch, min_context: int = 2) -> list[Edit]:
    """Derive unique ``edit_file`` replacements that turn ``old_text`` into the patched text.

    Each hunk becomes one edit. Its changed core is padded with ``min_context`` lines of context
    on each side and then grown line by line until ``old`` occurs exactly once in the *current*
    text (edits are applied in order, so later hunks see earlier results). The result is checked
    against :func:`apply_file_patch`; a mismatch raises :class:`PatchError`.
    """
    if fp.is_new or fp.is_deleted or fp.is_binary:
        raise PatchError(f"{fp.path}: only modifications of existing files become edits")
    target = apply_file_patch(old_text, fp)
    current, eol = _split(old_text)
    offset = 0  # line shift caused by previously applied hunks
    edits: list[Edit] = []
    for hk in fp.hunks:
        o, n = hk.old_lines, hk.new_lines
        lead, trail = _trim_common(o, n)
        start = (hk.old_start - 1 if hk.old_len else hk.old_start) + offset
        core_s, core_e = start + lead, start + len(o) - trail  # changed region in ``current``
        new_core = n[lead : len(n) - trail]
        # A hunk that touches the last line may also flip the trailing-newline state.
        at_eof = start + len(o) >= len(current) and fp.old_no_eol != fp.new_no_eol
        before = max(0, core_s - min_context)
        after = len(current) if at_eof else min(len(current), core_e + min_context)
        while True:
            old_block = "\n".join(current[before:after])
            if old_block.strip() and _count(current, before, after) == 1:
                break
            if before == 0 and after == len(current):
                raise PatchError(f"{fp.path}: cannot make the edit near line {hk.old_start} unique")
            before, after = max(0, before - 1), min(len(current), after + 1)
        new_block_lines = current[before:core_s] + new_core + current[core_e:after]
        new_block = "\n".join(new_block_lines)
        if at_eof:
            if eol:  # old ends with "\n", new does not: consume it
                old_block += "\n"
            else:
                new_block += "\n"
            eol = not fp.new_no_eol
        edits.append(Edit(old=old_block, new=new_block))
        current = current[:before] + new_block_lines + current[after:]
        offset += len(n) - len(o)
    if _join(current, eol) != target:
        raise PatchError(f"{fp.path}: derived edits do not reproduce the reference patch")
    return edits


def count_overlapping(hay: str, needle: str) -> int:
    """Occurrences of ``needle`` in ``hay`` *including overlapping ones*."""
    if not needle:
        return 0
    n, i = 0, hay.find(needle)
    while i != -1:
        n += 1
        i = hay.find(needle, i + 1)
    return n


def _count(lines: list[str], s: int, e: int) -> int:
    return count_overlapping("\n".join(lines), "\n".join(lines[s:e]))


def apply_edits(text: str, edits: list[Edit]) -> str:
    """Apply edits the way the harness's exact strategy does (each must match once)."""
    for ed in edits:
        if count_overlapping(text, ed.old) != 1:
            raise PatchError("edit old_string is not unique in the current text")
        text = text.replace(ed.old, ed.new, 1)
    return text
