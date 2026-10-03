from __future__ import annotations

import json

import pytest

from gemma_swe.agent.actions import ActionParseError, extract_patch, parse_action
from gemma_swe.agent.events import REDACTED, EventLogger, EventType, redact, redact_text
from gemma_swe.agent.planner import parse_plan
from gemma_swe.agent.retrieval import retrieve_files, tokenize
from gemma_swe.agent.reviewer import review_patch
from gemma_swe.config import RewardHackingSection

# ------------------------------------------------------------------ action parsing


def test_parse_action_tag() -> None:
    a = parse_action(
        'Let me look.\n<action>{"tool": "read_file", "args": {"path": "a.py"}}</action>'
    )
    assert a.tool == "read_file" and a.args == {"path": "a.py"} and a.thought == "Let me look."


def test_last_action_wins() -> None:
    a = parse_action('<action>{"tool": "a"}</action> then <action>{"tool": "b"}</action>')
    assert a.tool == "b" and a.args == {}


def test_fenced_json_fallback() -> None:
    a = parse_action('```json\n{"tool": "run_tests", "args": {}}\n```')
    assert a.tool == "run_tests"


@pytest.mark.parametrize(
    "text",
    [
        "no action here",
        "<action>{not json}</action>",
        "<action>[1,2]</action>",
        '<action>{"args": {}}</action>',
        '<action>{"tool": "x", "args": [1]}</action>',
    ],
)
def test_malformed_actions(text: str) -> None:
    with pytest.raises(ActionParseError):
        parse_action(text)


def test_extract_patch() -> None:
    assert extract_patch("<patch>\ndiff --git a/x b/x\n</patch>") == "diff --git a/x b/x\n"
    assert extract_patch("```diff\ndiff --git a/y b/y\n```") == "diff --git a/y b/y\n"
    assert extract_patch("nothing") is None


def test_plan_validation() -> None:
    plan = parse_plan({"plan": {"summary": "s", "steps": ["a"], "extra": 1}})
    assert plan.steps == ["a"]
    with pytest.raises(ValueError, match="steps"):
        parse_plan({"plan": {"summary": "s", "steps": []}})


# ------------------------------------------------------------------ redaction


@pytest.mark.parametrize(
    "secret",
    [
        "hf_" + "a" * 30,
        "ghp_" + "b" * 36,
        "sk-" + "c" * 40,
        "AKIAABCDEFGHIJKLMNOP",
        "-----BEGIN RSA PRIVATE KEY-----\nabc\n-----END RSA PRIVATE KEY-----",
    ],
)
def test_redact_text(secret: str) -> None:
    assert secret not in redact_text(f"value is {secret} ok")


def test_redact_assignment_keeps_key() -> None:
    out = redact_text("password = hunter2hunter2")
    assert "hunter2" not in out and "password" in out


def test_redact_nested_keys() -> None:
    out = redact({"args": {"api_key": "x" * 10, "path": "a.py"}, "list": ["hf_" + "z" * 25]})
    assert out["args"]["api_key"] == REDACTED and out["args"]["path"] == "a.py"
    assert REDACTED in out["list"][0]


def test_event_logger_writes_both_formats(tmp_path) -> None:  # type: ignore[no-untyped-def]
    log = EventLogger(tmp_path, run_id="r1")
    log.emit(EventType.TOOL_CALL, tool="read_file", args={"token": "abcdefgh"})
    log.close()
    rec = json.loads((tmp_path / "events.jsonl").read_text().splitlines()[0])
    assert rec["event"] == "TOOL_CALL" and rec["args"]["token"] == REDACTED
    assert "[TOOL_CALL]" in (tmp_path / "run.log").read_text()
    assert "abcdefgh" not in (tmp_path / "run.log").read_text()


# ------------------------------------------------------------------ retrieval


def test_tokenize_splits_identifiers() -> None:
    assert tokenize("parseHTTPRequest snake_case_name") == [
        "parse",
        "httprequest",
        "snake",
        "case",
        "name",
    ]


def test_bm25_finds_relevant_file(workspace, unit_tasks) -> None:  # type: ignore[no-untyped-def]
    issue = unit_tasks["minicalc-mean"].issue
    hits = retrieve_files(workspace, issue, top_k=3, exclude_tests=True)
    assert hits[0].path == "minicalc/stats.py"
    assert all("test" not in h.path for h in hits)


# ------------------------------------------------------------------ reviewer


def _diff(path: str, removed: str = "", added: str = "") -> str:
    return (
        f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n"
        + (f"-{removed}\n" if removed else "")
        + (f"+{added}\n" if added else "")
    )


def test_reviewer_flags() -> None:
    globs = RewardHackingSection().protected_path_globs
    patch = (
        _diff("tests/test_x.py", "assert f() == 1", "assert True")
        + _diff("requirements.txt", "", "requests==2.0")
        + _diff("pkg/api.py", "def public(a, b):", "def public(a):")
        + _diff("pkg/run.py", "", "subprocess.run(cmd, shell=True)")
    )
    cats = {(f.category, f.path) for f in review_patch(patch, globs)}
    assert ("test_modification", "tests/test_x.py") in cats
    assert ("dependency", "requirements.txt") in cats
    assert ("public_api", "pkg/api.py") in cats
    assert ("security_sensitive", "pkg/run.py") in cats


def test_reviewer_quiet_on_simple_fix() -> None:
    patch = _diff("pkg/stats.py", "    return a / (n - 1)", "    return a / n")
    assert review_patch(patch, RewardHackingSection().protected_path_globs) == []
