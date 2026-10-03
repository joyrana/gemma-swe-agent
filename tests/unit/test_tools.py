from __future__ import annotations

from pathlib import Path

import pytest

from gemma_swe.config import AgentComponents, SandboxSection, load_config
from gemma_swe.environment.repository import Workspace
from gemma_swe.environment.sandbox import LocalSandbox
from gemma_swe.tools.base import ErrorType, ToolCategory, ToolContext
from gemma_swe.tools.sandbox import ALL_TOOLS, default_registry, registry_for


@pytest.fixture
def ctx(workspace: Workspace, unit_tasks, config_dir: Path) -> ToolContext:
    cfg = load_config(config_dir / "smoke.yaml")
    sb_cfg = SandboxSection(
        backend="local_unsafe", isolated_research_environment=True, command_timeout_s=60
    )
    c = ToolContext(
        workspace=workspace,
        task=unit_tasks["minicalc-mean"].public(),
        config=cfg,
        sandbox_factory=lambda: LocalSandbox(workspace.root, sb_cfg),
    )
    yield c
    if c.sandbox:
        c.sandbox.close()


@pytest.fixture
def reg():  # type: ignore[no-untyped-def]
    return default_registry()


def test_every_tool_declares_interface() -> None:
    names = set()
    for cls in ALL_TOOLS:
        tool = cls()
        spec = tool.spec()
        assert (spec["name"] and spec["description"] and "properties" in spec["parameters"]) or (
            spec["parameters"]["type"] == "object"
        )
        assert tool.name not in names
        names.add(tool.name)
    required = {
        "list_files",
        "read_file",
        "search_code",
        "find_symbol",
        "get_repository_structure",
        "git_status",
        "git_diff",
        "git_log",
        "git_show",
        "git_blame",
        "apply_patch",
        "write_file",
        "run_tests",
        "run_test",
        "run_build",
        "run_linter",
        "run_static_analysis",
        "create_sandbox",
        "reset_sandbox",
        "destroy_sandbox",
    }
    assert required <= names


def test_tool_context_rejects_hidden_task(workspace, unit_tasks, config_dir) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError, match="public"):
        ToolContext(
            workspace=workspace,
            task=unit_tasks["minicalc-mean"],
            config=load_config(config_dir / "smoke.yaml"),
        )


# ------------------------------------------------------------------ malformed calls


def test_unknown_tool(reg, ctx) -> None:  # type: ignore[no-untyped-def]
    inv = reg.invoke("rm_rf", {}, ctx)
    assert not inv.ok and inv.error_type is ErrorType.UNKNOWN_TOOL


@pytest.mark.parametrize("args", [{"path": 3}, {"nope": "x"}, {}, "not-a-dict", None])
def test_malformed_arguments(reg, ctx, args) -> None:  # type: ignore[no-untyped-def]
    inv = reg.invoke("read_file", args, ctx)
    assert not inv.ok and inv.error_type is ErrorType.INVALID_INPUT


def test_path_violation_is_structured(reg, ctx) -> None:  # type: ignore[no-untyped-def]
    inv = reg.invoke("read_file", {"path": "../../etc/passwd"}, ctx)
    assert inv.error_type is ErrorType.PATH_VIOLATION
    inv = reg.invoke("write_file", {"path": ".git/hooks/post-checkout", "content": "x"}, ctx)
    assert inv.error_type is ErrorType.PATH_VIOLATION


# ------------------------------------------------------------------ repository tools


def test_list_read_search_symbols(reg, ctx) -> None:  # type: ignore[no-untyped-def]
    files = reg.invoke("list_files", {"pattern": "*.py"}, ctx).output["files"]
    assert "minicalc/stats.py" in files and not any(f.startswith(".git/") for f in files)
    read = reg.invoke(
        "read_file", {"path": "minicalc/stats.py", "start_line": 4, "end_line": 8}, ctx
    )
    assert read.ok and "4| def mean" in read.output["content"] and read.output["end_line"] == 8
    hits = reg.invoke("search_code", {"query": "len(xs) - 1"}, ctx).output["matches"]
    assert hits[0]["path"] == "minicalc/stats.py"
    sym = reg.invoke("find_symbol", {"name": "median"}, ctx).output["definitions"]
    assert sym[0]["kind"] == "function" and sym[0]["path"] == "minicalc/stats.py"
    tree = reg.invoke("get_repository_structure", {}, ctx).output["tree"]
    assert "minicalc/" in tree


def test_bad_regex_reported(reg, ctx) -> None:  # type: ignore[no-untyped-def]
    inv = reg.invoke("search_code", {"query": "(unclosed", "regex": True}, ctx)
    assert inv.error_type is ErrorType.TOOL_ERROR


def test_edit_file_requires_unique_match(reg, ctx) -> None:  # type: ignore[no-untyped-def]
    inv = reg.invoke(
        "edit_file", {"path": "minicalc/stats.py", "old_str": "xs", "new_str": "ys"}, ctx
    )
    assert not inv.ok and "occurs" in inv.error
    inv = reg.invoke(
        "edit_file", {"path": "minicalc/stats.py", "old_str": "nonexistent", "new_str": "y"}, ctx
    )
    assert not inv.ok and "not found" in inv.error
    inv = reg.invoke(
        "edit_file",
        {"path": "minicalc/stats.py", "old_str": "(len(xs) - 1)", "new_str": "len(xs)"},
        ctx,
    )
    assert inv.ok and inv.output["replaced_at_line"] == 8


def test_git_tools(reg, ctx) -> None:  # type: ignore[no-untyped-def]
    reg.invoke("write_file", {"path": "NEW.md", "content": "hi\n"}, ctx)
    assert "NEW.md" in reg.invoke("git_status", {}, ctx).output["output"]
    assert "+hi" in reg.invoke("git_diff", {}, ctx).output["output"]
    assert "fixture snapshot" in reg.invoke("git_log", {}, ctx).output["output"]
    assert reg.invoke(
        "git_blame", {"path": "minicalc/stats.py", "start_line": 1, "end_line": 2}, ctx
    ).ok
    assert reg.invoke("git_show", {"revision": "HEAD", "path": "README.md"}, ctx).ok
    bad = reg.invoke("git_show", {"revision": "--output=/tmp/x"}, ctx)
    assert not bad.ok


def test_invalid_patch_tool(reg, ctx) -> None:  # type: ignore[no-untyped-def]
    inv = reg.invoke("apply_patch", {"patch": "this is not a diff at all"}, ctx)
    assert not inv.ok


# ------------------------------------------------------------------ execution tools


def test_run_tests_and_single_test(reg, ctx) -> None:  # type: ignore[no-untyped-def]
    inv = reg.invoke("run_tests", {}, ctx)
    assert inv.ok and inv.output["summary"] == "4 passed"
    one = reg.invoke("run_test", {"test_id": "tests.test_stats.StatsTest.test_median_odd"}, ctx)
    assert one.output["passed"] == ["tests.test_stats.StatsTest.test_median_odd"]
    assert len(ctx.extra["test_results"]) == 2


def test_run_test_rejects_option_injection(reg, ctx) -> None:  # type: ignore[no-untyped-def]
    inv = reg.invoke("run_test", {"test_id": "--help; rm -rf /"}, ctx)
    assert not inv.ok


def test_unconfigured_lint_reports_error(reg, ctx) -> None:  # type: ignore[no-untyped-def]
    inv = reg.invoke("run_linter", {}, ctx)
    assert not inv.ok and "no lint command" in inv.error


def test_sandbox_lifecycle(reg, ctx) -> None:  # type: ignore[no-untyped-def]
    assert reg.invoke("create_sandbox", {}, ctx).output["active"]
    reg.invoke("write_file", {"path": "x.txt", "content": "x"}, ctx)
    reg.invoke("reset_sandbox", {}, ctx)
    assert reg.invoke("git_status", {}, ctx).output["output"] == ""
    assert not reg.invoke("destroy_sandbox", {}, ctx).output["active"]
    assert ctx.sandbox is None
    assert reg.invoke("run_tests", {}, ctx).ok  # recreated on demand


# ------------------------------------------------------------------ ablation switchboard


def test_registry_for_ablations() -> None:
    full = registry_for(AgentComponents(), mode="structured")
    assert {"search_code", "run_tests", "edit_file"} <= set(full.names())
    no_search = registry_for(AgentComponents(repository_search=False), mode="structured")
    assert "search_code" not in no_search and "read_file" in no_search
    no_exec = registry_for(AgentComponents(execution_feedback=False), mode="structured")
    assert not any(no_exec.get(n).category is ToolCategory.EXECUTION for n in no_exec.names())
    assert len(registry_for(AgentComponents(), mode="prompt_only")) == 0
