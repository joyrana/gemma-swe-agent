from __future__ import annotations

import io
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import pytest

from gemma_swe.kaggle import harness
from gemma_swe.kaggle.atif import atif_to_messages, instance_id_of, valid_tool_conversation
from gemma_swe.kaggle.lora import finalize_adapter_config, language_model_target_regex
from gemma_swe.kaggle.patches import (
    PatchError,
    apply_edits,
    apply_file_patch,
    edits_for_file,
    parse_patch,
)
from gemma_swe.kaggle.render import IGNORE_INDEX, RenderError, tokenize_conversation
from gemma_swe.kaggle.submission import (
    SubmissionError,
    build_submission,
    package_submission,
    validate_submission,
)
from gemma_swe.kaggle.synth import SynthesisError, synthesize
from gemma_swe.kaggle.tasks import KaggleTask, Snapshot, holdout_split, is_test_path

REPO_ROOT = Path(__file__).resolve().parents[2]
SUBMISSION = REPO_ROOT / "competition" / "submission"


@pytest.fixture
def fixture(
    tmp_path: Path, kaggle_demo_repo: tuple[Path, str, str], make_tgz: Any
) -> tuple[KaggleTask, Snapshot, Path]:
    repo, patch, test_patch = kaggle_demo_repo
    tgz = make_tgz(repo, tmp_path / "demo_1.tgz")
    task = KaggleTask(
        instance_id="demo_1",
        repo="acme/demo",
        base_commit="0" * 40,
        problem_statement="clamp() ignores its bounds.",
        patch=patch,
        test_patch=test_patch,
    )
    return task, Snapshot.from_tgz(tgz), repo


# ----------------------------------------------------------------------------- patches


def test_parse_and_apply_reproduces_git(fixture: tuple[KaggleTask, Snapshot, Path]) -> None:
    task, snap, _ = fixture
    files = {f.path: f for f in parse_patch(task.patch)}
    assert set(files) == {"pkg/core.py", "pkg/extra.py"}
    assert files["pkg/extra.py"].is_new
    core = files["pkg/core.py"]
    assert core.old_no_eol and not core.new_no_eol
    after = apply_file_patch(snap.text("pkg/core.py") or "", core)
    assert "return max(lo, min(x, hi))" in after and after.endswith("return 'END'\n")


def test_edits_are_unique_and_reproduce_patch(fixture: tuple[KaggleTask, Snapshot, Path]) -> None:
    task, snap, _ = fixture
    core = next(f for f in parse_patch(task.patch) if f.path == "pkg/core.py")
    before = snap.text("pkg/core.py") or ""
    edits = edits_for_file(before, core)
    assert len(edits) == len(core.hunks)
    # "return x" appears twice: the first edit must have grown context to be unique.
    assert before.count("    return x\n") == 2
    assert apply_edits(before, edits) == apply_file_patch(before, core)


def test_apply_rejects_mismatched_context(fixture: tuple[KaggleTask, Snapshot, Path]) -> None:
    task, _, _ = fixture
    core = next(f for f in parse_patch(task.patch) if f.path == "pkg/core.py")
    with pytest.raises(PatchError):
        apply_file_patch("completely different\n", core)


def test_hunk_count_mismatch_is_rejected() -> None:
    bad = "diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -1,3 +1,3 @@\n a\n-b\n+c\n"
    with pytest.raises(PatchError):
        parse_patch(bad)


# ----------------------------------------------------------------------------- tasks


def test_snapshot_strips_archive_prefix_and_git(fixture: tuple[KaggleTask, Snapshot, Path]) -> None:
    _, snap, _ = fixture
    assert "pkg/core.py" in snap.files
    assert not any(p.startswith(".git") for p in snap.files)
    assert "./pkg" in snap.layout().splitlines()


def test_task_helpers(fixture: tuple[KaggleTask, Snapshot, Path]) -> None:
    task, _, _ = fixture
    assert task.test_files == ["tests/test_core.py"]
    assert is_test_path("tests/x/helpers.py") and is_test_path("pkg/foo_test.py")
    assert not is_test_path("pkg/testing_utils.py")
    tasks = [task.model_copy(update={"instance_id": f"t{i}"}) for i in range(200)]
    train, val = holdout_split(tasks, 0.2)
    assert len(train) + len(val) == 200 and 20 < len(val) < 60
    assert holdout_split(tasks, 0.2)[1] == val  # deterministic


# ----------------------------------------------------------------------------- synth


def test_synthesized_conversation_is_faithful(fixture: tuple[KaggleTask, Snapshot, Path]) -> None:
    task, snap, _ = fixture
    conv = synthesize(task, snap, "SYSTEM")
    msgs = conv.messages
    assert msgs[0] == {"role": "system", "content": "SYSTEM"}
    assert msgs[1]["role"] == "user" and "clamp() ignores its bounds." in msgs[1]["content"]
    calls = [m["tool_calls"][0]["function"] for m in msgs if m.get("tool_calls")]
    names = [c["name"] for c in calls]
    assert set(names) <= harness.BUILTIN_TOOLS
    assert names[0] == "run_command" and names[-1] == "submit_patch"
    assert "read_file" in names and "write_file" in names
    # every tool call is followed by its JSON observation
    for i, m in enumerate(msgs):
        if m.get("tool_calls"):
            nxt = msgs[i + 1]
            assert nxt["role"] == "tool" and nxt["tool_call_id"] == m["tool_calls"][0]["id"]
            assert json.loads(nxt["content"])["status"] in ("ok", "error")
    # replaying the edit_file calls on the snapshot reproduces the reference patch
    text = snap.text("pkg/core.py") or ""
    for c in calls:
        if c["name"] == "edit_file":
            assert text.count(c["arguments"]["old_string"]) == 1
            text = text.replace(c["arguments"]["old_string"], c["arguments"]["new_string"], 1)
    core = next(f for f in parse_patch(task.patch) if f.path == "pkg/core.py")
    assert text == apply_file_patch(snap.text("pkg/core.py") or "", core)
    # read windows respect the harness's 150-line limit
    for c in calls:
        if c["name"] == "read_file":
            a = c["arguments"]
            assert a["end_line"] - a["start_line"] < harness.MAX_FILE_LINES
    assert msgs[-1]["role"] == "assistant" and "pkg/core.py" in msgs[-1]["content"]


def test_synth_refuses_patches_to_tests(fixture: tuple[KaggleTask, Snapshot, Path]) -> None:
    task, snap, _ = fixture
    bad = task.model_copy(update={"patch": task.test_patch})
    with pytest.raises(SynthesisError):
        synthesize(bad, snap, "S")


# ----------------------------------------------------------------------------- submission


def test_shipped_submission_is_valid() -> None:
    report = validate_submission(SUBMISSION)
    assert report.model == "gemma-4-e4b-it-qat-w4a16-ct"
    assert report.small_model_prize_eligible
    assert [a.name for a in report.agents] == ["swe_agent"]
    assert "submit_patch" in report.agents[0].tools
    assert not report.warnings, report.warnings


def test_prompt_only_mentions_declared_tools() -> None:
    text = (SUBMISSION / "prompts" / "system.md").read_text()
    declared = set(validate_submission(SUBMISSION).agents[0].tools)
    for tool in harness.BUILTIN_TOOLS:
        if f"`{tool}`" in text:
            assert tool in declared


def _copy(tmp_path: Path) -> Path:
    import shutil

    dst = tmp_path / "sub"
    shutil.copytree(SUBMISSION, dst)
    return dst


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: (d / "notes.pdf").write_bytes(b"x"), "extension"),
        (lambda d: (d / "link.md").symlink_to(d / "agent.yaml"), "symlink"),
        (lambda d: (d / "root_agent.yaml").write_text("name: x\n"), "exactly one root"),
        (
            lambda d: (
                (d / "other.yaml").write_text(
                    "name: other\nmodel: gemma-4-e2b-it-qat-w4a16-ct\ninstruction: x\n"
                ),
                (d / "agent.yaml").write_text(
                    (d / "agent.yaml")
                    .read_text()
                    .replace(
                        "  - submit_patch\n",
                        "  - submit_patch\n  - agent_tool:\n      config_path: other.yaml\n",
                    )
                ),
            ),
            "one base model",
        ),
        (
            lambda d: (d / "agent.yaml").write_text(
                (d / "agent.yaml").read_text().replace("- get_status", "- delete_repo")
            ),
            "unknown tool",
        ),
        (
            lambda d: (d / "agent.yaml").write_text(
                (d / "agent.yaml").read_text().replace("prompts/system.md", "../../etc/passwd")
            ),
            "escapes",
        ),
        (
            lambda d: (d / "agent.yaml").write_text(
                (d / "agent.yaml").read_text().replace("model:", "adapter: ghost\nmodel:")
            ),
            "missing adapter",
        ),
        (
            lambda d: (d / "configs" / "sampling.yaml").write_text("max_output_tokens: 99999\n"),
            "max_output_tokens",
        ),
        (
            lambda d: (d / "configs" / "sampling.yaml").write_text("tools: []\n"),
            "unsupported generation",
        ),
    ],
)
def test_validator_rejects(tmp_path: Path, mutate: Any, message: str) -> None:
    d = _copy(tmp_path)
    mutate(d)
    with pytest.raises(SubmissionError, match=message):
        validate_submission(d)


def _fake_adapter(path: Path, rank: int = 16) -> Path:
    path.mkdir(parents=True)
    (path / "adapter_config.json").write_text(
        json.dumps(
            {"peft_type": "LORA", "r": rank, "target_modules": language_model_target_regex()}
        )
    )
    (path / "adapter_model.safetensors").write_bytes(b"\0" * 16)
    return path


def test_build_attaches_adapter_and_packages(tmp_path: Path) -> None:
    adapter = _fake_adapter(tmp_path / "lora")
    report = build_submission(
        SUBMISSION, tmp_path / "out", model="gemma-4-e2b-it-qat-w4a16-ct", adapter_dir=adapter
    )
    assert report.model == "gemma-4-e2b-it-qat-w4a16-ct"
    assert {a.adapter for a in report.agents} == {"main_lora"}
    z = package_submission(tmp_path / "out", tmp_path / "submission.zip")
    with zipfile.ZipFile(z) as zf:
        names = zf.namelist()
    assert "agent.yaml" in names and "adapters/main_lora/adapter_model.safetensors" in names
    assert all(Path(n).suffix in harness.ALLOWED_EXTENSIONS for n in names)


def test_adapter_rank_limit(tmp_path: Path) -> None:
    d = _copy(tmp_path)
    _fake_adapter(d / "adapters" / "big", rank=256)
    with pytest.raises(SubmissionError, match="rank"):
        validate_submission(d)


def test_finalize_adapter_config(tmp_path: Path) -> None:
    adapter = _fake_adapter(tmp_path / "lora")
    cfg = finalize_adapter_config(adapter, "gemma-4-e4b-it-qat-w4a16-ct")
    assert cfg["target_modules"] == sorted(
        ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    assert cfg["base_model_name_or_path"] == "google/gemma-4-e4b-it-qat-w4a16-ct"
    with pytest.raises(ValueError):
        finalize_adapter_config(adapter, "gemma-4-e4b-it")


# ----------------------------------------------------------------------------- render


class _Tok:
    """Prefix-stable toy chat template; one token per character."""

    def apply_chat_template(self, conversation: Any, **kw: Any) -> str:
        out = "".join(f"<{m['role']}>{m.get('content', '')}{_calls(m)}</>" for m in conversation)
        return out + ("<assistant>" if kw.get("add_generation_prompt") else "")

    def __call__(self, text: str, **kw: Any) -> dict[str, list[int]]:
        return {"input_ids": [ord(c) for c in text]}


def _calls(m: dict[str, Any]) -> str:
    return "".join(json.dumps(c["function"]) for c in m.get("tool_calls", []))


class _ShiftingTok(_Tok):
    """Template that rewrites the assistant opener, so the generation prefix is not reused."""

    def apply_chat_template(self, conversation: Any, **kw: Any) -> str:
        out = "".join(f"[{m['role']}]{m.get('content', '')}" for m in conversation)
        return out + ("<gen>" if kw.get("add_generation_prompt") else "")


def test_render_masks_everything_but_assistant(fixture: tuple[KaggleTask, Snapshot, Path]) -> None:
    task, snap, _ = fixture
    msgs = synthesize(task, snap, "S").messages
    out = tokenize_conversation(_Tok(), msgs, list(harness.TOOL_SCHEMAS.values()), 10**6)
    text = "".join(chr(i) for i in out["input_ids"])
    trained = "".join(
        chr(i)
        for i, lab in zip(out["input_ids"], out["labels"], strict=True)
        if lab != IGNORE_INDEX
    )
    assert text == _Tok().apply_chat_template(msgs)
    assert '"name": "submit_patch"' in trained
    assert "clamp() ignores" not in trained and "SYSTEM" not in trained
    assert '"status": "ok"' not in trained  # tool observations are never trained on
    with pytest.raises(RenderError, match="max_length"):
        tokenize_conversation(_Tok(), msgs, None, 10)


def test_render_rejects_unstable_templates() -> None:
    msgs = [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]
    with pytest.raises(RenderError, match="prefix-stable"):
        tokenize_conversation(_ShiftingTok(), msgs, None, 1000)


# ----------------------------------------------------------------------------- atif


ATIF = {
    "schema_version": "ATIF-v1.7",
    "session_id": "s1",
    "steps": [
        {"step_id": 1, "source": "system", "message": "sys"},
        {"step_id": 2, "source": "user", "message": "fix it"},
        {
            "step_id": 3,
            "source": "agent",
            "message": "",
            "reasoning_content": "think",
            "tool_calls": [
                {
                    "tool_call_id": "c1",
                    "function_name": "read_file",
                    "arguments": '{"filepath": "a.py"}',
                }
            ],
            "observation": {"results": [{"source_call_id": "c1", "content": '{"status": "ok"}'}]},
        },
        {
            "step_id": 4,
            "source": "agent",
            "message": "",
            "tool_calls": [
                {"tool_call_id": "c2", "function_name": "submit_patch", "arguments": {}}
            ],
            "observation": {"results": [{"source_call_id": "c2", "content": [{"text": "ok"}]}]},
        },
        {"step_id": 5, "source": "agent", "message": "done"},
    ],
}


def test_atif_conversion() -> None:
    msgs = atif_to_messages(ATIF)
    assert [m["role"] for m in msgs] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
    ]
    assert msgs[2]["tool_calls"][0]["function"]["arguments"] == {"filepath": "a.py"}
    assert "reasoning_content" not in msgs[2]
    assert atif_to_messages(ATIF, keep_reasoning=True)[2]["reasoning_content"] == "think"
    assert msgs[5]["content"] == "ok" and msgs[5]["name"] == "submit_patch"
    assert valid_tool_conversation(msgs)
    assert not valid_tool_conversation(msgs[:4])
    assert instance_id_of(Path("results/demo_1/trace.json"), ATIF, {"demo_1"}) == "demo_1"
    assert instance_id_of(Path("x.json"), {**ATIF, "instance_id": "demo_2"}, {"demo_2"}) == "demo_2"


def test_task_prompt_sections() -> None:
    p = harness.build_task_prompt(
        "a/b", "Bug", "hint", with_graph_tools=False, workspace_layout="./a"
    )
    assert "## Hints:\nhint" in p and "Code Intelligence" not in p and p.endswith("./a")
    assert io.StringIO(p).readline().startswith("You are evaluating")


@pytest.mark.parametrize("seed", range(60))
def test_edits_match_git_on_random_changes(tmp_path: Path, seed: int) -> None:
    import random

    rng = random.Random(seed)
    vocab = ["pass", "return x", "x = 1", "", "    pass", "if x:", "    return None"]
    old_lines = [rng.choice(vocab) for _ in range(rng.randint(5, 120))]
    new_lines = list(old_lines)
    for _ in range(rng.randint(1, 6)):
        i = rng.randrange(len(new_lines) + 1)
        op = rng.choice(["ins", "del", "rep"])
        if op == "ins" or not new_lines or i == len(new_lines):
            new_lines.insert(i, f"new_{rng.randint(0, 999)}")
        elif op == "del":
            del new_lines[i]
        else:
            new_lines[i] = f"changed_{rng.randint(0, 999)}"
    old_eol, new_eol = rng.random() < 0.8, rng.random() < 0.8
    old = "\n".join(old_lines) + ("\n" if old_eol else "")
    new = "\n".join(new_lines) + ("\n" if new_eol else "")
    if old == new or not new_lines:
        pytest.skip("no-op change")
    a, b = tmp_path / "a" / "f.py", tmp_path / "b" / "f.py"
    a.parent.mkdir()
    b.parent.mkdir()
    a.write_text(old)
    b.write_text(new)
    diff = (
        subprocess.run(
            ["git", "diff", "--no-index", "--", "a/f.py", "b/f.py"],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        .stdout.replace("a/a/f.py", "a/f.py")
        .replace("b/b/f.py", "b/f.py")
    )
    fp = parse_patch(diff)[0]
    assert apply_file_patch(old, fp) == new
    plain = parse_patch(_as_plain_unified(diff))[0]
    assert apply_file_patch(old, plain) == new
    try:
        edits = edits_for_file(old, fp)
    except PatchError as exc:  # only acceptable when the file has no unique anchor at all
        assert "unique" in str(exc)
        return
    assert apply_edits(old, edits) == new


def test_notebooks_are_built_and_compile() -> None:
    import ast

    script = REPO_ROOT / "scripts" / "build_notebooks.py"
    assert subprocess.run([sys.executable, str(script), "--check"], check=False).returncode == 0
    for nb in sorted((REPO_ROOT / "competition" / "notebooks").glob("*.ipynb")):
        cells = json.loads(nb.read_text())["cells"]
        code = [c for c in cells if c["cell_type"] == "code"]
        assert code, nb.name
        for c in code:
            ast.parse("".join(c["source"]))  # no shell magics: Kaggle reruns must be pure Python


def _as_plain_unified(git_patch: str) -> str:
    """The competition's tasks.jsonl format: no ``diff --git``/``index``/mode lines, and new
    files written as ``--- a/x`` + ``@@ -0,0 ...`` instead of ``--- /dev/null``."""
    out = []
    for line in git_patch.splitlines(keepends=True):
        if line.startswith(("diff --git", "index ", "new file mode", "deleted file mode")):
            continue
        if line.startswith("--- /dev/null"):
            continue
        out.append(line)
    # re-insert an "a/" header for new files, as the competition data does
    text = "".join(out)
    return re.sub(r"(?m)^\+\+\+ b/(.+)\n(@@ -0,0 )", r"--- a/\1\n+++ b/\1\n\2", text)


def test_plain_unified_diffs_like_the_competition_data(
    fixture: tuple[KaggleTask, Snapshot, Path],
) -> None:
    task, snap, _ = fixture
    plain = _as_plain_unified(task.patch)
    assert "diff --git" not in plain and "/dev/null" not in plain
    files = {f.path: f for f in parse_patch(plain)}
    assert set(files) == {"pkg/core.py", "pkg/extra.py"}
    assert files["pkg/extra.py"].is_new and not files["pkg/core.py"].is_new
    before = snap.text("pkg/core.py") or ""
    git_core = next(f for f in parse_patch(task.patch) if f.path == "pkg/core.py")
    assert apply_file_patch(before, files["pkg/core.py"]) == apply_file_patch(before, git_core)
    conv = synthesize(
        task.model_copy(update={"patch": plain, "test_patch": _as_plain_unified(task.test_patch)}),
        snap,
        "S",
    )
    names = [m["tool_calls"][0]["function"]["name"] for m in conv.messages if m.get("tool_calls")]
    assert "write_file" in names and "edit_file" in names and names[-1] == "submit_patch"


def test_removed_line_starting_with_dashes_is_not_a_header() -> None:
    patch = "--- a/x.py\n+++ b/x.py\n@@ -1,3 +1,3 @@\n a\n--- not a header\n+++ also content\n c\n"
    (fp,) = parse_patch(patch)
    assert fp.hunks[0].old_lines == ["a", "-- not a header", "c"]
    assert fp.hunks[0].new_lines == ["a", "++ also content", "c"]


def test_package_tolerates_pre_1980_timestamps(tmp_path: Path) -> None:
    import os
    import shutil

    d = tmp_path / "sub"
    shutil.copytree(SUBMISSION, d)
    for p in d.rglob("*"):
        os.utime(p, (0, 0))  # 1970, as files unpacked from a zero-mtime tarball
    z = package_submission(d, tmp_path / "s.zip")
    with zipfile.ZipFile(z) as zf:
        assert "agent.yaml" in zf.namelist()


def test_profiles_build_valid_submissions(tmp_path: Path) -> None:
    from gemma_swe.kaggle.submission import load_profile

    for name, model, calls in (
        ("gemma-31b", "gemma-4-31b-it-qat-w4a16-ct", 30),
        ("gemma-e4b", "gemma-4-e4b-it-qat-w4a16-ct", 45),
    ):
        prof = load_profile(REPO_ROOT / "competition" / "profiles" / f"{name}.yaml")
        rep = build_submission(SUBMISSION, tmp_path / name, profile=prof)
        assert rep.model == model and rep.eval_config["max_tool_calls"] == calls
        sampling = (tmp_path / name / "configs" / "sampling.yaml").read_text()
        assert "include_thoughts: true" in sampling  # thinking summaries off cost ~12 points
        assert not rep.warnings, rep.warnings


def test_worst_case_time_budget_must_fit_12h(tmp_path: Path) -> None:
    import shutil

    from gemma_swe.kaggle.submission import validate_submission

    d = tmp_path / "sub"
    shutil.copytree(SUBMISSION, d)
    cfg = d / "eval_config.yaml"
    cfg.write_text(cfg.read_text().replace("max_time_minutes: 4.5", "max_time_minutes: 8"))
    with pytest.raises(SubmissionError, match="worst case"):
        validate_submission(d)


def test_render_instruction_matches_adk_placeholders() -> None:
    tpl = (SUBMISSION / "prompts" / "system.md").read_text()
    assert "{problem_description}" in tpl and "{hints?}" in tpl
    out = harness.render_instruction(tpl, "Bug X", "")
    assert "Bug X" in out and "{" + "hints" not in out and "{problem_description}" not in out
    assert "Hints:\nuse Y" in harness.render_instruction(tpl, "Bug X", "use Y")


EXTERNAL = {
    "instance_id": "acme__lib-1",
    "repo": "acme/lib",
    "issue": "f() should return 2",
    "n_turns": 3,
    "messages": [
        {
            "role": "assistant",
            "content": None,
            "reasoning": "look at f",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": {"filepath": "lib.py"}},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": '{"status": "ok"}'},
        {
            "role": "assistant",
            "content": None,
            "reasoning": None,
            "tool_calls": [
                {
                    "id": "c2",
                    "type": "function",
                    "function": {"name": "submit_patch", "arguments": {}},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "c2",
            "name": "submit_patch",
            "content": '{"status": "ok"}',
        },
        {"role": "assistant", "content": "Submitted the fix.", "reasoning": None},
    ],
}


class _ThinkTok(_Tok):
    """Template that renders a ``reasoning_content`` key, like a thinking-aware chat template."""

    def apply_chat_template(self, conversation: Any, **kw: Any) -> str:
        out = "".join(
            f"<{m['role']}>{m.get('reasoning_content', '')}|{m.get('content', '')}{_calls(m)}</>"
            for m in conversation
        )
        return out + ("<assistant>" if kw.get("add_generation_prompt") else "")


def test_external_trajectories_become_harness_conversations() -> None:
    from gemma_swe.kaggle.external import (
        detect_reasoning_key,
        select,
        strip_reasoning,
        to_conversation,
    )

    tpl = (SUBMISSION / "prompts" / "system.md").read_text()
    assert detect_reasoning_key(_ThinkTok()) == "reasoning_content"
    assert detect_reasoning_key(_Tok()) is None
    msgs = to_conversation(EXTERNAL, tpl, reasoning_key="reasoning_content")
    assert msgs is not None
    assert msgs[0]["role"] == "system" and "f() should return 2" in msgs[0]["content"]
    assert msgs[1]["role"] == "user" and "acme/lib" in msgs[1]["content"]
    assert msgs[2]["reasoning_content"] == "look at f" and msgs[2]["content"] == ""
    assert msgs[2]["tool_calls"][0]["function"]["arguments"] == {"filepath": "lib.py"}
    out = tokenize_conversation(_ThinkTok(), msgs, list(harness.TOOL_SCHEMAS.values()), 10**6)
    trained = "".join(
        chr(i)
        for i, lab in zip(out["input_ids"], out["labels"], strict=True)
        if lab != IGNORE_INDEX
    )
    assert "look at f" in trained and "f() should return 2" not in trained
    assert all("reasoning_content" not in m for m in strip_reasoning(msgs))
    bad = {**EXTERNAL, "messages": EXTERNAL["messages"][:2]}  # never submits
    assert to_conversation(bad, tpl, reasoning_key=None) is None
    recs = [
        {**EXTERNAL, "repo": r, "n_turns": n}
        for r, n in [("a/x", 3), ("encode/httpx", 3), ("b/y", 99)]
    ]
    assert [r["repo"] for r in select(recs, 10, exclude_repos=["encode/httpx"])] == ["a/x"]


def test_external_tool_outputs_are_shortened() -> None:
    from gemma_swe.kaggle.external import shorten, to_conversation

    long = "A" * 3000 + "ERROR at the end"
    s = shorten(long, 600)
    assert len(s) < 700 and s.startswith("AAAA") and s.endswith("ERROR at the end")
    assert shorten("short", 600) == "short"
    rec = {**EXTERNAL, "messages": [dict(m) for m in EXTERNAL["messages"]]}
    rec["messages"][1] = {**rec["messages"][1], "content": long}
    msgs = to_conversation(rec, "S {problem_description}", reasoning_key=None, max_tool_chars=600)
    assert msgs is not None and len(msgs[3]["content"]) < 700
