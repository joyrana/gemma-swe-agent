"""Facts about the Kaggle "Gemma 4 Developer Agent" scoring harness (``swegemma``).

Everything here mirrors the competition's HARNESS_README / Overview so that submissions can be
validated and training data rendered *offline*, without the ``swegemma`` / ``adk-submission``
wheels (which only exist inside Kaggle notebooks). When the harness changes, change it here.
"""

from __future__ import annotations

from typing import Any

ALLOWED_MODELS: frozenset[str] = frozenset(
    {
        "gemma-4-31b-it-qat-w4a16-ct",
        "gemma-4-12b-it-qat-w4a16-ct",
        "gemma-4-e4b-it-qat-w4a16-ct",
        "gemma-4-e2b-it-qat-w4a16-ct",
    }
)
SMALL_MODEL_PRIZE_MODELS: frozenset[str] = frozenset(
    {"gemma-4-e4b-it-qat-w4a16-ct", "gemma-4-e2b-it-qat-w4a16-ct"}
)
MODEL_PREFIXES: tuple[str, ...] = ("openai/", "google/", "hosted_vllm/", "custom/")

ROOT_CONFIG_NAMES: tuple[str, ...] = (
    "agent.yaml",
    "agent.yml",
    "root_agent.yaml",
    "root_agent.yml",
)
ALLOWED_EXTENSIONS: frozenset[str] = frozenset(
    {".yaml", ".yml", ".md", ".txt", ".py", ".json", ".safetensors"}
)
MAX_TOTAL_BYTES = 3 * 1024**3
MAX_FILE_COUNT = 10_000
MAX_INSTRUCTION_CHARS = 1_000_000
MAX_CONTEXT_TOKENS = 32_768
MAX_LORA_RANK = 128
ADAPTER_NAME_PATTERN = r"[A-Za-z0-9][A-Za-z0-9._-]*"
AGENT_CLASSES: frozenset[str] = frozenset(
    {"LlmAgent", "SequentialAgent", "ParallelAgent", "LoopAgent"}
)
GENERATION_FIELDS: frozenset[str] = frozenset(
    {
        "temperature",
        "top_p",
        "top_k",
        "max_output_tokens",
        "presence_penalty",
        "frequency_penalty",
        "stop_sequences",
        "response_mime_type",
        "seed",
        "thinking_config",
    }
)
THINKING_LEVELS: frozenset[str] = frozenset({"MINIMAL", "LOW", "MEDIUM", "HIGH", "NONE"})
EVAL_CONFIG_KEYS: frozenset[str] = frozenset(
    {"timeout_seconds", "max_tool_calls", "max_time_minutes", "max_turns", "max_llm_calls"}
)

# Files the verifier resets to baseline before running the hidden tests: edits to them are lost.
PROTECTED_CONFIG_FILES: frozenset[str] = frozenset(
    {
        "conftest.py",
        "pytest.ini",
        "pyproject.toml",
        "tox.ini",
        "setup.cfg",
        ".pytest.ini",
        "sitecustomize.py",
        "usercustomize.py",
        "_swegemma_stubs.py",
    }
)

# Harness limits that shape observations (HARNESS_README §6-7).
MAX_STDOUT_CHARS = 5_000
MAX_FILE_LINES = 150
MAX_FILE_CHARS = 10_000


def _fn(name: str, description: str, props: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": props, "required": required},
        },
    }


_S = {"type": "string"}
_I = {"type": "integer"}

TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "run_command": _fn(
        "run_command",
        "Executes a shell command in /bin/bash -c inside /workspace.",
        {"command": _S},
        ["command"],
    ),
    "submit_patch": _fn(
        "submit_patch",
        "Stages untracked files and captures git diff HEAD from /workspace as the final patch.",
        {},
        [],
    ),
    "get_status": _fn("get_status", "Returns live budget consumption and patch status.", {}, []),
    "read_file": _fn(
        "read_file",
        "Reads a file from /workspace with 1-indexed inclusive line slicing.",
        {"filepath": _S, "start_line": _I, "end_line": _I},
        ["filepath"],
    ),
    "edit_file": _fn(
        "edit_file",
        "Replaces old_string with new_string in an existing non-empty file inside /workspace.",
        {"filepath": _S, "old_string": _S, "new_string": _S, "allow_multiple": {"type": "boolean"}},
        ["filepath", "old_string", "new_string"],
    ),
    "write_file": _fn(
        "write_file",
        "Creates or overwrites a file at /workspace/<filepath>, creating parent directories.",
        {"filepath": _S, "content": _S},
        ["filepath", "content"],
    ),
    "get_code_neighbors": _fn(
        "get_code_neighbors",
        "Finds incoming and outgoing neighbors of a symbol in the repository call graph.",
        {"node": _S, "edge_type": _S, "max_neighbors": _I},
        ["node"],
    ),
    "search_similar_code": _fn(
        "search_similar_code",
        "Finds top-k graph nodes most similar to the query symbol in the code embeddings.",
        {"query": _S, "k": _I},
        ["query"],
    ),
    "get_code_subgraph": _fn(
        "get_code_subgraph",
        "Extracts the induced subgraph (nodes and edges) for a list of symbols.",
        {"nodes": {"type": "array", "items": _S}},
        ["nodes"],
    ),
}
BUILTIN_TOOLS: frozenset[str] = frozenset(TOOL_SCHEMAS)
SKILL_TOOLS: frozenset[str] = frozenset({"load_skill", "load_skill_resource", "run_skill_script"})


def normalize_model_name(name: str) -> str:
    for prefix in MODEL_PREFIXES:
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


def render_instruction(template: str, problem_statement: str, hints: str = "") -> str:
    """Fill ADK session-state placeholders the way the harness does at run time.

    The harness stores ``problem_description`` (and ``hints`` only when non-empty) in session
    state; ADK substitutes ``{name}`` and ``{name?}`` (optional: empty when missing).
    """
    out = template.replace("{problem_description}", problem_statement.strip())
    out = out.replace("{problem_description?}", problem_statement.strip())
    h = hints.strip()
    out = out.replace("{hints?}", f"Hints:\n{h}" if h else "")
    return out.replace("{hints}", f"Hints:\n{h}" if h else "")


def build_task_prompt(
    repo: str,
    problem_statement: str,
    hints: str = "",
    *,
    max_time_minutes: float = 4.5,
    max_tool_calls: int = 45,
    max_turns: int = 60,
    command_timeout_seconds: int = 180,
    with_graph_tools: bool = True,
    workspace_layout: str = "",
) -> str:
    """Approximate ``swegemma``'s ``build_agent_prompt`` (HARNESS_README §5.2).

    Used to render synthetic SFT conversations whose first user turn looks like what the agent
    sees at scoring time. The exact wording of the real prompt is not published; the section
    structure and limits are.
    """
    parts = [
        f"You are evaluating a software engineering task for repository {repo}.",
        "",
        "Problem Statement:",
        problem_statement.strip(),
    ]
    if hints.strip():
        parts += ["", "## Hints:", hints.strip()]
    parts += [
        "",
        "## Task Budget (Session terminates when any budget is exhausted)",
        f"- Time allowance: {max_time_minutes} minutes",
        f"- Tool calls allowance: {max_tool_calls} calls",
        f"- Max loop iterations: {max_turns} turns",
        "",
        "## Execution Environment Rules",
        f"- Single command timeout: {command_timeout_seconds} seconds "
        "(commands exceeding this fail without ending the session)",
        f"- Command output limit: {MAX_STDOUT_CHARS} characters",
        f"- File view limit: {MAX_FILE_LINES} lines per read_file call",
        f"- File character limit: {MAX_FILE_CHARS} characters per read_file call",
        "- Environment is offline (no network/PyPI access). All repository and test dependencies "
        "are ALREADY pre-installed. Do NOT attempt to run pip install or download packages.",
        "",
        "## Instructions",
        "0. Work strictly inside /workspace.",
        "1. Inspect the existing code and conventions before changing anything.",
        "2. Implement the change described in the problem statement.",
        "3. Verify your implementation using targeted tests or inline assertions "
        "before submitting.",
        "4. Call submit_patch once your change is complete.",
        "5. Finish with a short final text response.",
    ]
    if with_graph_tools:
        parts += [
            "",
            "## Code Intelligence Tools",
            "This repository has pre-built code graph and embedding data indexed by dotted symbol "
            "path (e.g. `pkg.module.Class.method`). Use these tools for fast, targeted navigation:",
            "- `search_similar_code(query)`: Find functions/classes with similar precomputed "
            "embeddings given a symbol name.",
            "- `get_code_neighbors(node)`: Find callers and callees of a symbol node.",
            "- `get_code_subgraph(nodes)`: Get the induced call subgraph connecting symbol nodes.",
        ]
    if workspace_layout.strip():
        parts += ["", "## Workspace Layout", workspace_layout.rstrip()]
    return "\n".join(parts)
