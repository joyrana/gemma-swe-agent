# Agent

> Status: **implemented (Phase 1)** — all three modes, budgets, repair loop, review flags,
> structured logs, trajectories and replay. Phase 5 refinements are noted inline.

## Action protocol

Model-agnostic text protocol: free-form reasoning followed by exactly one
`<action>{"tool": "...", "args": {...}}</action>`. A fenced ```json block with a `tool` key
is accepted as a fallback. Unparseable output is an **invalid action**: recorded as a step,
counted, fed back to the model as an error, and bounded by `agent.max_invalid_actions`.

## Modes (ablation axis — research spec §4)

| Mode | Flow | Used by |
|------|------|---------|
| `prompt_only` | BM25 top-k files → one generation → `<patch>` unified diff → `git apply` | E0, E2 |
| `unconstrained` | one ReAct loop over enabled tools until `finish`; with execution feedback the system runs the test suite on `finish` and, if the repair loop is on, sends regression-aware feedback (≤ `max_repairs`) | E1, E3–E7 |
| `structured` | UNDERSTAND (baseline tests, BM25 seed) → EXPLORE (read-only tools) → PLAN (typed `Plan`) → CODE (read+edit tools) → EXECUTE (system test run) ⇄ DEBUG (all tools) → REVIEW (deterministic flags) | E8 |

Each stage only exposes its own tools; calling another stage's tool returns
`error_type: not_permitted` (counted as an invalid action).

## State (`agent/state.py`)

`AgentState` holds: `task` (public view), `issue`, `current_plan`, `repository_context`,
`selected_files`, `tool_history`, `observations`, `patches` (diff snapshot after each edit),
`test_results`, `baseline_tests`, `build_results`, `lint_results`, `errors`,
`repair_iterations`, `final_patch`, `review_flags`, `reward`, `termination_reason`, the
conversation, and usage counters. It serializes to a `Trajectory` (`datasets/schema.py`).

## Tools (`tools/`)

| Category | Tools |
|----------|-------|
| repository | `list_files`, `read_file` (numbered lines, ranges), `search_code` (string/regex), `find_symbol` (Python AST, regex fallback), `get_repository_structure` |
| git (read-only) | `git_status`, `git_diff`, `git_log`, `git_show`, `git_blame` |
| edit | `edit_file` (unique `old_str` → `new_str`, preferred), `apply_patch`, `write_file` |
| execution | `run_tests`, `run_test`, `run_build`, `run_linter`, `run_static_analysis` |
| environment | `create_sandbox`, `reset_sandbox`, `destroy_sandbox` |

Every tool has pydantic input and output models. `ToolRegistry.invoke` never raises for model
mistakes; it returns a `ToolInvocation` with `error_type` ∈ {`unknown_tool`, `invalid_input`,
`path_violation`, `not_permitted`, `tool_error`, `sandbox_error`}.

`registry_for(components, mode)` is the H3 switchboard: `repository_search=false` removes
search/symbol/structure/git-history tools (keeps `read_file`, `git_diff`);
`execution_feedback=false` removes execution and environment tools.

## Termination

Checked before every model call: `TIMEOUT` (wall clock), `MAX_STEPS`, `BUDGET_EXCEEDED`
(tool calls, tokens, failed commands), `UNRECOVERABLE_ERROR` (invalid actions, model or
sandbox failure), `MAX_REPAIRS`, `GAVE_UP`, and `SUCCESS`. **`SUCCESS` means the agent
submitted a non-empty patch — not that the issue is resolved.** Resolution is decided only by
the evaluator with hidden tests.

## Context management

Observations are truncated to `max_observation_chars` in the prompt (full, size-capped
results stay in the trajectory). Only the last `keep_recent_observations` observations are
shown in full; older ones are elided, and if the prompt still exceeds the context budget the
oldest exchanges are dropped.

## Leakage guard

The agent, its tools and its trajectory only ever see `Task.public()`: no hidden test patch,
no gold patch, no FAIL_TO_PASS / PASS_TO_PASS ids. `ToolContext` and `Trajectory` both reject
a non-public task; a test asserts no hidden string reaches any prompt.

## Human boundary

`Plan.requires_human_decision` is where the agent must surface architecture, API, security or
dependency decisions. The reviewer flags (never makes) changes to public APIs, dependencies,
security-sensitive code, tests and CI/config, deleted files and large changes.

## Replay

`agent/replay.py` re-executes a trajectory's tool calls on a fresh workspace at the same base
commit, compares deterministic observations and requires a byte-identical final diff.
