# Agent

> Status: **design only** — implemented in Phase 1 (baseline) and Phase 5 (structured).

## State

`AgentState` (immutable pydantic model) carries: `task`, `repository`, `issue`,
`current_plan`, `repository_context`, `selected_files`, `tool_history`, `observations`,
`patches`, `test_results`, `build_results`, `lint_results`, `errors`, `repair_iterations`,
`final_patch`, `reward`, `termination_reason`, plus budget counters (`tool_calls`, `tokens`,
`elapsed_s`, `failed_commands`). Every transition appends an event; the full state history
serializes to one trajectory line.

## Modes (ablation axis, see `docs/research_spec.md` §4)

| Mode | Behaviour |
|------|-----------|
| `prompt_only` | single call: issue + BM25-retrieved files → diff |
| `unconstrained` | single ReAct loop over enabled tools |
| `structured` | explore → plan → code → execute → debug/repair → review, each stage switchable |

## Tools (Phase 1)

Repository: `list_files`, `read_file`, `search_code`, `find_symbol`,
`get_repository_structure` · Git: `git_status`, `git_diff`, `git_log`, `git_show`,
`git_blame` · Edit: `apply_patch`, `write_file` · Execution: `run_tests`, `run_test`,
`run_build`, `run_linter`, `run_static_analysis` · Sandbox: `create_sandbox`,
`reset_sandbox`, `destroy_sandbox`.

Each tool declares `name`, `description`, a pydantic input model and a pydantic output
model. Malformed calls are rejected at validation and counted as invalid actions.

## Termination

`SUCCESS`, `MAX_STEPS`, `MAX_REPAIRS`, `TIMEOUT`, `BUDGET_EXCEEDED`,
`UNRECOVERABLE_ERROR` — checked before every step against `agent.*` budgets.

## Human boundary

The reviewer stage *flags* (never silently makes) changes to public APIs, dependencies,
security-sensitive code, CI and configuration. Flags are part of the final output for the
human reviewer.
