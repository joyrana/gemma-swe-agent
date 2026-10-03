# Architecture

This document describes the target architecture and marks what exists today. Components
marked *planned* have an interface design here but no code yet.

## 1. Pipeline

```mermaid
flowchart TD
    I[GitHub issue / task] --> U[Task understanding]
    U --> X[Repository explorer<br/>search · files · symbols · git history]
    X --> P[Planner]
    P --> C[Coder<br/>patch generation]
    C --> S[Execution sandbox<br/>build · tests · lint · static analysis]
    S -->|fail| D[Debugger / repair]
    D --> C
    S -->|pass| V[Patch validation<br/>integrity checks]
    V --> H[Human review layer<br/>architecture · security · logic · maintainability]
    D -->|budget exhausted| T[Terminate with reason]
```

The same graph runs **interactively** (a human confirms each stage transition) or
**autonomously** (`agent.interactive: false`). Termination is guaranteed by the budgets in
`AgentSection` (spec §17): `SUCCESS`, `MAX_STEPS`, `MAX_REPAIRS`, `TIMEOUT`,
`BUDGET_EXCEEDED`, `UNRECOVERABLE_ERROR`.

## 2. Research loop

```mermaid
flowchart LR
    A[Agent runs] --> T[Trajectories<br/>JSONL, replayable]
    T --> R[Reward engine<br/>+ integrity checks]
    R --> DS[Versioned datasets<br/>train / validation / test]
    DS --> SFT[SFT · LoRA/QLoRA]
    SFT --> PO[Preference optimization]
    SFT --> RL[Execution-guided RL]
    PO --> RL
    SFT & PO & RL --> E[Independent evaluation<br/>held-out tasks]
    E --> AB[Ablation tables]
    AB --> P[Paper]
```

Evaluation never reads from the training split, and training never reads from evaluation
splits; this is enforced by configuration validation today and by repository-level
denylists from Phase 3.

## 3. Package layout and responsibilities

| Package | Responsibility | Depends on | Status |
|---------|---------------|-----------|--------|
| `gemma_swe.config` | Typed, frozen config; YAML `extends`; research invariants | — | **Phase 0 ✓** |
| `gemma_swe.experiments` | Experiment ids, metadata, provenance capture, artifact layout & validation | config | **Phase 0 ✓** (registry: Phase 2) |
| `gemma_swe.evaluation.ablation` | Ablation matrix as config overrides | config | **Phase 0 ✓** |
| `gemma_swe.cli` | `gemma-swe` entry point | all | **Phase 0 ✓** (partial) |
| `gemma_swe.models` | `ModelProvider` protocol; `MockProvider`, `GemmaProvider` | config | Phase 1 |
| `gemma_swe.environment` | Task, repository checkout, sandbox lifecycle, command execution | config | Phase 1 |
| `gemma_swe.tools` | Tool protocol + repository/git/edit/execution/sandbox tools | environment | Phase 1 |
| `gemma_swe.agent` | `AgentState`, stage implementations, orchestrator, termination | models, tools | Phase 1 (baseline), Phase 5 (structured) |
| `gemma_swe.datasets` | Versioned schemas: Task, Trajectory, PreferencePair, RewardRecord | — | Phase 3 |
| `gemma_swe.training` | Preprocessing, SFT, preference, reward, RL, checkpoints | datasets, models | Phases 4, 6, 7 |
| `gemma_swe.evaluation` | Metrics, evaluator, SWE-bench adapter, efficiency | agent, datasets | Phase 2 |
| `gemma_swe.reporting` | Tables, plots, paper population from artifacts | experiments | Phase 8–10 |

Dependency rule: arrows only point "down" this table's *Depends on* column. `agent` never
imports `training`; `training` never imports `evaluation`. This keeps the evaluator
independent of the thing being evaluated.

## 4. Key interfaces (design, implemented in Phase 1)

```python
class ModelProvider(Protocol):
    def generate(self, messages: list[Message], *, tools: list[ToolSpec] | None,
                 max_new_tokens: int, temperature: float, seed: int) -> Generation: ...
    @property
    def info(self) -> ModelInfo: ...

class Tool(Protocol[In, Out]):
    name: str
    description: str
    input_model: type[In]        # pydantic; malformed calls fail validation, not execution
    output_model: type[Out]      # structured results, never bare strings
    def execute(self, args: In, ctx: ToolContext) -> Out: ...

class Sandbox(Protocol):
    def run(self, cmd: Sequence[str], *, timeout_s: float) -> ExecResult: ...  # exit code, stdout, stderr, duration, timed_out
    def reset(self) -> None: ...      # back to base_commit
    def destroy(self) -> None: ...
```

`AgentState` is an immutable pydantic model; each stage is a pure-ish function
`(state, deps) -> state'` and the orchestrator appends an event to the trajectory for every
transition and tool call. This is compatible with LangGraph-style graphs without depending
on LangGraph.

## 5. Observability

Every run emits two streams: `logs/run.log` (human-readable) and `logs/events.jsonl`
(machine-readable) with event types `TASK_STARTED`, `REPOSITORY_ANALYSIS`, `TOOL_CALL`,
`TOOL_RESULT`, `PLAN_CREATED`, `PATCH_GENERATED`, `TEST_STARTED`, `TEST_RESULT`,
`REPAIR_STARTED`, `FINAL_PATCH`, `TASK_COMPLETED`. A redaction filter removes values whose
keys or patterns look like credentials before anything is written.

## 6. Design decisions

| Decision | Rationale |
|----------|-----------|
| Frozen pydantic config with `extra="forbid"` | Typos in YAML must fail loudly; configs are hashable into experiment ids. |
| Deterministic experiment id = name + config hash + seed | Re-running the same config lands in the same directory; differing configs can't collide. |
| Ablations as override dicts | Each ablation differs from its comparator only in declared keys — auditable in review. |
| `MetricValue` is either *observed* (with n and source) or *pending* | Makes fabricated or unsourced numbers unrepresentable. |
| No ML dependencies in core install | CI and CPU smoke tests stay fast; GPU stack is the `[train]` extra. |
| click CLI | Minimal dependency; typed wrappers added nothing needed here. |
