# Architecture

This document describes the architecture as implemented (Phases 0–10).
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

| Package | Responsibility | Key modules |
|---------|---------------|-------------|
| `gemma_swe.config` | Typed, frozen config; YAML `extends`; research-validity invariants | `config.py` |
| `gemma_swe.environment` | Workspaces (hardened git), sandboxes (Docker / local), execution results, test parsers, diffs, task loading | `repository.py`, `sandbox.py`, `execution.py`, `diffs.py`, `task.py` |
| `gemma_swe.tools` | Tool protocol, registry, 22 tools, ablation switchboard | `base.py`, `filesystem.py`, `search.py`, `symbols.py`, `git.py`, `tests.py`, `sandbox.py` |
| `gemma_swe.models` | `ModelProvider`: mock, Gemma (transformers + PEFT), OpenAI-compatible (vLLM) | `interface.py`, `mock.py`, `gemma.py`, `inference.py` |
| `gemma_swe.agent` | State, prompts, action protocol, retrieval, stages, orchestrator, events, runner, replay | `orchestrator.py`, `state.py`, `planner.py`, `explorer.py`, `coder.py`, `debugger.py`, `reviewer.py` |
| `gemma_swe.datasets` | Versioned schemas, trajectory store, curriculum builder, preference pairs, leakage guards, splits, manifests | `schema.py`, `preprocessing.py`, `preferences.py`, `leakage.py`, `versioning.py` |
| `gemma_swe.evaluation` | Hidden-test scoring, metrics with CIs, statistics, benchmarks, SWE-bench harness adapter, ablations, error analysis | `evaluator.py`, `metrics.py`, `stats.py`, `swebench.py`, `ablation.py`, `error_analysis.py` |
| `gemma_swe.training` | Integrity checks, reward, SFT, DPO, RL environment, GRPO (single/multi-turn) | `integrity.py`, `reward.py`, `sft.py`, `preference.py`, `rl_env.py`, `rl.py`, `common.py` |
| `gemma_swe.experiments` | Experiment ids, provenance, artefact layout/validation, registry, evaluation runner | `schema.py`, `artifacts.py`, `registry.py`, `runner.py` |
| `gemma_swe.reporting` | Tables (md/csv/LaTeX), paired comparisons, figures, paper population | `tables.py`, `comparison.py`, `plots.py`, `paper.py` |
| `gemma_swe.cli` | `gemma-swe` entry point | `cli.py` |

Dependency rules that protect the research design:

* The **agent never imports training or evaluation**: it cannot see rewards, hidden tests or
  scoring code.
* The **evaluator never shares state with the run it scores**: fresh checkout, fresh sandbox,
  test files restored before hidden tests are applied.
* `training.reward` *uses* `evaluation.evaluator` for scoring (one definition of "resolved"),
  and `experiments.runner` uses the pure `training.integrity` checks; neither imports model
  weights or trainers.
* Heavy ML libraries are imported only inside training/inference functions; the core package
  installs and tests without torch.

## 4. Key interfaces

```python
class ModelProvider(ABC):                     # models/interface.py
    info: ProviderInfo
    def generate(self, messages, *, max_new_tokens, temperature, top_p, seed) -> Generation: ...
    def begin_task(self, task_id, *, mode="", sample=0) -> None: ...

class Tool(ABC, Generic[In, Out]):            # tools/base.py
    name: str; description: str; category: ToolCategory
    input_model: type[ToolInput]; output_model: type[ToolOutput]; deterministic: bool
    def execute(self, args: In, ctx: ToolContext) -> Out: ...

class Sandbox(ABC):                           # environment/sandbox.py
    def run(self, command, *, timeout_s=None, cwd=None) -> ExecResult: ...
    def close(self) -> None: ...

class SWEEnv:                                 # training/rl_env.py
    def reset(self, task, sample_index=0) -> str: ...
    def step(self, action_text) -> StepResult  # (observation, reward, done, info)
```

`AgentState` is a typed pydantic model mutated only by the orchestrator; every transition is
mirrored as an event and every action as a trajectory `Step`. The structure is compatible with
LangGraph-style graphs without depending on LangGraph.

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
| Text action protocol (`<action>{json}</action>`) | Model-agnostic; identical for mock, Gemma, served models, SFT targets and RL episodes. |
| Official SWE-bench harness for scoring | Comparability with published results; no re-implementation drift. |
| Integrity checks before reward and before "resolved" | A tampering patch can neither earn reward nor count as a solution. |
| Conditional reward shaping | Minimality/efficiency only for resolved patches, so an empty patch is not rewarded. |
