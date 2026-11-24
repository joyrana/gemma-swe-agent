"""`gemma-swe` command-line interface.

Phase 0 implements configuration and experiment-bookkeeping commands. Commands for later
phases exist so the interface is stable, but they exit with code 2 and a clear message
rather than pretending to do work.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import NoReturn

import click
import yaml

from gemma_swe import __version__
from gemma_swe.config import Config, ConfigError, load_config
from gemma_swe.evaluation.ablation import load_ablations, resolve_ablation
from gemma_swe.experiments.artifacts import (
    IncompleteExperimentError,
    initialize_experiment,
    validate_experiment_dir,
)
from gemma_swe.experiments.schema import experiment_id_for

EXIT_ERROR = 1
EXIT_NOT_IMPLEMENTED = 2

_existing_file = click.Path(exists=True, dir_okay=False, path_type=Path)
_set_option = click.option(
    "--set",
    "overrides",
    multiple=True,
    metavar="KEY=VALUE",
    help="Override a config key, e.g. --set agent.max_steps=10 (repeatable).",
)


def _fail(msg: str, code: int = EXIT_ERROR) -> NoReturn:
    click.secho(msg, fg="red", err=True)
    raise SystemExit(code)


def _not_yet(command: str, phase: int) -> NoReturn:
    _fail(
        f"`gemma-swe {command}` belongs to Phase {phase} and is not implemented yet "
        "(see docs/roadmap.md). Nothing was run.",
        EXIT_NOT_IMPLEMENTED,
    )


def _load(path: Path, overrides: tuple[str, ...]) -> Config:
    try:
        return load_config(path, list(overrides))
    except ConfigError as e:
        _fail(str(e))


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, prog_name="gemma-swe")
def app() -> None:
    """Gemma SWE Agent research CLI."""


# ----------------------------------------------------------------------------- config


@app.group()
def config() -> None:
    """Inspect and validate configuration."""


@config.command("validate")
@click.argument("path", type=_existing_file)
@_set_option
def config_validate(path: Path, overrides: tuple[str, ...]) -> None:
    """Resolve `extends`, apply overrides, validate, and print the experiment id."""
    cfg = _load(path, overrides)
    click.echo(f"OK  {path}  ->  {experiment_id_for(cfg)}  [tier={cfg.experiment.tier}]")


@config.command("show")
@click.argument("path", type=_existing_file)
@_set_option
def config_show(path: Path, overrides: tuple[str, ...]) -> None:
    """Print the fully resolved configuration as YAML."""
    click.echo(yaml.safe_dump(_load(path, overrides).to_dict(), sort_keys=False), nl=False)


@config.command("ablations")
@click.option("--base", type=_existing_file, default="configs/evaluation.yaml", show_default=True)
@click.option("--matrix", type=_existing_file, default="configs/ablations.yaml", show_default=True)
def config_ablations(base: Path, matrix: Path) -> None:
    """Resolve every ablation against BASE and print the comparison plan."""
    try:
        m = load_ablations(matrix)
        rows = [(spec, resolve_ablation(base, spec)) for spec in m.experiments]
    except ConfigError as e:
        _fail(str(e))
    click.echo(f"{'id':<26}{'vs':<8}{'tests':<10}{'needs':<12}experiment_id")
    for spec, cfg in rows:
        hyp = ",".join(h.value for h in spec.hypotheses) or "-"
        click.echo(
            f"{spec.id:<26}{spec.compare_against or '-':<8}{hyp:<10}"
            f"{spec.requires_training.value:<12}{experiment_id_for(cfg)}"
        )


# ----------------------------------------------------------------------------- experiment


@app.group()
def experiment() -> None:
    """Create and validate experiment directories."""


@experiment.command("init")
@click.argument("path", type=_existing_file)
@_set_option
@click.option("--output-dir", type=click.Path(path_type=Path), default=None)
def experiment_init(path: Path, overrides: tuple[str, ...], output_dir: Path | None) -> None:
    """Create an experiment directory with resolved config and provenance metadata."""
    cfg = _load(path, overrides)
    try:
        layout = initialize_experiment(cfg, output_dir)
    except ValueError as e:  # pydantic ValidationError subclasses ValueError
        _fail(f"cannot record metadata: {e}")
    click.echo(str(layout.root))


@experiment.command("list")
@click.option("--dir", "exp_dir", type=click.Path(path_type=Path), default=Path("experiments"))
def experiment_list(exp_dir: Path) -> None:
    """Show the experiment registry (latest status per experiment, failures included)."""
    from gemma_swe.experiments.registry import ExperimentRegistry

    entries = ExperimentRegistry(exp_dir / "registry.jsonl").latest()
    if not entries:
        click.echo("no experiments recorded")
        return
    for e in sorted(entries.values(), key=lambda e: e.timestamp):
        rate = e.headline.get("issue_resolution_rate")
        status = "interrupted?" if e.status == "started" else e.status
        click.echo(
            f"{e.timestamp:%Y-%m-%d %H:%M}  {status:<12} {e.tier:<12} {e.experiment_id:<40} "
            f"resolved={'—' if rate is None else f'{rate:.1%}'}"
        )


@experiment.command("validate")
@click.argument("path", type=click.Path(path_type=Path))
def experiment_validate(path: Path) -> None:
    """Check an experiment directory has complete, well-formed artifacts."""
    try:
        meta = validate_experiment_dir(path)
    except IncompleteExperimentError as e:
        _fail(str(e))
    click.echo(f"OK  {meta.experiment_id}  commit={meta.git.commit[:12]}  tier={meta.tier}")


# ----------------------------------------------------------------------------- later phases


@app.command()
@click.option(
    "--task", "task_path", type=_existing_file, required=True, help="task .json or tasks .jsonl"
)
@click.option("--task-id", default=None, help="pick one task from a .jsonl file")
@click.option(
    "--config", "config_path", type=_existing_file, default="configs/smoke.yaml", show_default=True
)
@_set_option
@click.option(
    "--source-base",
    type=click.Path(path_type=Path),
    default=None,
    help="directory repo_source paths are relative to (default: the task file's dir)",
)
@click.option("--output-dir", type=click.Path(path_type=Path), default=None)
def run(
    task_path: Path,
    task_id: str | None,
    config_path: Path,
    overrides: tuple[str, ...],
    source_base: Path | None,
    output_dir: Path | None,
) -> None:
    """Run the agent on a single task and record the trajectory."""
    from gemma_swe.agent.runner import run_task
    from gemma_swe.datasets.trajectories import TrajectoryStore
    from gemma_swe.environment.task import TaskLoadError, load_tasks
    from gemma_swe.models.inference import build_provider
    from gemma_swe.models.interface import ModelError

    cfg = _load(config_path, overrides)
    try:
        tasks = load_tasks(task_path)
    except TaskLoadError as e:
        _fail(str(e))
    if task_id:
        tasks = [t for t in tasks if t.task_id == task_id]
        if not tasks:
            _fail(f"task {task_id!r} not found in {task_path}")
    elif len(tasks) != 1:
        _fail(
            f"{task_path} has {len(tasks)} tasks; pick one with --task-id "
            "(use `gemma-swe evaluate` for many)"
        )
    task = tasks[0]
    try:
        provider = build_provider(cfg.model)
    except ModelError as e:
        _fail(str(e))
    layout = initialize_experiment(cfg, output_dir)
    run_ = run_task(
        task,
        cfg,
        provider,
        log_dir=layout.subdir("logs") / task.task_id,
        source_base=source_base or task_path.parent,
    )
    traj = run_.result.trajectory
    TrajectoryStore(layout.trajectories).append(traj)
    (layout.subdir("patches") / f"{task.task_id}.diff").write_text(traj.final_patch)
    u = traj.usage
    click.echo(
        f"{task.task_id}: {traj.termination_reason.value}  steps={u.steps} "
        f"tool_calls={u.tool_calls} repairs={u.repair_iterations} "
        f"invalid={u.invalid_actions} patch_bytes={len(traj.final_patch)}"
    )
    if traj.review_flags:
        click.echo(
            "review flags: " + "; ".join(f"{f.category}:{f.path}" for f in traj.review_flags)
        )
    click.echo(f"artifacts: {layout.root}")
    click.echo(
        "note: resolution is decided by `gemma-swe evaluate` (hidden tests), not by this run."
    )


@app.command()
@click.option("--config", "config_path", type=_existing_file, required=True)
@click.option(
    "--dataset",
    type=click.Choice(["unit", "internal", "swebench"]),
    default=None,
    help="override evaluation.benchmark",
)
@click.option("--split", default="train", show_default=True)
@_set_option
@click.option("--output-dir", type=click.Path(path_type=Path), default=None)
def collect(
    config_path: Path,
    dataset: str | None,
    split: str,
    overrides: tuple[str, ...],
    output_dir: Path | None,
) -> None:
    """Collect scored agent trajectories on TRAINING tasks (input to `dataset build`)."""
    import sys

    from gemma_swe.evaluation.benchmark import BenchmarkError
    from gemma_swe.experiments.runner import EvaluationRunner

    if split != "train":
        _fail(
            "trajectories are collected on the train split only; collecting on evaluation "
            "splits would leak evaluation tasks into training data (research spec §5)"
        )
    extra = (f"evaluation.benchmark={dataset}",) if dataset else ()
    cfg = _load(config_path, (*extra, *overrides))
    try:
        out = EvaluationRunner(
            cfg, output_dir=output_dir, command=sys.argv, split="train", progress=click.echo
        ).run()
    except (BenchmarkError, ValueError) as e:
        _fail(str(e))
    resolved = sum(1 for r in out.results if r.resolved)
    click.echo(
        f"collected {len(out.results)} trajectories ({resolved} resolved) → "
        f"{out.layout.trajectories}"
    )


@app.group()
def dataset() -> None:
    """Build and verify versioned training datasets."""


@dataset.command("build")
@click.option("--trajectories", "traj_paths", type=_existing_file, multiple=True, required=True)
@click.option(
    "--eval-tasks",
    "eval_paths",
    type=_existing_file,
    multiple=True,
    help="tasks used for evaluation; their repos/patches/issues are excluded",
)
@click.option("--output", type=click.Path(path_type=Path), required=True)
@click.option("--name", default="trajectories", show_default=True)
@click.option("--version", "version_", default="0.1.0", show_default=True)
@click.option("--stages", default="ABCDE", show_default=True)
@click.option(
    "--allow-no-eval-tasks", is_flag=True, help="build without leakage filtering (smoke tests only)"
)
def dataset_build(
    traj_paths: tuple[Path, ...],
    eval_paths: tuple[Path, ...],
    output: Path,
    name: str,
    version_: str,
    stages: str,
    allow_no_eval_tasks: bool,
) -> None:
    """Turn collected trajectories into curriculum SFT examples with a hashed manifest."""
    from gemma_swe.datasets.preprocessing import BuildOptions, build_dataset
    from gemma_swe.datasets.schema import CurriculumStage
    from gemma_swe.environment.task import load_tasks

    if not eval_paths and not allow_no_eval_tasks:
        _fail(
            "pass --eval-tasks for every evaluation set so leakage can be filtered "
            "(or --allow-no-eval-tasks for smoke tests)"
        )
    eval_tasks = [t for p in eval_paths for t in load_tasks(p)]
    report = build_dataset(
        list(traj_paths),
        eval_tasks,
        output,
        name=name,
        version=version_,
        opts=BuildOptions(stages=tuple(CurriculumStage(s) for s in stages)),
    )
    for k, v in sorted(report.manifest.counts.items()):
        click.echo(f"{k:<36}{v}")
    click.echo(f"manifest: {output / 'manifest.json'}")


@dataset.command("verify")
@click.argument("path", type=click.Path(exists=True, path_type=Path))
def dataset_verify(path: Path) -> None:
    """Re-hash every file and compare with the manifest."""
    from gemma_swe.datasets.versioning import ManifestError, verify_manifest

    try:
        m = verify_manifest(path)
    except ManifestError as e:
        _fail(str(e))
    click.echo(f"OK  {m.name}@{m.version}  files={len(m.files)}")


@app.command()
@click.option("--config", "config_path", type=_existing_file, required=True)
@_set_option
@click.option("--output-dir", type=click.Path(path_type=Path), default=None)
@click.option("--quiet", is_flag=True)
def evaluate(
    config_path: Path, overrides: tuple[str, ...], output_dir: Path | None, quiet: bool
) -> None:
    """Run the agent on a benchmark and score every patch with hidden tests."""
    import sys

    from gemma_swe.evaluation.benchmark import BenchmarkError
    from gemma_swe.experiments.runner import EvaluationRunner

    cfg = _load(config_path, overrides)
    try:
        runner = EvaluationRunner(
            cfg, output_dir=output_dir, command=sys.argv, progress=None if quiet else click.echo
        )
        out = runner.run()
    except (BenchmarkError, ValueError) as e:
        _fail(str(e))
    click.echo(f"\nresults: {out.layout.root}")
    click.echo((out.layout.subdir("reports") / "summary.md").read_text().split("## Efficiency")[0])
    if out.pending_command:
        click.secho(
            "correctness metrics are PENDING: run the official harness (see "
            "reports/score_command.sh), then `gemma-swe swebench score`.",
            fg="yellow",
        )


@app.group()
def benchmark() -> None:
    """Benchmark hygiene."""


@benchmark.command("validate")
@click.option("--config", "config_path", type=_existing_file, required=True)
@_set_option
def benchmark_validate(config_path: Path, overrides: tuple[str, ...]) -> None:
    """Check every task: gold patch resolves it, F2P fails without it, no flaky tests."""
    from gemma_swe.evaluation.benchmark import load_benchmark
    from gemma_swe.evaluation.evaluator import validate_task

    cfg = _load(config_path, overrides)
    bench = load_benchmark(cfg)
    bad = 0
    for task in bench.tasks(cfg):
        v = validate_task(
            task,
            cfg,
            workspaces_dir=Path(cfg.sandbox.workspace_root) / "validate",
            source_base=bench.source_base,
            reruns=cfg.evaluation.flaky_reruns,
        )
        click.echo(
            f"{'OK ' if v.valid else 'BAD'} {task.task_id}"
            + ("" if v.valid else "  " + "; ".join(v.problems))
        )
        bad += not v.valid
    if bad:
        _fail(f"{bad} invalid task(s)")


@app.group()
def stats() -> None:
    """Statistical planning."""


@stats.command("power")
@click.option("--n", "n_tasks", type=int, required=True, help="number of paired tasks")
@click.option(
    "--discordance",
    type=float,
    default=0.2,
    show_default=True,
    help="expected fraction of tasks whose outcome differs between systems",
)
@click.option("--alpha", type=float, default=0.05, show_default=True)
@click.option("--power", "power_", type=float, default=0.8, show_default=True)
def stats_power(n_tasks: int, discordance: float, alpha: float, power_: float) -> None:
    """Minimum detectable difference in resolution rate (McNemar) for N tasks."""
    from gemma_swe.evaluation.stats import mcnemar_mde

    mde = mcnemar_mde(n_tasks, discordance, alpha, power_)
    if mde == float("inf"):
        click.echo(f"n={n_tasks}: no effect ≤ {discordance:.0%} is detectable at this power")
    else:
        click.echo(
            f"n={n_tasks}: minimum detectable difference = {100 * mde:.1f} percentage "
            f"points (α={alpha}, power={power_}, discordance={discordance})"
        )


@app.group()
def swebench() -> None:
    """SWE-bench scoring with the official harness."""


@swebench.command("score")
@click.option(
    "--experiment", "exp_path", type=click.Path(exists=True, path_type=Path), required=True
)
def swebench_score(exp_path: Path) -> None:
    """Merge official harness reports into an experiment and recompute metrics."""
    from gemma_swe.config import load_config
    from gemma_swe.experiments.artifacts import ExperimentLayout
    from gemma_swe.experiments.runner import finalize_metrics, merge_harness_results

    layout = ExperimentLayout(exp_path)
    cfg = load_config(layout.config)
    n = merge_harness_results(layout, f"gemma-swe/{layout.root.name}", layout.root.name)
    if not n:
        _fail(
            "no harness reports found under the experiment's logs/ — run the harness first "
            "(reports/score_command.sh)"
        )
    finalize_metrics(layout, cfg)
    click.echo(f"merged {n} harness verdicts; metrics updated in {layout.metrics}")


@app.command()
@click.option("--base", type=_existing_file, default="configs/evaluation.yaml", show_default=True)
@click.option("--matrix", type=_existing_file, default="configs/ablations.yaml", show_default=True)
@click.option("--only", default=None, help="comma-separated ablation ids, e.g. E0,E1,E8")
@_set_option
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path),
    default=Path("experiments/ablations"),
    show_default=True,
)
def ablate(
    base: Path, matrix: Path, only: str | None, overrides: tuple[str, ...], output_dir: Path
) -> None:
    """Run the ablation matrix and write paired comparison tables."""
    from gemma_swe.evaluation.ablation import run_ablations
    from gemma_swe.reporting.comparison import compare_all, write_reports

    ids = [x.strip() for x in only.split(",")] if only else None
    try:
        runs, blocked, m = run_ablations(
            base,
            matrix,
            output_dir=output_dir,
            only=ids,
            overrides=list(overrides),
            progress=click.echo,
        )
    except ConfigError as e:
        _fail(str(e))
    cfg = _load(base, overrides)
    comps = compare_all(m, runs, resamples=cfg.evaluation.bootstrap_resamples)
    note = _tier_note(cfg)
    report = write_reports(output_dir / "reports", m, runs, blocked, comps, tier_note=note)
    click.echo(f"\nreport: {report}")
    click.echo(report.read_text())


def _tier_note(cfg: Config) -> str:
    if cfg.experiment.tier.value in ("smoke", "development"):
        return (
            f"> **Tier: {cfg.experiment.tier.value}.** These runs validate the pipeline / guide "
            "development. They are not research results and must not be reported as such."
            + (
                " The mock provider ignores adapters, so E2–E8 differ only in agent structure."
                if cfg.model.provider == "mock"
                else ""
            )
        )
    return (
        f"> Tier: {cfg.experiment.tier.value}. Model `{cfg.model.name}` @ `{cfg.model.revision}`."
    )


@app.command()
@click.option("--experiment", "exp_path", type=click.Path(path_type=Path), required=True)
@click.option(
    "--tasks",
    "task_path",
    type=_existing_file,
    default=None,
    help="task file with hidden data (default: from the experiment's config)",
)
@click.pass_context
def analyze(ctx: click.Context, exp_path: Path, task_path: Path | None) -> None:
    """Validate an experiment's artefacts and categorise every failure."""
    from gemma_swe.config import load_config
    from gemma_swe.environment.task import load_tasks
    from gemma_swe.evaluation.benchmark import BenchmarkError, load_benchmark
    from gemma_swe.evaluation.error_analysis import analyze_experiment, write_error_report

    ctx.invoke(experiment_validate, path=exp_path)
    if not (exp_path / "results.jsonl").exists():
        click.echo("no results.jsonl yet: nothing to analyse")
        return
    try:
        if task_path:
            tasks = load_tasks(task_path)
        else:
            tasks = load_benchmark(load_config(exp_path / "config.yaml")).all_tasks()
    except BenchmarkError as e:
        _fail(f"cannot load the experiment's tasks ({e}); pass --tasks")
    report = analyze_experiment(exp_path, {t.task_id: t for t in tasks})
    path = write_error_report(report, exp_path / "reports")
    click.echo(path.read_text())


@app.group()
def report() -> None:
    """Generate research tables, figures and paper sections from artefacts."""


@report.command("paper")
@click.option(
    "--ablations",
    "abl_dir",
    type=click.Path(exists=True, path_type=Path),
    default=Path("experiments/ablations/reports"),
    show_default=True,
    help="reports dir written by `gemma-swe ablate`",
)
@click.option("--matrix", type=_existing_file, default="configs/ablations.yaml", show_default=True)
@click.option(
    "--paper", "paper_path", type=_existing_file, default="paper/paper.md", show_default=True
)
@click.option(
    "--figures", type=click.Path(path_type=Path), default=Path("paper/figures"), show_default=True
)
@click.option("--tasks", "task_paths", type=_existing_file, multiple=True)
@click.option(
    "--preview",
    is_flag=True,
    help="write paper.preview.md including non-reportable runs (layout check only)",
)
def report_paper(
    abl_dir: Path,
    matrix: Path,
    paper_path: Path,
    figures: Path,
    task_paths: tuple[Path, ...],
    preview: bool,
) -> None:
    """Fill the paper's generated regions; only research-tier runs are admitted."""
    from gemma_swe.reporting.paper import populate

    figs = (figures.parent / "figures-preview") if preview else figures
    upd = populate(
        paper_path,
        abl_dir,
        matrix,
        preview=preview,
        figures_dir=figs,
        task_files=list(task_paths) or None,
    )
    click.echo(f"regions updated: {', '.join(upd.regions) or 'none'}")
    for k, v in upd.included.items():
        click.echo(f"  included {k}: {v}")
    for k, v in upd.excluded.items():
        click.echo(f"  excluded {k}: {v}")
    if upd.figures:
        click.echo("figures: " + ", ".join(upd.figures))
    if not upd.included:
        click.secho("no reportable runs: the paper keeps [RESULT_PENDING]", fg="yellow")


@app.group()
def train() -> None:
    """Post-training stages."""


def _train(
    kind: str, config_path: Path, overrides: tuple[str, ...], output_dir: Path | None
) -> None:
    import sys

    from gemma_swe.datasets.versioning import ManifestError
    from gemma_swe.training.common import TrainingUnavailable

    cfg = _load(config_path, overrides)
    try:
        if kind == "sft":
            from gemma_swe.training.sft import run_sft as fn
        elif kind == "preference":
            from gemma_swe.training.preference import run_preference as fn
        else:
            from gemma_swe.training.rl import run_rl as fn
        out = fn(cfg, output_dir=output_dir, command=sys.argv)
    except TrainingUnavailable as e:
        _fail(f"{e}\nNothing was trained.", EXIT_NOT_IMPLEMENTED)
    except (ManifestError, ValueError) as e:
        _fail(str(e))
    click.echo(f"adapter: {out.adapter}\nexperiment: {out.layout.root}")
    for k, v in out.metrics.metrics.items():
        click.echo(f"  {k}: {v.render()}")


_train_opts = [
    click.option("--config", "config_path", type=_existing_file, required=True),
    _set_option,
    click.option("--output-dir", type=click.Path(path_type=Path), default=None),
]


def _with_train_opts(f: Callable[..., None]) -> Callable[..., None]:
    for opt in reversed(_train_opts):
        f = opt(f)
    return f


@train.command("sft")
@_with_train_opts
def train_sft(config_path: Path, overrides: tuple[str, ...], output_dir: Path | None) -> None:
    """Supervised fine-tuning with LoRA/QLoRA on a versioned dataset."""
    _train("sft", config_path, overrides, output_dir)


@train.command("preference")
@_with_train_opts
def train_preference(
    config_path: Path, overrides: tuple[str, ...], output_dir: Path | None
) -> None:
    """Preference optimisation (DPO family) on execution-ranked pairs."""
    _train("preference", config_path, overrides, output_dir)


@train.command("rl")
@_with_train_opts
def train_rl(config_path: Path, overrides: tuple[str, ...], output_dir: Path | None) -> None:
    """Execution-guided RL (GRPO; single-step or multi-turn)."""
    _train("rl", config_path, overrides, output_dir)


@dataset.command("preferences")
@click.option(
    "--experiment",
    "exp_dirs",
    type=click.Path(exists=True, path_type=Path),
    multiple=True,
    required=True,
    help="collection experiment dir(s)",
)
@click.option(
    "--tasks",
    "task_paths",
    type=_existing_file,
    multiple=True,
    required=True,
    help="the tasks those rollouts were run on (with hidden data)",
)
@click.option("--eval-tasks", "eval_paths", type=_existing_file, multiple=True)
@click.option(
    "--config",
    "config_path",
    type=_existing_file,
    default="configs/preference.yaml",
    show_default=True,
)
@_set_option
@click.option("--output", type=click.Path(path_type=Path), required=True)
@click.option("--version", "version_", default="0.1.0", show_default=True)
def dataset_preferences(
    exp_dirs: tuple[Path, ...],
    task_paths: tuple[Path, ...],
    eval_paths: tuple[Path, ...],
    config_path: Path,
    overrides: tuple[str, ...],
    output: Path,
    version_: str,
) -> None:
    """Build preference pairs by ranking same-task rollouts with the execution reward."""
    from gemma_swe.datasets.preferences import build_preference_dataset
    from gemma_swe.environment.task import load_tasks

    cfg = _load(config_path, overrides)
    tasks = {t.task_id: t for p in task_paths for t in load_tasks(p)}
    eval_tasks = [t for p in eval_paths for t in load_tasks(p)]
    m = build_preference_dataset(
        list(exp_dirs), tasks, eval_tasks, cfg, output, name="preference-pairs", version=version_
    )
    for k, v in sorted(m.counts.items()):
        click.echo(f"{k:<32}{v}")


# ----------------------------------------------------------------------------- kaggle


@app.group()
def kaggle() -> None:
    """Kaggle "Gemma 4 Developer Agent" competition: submission, SFT data, packaging."""


_dir = click.Path(exists=True, file_okay=False, path_type=Path)


@kaggle.command("validate")
@click.argument("submission_dir", type=_dir, default="competition/submission")
def kaggle_validate(submission_dir: Path) -> None:
    """Check a submission directory against the documented competition rules."""
    from gemma_swe.kaggle.submission import SubmissionError, validate_submission

    try:
        report = validate_submission(submission_dir)
    except SubmissionError as e:
        _fail(f"INVALID: {e}")
    click.echo("OK\n" + report.summary())


@kaggle.command("package")
@click.argument("submission_dir", type=_dir, default="competition/submission")
@click.option("--output", type=click.Path(path_type=Path), default="build/submission.zip")
@click.option(
    "--profile",
    "profile_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="Model profile (competition/profiles/*.yaml): model, sampling and budgets.",
)
@click.option("--model", default=None, help="Override the base model of every agent.")
@click.option("--adapter", "adapter_dir", type=_dir, default=None, help="PEFT LoRA directory.")
@click.option("--adapter-name", default="main_lora", show_default=True)
def kaggle_package(
    submission_dir: Path,
    output: Path,
    profile_path: Path | None,
    model: str | None,
    adapter_dir: Path | None,
    adapter_name: str,
) -> None:
    """Build (profile / model / adapter overrides), validate and zip a submission."""
    from gemma_swe.kaggle.submission import (
        SubmissionError,
        build_submission,
        load_profile,
        package_submission,
    )

    staged = output.parent / (output.stem + "_dir")
    try:
        profile = load_profile(profile_path) if profile_path else None
        report = build_submission(
            submission_dir,
            staged,
            profile=profile,
            model=model,
            adapter_dir=adapter_dir,
            adapter_name=adapter_name,
        )
        package_submission(staged, output)
    except SubmissionError as e:
        _fail(f"INVALID: {e}")
    click.echo(report.summary())
    click.echo(f"wrote {output}")


@kaggle.command("synth")
@click.option("--tasks", "tasks_path", type=_existing_file, required=True)
@click.option("--snapshots", "snapshots_dir", type=_dir, required=True)
@click.option(
    "--submission",
    "submission_dir",
    type=_dir,
    default="competition/submission",
    show_default=True,
    help="Its prompts/system.md and eval_config.yaml shape the conversations.",
)
@click.option("--output", type=click.Path(path_type=Path), required=True)
@click.option("--holdout", type=float, default=0.15, show_default=True)
def kaggle_synth(
    tasks_path: Path, snapshots_dir: Path, submission_dir: Path, output: Path, holdout: float
) -> None:
    """Turn reference patches into tool-calling SFT conversations (train/val JSONL)."""
    import json

    from gemma_swe.kaggle.submission import load_eval_config
    from gemma_swe.kaggle.synth import synthesize_all
    from gemma_swe.kaggle.tasks import KaggleTask, Snapshot, holdout_split, load_tasks

    system = (submission_dir / "prompts" / "system.md").read_text(encoding="utf-8")
    budget = load_eval_config(submission_dir)
    train, val = holdout_split(load_tasks(tasks_path), holdout)

    def snap(t: KaggleTask) -> Snapshot:
        return Snapshot.from_tgz(snapshots_dir / f"{t.instance_id}.tgz")

    output.mkdir(parents=True, exist_ok=True)
    for split, tasks in (("train", train), ("validation", val)):
        kept = skipped = 0
        with (output / f"{split}.jsonl").open("w", encoding="utf-8") as fh:
            for t, conv, why in synthesize_all(tasks, snap, system, budget=budget):
                if conv is None:
                    skipped += 1
                    click.echo(f"skip {t.instance_id}: {why}", err=True)
                    continue
                kept += 1
                fh.write(json.dumps(conv.to_record()) + "\n")
        click.echo(f"{split}: {kept} conversations ({skipped} skipped)")


@kaggle.command("atif")
@click.option("--results", "results_dir", type=_dir, required=True)
@click.option("--tasks", "tasks_path", type=_existing_file, required=True)
@click.option(
    "--resolved",
    "resolved_path",
    type=_existing_file,
    required=True,
    help="Text file with one resolved instance_id per line.",
)
@click.option("--output", type=click.Path(path_type=Path), required=True)
def kaggle_atif(results_dir: Path, tasks_path: Path, resolved_path: Path, output: Path) -> None:
    """Keep the harness trajectories of resolved tasks as SFT records (rejection sampling)."""
    import json

    from gemma_swe.kaggle.atif import (
        atif_to_messages,
        instance_id_of,
        iter_atif,
        valid_tool_conversation,
    )
    from gemma_swe.kaggle.tasks import load_tasks

    known = {t.instance_id for t in load_tasks(tasks_path)}
    resolved = {ln.strip() for ln in resolved_path.read_text().splitlines() if ln.strip()}
    seen = kept = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as fh:
        for path, traj in iter_atif(results_dir):
            seen += 1
            iid = instance_id_of(path, traj, known)
            if iid is None or iid not in resolved:
                continue
            msgs = atif_to_messages(traj)
            if not valid_tool_conversation(msgs):
                continue
            kept += 1
            fh.write(json.dumps({"instance_id": iid, "messages": msgs, "source": "rft"}) + "\n")
    click.echo(f"trajectories found: {seen}; kept (resolved + submitted): {kept}")


if __name__ == "__main__":
    app()
