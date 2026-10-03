"""`gemma-swe` command-line interface.

Phase 0 implements configuration and experiment-bookkeeping commands. Commands for later
phases exist so the interface is stable, but they exit with code 2 and a clear message
rather than pretending to do work.
"""

from __future__ import annotations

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
@click.option("--task", type=click.Path(path_type=Path), required=True)
@click.option("--config", "config_path", type=click.Path(path_type=Path), default=None)
def run(task: Path, config_path: Path | None) -> None:
    """Run the agent on a single task. (Phase 1)"""
    _not_yet("run", 1)


@app.command()
@click.option("--dataset", required=True)
@click.option("--split", default="train", show_default=True)
def collect(dataset: str, split: str) -> None:
    """Collect agent trajectories. (Phase 3)"""
    _not_yet("collect", 3)


@app.command()
@click.option("--config", "config_path", type=click.Path(path_type=Path), required=True)
def evaluate(config_path: Path) -> None:
    """Evaluate an agent configuration on a benchmark. (Phase 2)"""
    _not_yet("evaluate", 2)


@app.command()
@click.option("--experiment", "exp_path", type=click.Path(path_type=Path), required=True)
@click.pass_context
def analyze(ctx: click.Context, exp_path: Path) -> None:
    """Analyze an experiment. (Phase 9 — currently validates its artifacts only.)"""
    ctx.invoke(experiment_validate, path=exp_path)


@app.group()
def train() -> None:
    """Post-training stages."""


@train.command("sft")
@click.option("--config", "config_path", type=click.Path(path_type=Path), required=True)
def train_sft(config_path: Path) -> None:
    """Supervised fine-tuning with LoRA/QLoRA. (Phase 4)"""
    _not_yet("train sft", 4)


@train.command("preference")
@click.option("--config", "config_path", type=click.Path(path_type=Path), required=True)
def train_preference(config_path: Path) -> None:
    """Preference optimization. (Phase 6)"""
    _not_yet("train preference", 6)


@train.command("rl")
@click.option("--config", "config_path", type=click.Path(path_type=Path), required=True)
def train_rl(config_path: Path) -> None:
    """Execution-guided RL. (Phase 7)"""
    _not_yet("train rl", 7)


if __name__ == "__main__":
    app()
