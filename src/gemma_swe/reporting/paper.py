"""Populate ``paper/paper.md`` tables and figures from recorded experiment artefacts.

Rules (spec §22, §34):
* Only experiments whose metadata tier is ``research`` or ``full_benchmark`` may enter the
  paper. Smoke/development runs are treated as *not run* — their numbers never appear.
* Missing values stay ``[RESULT_PENDING]``. Nothing is estimated or interpolated.
* Generated regions are delimited by ``<!-- BEGIN:name -->`` / ``<!-- END:name -->``
  markers; text outside them is never touched, so hand-written prose is safe.
* ``preview=True`` writes a separate, clearly labelled preview (any tier) for layout checks.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from gemma_swe.config import load_config
from gemma_swe.environment.task import load_tasks
from gemma_swe.evaluation.ablation import load_ablations
from gemma_swe.evaluation.benchmark import load_benchmark
from gemma_swe.evaluation.error_analysis import CATEGORIES, analyze_experiment
from gemma_swe.experiments.artifacts import validate_experiment_dir
from gemma_swe.experiments.schema import MetricsRecord
from gemma_swe.reporting import plots
from gemma_swe.reporting.comparison import compare_all, comparison_rows, results_rows
from gemma_swe.reporting.tables import markdown_table

REPORTABLE = {"research", "full_benchmark"}
_REGION = re.compile(
    r"(<!-- BEGIN:(?P<name>[a-z_]+) -->\n)(?P<body>.*?)(<!-- END:(?P=name) -->)", re.S
)


@dataclass
class PaperUpdate:
    included: dict[str, str] = field(default_factory=dict)
    excluded: dict[str, str] = field(default_factory=dict)
    regions: list[str] = field(default_factory=list)
    figures: list[str] = field(default_factory=list)


def replace_regions(text: str, content: dict[str, str]) -> tuple[str, list[str]]:
    done: list[str] = []

    def sub(m: re.Match[str]) -> str:
        name = m.group("name")
        if name not in content:
            return m.group(0)
        done.append(name)
        return f"{m.group(1)}{content[name].rstrip()}\n{m.group(4)}"

    return _REGION.sub(sub, text), done


def populate(
    paper: Path,
    ablation_reports: Path,
    matrix_path: Path,
    *,
    preview: bool = False,
    figures_dir: Path | None = None,
    task_files: list[Path] | None = None,
) -> PaperUpdate:
    runs_raw = json.loads((ablation_reports / "runs.json").read_text())
    runs_all = {k: Path(v) for k, v in runs_raw.items() if not k.startswith("blocked:")}
    blocked = {k.split(":", 1)[1]: v for k, v in runs_raw.items() if k.startswith("blocked:")}
    update = PaperUpdate()
    runs: dict[str, Path] = {}
    for aid, d in runs_all.items():
        meta = validate_experiment_dir(d)
        if preview or meta.tier.value in REPORTABLE:
            runs[aid] = d
            update.included[aid] = (
                f"{meta.experiment_id} ({meta.tier.value}, {meta.git.commit[:10]})"
            )
        else:
            update.excluded[aid] = f"tier {meta.tier.value} is not reportable"
            blocked[aid] = f"excluded: tier {meta.tier.value}"
    matrix = load_ablations(matrix_path)
    rh, rr = results_rows(matrix, runs, blocked)
    comps = compare_all(matrix, runs)
    ch, cr = comparison_rows(comps)
    content = {"results": markdown_table(rh, rr), "ablations": markdown_table(ch, cr)}

    if runs:
        first = next(iter(runs.values()))
        cfg = load_config(first / "config.yaml")
        content["setup"] = markdown_table(
            ["item", "value"],
            [
                ["Base model / revision", f"`{cfg.model.name}` @ `{cfg.model.revision}`"],
                ["Benchmark / split", f"{cfg.evaluation.benchmark} / {cfg.evaluation.split}"],
                ["Tasks per run", ", ".join(sorted({_n_tasks(d) for d in runs.values()}))],
                ["Seeds", str(cfg.experiment.seed)],
                [
                    "Budgets",
                    f"max_steps={cfg.agent.max_steps}, max_tool_calls={cfg.agent.max_tool_calls}, "
                    f"max_total_tokens={cfg.agent.max_total_tokens}",
                ],
                ["Experiments", "; ".join(f"{k}: {v}" for k, v in update.included.items())],
            ],
        )
        tasks = (
            [t for f in task_files for t in load_tasks(f)]
            if task_files
            else load_benchmark(cfg).all_tasks()
        )
        by_id = {t.task_id: t for t in tasks}
        profiles = {aid: analyze_experiment(d, by_id).primary_counts for aid, d in runs.items()}
        content["errors"] = markdown_table(
            ["category", *profiles],
            [[c, *[str(p.get(c, 0)) for p in profiles.values()]] for c in CATEGORIES],
        )
        if figures_dir is not None:
            update.figures += [str(p) for p in _figures(runs, profiles, figures_dir)]

    text = paper.read_text()
    new, regions = replace_regions(text, content)
    update.regions = regions
    target = paper if not preview else paper.with_name("paper.preview.md")
    if preview:
        new = (
            "> **PREVIEW — includes non-reportable (smoke/development) runs. Not results.**\n\n"
            + new
        )
    target.write_text(new)
    return update


def _n_tasks(d: Path) -> str:
    m = MetricsRecord.model_validate_json((d / "metrics.json").read_text()).metrics.get("n_tasks")
    return str(int(m.value)) if m and m.value is not None else "?"


def _figures(runs: dict[str, Path], profiles: dict[str, dict[str, int]], out: Path) -> list[Path]:
    res, eff = [], []
    for aid, d in runs.items():
        m = MetricsRecord.model_validate_json((d / "metrics.json").read_text()).metrics
        r, t = m.get("issue_resolution_rate"), m.get("tool_calls")
        if r and r.value is not None and r.ci_low is not None and r.ci_high is not None:
            res.append((aid, r.value, r.ci_low, r.ci_high))
            if t and t.value is not None:
                eff.append((aid, t.value, r.value))
    paths: list[Path] = []
    if res:
        paths += plots.resolution_chart(res, out / "resolution")
    if eff:
        paths += plots.efficiency_chart(eff, out / "efficiency")
    if profiles:
        paths += plots.error_heatmap(CATEGORIES, profiles, out / "errors")
    return paths
