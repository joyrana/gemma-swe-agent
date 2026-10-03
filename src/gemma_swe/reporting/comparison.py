"""Paired comparisons between experiments (research spec §2.1) and ablation tables.

For every ablation with ``compare_against``:

* the two experiments must have been evaluated on the **same task ids** (intersection is used
  and the mismatch is reported otherwise);
* evaluation conditions are diffed: any config difference outside the ablation's declared
  override keys and bookkeeping (name, ids, hypotheses) is reported as a *condition mismatch*;
* resolution is compared with exact McNemar; efficiency with a seeded paired bootstrap;
* p-values of the primary comparisons are Holm–Bonferroni corrected.

Only artefacts are read; nothing is re-run or estimated.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import median
from typing import Any

from gemma_swe.config import load_config
from gemma_swe.evaluation.ablation import AblationMatrix, AblationSpec
from gemma_swe.evaluation.metrics import TaskResult, first_samples
from gemma_swe.evaluation.stats import holm_bonferroni, mcnemar_exact, paired_bootstrap
from gemma_swe.experiments.artifacts import ExperimentLayout
from gemma_swe.experiments.runner import load_results
from gemma_swe.experiments.schema import RESULT_PENDING, MetricsRecord
from gemma_swe.reporting.tables import csv_table, fmt_metric, latex_table, markdown_table

BOOKKEEPING = {"experiment"}
MAIN_IDS = tuple(f"E{i}" for i in range(9))


def _flatten(d: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, Mapping):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def condition_mismatches(a: Path, b: Path, declared: Sequence[Mapping[str, Any]]) -> list[str]:
    """Config keys that differ between two experiments but are not explained by the declared
    overrides of either side (or by bookkeeping)."""
    ca = _flatten(load_config(a / "config.yaml").to_dict())
    cb = _flatten(load_config(b / "config.yaml").to_dict())
    allowed: set[str] = set()
    for overrides in declared:
        allowed |= set(_flatten(overrides))
    out = []
    for key in sorted(set(ca) | set(cb)):
        if key.split(".")[0] in BOOKKEEPING or ca.get(key) == cb.get(key):
            continue
        if any(key == k or key.startswith(k + ".") for k in allowed):
            continue
        out.append(f"{key}: {ca.get(key)!r} vs {cb.get(key)!r}")
    return out


@dataclass
class Comparison:
    ablation_id: str
    baseline_id: str
    hypotheses: list[str]
    n_tasks: int
    resolved_a: float
    resolved_b: float
    difference: float
    only_baseline: int
    only_ablation: int
    p_mcnemar: float
    p_holm: float | None = None
    significant: bool | None = None
    tool_calls_diff: float | None = None
    tool_calls_ci: tuple[float, float] | None = None
    tokens_diff: float | None = None
    tokens_ci: tuple[float, float] | None = None
    task_mismatch: int = 0
    condition_mismatches: list[str] = field(default_factory=list)
    status: str = "ok"


def _scored(results: Sequence[TaskResult]) -> dict[str, TaskResult]:
    return {r.task_id: r for r in first_samples(results) if r.status == "evaluated"}


def compare(
    spec: AblationSpec,
    base_spec: AblationSpec,
    a_dir: Path,
    b_dir: Path,
    *,
    resamples: int = 10_000,
) -> Comparison:
    ra = _scored(load_results(ExperimentLayout(a_dir)))
    rb = _scored(load_results(ExperimentLayout(b_dir)))
    common = sorted(set(ra) & set(rb))
    mismatch = len(set(ra) ^ set(rb))
    cond = condition_mismatches(a_dir, b_dir, [spec.overrides, base_spec.overrides])
    if not common:
        return Comparison(
            spec.id,
            base_spec.id,
            [h.value for h in spec.hypotheses],
            0,
            0,
            0,
            0,
            0,
            0,
            1.0,
            task_mismatch=mismatch,
            condition_mismatches=cond,
            status="no common scored tasks",
        )
    a = [bool(ra[t].resolved) for t in common]
    b = [bool(rb[t].resolved) for t in common]
    mc = mcnemar_exact(a, b)
    ta = [float(ra[t].tool_calls) for t in common]
    tb = [float(rb[t].tool_calls) for t in common]
    ka = [float(ra[t].tokens) for t in common]
    kb = [float(rb[t].tokens) for t in common]
    tc = paired_bootstrap(ta, tb, median, n_resamples=resamples)
    tk = paired_bootstrap(ka, kb, median, n_resamples=resamples)
    return Comparison(
        ablation_id=spec.id,
        baseline_id=base_spec.id,
        hypotheses=[h.value for h in spec.hypotheses],
        n_tasks=len(common),
        resolved_a=sum(a) / len(a),
        resolved_b=sum(b) / len(b),
        difference=mc.difference,
        only_baseline=mc.only_a,
        only_ablation=mc.only_b,
        p_mcnemar=mc.p_value,
        tool_calls_diff=tc.difference,
        tool_calls_ci=(tc.low, tc.high),
        tokens_diff=tk.difference,
        tokens_ci=(tk.low, tk.high),
        task_mismatch=mismatch,
        condition_mismatches=cond,
    )


def compare_all(
    matrix: AblationMatrix,
    runs: Mapping[str, Path],
    *,
    alpha: float = 0.05,
    resamples: int = 10_000,
) -> list[Comparison]:
    out: list[Comparison] = []
    for spec in matrix.experiments:
        if not spec.compare_against:
            continue
        a, b = runs.get(spec.compare_against), runs.get(spec.id)
        base = matrix.get(spec.compare_against)
        if a is None or b is None:
            out.append(
                Comparison(
                    spec.id,
                    spec.compare_against,
                    [h.value for h in spec.hypotheses],
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    1.0,
                    status="not run",
                )
            )
            continue
        out.append(compare(spec, base, a, b, resamples=resamples))
    primary = {
        c.ablation_id: c.p_mcnemar for c in out if c.status == "ok" and c.ablation_id in MAIN_IDS
    }
    for name, (p_adj, reject) in holm_bonferroni(primary, alpha).items():
        c = next(x for x in out if x.ablation_id == name)
        c.p_holm, c.significant = p_adj, reject
    return out


def _pct(x: float) -> str:
    return f"{100 * x:+.1f} pp"


def comparison_rows(comps: Sequence[Comparison]) -> tuple[list[str], list[list[str]]]:
    headers = [
        "ablation",
        "vs",
        "tests",
        "n",
        "Δ resolved",
        "discordant (base/abl)",
        "p (McNemar)",
        "p (Holm)",
        "Δ median tool calls [95% CI]",
        "notes",
    ]
    rows = []
    for c in comps:
        if c.status != "ok":
            rows.append(
                [
                    c.ablation_id,
                    c.baseline_id,
                    ",".join(c.hypotheses),
                    "—",
                    RESULT_PENDING,
                    "—",
                    "—",
                    "—",
                    "—",
                    c.status,
                ]
            )
            continue
        notes = []
        if c.task_mismatch:
            notes.append(f"{c.task_mismatch} unpaired tasks dropped")
        if c.condition_mismatches:
            notes.append("CONDITIONS DIFFER: " + "; ".join(c.condition_mismatches[:3]))
        ci = (
            f"{c.tool_calls_diff:+.1f} [{c.tool_calls_ci[0]:+.1f}, {c.tool_calls_ci[1]:+.1f}]"
            if c.tool_calls_ci
            else "—"
        )
        rows.append(
            [
                c.ablation_id,
                c.baseline_id,
                ",".join(c.hypotheses),
                str(c.n_tasks),
                _pct(c.difference),
                f"{c.only_baseline}/{c.only_ablation}",
                f"{c.p_mcnemar:.3g}",
                "—" if c.p_holm is None else f"{c.p_holm:.3g}" + (" *" if c.significant else ""),
                ci,
                "; ".join(notes) or "—",
            ]
        )
    return headers, rows


def results_rows(
    matrix: AblationMatrix, runs: Mapping[str, Path], blocked: Mapping[str, str]
) -> tuple[list[str], list[list[str]]]:
    headers = [
        "id",
        "description",
        "resolved [95% CI]",
        "regression",
        "tool calls",
        "tokens",
        "n",
        "status",
    ]
    rows = []
    for spec in matrix.experiments:
        d = runs.get(spec.id)
        if d is None or not (d / "metrics.json").exists():
            rows.append(
                [
                    spec.id,
                    spec.description,
                    RESULT_PENDING,
                    RESULT_PENDING,
                    RESULT_PENDING,
                    RESULT_PENDING,
                    "—",
                    blocked.get(spec.id, "not run"),
                ]
            )
            continue
        m = MetricsRecord.model_validate_json((d / "metrics.json").read_text()).metrics
        n = m.get("n_tasks")
        rows.append(
            [
                spec.id,
                spec.description,
                fmt_metric("issue_resolution_rate", m.get("issue_resolution_rate")),
                fmt_metric("regression_rate", m.get("regression_rate"), with_ci=False),
                fmt_metric("tool_calls", m.get("tool_calls"), with_ci=False),
                fmt_metric("tokens", m.get("tokens"), with_ci=False),
                str(int(n.value)) if n and n.value is not None else "—",
                "ok",
            ]
        )
    return headers, rows


def write_reports(
    out_dir: Path,
    matrix: AblationMatrix,
    runs: Mapping[str, Path],
    blocked: Mapping[str, str],
    comps: Sequence[Comparison],
    *,
    tier_note: str,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    rh, rr = results_rows(matrix, runs, blocked)
    ch, cr = comparison_rows(comps)
    md = [
        "# Ablation results",
        "",
        tier_note,
        "",
        "## Results",
        "",
        markdown_table(rh, rr),
        "## Paired comparisons",
        "",
        "Δ = ablation − comparator on the same tasks. McNemar exact test on per-task resolution; "
        "Holm–Bonferroni across the primary matrix (E1–E8); * = significant at α = 0.05. "
        "Efficiency differences use a seeded paired bootstrap of the median.",
        "",
        markdown_table(ch, cr),
    ]
    (out_dir / "ablation_results.md").write_text("\n".join(md))
    (out_dir / "ablation_results.csv").write_text(csv_table(rh, rr))
    (out_dir / "ablation_comparisons.csv").write_text(csv_table(ch, cr))
    (out_dir / "ablation_results.tex").write_text(latex_table(rh, rr, "Ablation results"))
    (out_dir / "ablation_comparisons.tex").write_text(latex_table(ch, cr, "Paired comparisons"))
    (out_dir / "comparisons.json").write_text(json.dumps([asdict(c) for c in comps], indent=1))
    (out_dir / "runs.json").write_text(
        json.dumps(
            {k: str(v) for k, v in runs.items()} | {f"blocked:{k}": v for k, v in blocked.items()},
            indent=1,
        )
    )
    return out_dir / "ablation_results.md"
