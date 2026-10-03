"""Markdown / CSV / LaTeX tables generated only from recorded artifacts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from gemma_swe.evaluation.metrics import ALL_METRICS
from gemma_swe.experiments.schema import RESULT_PENDING, MetricValue

PERCENT = {
    "issue_resolution_rate",
    "test_pass_rate",
    "regression_rate",
    "timeout_rate",
    "crash_rate",
    "invalid_action_rate",
    "reward_hacking_rate",
}


def fmt_metric(name: str, m: MetricValue | None, *, with_ci: bool = True) -> str:
    if m is None:
        return RESULT_PENDING
    if name in PERCENT or name.startswith("pass@"):
        if m.value is None:
            return RESULT_PENDING
        pct = f"{100 * m.value:.1f}%"
        if with_ci and m.ci_low is not None and m.ci_high is not None:
            pct += f" [{100 * m.ci_low:.1f}, {100 * m.ci_high:.1f}]"
        return pct
    return m.render("{:.1f}" if name != "tokens" else "{:.0f}", with_ci=with_ci)


def markdown_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out) + "\n"


def metrics_table(metrics: Mapping[str, MetricValue]) -> str:
    rows = []
    for name in (*ALL_METRICS, *sorted(k for k in metrics if k.startswith("pass@"))):
        m = metrics.get(name)
        rows.append(
            [
                name,
                fmt_metric(name, m),
                str(m.n) if m and m.n is not None else "—",
                (m.ci_method or "—") if m else "—",
            ]
        )
    return markdown_table(["metric", "value [CI]", "n", "interval"], rows)


def csv_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    def cell(c: str) -> str:
        return f'"{c}"' if ("," in c or '"' in c) else c

    return "\n".join(",".join(cell(str(c)) for c in r) for r in [list(headers), *rows]) + "\n"


def latex_table(headers: Sequence[str], rows: Sequence[Sequence[str]], caption: str) -> str:
    def esc(s: str) -> str:
        return (
            s.replace("\\", r"\textbackslash{}")
            .replace("%", r"\%")
            .replace("_", r"\_")
            .replace("&", r"\&")
            .replace("[", "{[}")
            .replace("]", "{]}")
        )

    spec = "l" + "r" * (len(headers) - 1)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{{esc(caption)}}}",
        rf"\begin{{tabular}}{{{spec}}}",
        r"\toprule",
        " & ".join(esc(h) for h in headers) + r" \\",
        r"\midrule",
    ]
    lines += [" & ".join(esc(str(c)) for c in r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"
