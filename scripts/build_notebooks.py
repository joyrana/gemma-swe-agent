"""Convert percent-format notebook sources (``# %%``) to ``.ipynb`` for Kaggle.

    python scripts/build_notebooks.py           # write competition/notebooks/*.ipynb
    python scripts/build_notebooks.py --check   # fail if any .ipynb is stale (CI)

The ``.py`` files are the reviewed source of truth; the ``.ipynb`` files are generated so they
can be imported into Kaggle ("File → Import Notebook") without extra tooling.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

NB_DIR = Path(__file__).resolve().parents[1] / "competition" / "notebooks"


def to_notebook(source: str) -> dict[str, object]:
    cells: list[dict[str, object]] = []
    kind = "code"
    buf: list[str] = []

    def flush() -> None:
        lines = list(buf)
        while lines and not lines[-1].strip():
            lines.pop()
        while lines and not lines[0].strip():
            lines.pop(0)
        if not lines:
            return
        if kind == "markdown":
            lines = [ln[2:] if ln.startswith("# ") else ln.lstrip("#") for ln in lines]
            cells.append({"cell_type": "markdown", "metadata": {}, "source": _src(lines)})
        else:
            cells.append(
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "metadata": {},
                    "outputs": [],
                    "source": _src(lines),
                }
            )

    for line in source.splitlines():
        if line.startswith("# %%"):
            flush()
            buf.clear()
            kind = "markdown" if "[markdown]" in line else "code"
            continue
        buf.append(line)
    flush()
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def _src(lines: list[str]) -> list[str]:
    return [ln + "\n" for ln in lines[:-1]] + lines[-1:]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    stale = []
    for py in sorted(NB_DIR.glob("*.py")):
        text = json.dumps(to_notebook(py.read_text(encoding="utf-8")), indent=1) + "\n"
        target = py.with_suffix(".ipynb")
        if args.check:
            if not target.exists() or target.read_text(encoding="utf-8") != text:
                stale.append(target.name)
        else:
            target.write_text(text, encoding="utf-8")
    if stale:
        print(f"stale notebooks (run scripts/build_notebooks.py): {', '.join(stale)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
