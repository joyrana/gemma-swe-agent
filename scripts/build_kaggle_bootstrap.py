"""Write a one-line Kaggle notebook cell that carries the competition code with it.

    python scripts/build_kaggle_bootstrap.py [--notebook 05_train_and_package.py]

The cell embeds a gzip'd tar of ``src/gemma_swe`` (package metadata + the ``kaggle`` package),
``competition/submission``, ``competition/profiles`` and the chosen notebook (base64), checks
its hash, unpacks it to ``/tmp/gemma-swe-agent``, puts ``src`` on ``sys.path`` and runs the
notebook as ``__main__``. Pasting it into a copy of the official "Getting Started" notebook
(which already has the competition, the wheelhouse and the Gemma 4 models attached) needs no
dataset upload and works with internet off.

To change a notebook setting, prefix the pasted cell with environment overrides, e.g.
``import os; os.environ["GEMMA_SWE_SUBMIT"] = "e4b0";`` (see each notebook's ``Config``).

The archive is deterministic (sorted entries, fixed mtimes and owners), so the cell only
changes when the code does.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import io
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "competition" / "notebooks"
INCLUDE = (
    "src/gemma_swe/__init__.py",
    "src/gemma_swe/kaggle",
    "competition/submission",
    "competition/profiles",
)
FIXED_MTIME = 1_767_225_600  # 2026-01-01 UTC (zip timestamps must be >= 1980)
UNPACK_DIR = "/tmp/gemma-swe-agent"


def _add(tar: tarfile.TarFile, path: Path) -> None:
    for p in sorted([path, *path.rglob("*")] if path.is_dir() else [path]):
        if "__pycache__" in p.parts or p.suffix == ".pyc":
            continue
        info = tar.gettarinfo(str(p), arcname=str(p.relative_to(ROOT)))
        info.mtime, info.uid, info.gid, info.uname, info.gname = FIXED_MTIME, 0, 0, "", ""
        if p.is_file():
            with p.open("rb") as fh:
                tar.addfile(info, fh)
        else:
            tar.addfile(info)


def bundle(notebook: str) -> bytes:
    """A deterministic ``.tar.gz`` of the code ``notebook`` needs."""
    if not (NOTEBOOKS / notebook).is_file():
        raise SystemExit(f"no notebook {notebook!r} in {NOTEBOOKS}")
    buf = io.BytesIO()
    with (
        gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w") as tar,
    ):
        for rel in (*INCLUDE, f"competition/notebooks/{notebook}"):
            _add(tar, ROOT / rel)
    return buf.getvalue()


def cell(notebook: str) -> str:
    """The pasteable one-line cell for ``notebook``."""
    b64 = base64.b64encode(bundle(notebook)).decode()
    digest = hashlib.sha256(b64.encode()).hexdigest()[:16]
    nb = f"{UNPACK_DIR}/competition/notebooks/{notebook}"
    return (
        "import base64, hashlib, io, runpy, shutil, sys, tarfile; "
        f'B = "{b64}"; '
        f'assert hashlib.sha256(B.encode()).hexdigest()[:16] == "{digest}", "bundle corrupted"; '
        f'shutil.rmtree("{UNPACK_DIR}", ignore_errors=True); '
        "tarfile.open(fileobj=io.BytesIO(base64.b64decode(B)))"
        f'.extractall("{UNPACK_DIR}", filter="data"); '
        f'sys.path.insert(0, "{UNPACK_DIR}/src"); '
        f'runpy.run_path("{nb}", run_name="__main__")'
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--notebook",
        default="05_train_and_package.py",
        choices=sorted(p.name for p in NOTEBOOKS.glob("*.py")),
    )
    ap.add_argument("--output", type=Path, default=ROOT / "competition" / "bootstrap_cell.txt")
    args = ap.parse_args()
    text = cell(args.notebook)
    args.output.write_text(text + "\n")
    print(f"wrote {args.output} ({len(text)} chars) for {args.notebook}")


if __name__ == "__main__":
    main()
