"""Write a one-line Kaggle notebook cell that carries the competition code with it.

    python scripts/build_kaggle_bootstrap.py [--notebook 05_train_and_package.py]

The cell embeds a base64 tarball of ``src/gemma_swe/kaggle``, ``competition/submission`` and the
chosen notebook, checks its hash, unpacks it to ``/tmp/gemma-swe-agent`` and executes the
notebook. Pasting it into a copy of the official "Getting Started" notebook (which already has the
competition, wheelhouse and model inputs) runs the pipeline without uploading a dataset.
Output: ``competition/bootstrap_cell.txt``.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# A fixed post-1980 timestamp keeps the bundle reproducible and the unpacked files zippable.
FIXED_MTIME = 1_767_225_600  # 2026-01-01T00:00:00Z
INCLUDE = (
    "src/gemma_swe/__init__.py",
    "src/gemma_swe/kaggle",
    "competition/submission",
    "competition/profiles",
)


def bundle(notebook: str) -> bytes:
    buf = io.BytesIO()
    paths = [*INCLUDE, f"competition/notebooks/{notebook}"]
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel in paths:
            for p in sorted([ROOT / rel, *(ROOT / rel).rglob("*")]):
                if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
                    info = tf.gettarinfo(str(p), arcname=str(p.relative_to(ROOT)))
                    info.mtime, info.uid, info.gid, info.uname, info.gname = (
                        FIXED_MTIME,
                        0,
                        0,
                        "",
                        "",
                    )
                    with p.open("rb") as fh:
                        tf.addfile(info, fh)
    return buf.getvalue()


def cell(notebook: str) -> str:
    b64 = base64.b64encode(bundle(notebook)).decode()
    digest = hashlib.sha256(b64.encode()).hexdigest()[:16]
    nb = f"/tmp/gemma-swe-agent/competition/notebooks/{notebook}"
    return (
        "import base64, hashlib, io, shutil, tarfile; "
        f'B = "{b64}"; '
        f'assert hashlib.sha256(B.encode()).hexdigest()[:16] == "{digest}", "bundle corrupted"; '
        'shutil.rmtree("/tmp/gemma-swe-agent", ignore_errors=True); '
        'tarfile.open(fileobj=io.BytesIO(base64.b64decode(B))).extractall("/tmp/gemma-swe-agent"); '
        f'NB = "{nb}"; '
        'exec(compile(open(NB).read(), NB, "exec"))\n'
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--notebook", default="05_train_and_package.py")
    ap.add_argument("--output", type=Path, default=ROOT / "competition" / "bootstrap_cell.txt")
    args = ap.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = cell(args.notebook)
    args.output.write_text(text, encoding="utf-8")
    print(f"wrote {args.output} ({len(text)} chars)")


if __name__ == "__main__":
    main()
