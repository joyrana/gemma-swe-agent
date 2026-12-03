# %% [markdown]
# # Gemma SWE Agent — package prompt-only submissions (no GPU)
#
# **Accelerator:** none · **Inputs:** none required (code comes from the bootstrap cell or an
# attached `gemma-swe-agent` dataset).
#
# Writes one validated zip per model profile:
#
# * `submission.zip` / `submission_31b.zip` — `gemma-4-31b-it-qat-w4a16-ct` (main leaderboard)
# * `submission_e4b.zip` — `gemma-4-e4b-it-qat-w4a16-ct` without LoRA (small-model prize)
#
# Submit with "Submit Prediction → Notebook", choosing the output file.

# %%
import glob
import hashlib
import shutil
import sys
from pathlib import Path

_CANDIDATES = (
    sorted(glob.glob("/tmp/gemma-swe-agent/src"))
    + sorted(glob.glob("/kaggle/input/*/gemma-swe-agent*/src"))
    + sorted(glob.glob("/kaggle/input/datasets/*/gemma-swe-agent*/src"))
)
assert _CANDIDATES, "Unpack the bootstrap bundle or attach the gemma-swe-agent dataset."
SRC = _CANDIDATES[0]
REPO = Path(SRC).parent
sys.path.insert(0, SRC)

from gemma_swe.kaggle.submission import (  # noqa: E402
    build_submission,
    load_profile,
    package_submission,
)

WORK = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path("build")
WORK.mkdir(parents=True, exist_ok=True)

# %%
for name in ("gemma-31b", "gemma-e4b"):
    profile = load_profile(REPO / "competition" / "profiles" / f"{name}.yaml")
    staged = WORK / f"agent_{name}"
    report = build_submission(REPO / "competition" / "submission", staged, profile=profile)
    print(report.summary())
    zip_path = package_submission(staged, WORK / f"submission_{name.split('-')[1]}.zip")
    shutil.rmtree(staged)
    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()[:12]
    print(f"wrote {zip_path} ({zip_path.stat().st_size} bytes, sha256 {digest})\n")

shutil.copy(WORK / "submission_31b.zip", WORK / "submission.zip")
print(sorted(p.name for p in WORK.glob("*.zip")))
