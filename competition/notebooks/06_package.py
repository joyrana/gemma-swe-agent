# %% [markdown]
# # Gemma SWE Agent — package prompt-only submissions (no GPU)
#
# **Accelerator:** none · **Inputs:** none required (code comes from the bootstrap cell or an
# attached `gemma-swe-agent` dataset).
#
# Writes one validated zip per model profile:
#
# * `submission.zip` — a copy of the entry chosen with GEMMA_SWE_SUBMIT (default `31b`)
# * `submission_31b.zip` — `gemma-4-31b-it-qat-w4a16-ct` (main leaderboard)
# * `submission_e4b.zip` — `gemma-4-e4b-it-qat-w4a16-ct` without LoRA (small-model prize)
# * `submission_e4b0.zip` — the same with zero thinking budget
# * `submission_e4b_lora.zip` — E4B + the LoRA adapter from an attached training-notebook
#   output (any `submission*.zip` under `/kaggle/input` that contains `adapters/`), repacked
#   with the current prompt and the E4B profile's budgets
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
for name in ("gemma-31b", "gemma-e4b", "gemma-e4b0"):
    profile = load_profile(REPO / "competition" / "profiles" / f"{name}.yaml")
    staged = WORK / f"agent_{name}"
    report = build_submission(REPO / "competition" / "submission", staged, profile=profile)
    print(report.summary())
    zip_path = package_submission(staged, WORK / f"submission_{name.removeprefix('gemma-')}.zip")
    shutil.rmtree(staged)
    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()[:12]
    print(f"wrote {zip_path} ({zip_path.stat().st_size} bytes, sha256 {digest})\n")

# %% Repack an attached LoRA adapter with the current prompt and budgets.
import os  # noqa: E402
import zipfile  # noqa: E402

INPUT_ROOT = os.environ.get("GEMMA_SWE_INPUT", "/kaggle/input")
lora_zips = [
    Path(p)
    for p in sorted(glob.glob(f"{INPUT_ROOT}/**/submission*.zip", recursive=True))
    if any(n.startswith("adapters/") for n in zipfile.ZipFile(p).namelist())
]
print("LoRA zips found:", lora_zips)
if lora_zips:
    src_zip = lora_zips[0]
    unpacked = WORK / "lora_src"
    shutil.rmtree(unpacked, ignore_errors=True)
    zipfile.ZipFile(src_zip).extractall(unpacked)
    adapter_dir = next(p.parent for p in unpacked.glob("adapters/*/adapter_config.json"))
    staged = WORK / "agent_e4b_lora"
    report = build_submission(
        REPO / "competition" / "submission",
        staged,
        profile=load_profile(REPO / "competition" / "profiles" / "gemma-e4b.yaml"),
        adapter_dir=adapter_dir,
        adapter_name=adapter_dir.name,
    )
    print(report.summary())
    zip_path = package_submission(staged, WORK / "submission_e4b_lora.zip")
    shutil.rmtree(staged)
    shutil.rmtree(unpacked)
    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()[:12]
    print(f"wrote {zip_path} from {src_zip} ({zip_path.stat().st_size} bytes, sha256 {digest})")

# Kaggle's submit form only offers `submission.zip`, so copy the chosen entry there.
# Pick it by prefixing the bootstrap cell with: import os; os.environ["GEMMA_SWE_SUBMIT"] = "e4b";
SUBMIT = os.environ.get("GEMMA_SWE_SUBMIT", "31b")
chosen = WORK / f"submission_{SUBMIT}.zip"
assert chosen.is_file(), f"no {chosen.name}; choose one of {sorted(p.name for p in WORK.glob('*.zip'))}"
shutil.copy(chosen, WORK / "submission.zip")
print(f"submission.zip = {chosen.name}")
print(sorted(p.name for p in WORK.glob("*.zip")))
