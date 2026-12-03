# %% [markdown]
# # Gemma SWE Agent — package submissions (CPU, no GPU)
#
# **Accelerator:** none · **Internet:** off · **Inputs:** optional — a training notebook's output
# (any `submission*.zip` with `adapters/` inside) to repack its LoRA with the current prompt.
#
# Writes one validated zip per model profile to `/kaggle/working`:
#
# | file | contents |
# |---|---|
# | `submission_31b.zip` | `gemma-4-31b-it-qat-w4a16-ct` (main leaderboard) |
# | `submission_e4b.zip` | E4B base model, thinking 512 (small-model prize) |
# | `submission_e4b0.zip` | E4B base model, zero thinking |
# | `submission_e4b_lora.zip` | E4B + the attached LoRA, repacked (only with an attached zip) |
# | `submission.zip` | a copy of the entry chosen by `Config.submit` |
#
# Kaggle's "Submit Prediction → Notebook" form only offers `submission.zip`, so choose the entry
# with `submit`, e.g. by prefixing the bootstrap cell with
# `import os; os.environ["GEMMA_SWE_SUBMIT"] = "e4b0";`.
# Every `Config` field can be overridden the same way (`GEMMA_SWE_<FIELD>`).

# %%
from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path

try:
    import gemma_swe
except ModuleNotFoundError:  # attached as a Kaggle dataset rather than unpacked by the bootstrap
    sys.path.insert(0, str(next(Path("/kaggle/input").glob("**/gemma-swe-agent*/src"))))
    import gemma_swe

from gemma_swe.kaggle.notebook import config_from_env, describe, setup_logging
from gemma_swe.kaggle.pipeline import find_lora_zips, package_profiles

REPO = Path(gemma_swe.__file__).resolve().parents[2]
log = logging.getLogger("gemma_swe.notebook")


@dataclass(frozen=True)
class Config:
    profiles: tuple[str, ...] = ("gemma-31b", "gemma-e4b", "gemma-e4b0")
    submit: str = "31b"  # entry copied to submission.zip: 31b | e4b | e4b0 | e4b_lora
    input_root: Path = Path("/kaggle/input")  # searched for a LoRA submission zip
    repack_lora: bool = True
    lora_profile: str = "gemma-e4b"
    source: Path = REPO / "competition" / "submission"
    profiles_dir: Path = REPO / "competition" / "profiles"
    out_dir: Path = Path("/kaggle/working")

    def validate(self) -> None:
        if not self.profiles:
            raise ValueError("at least one profile is required")
        missing = [p for p in self.profiles if not (self.profiles_dir / f"{p}.yaml").is_file()]
        if missing:
            raise ValueError(f"unknown profiles {missing} in {self.profiles_dir}")


# %%
def main(config: Config) -> None:
    log.info("configuration:\n%s", describe(config))
    lora_zips = find_lora_zips(config.input_root) if config.repack_lora else []
    if len(lora_zips) > 1:
        log.warning("several LoRA zips found; using the first: %s", lora_zips)
    entries = package_profiles(
        config.source,
        config.profiles_dir,
        config.out_dir,
        profiles=config.profiles,
        submit=config.submit,
        lora_zip=lora_zips[0] if lora_zips else None,
        lora_profile=config.lora_profile,
    )
    for entry in entries.values():
        log.info("%s", entry.summary())
    log.info("submission.zip = submission_%s.zip", config.submit)


# %%
if __name__ == "__main__":
    setup_logging()
    main(config_from_env(Config))
