"""Execution-guided RL. Same as `gemma-swe train rl ...`.

Thin wrapper kept for discoverability; all logic lives in the `gemma-swe` CLI so there is
exactly one code path. Extra arguments are passed through unchanged.
"""

import sys

from gemma_swe.cli import app

if __name__ == "__main__":
    app(["train", "rl", *sys.argv[1:]])
