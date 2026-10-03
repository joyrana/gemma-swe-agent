"""Evaluate on a benchmark. Same as `gemma-swe evaluate ...`.

Thin wrapper kept for discoverability; all logic lives in the `gemma-swe` CLI so there is
exactly one code path. Extra arguments are passed through unchanged.
"""

import sys

from gemma_swe.cli import app

if __name__ == "__main__":
    app(["evaluate", *sys.argv[1:]])
