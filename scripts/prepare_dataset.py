"""Build a versioned SFT dataset. Same as `gemma-swe dataset build ...`.

Thin wrapper kept for discoverability; all logic lives in the `gemma-swe` CLI so there is
exactly one code path. Extra arguments are passed through unchanged.
"""

import sys

from gemma_swe.cli import app

if __name__ == "__main__":
    app(["dataset", "build", *sys.argv[1:]])
