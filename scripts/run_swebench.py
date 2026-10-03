"""SWE-bench evaluation via the official harness.

Same as `gemma-swe evaluate --config configs/evaluation.yaml ...`; merge late harness
results with `gemma-swe swebench score`.

Thin wrapper kept for discoverability; all logic lives in the `gemma-swe` CLI so there is
exactly one code path. Extra arguments are passed through unchanged.
"""

import sys

from gemma_swe.cli import app

if __name__ == "__main__":
    app(["evaluate", *sys.argv[1:]])
