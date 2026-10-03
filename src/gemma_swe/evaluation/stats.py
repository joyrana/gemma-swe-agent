"""Statistics for paired agent comparisons (research spec §2.1).

Pure standard library and seeded, so every number is reproducible bit-for-bit.

* ``wilson_interval``        — CI for a resolution rate (better than Wald at small n / extreme p)
* ``mcnemar_exact``          — paired test on per-task binary outcomes (primary test)
* ``paired_bootstrap``       — CI + p-value for a difference in any per-task statistic
* ``holm_bonferroni``        — family-wise error control across primary comparisons
* ``pass_at_k``              — unbiased pass@k estimator (Chen et al., 2021)
* ``mcnemar_mde``            — minimum detectable effect for a given number of tasks
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import NormalDist, median

_N = NormalDist()


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float


def wilson_interval(successes: int, n: int, confidence: float = 0.95) -> Interval:
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= successes <= n:
        raise ValueError("successes must be in [0, n]")
    z = _N.inv_cdf(0.5 + confidence / 2)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == n else min(1.0, centre + half)
    return Interval(p, low, high)


def _binom_two_sided(k: int, n: int) -> float:
    """Exact two-sided binomial test p-value against p=0.5."""
    if n == 0:
        return 1.0
    k = min(k, n - k)
    tail: float = sum(math.comb(n, i) for i in range(k + 1)) / float(2**n)
    return min(1.0, 2.0 * tail)


@dataclass(frozen=True)
class McNemarResult:
    n: int
    only_a: int  # A resolved, B not
    only_b: int  # B resolved, A not
    p_value: float

    @property
    def difference(self) -> float:
        """Resolution rate of B minus A."""
        return (self.only_b - self.only_a) / self.n if self.n else 0.0


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> McNemarResult:
    if len(a) != len(b):
        raise ValueError("paired samples must have equal length (same tasks, same order)")
    only_a = sum(1 for x, y in zip(a, b, strict=True) if x and not y)
    only_b = sum(1 for x, y in zip(a, b, strict=True) if y and not x)
    return McNemarResult(len(a), only_a, only_b, _binom_two_sided(only_a, only_a + only_b))


@dataclass(frozen=True)
class BootstrapResult:
    difference: float  # stat(b) - stat(a)
    low: float
    high: float
    p_value: float  # two-sided, from the bootstrap distribution
    n_resamples: int


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs)


def bootstrap_ci(
    values: Sequence[float],
    stat: Callable[[Sequence[float]], float] = _mean,
    *,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> Interval:
    if not values:
        raise ValueError("no values")
    rng = random.Random(seed)
    n = len(values)
    est = stat(values)
    draws = sorted(stat([values[rng.randrange(n)] for _ in range(n)]) for _ in range(n_resamples))
    lo_i = int((1 - confidence) / 2 * n_resamples)
    hi_i = max(lo_i, int((1 + confidence) / 2 * n_resamples) - 1)
    return Interval(est, draws[lo_i], draws[hi_i])


def paired_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    stat: Callable[[Sequence[float]], float] = _mean,
    *,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> BootstrapResult:
    """Resample *tasks* (pairs) with replacement; preserves within-task correlation."""
    if len(a) != len(b) or not a:
        raise ValueError("paired samples must be non-empty and of equal length")
    rng = random.Random(seed)
    n = len(a)
    observed = stat(b) - stat(a)
    diffs = []
    for _ in range(n_resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(stat([b[i] for i in idx]) - stat([a[i] for i in idx]))
    diffs.sort()
    lo_i = int((1 - confidence) / 2 * n_resamples)
    hi_i = max(lo_i, int((1 + confidence) / 2 * n_resamples) - 1)
    # Two-sided p: how often the bootstrap distribution crosses zero.
    below = sum(1 for d in diffs if d <= 0) / n_resamples
    above = sum(1 for d in diffs if d >= 0) / n_resamples
    p = min(1.0, 2 * min(below, above))
    return BootstrapResult(observed, diffs[lo_i], diffs[hi_i], p, n_resamples)


def holm_bonferroni(
    pvalues: dict[str, float], alpha: float = 0.05
) -> dict[str, tuple[float, bool]]:
    """Return {name: (adjusted_p, reject)} with Holm's step-down procedure."""
    items = sorted(pvalues.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    out: dict[str, tuple[float, bool]] = {}
    running = 0.0
    still_rejecting = True
    for i, (name, p) in enumerate(items):
        adj = min(1.0, max(running, (m - i) * p))
        running = adj
        reject = still_rejecting and adj <= alpha
        still_rejecting = reject
        out[name] = (adj, reject)
    return out


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator: probability that at least one of k samples (of n, c correct) passes."""
    if not 0 <= c <= n or k <= 0 or k > n:
        raise ValueError("require 0 <= c <= n and 0 < k <= n")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def mcnemar_power(n: int, delta: float, discordance: float, alpha: float = 0.05) -> float:
    """Approximate power (Connor 1987) to detect a rate difference ``delta`` with n paired tasks
    when a fraction ``discordance`` of tasks have different outcomes under A and B."""
    if not 0 < discordance <= 1 or not 0 < abs(delta) <= discordance:
        return 0.0
    z_a = _N.inv_cdf(1 - alpha / 2)
    num = abs(delta) * math.sqrt(n) - z_a * math.sqrt(discordance)
    return _N.cdf(num / math.sqrt(discordance - delta * delta))


def mcnemar_mde(n: int, discordance: float, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest |difference in resolution rate| detectable with the given power."""
    lo, hi = 1e-6, discordance
    if mcnemar_power(n, hi, discordance, alpha) < power:
        return math.inf
    for _ in range(80):
        mid = (lo + hi) / 2
        if mcnemar_power(n, mid, discordance, alpha) >= power:
            hi = mid
        else:
            lo = mid
    return hi


def iqr(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        raise ValueError("no values")
    s = sorted(values)

    def q(p: float) -> float:
        pos = p * (len(s) - 1)
        lo = math.floor(pos)
        hi = math.ceil(pos)
        return s[lo] + (s[hi] - s[lo]) * (pos - lo)

    return q(0.25), q(0.75)


__all__ = [
    "BootstrapResult",
    "Interval",
    "McNemarResult",
    "bootstrap_ci",
    "holm_bonferroni",
    "iqr",
    "mcnemar_exact",
    "mcnemar_mde",
    "mcnemar_power",
    "median",
    "paired_bootstrap",
    "pass_at_k",
    "wilson_interval",
]
