from __future__ import annotations

import math

import pytest

from gemma_swe.evaluation.stats import (
    bootstrap_ci,
    holm_bonferroni,
    iqr,
    mcnemar_exact,
    mcnemar_mde,
    mcnemar_power,
    paired_bootstrap,
    pass_at_k,
    wilson_interval,
)


def test_wilson_known_values() -> None:
    # Reference values (Wilson score, z=1.96)
    ci = wilson_interval(0, 10)
    assert ci.low == 0.0 and ci.high == pytest.approx(0.2775, abs=1e-3)
    ci = wilson_interval(5, 10)
    assert (ci.low, ci.high) == (pytest.approx(0.2366, abs=1e-3), pytest.approx(0.7634, abs=1e-3))


@pytest.mark.parametrize("k,n", [(-1, 5), (6, 5), (0, 0)])
def test_wilson_rejects_bad_input(k: int, n: int) -> None:
    with pytest.raises(ValueError):
        wilson_interval(k, n)


def test_mcnemar_exact() -> None:
    a = [True] * 10 + [False] * 10
    b = [True] * 10 + [True] * 8 + [False] * 2
    r = mcnemar_exact(a, b)
    assert (r.only_a, r.only_b) == (0, 8)
    assert r.p_value == pytest.approx(2 / 2**8)  # exact binomial, two-sided
    assert r.difference == pytest.approx(0.4)
    assert mcnemar_exact(a, a).p_value == 1.0
    with pytest.raises(ValueError, match="equal length"):
        mcnemar_exact(a, b[:-1])


def test_paired_bootstrap_detects_shift_and_is_seeded() -> None:
    a = [0.0] * 30 + [1.0] * 10
    b = [0.0] * 15 + [1.0] * 25
    r1 = paired_bootstrap(a, b, n_resamples=2000, seed=3)
    r2 = paired_bootstrap(a, b, n_resamples=2000, seed=3)
    assert r1 == r2
    assert r1.difference == pytest.approx(0.375)
    assert r1.low > 0 and r1.p_value < 0.01
    null = paired_bootstrap(a, a, n_resamples=500)
    assert null.difference == 0 and null.p_value == 1.0


def test_bootstrap_ci_contains_estimate() -> None:
    ci = bootstrap_ci([1.0, 2.0, 3.0, 4.0, 10.0], n_resamples=1000)
    assert ci.low <= ci.estimate <= ci.high


def test_holm_bonferroni() -> None:
    out = holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.03}, alpha=0.05)
    assert out["a"] == (pytest.approx(0.03), True)
    assert out["c"] == (pytest.approx(0.06), False)
    assert out["b"] == (pytest.approx(0.06), False)  # monotone, step-down stops


def test_pass_at_k() -> None:
    assert pass_at_k(10, 0, 1) == 0.0
    assert pass_at_k(10, 10, 5) == 1.0
    assert pass_at_k(10, 3, 1) == pytest.approx(0.3)
    assert pass_at_k(5, 2, 2) == pytest.approx(1 - math.comb(3, 2) / math.comb(5, 2))
    with pytest.raises(ValueError):
        pass_at_k(3, 4, 1)


def test_power_and_mde_are_consistent() -> None:
    mde = mcnemar_mde(300, 0.2)
    assert 0.05 < mde < 0.08
    assert mcnemar_power(300, mde, 0.2) == pytest.approx(0.8, abs=0.01)
    assert mcnemar_mde(300, 0.2) < mcnemar_mde(100, 0.2)  # more tasks → smaller MDE
    assert mcnemar_mde(3, 0.2) == math.inf


def test_iqr() -> None:
    assert iqr([1, 2, 3, 4, 5]) == (2.0, 4.0)
