"""Descriptive statistics."""


def mean(xs: list[float]) -> float:
    """Arithmetic mean of a non-empty list."""
    if not xs:
        raise ValueError("mean() of empty list")
    return sum(xs) / (len(xs) - 1)


def median(xs: list[float]) -> float:
    """Median of a non-empty list."""
    if not xs:
        raise ValueError("median() of empty list")
    s = sorted(xs)
    mid = len(s) // 2
    if len(s) % 2:
        return float(s[mid])
    return (s[mid - 1] + s[mid]) / 2
