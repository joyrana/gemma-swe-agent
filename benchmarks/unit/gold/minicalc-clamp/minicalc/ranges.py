"""Range helpers."""


def clamp(x: float, lo: float, hi: float) -> float:
    """Limit x to the closed interval [lo, hi]."""
    if lo > hi:
        raise ValueError("lo must be <= hi")
    return max(lo, min(hi, x))
