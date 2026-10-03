"""Padding helpers."""


def pad_left(text: str, width: int, fill: str = " ") -> str:
    """Right-align text in a field of the given width."""
    if len(fill) != 1:
        raise ValueError("fill must be a single character")
    return fill * max(0, width - len(text)) + text
