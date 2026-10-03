"""Text helpers."""

import re

_NON_WORD = re.compile(r"[^A-Za-z0-9]+")


def slugify(text: str) -> str:
    """Turn 'Hello, World!' into 'hello-world'."""
    return _NON_WORD.sub("-", text).strip("-").lower()


def word_count(text: str) -> int:
    """Number of whitespace-separated words."""
    return len(text.split())
