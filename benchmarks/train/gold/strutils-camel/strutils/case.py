"""Identifier case conversion."""

import re


def snake_to_camel(name: str) -> str:
    """'hello_world' -> 'helloWorld'."""
    parts = name.split("_")
    return parts[0] + "".join(p.capitalize() for p in parts[1:])


def camel_to_snake(name: str) -> str:
    """'helloWorld' -> 'hello_world'."""
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()
