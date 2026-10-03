"""Lexical retrieval (BM25) over repository files.

Used by prompt-only mode (to pick context files) and to seed the structured explorer.
A deterministic, dependency-free baseline retriever is a deliberate research choice:
retrieval quality is held constant across ablations, so measured differences come from the
model and agent structure, not from a learned retriever.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from gemma_swe.environment.repository import Workspace
from gemma_swe.tools.base import ToolError
from gemma_swe.tools.filesystem import iter_files, read_text

_WORD = re.compile(r"[A-Za-z][A-Za-z0-9]*")
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_STOP = frozenset(
    (
        "the a an and or of to in is it for on with be this that as are was not by at from "
        "self def return import if else none true false"
    ).split()
)
CODE_SUFFIXES = (
    ".py",
    ".pyi",
    ".js",
    ".ts",
    ".tsx",
    ".java",
    ".go",
    ".rs",
    ".rb",
    ".c",
    ".cc",
    ".cpp",
    ".h",
    ".hpp",
    ".cs",
    ".php",
    ".kt",
    ".scala",
    ".md",
    ".rst",
    ".txt",
    ".toml",
    ".cfg",
    ".ini",
    ".yaml",
    ".yml",
    ".json",
)


def tokenize(text: str) -> list[str]:
    out: list[str] = []
    for word in _WORD.findall(text):
        for piece in _CAMEL.sub(" ", word).replace("_", " ").split():
            token = piece.lower()
            if len(token) > 1 and token not in _STOP:
                out.append(token)
    return out


@dataclass(frozen=True)
class RetrievedFile:
    path: str
    score: float


class BM25:
    def __init__(self, docs: dict[str, list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.tf = {d: Counter(toks) for d, toks in docs.items()}
        self.len = {d: len(toks) for d, toks in docs.items()}
        self.avgdl = (sum(self.len.values()) / len(docs)) if docs else 0.0
        df: Counter[str] = Counter()
        for toks in docs.values():
            df.update(set(toks))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def score(self, query: list[str]) -> list[tuple[str, float]]:
        scores: list[tuple[str, float]] = []
        for doc, tf in self.tf.items():
            s = 0.0
            norm = self.k1 * (1 - self.b + self.b * self.len[doc] / (self.avgdl or 1))
            for term in query:
                f = tf.get(term, 0)
                if f:
                    s += self.idf.get(term, 0.0) * f * (self.k1 + 1) / (f + norm)
            if s > 0:
                scores.append((doc, s))
        # Ties broken by path for determinism.
        return sorted(scores, key=lambda x: (-x[1], x[0]))


def retrieve_files(
    ws: Workspace, query: str, *, top_k: int = 5, exclude_tests: bool = False
) -> list[RetrievedFile]:
    docs: dict[str, list[str]] = {}
    for path in iter_files(ws):
        rel = ws.relative(path)
        if not rel.endswith(CODE_SUFFIXES) or rel.startswith(ws.scratch_dir):
            continue
        if exclude_tests and ("test" in rel.split("/")[-1] or "/tests/" in f"/{rel}"):
            continue
        try:
            text = read_text(path)
        except ToolError:
            continue
        # Path tokens are repeated so file names weigh more than incidental body matches.
        docs[rel] = tokenize(rel) * 3 + tokenize(text)
    if not docs:
        return []
    ranked = BM25(docs).score(tokenize(query))
    return [RetrievedFile(path=p, score=round(s, 4)) for p, s in ranked[:top_k]]
