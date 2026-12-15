"""Deterministic, bounded source selection for the CorvusCode context."""

from __future__ import annotations

import ast
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import PurePosixPath

MAX_CHUNKS = 8
MAX_TRIALS = 48
WINDOW_LINES = 12
MAX_SYMBOL_CHARS = 2048
_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_STOP = frozenset({"a", "an", "the", "of", "to", "in", "and", "for", "is", "this",
                   "with", "what", "how", "please", "explain", "fix", "le", "la",
                   "les", "de", "du", "des", "dans", "une", "un", "et", "pour"})


def _terms(text: str) -> set[str]:
    return set(_WORD.findall(text.casefold())) - _STOP


@dataclass(frozen=True)
class Chunk:
    path: str
    start: int
    end: int
    symbol: str
    content: str
    score: int

    @property
    def key(self) -> str:
        return f"{self.path}:{self.start}-{self.end}"


def _lines(source: str) -> list[str]:
    # Match Python's physical line endings, not Unicode separators in strings.
    return [line for line in re.findall(r"[^\r\n]*(?:\r\n|\r|\n|$)", source) if line]


def _spans(path: str, source: str, lines: list[str]) -> list[tuple[int, int, str]]:
    if PurePosixPath(path).suffix != ".py":
        return []
    try:
        module = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return []
    spans = []
    for node in module.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = min([node.lineno, *(item.lineno for item in node.decorator_list)])
            end = node.end_lineno
            if end is not None and 1 <= start <= end <= len(lines):
                spans.append((start, end, node.name))
    return spans


def _file_chunks(path: str, source: str, terms: set[str]) -> list[Chunk]:
    chunks = []
    lines = _lines(source)
    path_terms = _terms(path)

    def add(start: int, end: int, symbol: str = "") -> None:
        if start > end:
            return
        content = "".join(lines[start - 1:end])
        if not content.strip():
            return
        if len(content) > MAX_SYMBOL_CHARS and start < end:
            for offset in range(start, end + 1, WINDOW_LINES):
                # Further split unusually long windows into individual physical lines.
                last = min(offset + WINDOW_LINES - 1, end)
                if len("".join(lines[offset - 1:last])) > MAX_SYMBOL_CHARS:
                    for line in range(offset, last + 1):
                        add(line, line, symbol)
                else:
                    add(offset, last, symbol)
            return
        if len(content) > MAX_SYMBOL_CHARS:
            return
        score = (4 * len(terms & _terms(symbol)) + 2 * len(terms & path_terms)
                 + len(terms & _terms(content)))
        chunks.append(Chunk(path, start, end, symbol, content, score))

    def windows(start: int, end: int) -> None:
        for offset in range(start, end + 1, WINDOW_LINES):
            add(offset, min(offset + WINDOW_LINES - 1, end))

    cursor = 1
    for start, end, symbol in _spans(path, source, lines):
        # Definitions separated by semicolons or overlapping ranges are not duplicated.
        if start < cursor:
            continue
        windows(cursor, start - 1)
        add(start, end, symbol)
        cursor = end + 1
    windows(cursor, len(lines))
    return chunks


def rank_chunks(sources: dict[str, str], goal: str) -> list[Chunk]:
    """Partition files into nonoverlapping physical line ranges, then rank them."""
    terms = _terms(goal)
    chunks = []

    for path, source in sources.items():
        chunks.extend(_file_chunks(path, source, terms))
    return sorted(chunks, key=lambda chunk: (-chunk.score, chunk.path, chunk.start, chunk.end))


def select_snippets(sources: dict[str, str], goal: str,
                    fits: Callable[[dict[str, str]], bool]) -> tuple[dict[str, str], list[dict]]:
    """Greedily admit complete ranges only when the fully serialized prompt fits."""
    ranked = rank_chunks(sources, goal)
    selected = {}
    metadata = []
    for chunk in ranked[:MAX_TRIALS]:
        if len(selected) == MAX_CHUNKS:
            break
        if chunk.score == 0 and ranked[0].score > 0:
            break
        candidate = {**selected, chunk.key: chunk.content}
        if fits(candidate):
            selected = candidate
            metadata.append({"path": chunk.path, "start_line": chunk.start,
                             "end_line": chunk.end, "symbol": chunk.symbol,
                             "score": chunk.score, "key": chunk.key})
    if not selected:
        raise ValueError("Context budget cannot fit any selected source range")
    return selected, metadata
