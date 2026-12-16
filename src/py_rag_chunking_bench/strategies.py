"""Chunking strategies sharing one interface.

Every strategy is a pure function of ``(text, parameters)``: no randomness,
no clock, no I/O, so the same input always produces the same chunks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from .embeddings import EmbeddingProvider, cosine
from .errors import StrategyError

MAX_TEXT_CHARS = 200_000
MAX_CHUNK_SIZE = 8_192
MAX_DEPTH = 12


@dataclass(frozen=True)
class Chunk:
    """A piece of text produced by a chunking strategy."""

    text: str
    heading: str = ""


class Strategy(Protocol):
    """Common interface implemented by every chunking strategy."""

    name: str

    def chunk(self, text: str) -> tuple[Chunk, ...]:
        """Split ``text`` into chunks."""
        ...


def _validate_text(text: str) -> None:
    if not text.strip():
        raise StrategyError("text must not be empty")
    if len(text) > MAX_TEXT_CHARS:
        raise StrategyError(f"text exceeds the {MAX_TEXT_CHARS} character limit")


def _validate_size(size: int, label: str) -> None:
    if not 1 <= size <= MAX_CHUNK_SIZE:
        raise StrategyError(f"{label} must be within [1, {MAX_CHUNK_SIZE}]")


class FixedStrategy:
    """Cut text into consecutive windows of ``size`` characters with overlap."""

    name = "fixed"

    def __init__(self, *, size: int = 400, overlap: int = 50) -> None:
        _validate_size(size, "size")
        if not 0 <= overlap < size:
            raise StrategyError("overlap must be within [0, size)")
        self._size = size
        self._overlap = overlap

    def chunk(self, text: str) -> tuple[Chunk, ...]:
        _validate_text(text)
        step = self._size - self._overlap
        chunks: list[Chunk] = []
        start = 0
        while start < len(text):
            piece = text[start : start + self._size]
            if piece.strip():
                chunks.append(Chunk(piece))
            if start + self._size >= len(text):
                break
            start += step
        return tuple(chunks) if chunks else (Chunk(text.strip()),)


def _recursive_split(
    text: str, separators: tuple[str, ...], size: int, depth: int = 0
) -> list[str]:
    if len(text) <= size:
        return [text]
    if depth >= MAX_DEPTH or not separators:
        return [text[start : start + size] for start in range(0, len(text), size)]
    head, rest = separators[0], separators[1:]
    pieces: list[str] = []
    for piece in text.split(head) if head else list(text):
        if piece:
            pieces.extend(_recursive_split(piece, rest, size, depth + 1))
    return pieces


def _merge(pieces: list[str], size: int) -> list[str]:
    merged: list[str] = []
    current = ""
    for piece in pieces:
        if not piece:
            continue
        candidate = f"{current} {piece}" if current else piece
        if len(candidate) <= size or not current:
            current = candidate
        else:
            merged.append(current)
            current = piece
    if current:
        merged.append(current)
    return merged


class RecursiveStrategy:
    """Split with the largest separator first, falling back to smaller ones."""

    name = "recursive"

    def __init__(
        self,
        *,
        size: int = 400,
        separators: tuple[str, ...] = ("\n\n", "\n", ". ", " "),
    ) -> None:
        _validate_size(size, "size")
        if not separators:
            raise StrategyError("separators must not be empty")
        self._size = size
        self._separators = separators

    def chunk(self, text: str) -> tuple[Chunk, ...]:
        _validate_text(text)
        pieces = _recursive_split(text, self._separators, self._size)
        merged = _merge(pieces, self._size)
        chunks = tuple(Chunk(piece) for piece in merged if piece.strip())
        return chunks if chunks else (Chunk(text.strip()),)


_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


class SemanticStrategy:
    """Start a new chunk where neighbouring sentences are dissimilar."""

    name = "semantic"

    def __init__(
        self,
        embedder: EmbeddingProvider,
        *,
        threshold: float = 0.3,
        max_chars: int = 600,
    ) -> None:
        if not -1.0 <= threshold <= 1.0:
            raise StrategyError("threshold must be within [-1.0, 1.0]")
        _validate_size(max_chars, "max_chars")
        self._embedder = embedder
        self._threshold = threshold
        self._max_chars = max_chars

    def chunk(self, text: str) -> tuple[Chunk, ...]:
        _validate_text(text)
        sentences = [sentence for sentence in _SENTENCE_RE.split(text) if sentence.strip()]
        if len(sentences) <= 1:
            return (Chunk(text.strip()),)
        vectors = [self._embedder.embed(sentence) for sentence in sentences]
        groups: list[list[str]] = [[sentences[0]]]
        for index in range(1, len(sentences)):
            sentence = sentences[index]
            current = groups[-1]
            similarity = cosine(vectors[index - 1], vectors[index])
            joined = " ".join(current)
            if similarity < self._threshold or len(joined) + len(sentence) + 1 > self._max_chars:
                groups.append([sentence])
            else:
                current.append(sentence)
        chunks = tuple(Chunk(" ".join(group)) for group in groups if " ".join(group).strip())
        return chunks if chunks else (Chunk(text.strip()),)


_HEADING_RE = re.compile(r"^#{1,6}[ \t]+.*$", re.MULTILINE)
_PARAGRAPH_RE = re.compile(r"\n\s*\n")


class StructuralStrategy:
    """Split documents at markdown headings, keeping sections under a limit."""

    name = "structural"

    def __init__(self, *, max_chars: int = 600) -> None:
        _validate_size(max_chars, "max_chars")
        self._max_chars = max_chars

    def chunk(self, text: str) -> tuple[Chunk, ...]:
        _validate_text(text)
        matches = list(_HEADING_RE.finditer(text))
        sections: list[tuple[str, str]] = []
        if not matches:
            sections.append(("", text))
        else:
            first = matches[0]
            if first.start() > 0 and text[: first.start()].strip():
                sections.append(("", text[: first.start()]))
            for index, match in enumerate(matches):
                end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
                sections.append((match.group(0).strip(), text[match.start() : end]))
        chunks: list[Chunk] = []
        for heading, body in sections:
            paragraphs = [p for p in _PARAGRAPH_RE.split(body) if p.strip()]
            current = ""
            for paragraph in paragraphs:
                candidate = f"{current}\n\n{paragraph}" if current else paragraph
                if len(candidate) <= self._max_chars or not current:
                    current = candidate
                else:
                    chunks.append(Chunk(current.strip(), heading))
                    current = paragraph
            if current.strip():
                chunks.append(Chunk(current.strip(), heading))
        return tuple(chunks)
