"""Embedding backends.

The default backend is a deterministic seeded hashing embedder: the same
seed always produces the same vectors, so benchmark results reproduce
exactly on any machine. :class:`RecordedEmbeddingProvider` replays embeddings
recorded from a real provider, which is how tests exercise the optional real
embedding path without any network access.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from .errors import EmbeddingError

MAX_EMBED_TEXT_CHARS = 100_000
MAX_EMBED_DIM = 4_096
MAX_RECORDED_ENTRIES = 100_000


class EmbeddingProvider(Protocol):
    """Interface every embedding backend implements."""

    dim: int

    def embed(self, text: str) -> tuple[float, ...]:
        """Return the embedding vector for ``text``."""
        ...


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Return the cosine similarity between two vectors."""
    if len(a) != len(b):
        raise EmbeddingError("vectors must have the same dimension")
    if not a:
        raise EmbeddingError("vectors must not be empty")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class HashingEmbedder:
    """Deterministic local embedding based on a seeded word hash.

    Every whitespace token is mapped to one dimension of a fixed-size
    vector with a sign derived from the keyed SHA-256 digest; the vector is
    L2-normalised. No model download and no network access are required.
    """

    def __init__(self, *, dim: int = 256, seed: int = 0) -> None:
        if not 2 <= dim <= MAX_EMBED_DIM:
            raise EmbeddingError(f"dim must be within [2, {MAX_EMBED_DIM}]")
        if not 0 <= seed < 2**32:
            raise EmbeddingError("seed must be within [0, 2**32)")
        self.dim = dim
        self._seed = seed

    def embed(self, text: str) -> tuple[float, ...]:
        """Embed ``text`` deterministically."""
        if len(text) > MAX_EMBED_TEXT_CHARS:
            raise EmbeddingError(f"text exceeds the {MAX_EMBED_TEXT_CHARS} character limit")
        vector = [0.0] * self.dim
        for token in text.lower().split():
            digest = hashlib.sha256(f"{self._seed}:{token}".encode()).digest()
            index = int.from_bytes(digest[:8], "big") % self.dim
            sign = 1.0 if digest[8] & 1 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            return tuple(vector)
        return tuple(value / norm for value in vector)


class RecordedEmbeddingProvider:
    """Replays embeddings recorded from a real embedding provider.

    The fixture is a JSON object ``{"provider": str, "dim": int,
    "vectors": {text: [float, ...]}}``. Tests use this class to exercise the
    optional real-provider code path without calling a live service.
    """

    def __init__(self, path: Path | str) -> None:
        file_path = Path(path)
        if not file_path.is_file():
            raise EmbeddingError("recorded embeddings file not found")
        try:
            payload = json.loads(file_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            raise EmbeddingError("recorded embeddings file is not valid JSON") from exc
        if not isinstance(payload, dict):
            raise EmbeddingError("recorded embeddings must be a JSON object")
        dim = payload.get("dim")
        vectors = payload.get("vectors")
        if not isinstance(dim, int) or not 2 <= dim <= MAX_EMBED_DIM:
            raise EmbeddingError("recorded embeddings must declare an integer dim")
        if not isinstance(vectors, dict) or not vectors:
            raise EmbeddingError("recorded embeddings must contain a non-empty vectors map")
        if len(vectors) > MAX_RECORDED_ENTRIES:
            raise EmbeddingError(f"recorded embeddings exceed {MAX_RECORDED_ENTRIES} entries")
        for text, vector in vectors.items():
            if not isinstance(text, str) or not isinstance(vector, list):
                raise EmbeddingError("recorded vectors must map text to a list of floats")
            if len(vector) != dim:
                raise EmbeddingError("recorded vector has the wrong dimension")
        self.dim = dim
        self._vectors = {text: tuple(vector) for text, vector in vectors.items()}

    def embed(self, text: str) -> tuple[float, ...]:
        """Return the recorded vector for ``text``.

        Raises:
            EmbeddingError: if ``text`` was never recorded.
        """
        vector = self._vectors.get(text)
        if vector is None:
            raise EmbeddingError("no recorded embedding for this text", code="missing_embedding")
        return vector
