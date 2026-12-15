"""Unit tests for the embedding backends."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from py_rag_chunking_bench import (
    EmbeddingError,
    HashingEmbedder,
    RecordedEmbeddingProvider,
    cosine,
)

FIXTURE = Path(__file__).parent / "fixtures" / "recorded_embeddings.json"


def test_hashing_is_deterministic_per_seed() -> None:
    first = HashingEmbedder(dim=64, seed=7).embed("the sky is blue")
    second = HashingEmbedder(dim=64, seed=7).embed("the sky is blue")
    assert first == second


def test_hashing_changes_with_seed() -> None:
    first = HashingEmbedder(dim=64, seed=0).embed("the sky is blue")
    second = HashingEmbedder(dim=64, seed=1).embed("the sky is blue")
    assert first != second


def test_hashing_vector_is_normalized() -> None:
    vector = HashingEmbedder(dim=64, seed=0).embed("some words to hash here")
    assert len(vector) == 64
    assert math.isclose(sum(v * v for v in vector), 1.0, rel_tol=1e-9)


def test_hashing_empty_tokens_returns_zero_vector() -> None:
    vector = HashingEmbedder(dim=8, seed=0).embed("")
    assert vector == (0.0,) * 8


def test_hashing_rejects_invalid_parameters() -> None:
    with pytest.raises(EmbeddingError):
        HashingEmbedder(dim=1)
    with pytest.raises(EmbeddingError):
        HashingEmbedder(dim=64, seed=-1)
    with pytest.raises(EmbeddingError):
        HashingEmbedder(dim=64, seed=2**32)


def test_hashing_rejects_oversized_text() -> None:
    embedder = HashingEmbedder(dim=8, seed=0)
    with pytest.raises(EmbeddingError):
        embedder.embed("a" * 100_001)


def test_cosine_values() -> None:
    assert cosine((1.0, 0.0), (1.0, 0.0)) == pytest.approx(1.0)
    assert cosine((1.0, 0.0), (0.0, 1.0)) == pytest.approx(0.0)
    assert cosine((1.0, 0.0), (-1.0, 0.0)) == pytest.approx(-1.0)
    assert cosine((0.0, 0.0), (1.0, 1.0)) == 0.0


def test_cosine_rejects_mismatched_vectors() -> None:
    with pytest.raises(EmbeddingError):
        cosine((1.0, 0.0), (1.0, 0.0, 0.0))
    with pytest.raises(EmbeddingError):
        cosine((), ())


def test_recorded_provider_replays_fixture(tmp_path: Path) -> None:
    provider = RecordedEmbeddingProvider(FIXTURE)
    assert provider.dim == 4
    assert provider.embed("What colour is the sky?") == (1.0, 0.0, 0.0, 0.0)
    assert provider.embed("What is two plus two?") == (0.0, 1.0, 0.0, 0.0)


def test_recorded_provider_missing_text(tmp_path: Path) -> None:
    provider = RecordedEmbeddingProvider(FIXTURE)
    with pytest.raises(EmbeddingError) as excinfo:
        provider.embed("never recorded text")
    assert excinfo.value.code == "missing_embedding"


def test_recorded_provider_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(EmbeddingError):
        RecordedEmbeddingProvider(tmp_path / "missing.json")


def _write_fixture(tmp_path: Path, payload: object) -> Path:
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_recorded_provider_rejects_invalid_fixtures(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(EmbeddingError):
        RecordedEmbeddingProvider(bad)
    with pytest.raises(EmbeddingError):
        RecordedEmbeddingProvider(_write_fixture(tmp_path, [1, 2]))
    with pytest.raises(EmbeddingError):
        RecordedEmbeddingProvider(_write_fixture(tmp_path, {"dim": "four", "vectors": {}}))
    with pytest.raises(EmbeddingError):
        RecordedEmbeddingProvider(_write_fixture(tmp_path, {"dim": 4, "vectors": {}}))
    with pytest.raises(EmbeddingError):
        RecordedEmbeddingProvider(
            _write_fixture(tmp_path, {"dim": 4, "vectors": {"a": [1.0, 2.0]}})
        )
    with pytest.raises(EmbeddingError):
        RecordedEmbeddingProvider(
            _write_fixture(tmp_path, {"dim": 4, "vectors": {"a": "not a list"}})
        )
