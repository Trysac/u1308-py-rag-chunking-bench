"""Tests for the benchmark runner, including determinism and error paths."""

from __future__ import annotations

from pathlib import Path

import pytest

from py_rag_chunking_bench import (
    DatasetError,
    FixedStrategy,
    HashingEmbedder,
    QAPair,
    RecordedEmbeddingProvider,
    RecursiveStrategy,
    SemanticStrategy,
    StrategyError,
    StructuralStrategy,
    default_dataset_path,
    load_dataset,
    run_benchmark,
)

FIXTURE = Path(__file__).parent / "fixtures" / "recorded_embeddings.json"


def _strategies(embedder: HashingEmbedder) -> list[object]:
    return [
        FixedStrategy(),
        RecursiveStrategy(),
        SemanticStrategy(embedder),
        StructuralStrategy(),
    ]


def test_benchmark_runs_all_four_strategies() -> None:
    dataset = load_dataset(default_dataset_path())
    embedder = HashingEmbedder(dim=256, seed=0)
    metrics = run_benchmark(dataset, _strategies(embedder), embedder, seed=0)
    names = [metric.strategy for metric in metrics]
    assert names == ["fixed", "recursive", "semantic", "structural"]
    for metric in metrics:
        assert 0.0 <= metric.recall_at_1 <= 1.0
        assert 0.0 <= metric.recall_at_5 <= 1.0
        assert metric.recall_at_5 >= metric.recall_at_1
        assert metric.chunks > 0
        assert metric.tokens > 0


def test_same_seed_gives_identical_results() -> None:
    dataset = load_dataset(default_dataset_path())
    first_embedder = HashingEmbedder(dim=256, seed=42)
    second_embedder = HashingEmbedder(dim=256, seed=42)
    first = run_benchmark(dataset, _strategies(first_embedder), first_embedder, seed=42)
    second = run_benchmark(dataset, _strategies(second_embedder), second_embedder, seed=42)
    assert first == second


def test_benchmark_rejects_empty_dataset() -> None:
    embedder = HashingEmbedder(dim=16, seed=0)
    with pytest.raises(DatasetError):
        run_benchmark((), _strategies(embedder), embedder)


def test_benchmark_rejects_empty_strategies() -> None:
    dataset = load_dataset(default_dataset_path())
    embedder = HashingEmbedder(dim=16, seed=0)
    with pytest.raises(StrategyError):
        run_benchmark(dataset, (), embedder)


def test_benchmark_rejects_invalid_top_k_and_seed() -> None:
    dataset = load_dataset(default_dataset_path())
    embedder = HashingEmbedder(dim=16, seed=0)
    strategies = [FixedStrategy()]
    with pytest.raises(StrategyError):
        run_benchmark(dataset, strategies, embedder, top_k=0)
    with pytest.raises(StrategyError):
        run_benchmark(dataset, strategies, embedder, top_k=51)
    with pytest.raises(StrategyError):
        run_benchmark(dataset, strategies, embedder, seed=-1)


def test_benchmark_rejects_strategy_without_chunks() -> None:
    class EmptyStrategy:
        name = "empty"

        def chunk(self, text: str) -> tuple[...]:
            return ()

    dataset = load_dataset(default_dataset_path())
    embedder = HashingEmbedder(dim=16, seed=0)
    with pytest.raises(StrategyError):
        run_benchmark(dataset, [EmptyStrategy()], embedder)


def test_benchmark_rejects_dimension_mismatch() -> None:
    class MismatchEmbedder:
        dim = 3

        def embed(self, text: str) -> tuple[float, ...]:
            return (1.0, 0.0)

    dataset = load_dataset(default_dataset_path())
    with pytest.raises(Exception) as excinfo:
        run_benchmark(dataset, [FixedStrategy()], MismatchEmbedder())
    assert excinfo.value.code in {"embedding_error", "benchmark_error"}


def test_benchmark_with_recorded_provider() -> None:
    """The optional real embedding provider path, replayed from a fixture."""
    provider = RecordedEmbeddingProvider(FIXTURE)
    dataset = (
        QAPair("What colour is the sky?", ("blue",), "The sky is blue. Grass is green."),
        QAPair("What is two plus two?", ("four",), "Two plus two equals four. Maths is exact."),
    )
    metrics = run_benchmark(dataset, [FixedStrategy(size=1000, overlap=0)], provider, seed=0)
    assert len(metrics) == 1
    assert metrics[0].strategy == "fixed"
    assert metrics[0].recall_at_1 == 1.0
    assert metrics[0].recall_at_5 == 1.0
    assert metrics[0].chunks == 2


def test_benchmark_recall_counts_hits_case_insensitively() -> None:
    class SameVectorEmbedder:
        dim = 2

        def embed(self, text: str) -> tuple[float, ...]:
            return (1.0, 0.0)

    dataset = (QAPair("Q?", ("Four",), "one two three four five six seven eight nine ten eleven"),)
    metrics = run_benchmark(dataset, [FixedStrategy(size=20, overlap=0)], SameVectorEmbedder())
    # All chunks tie, so recall@5 sees all of them and finds the answer.
    assert metrics[0].recall_at_5 == 1.0
