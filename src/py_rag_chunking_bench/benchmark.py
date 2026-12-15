"""Reproducible benchmark runner.

For every strategy the corpus of each QA pair is chunked, chunks are ranked
against the question embedding by cosine similarity and a hit is counted when
a gold answer appears in one of the top-k chunk texts (case-insensitive).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .dataset import QAPair
from .embeddings import EmbeddingProvider, cosine
from .errors import DatasetError, EmbeddingError, StrategyError
from .strategies import Strategy

MAX_TOP_K = 50


@dataclass(frozen=True)
class StrategyMetrics:
    """Benchmark results for one chunking strategy."""

    strategy: str
    recall_at_1: float
    recall_at_5: float
    chunks: int
    tokens: int


def _tokens(text: str) -> int:
    return len(text.split())


def _answer_hit(answers: tuple[str, ...], top_chunks: Sequence[str]) -> bool:
    haystack = " ".join(top_chunks).lower()
    return any(answer.lower() in haystack for answer in answers if answer.strip())


def run_benchmark(
    dataset: Sequence[QAPair],
    strategies: Sequence[Strategy],
    embedder: EmbeddingProvider,
    *,
    seed: int = 0,
    top_k: int = 5,
) -> tuple[StrategyMetrics, ...]:
    """Run every strategy on ``dataset`` and return its metrics.

    The result depends only on the inputs and ``seed``; the same seed gives
    identical results across runs.

    Raises:
        DatasetError: if the dataset is empty.
        StrategyError: if no strategy is given, parameters are invalid or a
            strategy produces no chunks.
    """
    if not dataset:
        raise DatasetError("dataset must contain at least one question")
    if not strategies:
        raise StrategyError("at least one strategy is required")
    if not 1 <= top_k <= MAX_TOP_K:
        raise StrategyError(f"top_k must be within [1, {MAX_TOP_K}]")
    if seed < 0:
        raise StrategyError("seed must be non-negative")
    metrics: list[StrategyMetrics] = []
    total = len(dataset)
    for strategy in strategies:
        recall_1 = 0
        recall_5 = 0
        total_chunks = 0
        total_tokens = 0
        for qa in dataset:
            chunks = strategy.chunk(qa.context)
            if not chunks:
                raise StrategyError(f"strategy {strategy.name!r} produced no chunks")
            total_chunks += len(chunks)
            total_tokens += sum(_tokens(chunk.text) for chunk in chunks)
            question_vector = embedder.embed(qa.question)
            if len(question_vector) != embedder.dim:
                raise EmbeddingError("embedding dimension does not match the provider dim")
            scored = sorted(
                (
                    (cosine(question_vector, embedder.embed(chunk.text)), chunk.text)
                    for chunk in chunks
                ),
                key=lambda item: (-item[0], item[1]),
            )
            top = [text for _, text in scored[:top_k]]
            if _answer_hit(qa.answers, top[:1]):
                recall_1 += 1
            if _answer_hit(qa.answers, top):
                recall_5 += 1
        metrics.append(
            StrategyMetrics(
                strategy=strategy.name,
                recall_at_1=recall_1 / total,
                recall_at_5=recall_5 / total,
                chunks=total_chunks,
                tokens=total_tokens,
            )
        )
    return tuple(metrics)
