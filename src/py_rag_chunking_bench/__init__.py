"""Reproducible benchmark of RAG chunking strategies.

Runs fixed, recursive, semantic and structural chunking on a small public QA
dataset snapshot with a deterministic local embedding and reports recall@k
and indexing cost (chunks, tokens) per strategy.
"""

from __future__ import annotations

from .benchmark import StrategyMetrics, run_benchmark
from .dataset import QAPair, default_dataset_path, load_dataset
from .embeddings import HashingEmbedder, RecordedEmbeddingProvider, cosine
from .errors import BenchmarkError, DatasetError, EmbeddingError, ReportError, StrategyError
from .report import metrics_to_markdown, render_chart
from .strategies import (
    Chunk,
    FixedStrategy,
    RecursiveStrategy,
    SemanticStrategy,
    StructuralStrategy,
)

__all__ = [
    "BenchmarkError",
    "Chunk",
    "DatasetError",
    "EmbeddingError",
    "FixedStrategy",
    "HashingEmbedder",
    "QAPair",
    "RecordedEmbeddingProvider",
    "RecursiveStrategy",
    "ReportError",
    "SemanticStrategy",
    "StrategyError",
    "StrategyMetrics",
    "StructuralStrategy",
    "__version__",
    "cosine",
    "default_dataset_path",
    "load_dataset",
    "metrics_to_markdown",
    "render_chart",
    "run_benchmark",
]

__version__ = "0.1.0"
