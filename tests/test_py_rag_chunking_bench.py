"""Package-level tests: exports, version and the public API surface."""

from __future__ import annotations

import py_rag_chunking_bench as pkg


def test_version_is_exported() -> None:
    assert pkg.__version__ == "0.1.0"


def test_all_exports_resolve() -> None:
    for name in pkg.__all__:
        assert hasattr(pkg, name), name


def test_all_is_sorted_and_complete() -> None:
    assert pkg.__all__ == sorted(pkg.__all__)
    expected = {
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
    }
    assert set(pkg.__all__) == expected
