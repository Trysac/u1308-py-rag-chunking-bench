"""Typed errors for the benchmark library.

Every error derives from :class:`BenchmarkError` and carries a stable,
machine-readable ``code``. Messages never contain secrets and never quote
more than 200 characters of input.
"""

from __future__ import annotations


class BenchmarkError(Exception):
    """Base error for every failure raised by this library."""

    code: str = "benchmark_error"

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code


class DatasetError(BenchmarkError):
    """Raised when a QA dataset cannot be loaded or is invalid."""

    code = "dataset_error"


class StrategyError(BenchmarkError):
    """Raised when a chunking strategy receives invalid input or parameters."""

    code = "strategy_error"


class EmbeddingError(BenchmarkError):
    """Raised when embedding a text or replaying a recorded embedding fails."""

    code = "embedding_error"


class ReportError(BenchmarkError):
    """Raised when rendering a Markdown report or chart fails."""

    code = "report_error"
