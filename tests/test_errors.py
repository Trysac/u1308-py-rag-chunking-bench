"""Tests for the typed error hierarchy."""

from __future__ import annotations

import pytest

from py_rag_chunking_bench import (
    BenchmarkError,
    DatasetError,
    EmbeddingError,
    ReportError,
    StrategyError,
)


def test_error_codes_are_stable() -> None:
    assert BenchmarkError("x").code == "benchmark_error"
    assert DatasetError("x").code == "dataset_error"
    assert StrategyError("x").code == "strategy_error"
    assert EmbeddingError("x").code == "embedding_error"
    assert ReportError("x").code == "report_error"


def test_code_can_be_overridden() -> None:
    error = BenchmarkError("x", code="custom_code")
    assert error.code == "custom_code"


def test_subclasses_inherit_from_base() -> None:
    for error_cls in (DatasetError, StrategyError, EmbeddingError, ReportError):
        assert issubclass(error_cls, BenchmarkError)
        with pytest.raises(BenchmarkError):
            raise error_cls("boom")
