"""Tests for Markdown and chart rendering."""

from __future__ import annotations

from pathlib import Path

import pytest

from py_rag_chunking_bench import (
    FixedStrategy,
    HashingEmbedder,
    ReportError,
    StrategyMetrics,
    StructuralStrategy,
    default_dataset_path,
    load_dataset,
    metrics_to_markdown,
    render_chart,
    run_benchmark,
)


def test_markdown_table_format() -> None:
    metrics = (
        StrategyMetrics("fixed", 0.5, 0.875, 24, 2100),
        StrategyMetrics("recursive", 0.625, 1.0, 20, 1900),
    )
    table = metrics_to_markdown(metrics)
    lines = table.strip().splitlines()
    assert lines[0] == "| Strategy | recall@1 | recall@5 | Chunks | Tokens |"
    assert lines[1] == "| --- | --- | --- | --- | --- |"
    assert lines[2] == "| fixed | 0.500 | 0.875 | 24 | 2100 |"
    assert lines[3] == "| recursive | 0.625 | 1.000 | 20 | 1900 |"


def test_markdown_rejects_empty_metrics() -> None:
    with pytest.raises(ReportError):
        metrics_to_markdown(())


def test_render_chart_writes_png(tmp_path: Path) -> None:
    dataset = load_dataset(default_dataset_path())
    embedder = HashingEmbedder(dim=64, seed=0)
    strategies = [FixedStrategy(), StructuralStrategy()]
    metrics = run_benchmark(dataset, strategies, embedder)
    target = tmp_path / "benchmark.png"
    render_chart(metrics, target)
    assert target.is_file()
    assert target.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_render_chart_accepts_string_path(tmp_path: Path) -> None:
    metrics = (StrategyMetrics("fixed", 0.5, 0.9, 10, 100),)
    target = tmp_path / "chart.png"
    render_chart(metrics, str(target))
    assert target.is_file()


def test_render_chart_rejects_empty_metrics(tmp_path: Path) -> None:
    with pytest.raises(ReportError):
        render_chart((), tmp_path / "nope.png")
