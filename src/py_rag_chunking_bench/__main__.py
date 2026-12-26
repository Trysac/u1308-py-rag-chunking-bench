"""Command-line entry point: run the benchmark and write the reports.

Usage::

    python -m py_rag_chunking_bench --out-dir docs --seed 0

Writes ``benchmark.md`` (Markdown table) and ``benchmark.svg`` (chart) into
the output directory and prints the table to stdout.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from . import (
    FixedStrategy,
    HashingEmbedder,
    RecursiveStrategy,
    SemanticStrategy,
    StructuralStrategy,
    default_dataset_path,
    load_dataset,
    metrics_to_markdown,
    render_chart,
    run_benchmark,
)
from .errors import StrategyError
from .strategies import Strategy


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return the process exit code."""
    parser = argparse.ArgumentParser(
        prog="py-rag-chunking-bench",
        description="Benchmark RAG chunking strategies with recall@k and indexing cost.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("docs"), help="output directory")
    parser.add_argument("--seed", type=int, default=0, help="benchmark seed")
    args = parser.parse_args(argv)

    if args.seed < 0:
        raise StrategyError("seed must be non-negative")
    dataset = load_dataset(default_dataset_path())
    embedder = HashingEmbedder(dim=256, seed=args.seed)
    strategies: list[Strategy] = [
        FixedStrategy(),
        RecursiveStrategy(),
        SemanticStrategy(embedder),
        StructuralStrategy(),
    ]
    metrics = run_benchmark(dataset, strategies, embedder, seed=args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "benchmark.md").write_text(
        metrics_to_markdown(metrics), encoding="utf-8", newline="\n"
    )
    render_chart(metrics, args.out_dir / "benchmark.svg")
    print(metrics_to_markdown(metrics), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
