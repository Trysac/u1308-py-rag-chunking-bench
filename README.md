# py-rag-chunking-bench

[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Reproducible benchmark of RAG chunking strategies with recall@k and indexing
cost on a public QA dataset.

Chunking choices change RAG quality a lot, but comparisons are anecdotal and
not reproducible. This benchmark runs fixed, recursive, semantic and structural
chunking on a small committed QA snapshot with a seed and reports recall@1,
recall@5 and indexing cost (chunks, tokens) per strategy. The default embedding
is a deterministic local hashing embedder, so the same seed gives identical
results across runs and machines. The benchmark does not call a live model or a
remote service.

## Strategies

| Strategy | Behaviour |
| --- | --- |
| `fixed` | Consecutive character windows of a given size with optional overlap. |
| `recursive` | Largest separator first (blank line, line, sentence, space). |
| `semantic` | New chunk where neighbouring sentences are dissimilar under an embedding threshold. |
| `structural` | Split at markdown headings; long sections fall back to paragraph grouping. |

All four implement the `Strategy` protocol: `name: str` and
`chunk(text) -> tuple[Chunk, ...]`. `Chunk` is a frozen dataclass with `text`
and optional `heading`.

## Installation

```bash
uv sync
```

## Usage

```python
from py_rag_chunking_bench import (
    FixedStrategy,
    HashingEmbedder,
    RecursiveStrategy,
    SemanticStrategy,
    StructuralStrategy,
    default_dataset_path,
    load_dataset,
    run_benchmark,
)

dataset = load_dataset(default_dataset_path())
embedder = HashingEmbedder(dim=256, seed=0)
strategies = [
    FixedStrategy(),
    RecursiveStrategy(),
    SemanticStrategy(embedder),
    StructuralStrategy(),
]
for m in run_benchmark(dataset, strategies, embedder, seed=0):
    print(m.strategy, m.recall_at_1, m.recall_at_5, m.chunks, m.tokens)
```

`run_benchmark` returns a tuple of `StrategyMetrics` with `strategy`,
`recall_at_1`, `recall_at_5`, `chunks` and `tokens`.

## Results

Run:

```bash
uv run python -m py_rag_chunking_bench --out-dir docs --seed 0
```

The command writes `docs/benchmark.md` (Markdown table) and
`docs/benchmark.svg` (grouped bar chart) and prints the Markdown table. The
table columns are `Strategy`, `recall@1`, `recall@5`, `Chunks`, `Tokens`. This is
the chart for the bundled dataset, which that command reproduces byte for byte:

![recall@1 and recall@5 for each chunking strategy](docs/benchmark.svg)

## Public API

| Name | Contract |
| --- | --- |
| `load_dataset(path)` | Loads a SQuAD-like JSON file and returns `tuple[QAPair, ...]`. Raises `DatasetError`. |
| `default_dataset_path()` | Returns the path of the bundled `data/qa_snapshot.json`. |
| `HashingEmbedder(dim=256, seed=0)` | Deterministic local embedder; `embed(text)` returns a normalised tuple of floats. Raises `EmbeddingError`. |
| `RecordedEmbeddingProvider(path)` | Replays embeddings from a recorded JSON fixture; `embed(text)` raises `EmbeddingError` for unknown text. |
| `cosine(a, b)` | Cosine similarity for two non-empty equal-length vectors. Raises `EmbeddingError`. |
| `FixedStrategy(size, overlap)` | Fixed-size character chunks; overlap must be within `[0, size)`. Raises `StrategyError`. |
| `RecursiveStrategy(separators)` | Recursive splitting; separators must not be empty. Raises `StrategyError`. |
| `SemanticStrategy(embedder, threshold, max_chars)` | Embedding-based sentence grouping; threshold must be within `[-1.0, 1.0]`. Raises `StrategyError`. |
| `StructuralStrategy(max_chars)` | Markdown-heading sections with paragraph fallback. Raises `StrategyError`. |
| `run_benchmark(dataset, strategies, embedder, *, seed=0, top_k=5)` | Runs every strategy and returns `tuple[StrategyMetrics, ...]`. Raises `DatasetError`, `StrategyError` or `EmbeddingError`. |
| `metrics_to_markdown(metrics)` | Renders the Markdown table. Raises `ReportError` when metrics are empty. |
| `render_chart(metrics, path)` | Writes an SVG chart. Raises `ReportError` when metrics are empty. |

All errors derive from `BenchmarkError` and carry a stable machine-readable
`code`. Named limits enforced by the code include: dataset file size
5,000,000 bytes; 10,000 dataset data items; 100,000 characters per dataset
field and embedding text; embedding dimension `[2, 4096]`; hashing seed
`[0, 2**32)`; 100,000 recorded embedding entries; benchmark `top_k` `[1, 50]`;
fixed overlap `[0, size)`; semantic threshold `[-1.0, 1.0]`. Strategy inputs are
validated for non-empty text and size limits.

## Dataset

The bundled snapshot (`src/py_rag_chunking_bench/data/qa_snapshot.json`) uses
the SQuAD v1.1 JSON shape (`data` -> `paragraphs` -> `qas`). It was authored for
this project and is dedicated to the public domain under **CC0-1.0**; the file
records its `source` and `licence` fields itself. Any SQuAD-like dataset can be
passed to `load_dataset(path)` instead.

## Optional real embedding provider

Implement the `EmbeddingProvider` protocol (`dim` plus
`embed(text) -> tuple[float, ...]`) to plug a real embedding model.
`RecordedEmbeddingProvider` replays embeddings recorded from a real provider so
tests exercise that path without network access. The fixture is a JSON object
with `provider`, integer `dim` and a `vectors` map from text to a list of floats.

## How to verify

```bash
uv sync
uv run python scripts/check.py
uv run pytest --cov=py_rag_chunking_bench
uv run python -m py_rag_chunking_bench --out-dir docs --seed 0
```

`scripts/check.py` runs the local gates. The last command regenerates
`docs/benchmark.md` and `docs/benchmark.svg`. Everything runs offline; no test
calls a live model or remote service.

## Publishing

Package-registry publishing is prepared (metadata, `uv build`, twine/`uv publish
dry-run`) but never uploaded from this repository; releases are cut manually.

## Security

See [docs/SECURITY.md](docs/SECURITY.md) for the threat model and enforced
limits.

## License

MIT - see [LICENSE](LICENSE).
