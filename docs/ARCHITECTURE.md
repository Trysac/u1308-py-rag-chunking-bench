# Architecture

## Overview

`py-rag-chunking-bench` is a reproducible benchmark of RAG chunking
strategies. It is a pure-Python library with a single runtime dependency
(matplotlib, used only to render the PNG chart) and no network access
anywhere.

## Module map

| Module | Responsibility |
| --- | --- |
| `errors.py` | `BenchmarkError` base with a stable machine-readable `code`, plus `DatasetError`, `StrategyError`, `EmbeddingError`, `ReportError`. |
| `strategies.py` | `Chunk` and the `Strategy` protocol; `FixedStrategy`, `RecursiveStrategy`, `SemanticStrategy`, `StructuralStrategy`. Pure functions of `(text, parameters)`. |
| `embeddings.py` | `HashingEmbedder` (deterministic, seeded SHA-256 word hashing, L2-normalised), `RecordedEmbeddingProvider` (replays recorded real-provider embeddings), `cosine`. |
| `dataset.py` | `QAPair` and SQuAD-like JSON loading with size limits; bundled CC0 snapshot. |
| `benchmark.py` | `run_benchmark`: chunks each context, ranks chunks by cosine similarity to the question, counts a hit when a gold answer appears in the top-k chunk texts; produces `StrategyMetrics` (recall@1, recall@5, chunks, tokens). |
| `report.py` | `metrics_to_markdown` and `render_chart` (matplotlib `Agg` backend, imported lazily). |
| `__main__.py` | CLI: `python -m py_rag_chunking_bench --out-dir docs --seed 0`. |

## Decisions

- **Deterministic by default.** The default embedder is the seeded
  `HashingEmbedder`; every strategy is a pure function, so the same seed gives
  byte-identical metrics across runs and machines. A test asserts this.
- **Recorded embeddings for the real-provider path.** The optional real
  embedding provider is exercised in tests through
  `RecordedEmbeddingProvider` and a committed fixture; no test ever calls a
  live model or remote service.
- **Chart generated at runtime.** Binary PNG assets are not committed to the
  repository; `python -m py_rag_chunking_bench` writes `docs/benchmark.png`
  (linked from the README) and `docs/benchmark.md` on demand.
- **Size limits everywhere.** Text inputs, chunk sizes, embedding dimensions,
  dataset bytes/items/fields and recorded-embedding entries all have named
  limits enforced with the library's typed errors; recursive splitting has a
  depth limit.
- **Dataset provenance.** The bundled snapshot is authored for this project in
  the SQuAD v1.1 JSON shape and dedicated to the public domain (CC0-1.0); the
  file records its `source` and `licence` itself.
- **Tie-breaking.** Chunks with equal cosine similarity are ranked by text so
  the ranking, and therefore recall, is fully deterministic.
