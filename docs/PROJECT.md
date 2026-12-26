# Project record

## Objective

Reproducible benchmark of RAG chunking strategies with recall@k and indexing
cost on a public QA dataset. The package runs fixed, recursive, semantic and
structural chunking behind one `Strategy` protocol, uses a deterministic seeded
hashing embedder by default, and reports recall@1, recall@5, chunks and tokens
per strategy. The same seed must give identical results across runs.

## Scope

- In scope: the public API exported by `py_rag_chunking_bench` and documented in
  [README.md](../README.md): dataset loading, the four strategies, the hashing
  embedder, recorded-embedding replay, cosine similarity, benchmark execution,
  Markdown table rendering, SVG chart rendering and the command-line entry point.
- In scope: a small public QA snapshot committed with its `source` and `licence`
  fields, authored for this project in the SQuAD v1.1 JSON shape and dedicated
  to CC0-1.0.
- In scope: offline tests for the four strategies on small texts, deterministic
  same-seed benchmark results, and the optional real-provider path through
  recorded embeddings.
- In scope: Markdown table and SVG chart output for recall@1, recall@5 and
  indexing cost (chunks, tokens).

## Out of scope

- Calling a live model or any remote service from the library, CLI or tests.
- Downloading datasets or model weights at benchmark time.
- Providing a vector database, document ingestion pipeline, HTML/PDF parsing or
  a generation/answering system.
- Verifying the authenticity of recorded embeddings; the recorded provider only
  replays the committed fixture.
- Uploading packages to a registry from this repository; publishing is prepared
  but releases are cut manually.
- Service-backed test tiers for Redis, Kafka or PostgreSQL; this utility does
  not require those services.

## Timeline

The provided source bundle does not record dated project events.

## Effort metrics

Measured values only; a value that has not been measured stays "pending measurement".

| Metric | Value |
|---|---|
| Tokens (input / output) | 2315672 / 101355 |
| Hours (human) | pending measurement |
| Cost (USD) | 1.3688 |

## Factory run u1308 (measured from API usage)

| Date (UTC) | Phase | Model | Batch | Input | Output | Cache write | Cache read | Cost (USD) |
|---|---|---|---|---|---|---|---|---|
| 2026-12-15 | generation | glm-5.3 | yes | 3791 | 30211 | 0 | 0 | 0.1382 |
| 2026-12-15 | fix-1 | glm-5.3 | no | 65518 | 5440 | 0 | 142656 | 0.1528 |
| 2026-12-15 | fix-2 | glm-5.3 | no | 461046 | 29300 | 0 | 708992 | 0.9587 |
| 2026-12-15 | audit | deepseek-v4.1-flash-1017 | no | 153706 | 22780 | 0 | 696320 | 0.0776 |
| 2026-12-15 | docs | deepseek-v4.1-flash-1017 | no | 83643 | 13624 | 0 | 0 | 0.0414 |

Total: $1.3688. Prices: huawei line, as measured by its adapter. Providers serve the current version of each model id, so the date tells which version answered; versions, launch stages and price sources per line are in the factory's model register (docs/MODELS.md).

### Run summary

| Field | Value |
|---|---|
| Configuration | config-2 |
| Generation model | glm-5.3 |
| Generation effort | low |
| Fix rounds | 0 |
| Elapsed (queue to ready) | 309.2 min |

| Round | Gate results |
|---|---|
| 0 | lint failed, lint ok, format ok, types ok, security ok, semgrep ok, conformance ok, tests ok, docs ok, secrets ok, audit ok, osv ok |
| 1 | lint ok, format ok, types ok, security ok, semgrep ok, conformance ok, tests ok, docs ok, secrets ok, audit ok, osv failed |
| 2 | lint ok, format ok, types ok, security ok, semgrep ok, conformance ok, tests ok, docs ok, secrets ok, audit ok, osv failed |
| 3 | run by hand on 2026-12-26, on Linux: every gate ok |
