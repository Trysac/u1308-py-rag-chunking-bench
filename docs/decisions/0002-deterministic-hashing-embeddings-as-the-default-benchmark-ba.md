# Deterministic hashing embeddings as the default benchmark backend

Status: accepted (generated, pending human review)

## Context

The benchmark must reproduce exactly across runs and machines, but real embedding providers depend on a remote service, cost money and drift over time, which would make published comparisons anecdotal again.

## Decision

The default embedding backend is a seeded hashing embedder (SHA-256 keyed by seed, fixed dimension, L2-normalised). All four strategies are pure functions of (text, parameters, seed), so the same seed yields byte-identical metrics. An optional provider interface exists for real embeddings; tests replay recorded embeddings from a committed fixture instead of calling a service. The chart is an SVG file written without a plotting library (changed on 2026-12-26: it was a PNG made with matplotlib).

## Consequences

Recall numbers reflect the benchmark harness, not production embedding quality; users can plug a real provider via the EmbeddingProvider protocol. No network access is needed anywhere, tests are deterministic, and results are auditable from the committed QA snapshot (CC0, SQuAD-like format).
