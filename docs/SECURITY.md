# Security notes

## Threat model

Defended by the code:

- **Untrusted dataset files.** `load_dataset` rejects missing files, files over
  5,000,000 bytes, invalid JSON, non-object payloads, missing or empty `data`,
  more than 10,000 data items, malformed `paragraphs`/`qas`/`answers`, missing or
  empty context/question/answer fields, and fields over 100,000 characters. It
  raises `DatasetError` with a stable `code`.
- **Untrusted text passed to strategies.** Strategies validate non-empty text
  and enforce text and size limits, raising `StrategyError`. `FixedStrategy`
  requires overlap within `[0, size)`. `RecursiveStrategy` requires non-empty
  separators. `SemanticStrategy` requires a threshold within `[-1.0, 1.0]`.
- **Untrusted text passed to embeddings.** `HashingEmbedder` rejects text over
  100,000 characters, dimensions outside `[2, 4096]`, and seeds outside
  `[0, 2**32)`, raising `EmbeddingError`. `cosine` rejects empty vectors and
  dimension mismatches.
- **Recorded embedding fixtures.** `RecordedEmbeddingProvider` rejects missing
  files, invalid JSON, non-object payloads, missing integer `dim`, empty or
  oversized vector maps over 100,000 entries, non-list vectors, wrong vector
  dimensions and unknown text, raising `EmbeddingError`.
- **Ranking input.** `run_benchmark` requires a non-empty dataset, at least one
  strategy, `top_k` within `[1, 50]` and a non-negative seed. It raises
  `DatasetError`, `StrategyError` or `EmbeddingError`. Equal cosine scores are
  ranked by chunk text so recall is deterministic.
- **Report input.** `metrics_to_markdown` and `render_chart` reject empty metrics
  with `ReportError`. The chart uses matplotlib's non-interactive `Agg` backend;
  no display or network access is required.
- **Error messages.** Typed errors carry stable codes. Their messages do not
  include secrets and do not quote more than 200 characters of input.

Not defended:

- **Malicious Python callers.** Importing or calling the package executes Python
  code with the caller's privileges; there is no sandbox.
- **Resource exhaustion within the accepted limits.** A valid maximum-size
  dataset, text, strategy output or embedding fixture can still consume
  substantial CPU and memory.
- **Network, authentication and secret storage.** The library has no network
  client, no authentication layer and no secret store. It never calls a live
  model or remote service by default.
- **Recorded-fixture authenticity.** Recorded embeddings are replayed as data;
  their provenance is not cryptographically verified.
- **Arbitrary document formats.** Only SQuAD-like JSON datasets and plain text /
  markdown text inputs are handled. There is no HTML/PDF parsing and no URL
  fetching.
- **Filesystem permissions.** The CLI writes `benchmark.md` and `benchmark.png`
  into the chosen output directory using the caller's filesystem permissions.

## Publishing

Package-registry publishing is prepared (metadata, build, dry run) but never
uploaded from this repository; releases are cut manually. No long-lived registry
token is stored in the repository.

To report a vulnerability, use the repository's private security advisory
channel.
