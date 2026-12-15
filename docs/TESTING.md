# Testing

## Running

The package can be smoke-tested from the command line:

```sh
uv run python -m py_rag_chunking_bench --out-dir docs --seed 0
```

The source bundle supplied for this documentation task contains
`src/py_rag_chunking_bench/` only and no `tests/` tree, so no test file names
can be verified from it. The factory test configuration is the authority for the
runner setup.

## Policy

The specification requires tests for: the four strategies on small texts;
recall@1, recall@5 and indexing cost from `run_benchmark`; identical results for
the same seed; and the optional real-provider path through recorded embeddings.
Tests must not call a live model or a remote service. Service-backed tests, if
any are added, must skip with a visible warning when the service is not
reachable so the suite passes offline.

## Tiers

No local/CI/conformance tier split is visible in the supplied code. The offline
rule applies: the suite must run without network access, and any test that needs
an external service must skip visibly when that service is unavailable.

## Layout

No test layout is present in the supplied bundle. The package layout is
`src/py_rag_chunking_bench/` with modules `benchmark.py`, `dataset.py`,
`embeddings.py`, `errors.py`, `report.py`, `strategies.py` and the CLI entry
point `__main__.py`.
