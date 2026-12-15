# py-rag-chunking-bench

[![PyPI version](https://img.shields.io/pypi/v/trysac-py-rag-chunking-bench)](https://pypi.org/project/trysac-py-rag-chunking-bench/)
[![License: MIT](https://img.shields.io/pypi/l/trysac-py-rag-chunking-bench)](LICENSE)
[![CI](https://github.com/Trysac/u1308-py-rag-chunking-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/Trysac/u1308-py-rag-chunking-bench/actions/workflows/ci.yml)

Reproducible benchmark of RAG chunking strategies with recall@k and indexing cost on a public QA dataset

## Problem

Describe in two or three sentences the concrete problem this utility solves, who hits it, and what
they do today without it. Replace this paragraph when the first real feature lands.

## Install

```sh
pip install trysac-py-rag-chunking-bench
# or
uv add trysac-py-rag-chunking-bench
```

Requires Python 3.10 or newer. No runtime dependencies.

## Usage

```python
import py_rag_chunking_bench

# normalize() trims surrounding whitespace and lower-cases the text.
print(py_rag_chunking_bench.normalize("  Hello World "))  # -> "hello world"

# Blank input is rejected explicitly instead of returning an empty string.
try:
    py_rag_chunking_bench.normalize("   ")
except ValueError as exc:
    print(f"rejected: {exc}")
```

## Documentation

- [Architecture](docs/ARCHITECTURE.md) and [decisions](docs/decisions/)
- [Testing](docs/TESTING.md) and [security](docs/SECURITY.md)
- [Project record](docs/PROJECT.md) and [stack](docs/STACK.md)
- [Changelog](CHANGELOG.md) and [contributing guide](CONTRIBUTING.md)

## License

[MIT](LICENSE) (c) 2026 Miguel Gomez
