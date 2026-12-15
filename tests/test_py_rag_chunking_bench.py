"""Behavior tests for the public API of py_rag_chunking_bench."""

from __future__ import annotations

import pytest

import py_rag_chunking_bench


def test_normalize_trims_and_lowercases() -> None:
    assert py_rag_chunking_bench.normalize("  Hello World ") == "hello world"


@pytest.mark.parametrize("value", ["", "   ", "\t\n"])
def test_normalize_rejects_blank_input(value: str) -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        py_rag_chunking_bench.normalize(value)


def test_version_is_semver() -> None:
    parts = py_rag_chunking_bench.__version__.split(".")
    assert len(parts) == 3
    assert all(part.isdigit() for part in parts)
