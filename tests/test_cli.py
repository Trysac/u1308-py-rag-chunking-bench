"""Tests for the command-line entry point."""

from __future__ import annotations

from pathlib import Path

import pytest

from py_rag_chunking_bench import StrategyError
from py_rag_chunking_bench.__main__ import main


def test_cli_writes_markdown_and_chart(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["--out-dir", str(tmp_path), "--seed", "0"])
    assert code == 0
    markdown = (tmp_path / "benchmark.md").read_text(encoding="utf-8")
    assert markdown.startswith("| Strategy | recall@1 | recall@5 | Chunks | Tokens |")
    assert "fixed" in markdown
    assert "recursive" in markdown
    assert "semantic" in markdown
    assert "structural" in markdown
    # The files in docs/ are what the README shows: they must be what the code produces today.
    docs = Path(__file__).parents[1] / "docs"
    for name in ("benchmark.md", "benchmark.svg"):
        assert (tmp_path / name).read_bytes() == (docs / name).read_bytes(), name
    assert "recall@1" in capsys.readouterr().out


def test_cli_rejects_negative_seed(tmp_path: Path) -> None:
    with pytest.raises(StrategyError):
        main(["--out-dir", str(tmp_path), "--seed", "-1"])


def test_cli_help_exits_cleanly() -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--help"])
    assert excinfo.value.code == 0


def test_cli_unknown_flag_exits_with_error() -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--nope"])
    assert excinfo.value.code == 2
