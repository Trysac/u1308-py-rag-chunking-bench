"""Unit tests for the four chunking strategies."""

from __future__ import annotations

import pytest

from py_rag_chunking_bench import (
    FixedStrategy,
    HashingEmbedder,
    RecursiveStrategy,
    SemanticStrategy,
    StrategyError,
    StructuralStrategy,
)


def test_fixed_cuts_windows_with_overlap() -> None:
    chunks = FixedStrategy(size=20, overlap=5).chunk("a" * 50)
    assert [chunk.text for chunk in chunks] == ["a" * 20, "a" * 20, "a" * 20]
    assert all(chunk.heading == "" for chunk in chunks)


def test_fixed_short_text_is_one_chunk() -> None:
    chunks = FixedStrategy(size=100, overlap=10).chunk("short text")
    assert len(chunks) == 1
    assert chunks[0].text == "short text"


def test_fixed_rejects_invalid_parameters() -> None:
    with pytest.raises(StrategyError):
        FixedStrategy(size=0)
    with pytest.raises(StrategyError):
        FixedStrategy(size=10, overlap=10)
    with pytest.raises(StrategyError):
        FixedStrategy(size=10, overlap=-1)


def test_fixed_rejects_invalid_text() -> None:
    strategy = FixedStrategy(size=100, overlap=0)
    with pytest.raises(StrategyError):
        strategy.chunk("   ")
    with pytest.raises(StrategyError):
        strategy.chunk("a" * 200_001)


def test_recursive_keeps_paragraphs_together() -> None:
    text = "first paragraph is long enough. " * 3 + "\n\n" + "second paragraph here. " * 3
    chunks = RecursiveStrategy(size=100).chunk(text)
    assert len(chunks) == 2
    assert all(len(chunk.text) <= 100 for chunk in chunks)
    assert "first paragraph" in chunks[0].text
    assert "second paragraph" in chunks[1].text


def test_recursive_falls_back_to_hard_splits() -> None:
    chunks = RecursiveStrategy(size=10, separators=("\n\n", " ")).chunk("a" * 45)
    assert len(chunks) == 5
    assert all(len(chunk.text) <= 10 for chunk in chunks)


def test_recursive_single_small_piece() -> None:
    chunks = RecursiveStrategy(size=100).chunk("one small piece")
    assert [chunk.text for chunk in chunks] == ["one small piece"]


def test_recursive_rejects_invalid_parameters() -> None:
    with pytest.raises(StrategyError):
        RecursiveStrategy(size=0)
    with pytest.raises(StrategyError):
        RecursiveStrategy(separators=())
    with pytest.raises(StrategyError):
        RecursiveStrategy().chunk("")


def test_semantic_splits_on_topic_shift() -> None:
    class TopicEmbedder:
        """Deterministic stub: sky/ocean sentences vs quantum sentences."""

        dim = 2

        def embed(self, text: str) -> tuple[float, ...]:
            if "sky" in text or "ocean" in text:
                return (1.0, 0.0)
            return (0.0, 1.0)

    text = (
        "The sky is blue and the grass is green. The ocean reflects the blue sky. "
        "Quantum mechanics describes subatomic particles. Quantum mechanics wave functions evolve."
    )
    chunks = SemanticStrategy(TopicEmbedder(), threshold=0.5).chunk(text)
    assert len(chunks) >= 2
    assert "sky" in chunks[0].text
    assert "Quantum" in chunks[-1].text


def test_semantic_single_sentence_is_one_chunk() -> None:
    embedder = HashingEmbedder(dim=16, seed=1)
    chunks = SemanticStrategy(embedder).chunk("Only one sentence here.")
    assert len(chunks) == 1
    assert chunks[0].text == "Only one sentence here."


def test_semantic_respects_max_chars() -> None:
    embedder = HashingEmbedder(dim=16, seed=0)
    text = ". ".join(f"word{i} token{i}" for i in range(20)) + "."
    chunks = SemanticStrategy(embedder, threshold=-1.0, max_chars=40).chunk(text)
    assert len(chunks) > 1
    assert all(len(chunk.text) <= 40 for chunk in chunks)


def test_semantic_rejects_invalid_parameters() -> None:
    embedder = HashingEmbedder(dim=16, seed=0)
    with pytest.raises(StrategyError):
        SemanticStrategy(embedder, threshold=2.0)
    with pytest.raises(StrategyError):
        SemanticStrategy(embedder, max_chars=0)
    with pytest.raises(StrategyError):
        SemanticStrategy(embedder).chunk("   ")


def test_structural_splits_at_headings() -> None:
    text = (
        "Intro paragraph without heading.\n\n"
        "# Alpha\nFirst alpha paragraph.\n\nSecond alpha paragraph.\n\n"
        "## Beta\nBeta paragraph."
    )
    chunks = StructuralStrategy(max_chars=200).chunk(text)
    headings = [chunk.heading for chunk in chunks]
    assert headings[0] == ""
    assert "# Alpha" in headings[1]
    assert "## Beta" in headings[-1]
    assert any("Intro" in chunk.text for chunk in chunks)


def test_structural_splits_long_sections() -> None:
    text = "# Head\n" + "\n\n".join(f"paragraph {i} with some words" for i in range(10))
    chunks = StructuralStrategy(max_chars=40).chunk(text)
    assert len(chunks) > 1
    assert all(len(chunk.text) <= 40 for chunk in chunks)
    assert all(chunk.heading == "# Head" for chunk in chunks)


def test_structural_without_headings_groups_paragraphs() -> None:
    text = "one.\n\ntwo.\n\nthree."
    chunks = StructuralStrategy(max_chars=100).chunk(text)
    assert len(chunks) == 1
    assert chunks[0].heading == ""


def test_structural_rejects_invalid_input() -> None:
    with pytest.raises(StrategyError):
        StructuralStrategy(max_chars=0)
    with pytest.raises(StrategyError):
        StructuralStrategy().chunk(" ")
    with pytest.raises(StrategyError):
        StructuralStrategy().chunk("a" * 200_001)


def test_all_strategies_share_the_interface() -> None:
    embedder = HashingEmbedder(dim=16, seed=0)
    strategies = [
        FixedStrategy(size=50, overlap=10),
        RecursiveStrategy(size=50),
        SemanticStrategy(embedder),
        StructuralStrategy(),
    ]
    text = "A heading free text. It has sentences. More sentences follow here."
    for strategy in strategies:
        chunks = strategy.chunk(text)
        assert strategy.name
        assert chunks, strategy.name
        assert all(chunk.text for chunk in chunks)
