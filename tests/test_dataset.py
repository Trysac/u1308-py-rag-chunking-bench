"""Unit tests for dataset loading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from py_rag_chunking_bench import DatasetError, QAPair, default_dataset_path, load_dataset


def test_bundled_snapshot_loads() -> None:
    dataset = load_dataset(default_dataset_path())
    assert len(dataset) == 16
    assert all(isinstance(pair, QAPair) for pair in dataset)
    assert all(pair.question.strip() for pair in dataset)
    assert all(pair.answers for pair in dataset)
    assert all(pair.context.strip() for pair in dataset)


def test_bundled_snapshot_declares_source_and_licence() -> None:
    payload = json.loads(default_dataset_path().read_text(encoding="utf-8"))
    assert payload["licence"] == "CC0-1.0"
    assert "SQuAD v1.1" in payload["source"]


def test_load_dataset_accepts_plain_string_answers(tmp_path: Path) -> None:
    path = tmp_path / "ds.json"
    path.write_text(
        json.dumps(
            {
                "data": [
                    {
                        "paragraphs": [
                            {
                                "context": "ctx",
                                "qas": [{"question": "q", "answers": ["a"]}],
                            }
                        ]
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    dataset = load_dataset(path)
    assert dataset == (QAPair("q", ("a",), "ctx"),)


def test_load_dataset_missing_file(tmp_path: Path) -> None:
    with pytest.raises(DatasetError):
        load_dataset(tmp_path / "nope.json")


def test_load_dataset_invalid_json(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text("{oops", encoding="utf-8")
    with pytest.raises(DatasetError):
        load_dataset(path)


def _payload(items: list[object]) -> str:
    return json.dumps({"data": items})


def test_load_dataset_rejects_structural_errors(tmp_path: Path) -> None:
    cases = [
        {"data": "not a list"},
        {"data": []},
        {"other": []},
        {"data": [{"paragraphs": "nope"}]},
        {"data": [{"paragraphs": ["nope"]}]},
        {"data": [{"paragraphs": [{"context": "c", "qas": []}]}]},
        {"data": [{"paragraphs": [{"context": "c", "qas": ["nope"]}]}]},
        {"data": [{"paragraphs": [{"context": "c", "qas": [{"question": "q", "answers": []}]}]}]},
        {
            "data": [
                {
                    "paragraphs": [
                        {
                            "context": "c",
                            "qas": [{"question": "q", "answers": [{"text": ""}]}],
                        }
                    ]
                }
            ]
        },
        {
            "data": [
                {
                    "paragraphs": [
                        {
                            "context": "c",
                            "qas": [{"question": "", "answers": [{"text": "a"}]}],
                        }
                    ]
                }
            ]
        },
    ]
    for index, case in enumerate(cases):
        path = tmp_path / f"case{index}.json"
        path.write_text(json.dumps(case), encoding="utf-8")
        with pytest.raises(DatasetError):
            load_dataset(path)


def test_load_dataset_rejects_oversized_field(tmp_path: Path) -> None:
    path = tmp_path / "big.json"
    path.write_text(
        _payload(
            [
                {
                    "paragraphs": [
                        {
                            "context": "c" * 100_001,
                            "qas": [{"question": "q", "answers": [{"text": "a"}]}],
                        }
                    ]
                }
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(DatasetError):
        load_dataset(path)


def test_load_dataset_rejects_too_many_items(tmp_path: Path) -> None:
    item = {"paragraphs": [{"context": "c", "qas": [{"question": "q", "answers": ["a"]}]}]}
    path = tmp_path / "many.json"
    path.write_text(_payload([item] * 10_001), encoding="utf-8")
    with pytest.raises(DatasetError):
        load_dataset(path)


def test_load_dataset_rejects_oversized_file(tmp_path: Path) -> None:
    path = tmp_path / "huge.json"
    path.write_text(
        _payload([{"paragraphs": [{"context": "c" * 600_000, "qas": []}]}]), encoding="utf-8"
    )
    with pytest.raises(DatasetError):
        load_dataset(path)
