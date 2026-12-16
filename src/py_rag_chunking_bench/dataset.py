"""QA dataset loading.

The bundled snapshot uses the SQuAD v1.1 JSON shape (``data`` ->
``paragraphs`` -> ``qas``) so it can be replaced by any dataset in that
format. The snapshot shipped with this project was authored for it and is
dedicated to the public domain under CC0-1.0; its ``source`` and ``licence``
fields are part of the file.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib.resources import files as resource_files
from pathlib import Path

from .errors import DatasetError

MAX_DATASET_BYTES = 5_000_000
MAX_ITEMS = 10_000
MAX_FIELD_CHARS = 100_000


@dataclass(frozen=True)
class QAPair:
    """One question with its gold answers and the context to chunk."""

    question: str
    answers: tuple[str, ...]
    context: str


def default_dataset_path() -> Path:
    """Return the path of the QA snapshot bundled with the package."""
    return Path(str(resource_files(__package__).joinpath("data/qa_snapshot.json")))


def _check_field(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DatasetError(f"{label} must be a non-empty string")
    if len(value) > MAX_FIELD_CHARS:
        raise DatasetError(f"{label} exceeds the {MAX_FIELD_CHARS} character limit")
    return value


def load_dataset(path: Path | str) -> tuple[QAPair, ...]:
    """Load a SQuAD-like QA dataset from ``path``.

    Raises:
        DatasetError: if the file is missing, invalid or exceeds the size limits.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise DatasetError("dataset file not found")
    if file_path.stat().st_size > MAX_DATASET_BYTES:
        raise DatasetError(f"dataset exceeds the {MAX_DATASET_BYTES} byte limit")
    try:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise DatasetError("dataset is not valid JSON") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise DatasetError("dataset must be a JSON object with a 'data' list")
    data = payload["data"]
    if not data:
        raise DatasetError("dataset 'data' must not be empty")
    if len(data) > MAX_ITEMS:
        raise DatasetError(f"dataset exceeds {MAX_ITEMS} items")
    pairs: list[QAPair] = []
    for item in data:
        if not isinstance(item, dict) or not isinstance(item.get("paragraphs"), list):
            raise DatasetError("each dataset item must have a 'paragraphs' list")
        for paragraph in item["paragraphs"]:
            if not isinstance(paragraph, dict):
                raise DatasetError("each paragraph must be a JSON object")
            context = _check_field(paragraph.get("context"), "context")
            qas = paragraph.get("qas")
            if not isinstance(qas, list) or not qas:
                raise DatasetError("each paragraph must have a non-empty 'qas' list")
            for qa in qas:
                if not isinstance(qa, dict):
                    raise DatasetError("each qa must be a JSON object")
                question = _check_field(qa.get("question"), "question")
                raw_answers = qa.get("answers")
                if not isinstance(raw_answers, list) or not raw_answers:
                    raise DatasetError("each qa must have a non-empty 'answers' list")
                answers: list[str] = []
                for answer in raw_answers:
                    if isinstance(answer, dict):
                        answer = answer.get("text")
                    answers.append(_check_field(answer, "answer"))
                pairs.append(QAPair(question, tuple(answers), context))
    if not pairs:
        raise DatasetError("dataset contains no question-answer pairs")
    return tuple(pairs)
