import json

import pytest
from pydantic import ValidationError

from evaluation.dataset import EvaluationQuestion, load_dataset, validate_separation


def row(identifier="Q1", question="Question ?", answerable=True):
    return {"question_id": identifier, "question": question, "answerable": answerable,
            "gold_spans": [{"document_name": "rules.pdf", "page": 1, "text": "AAA"}] if answerable else []}


def test_original_schema_and_alternatives(tmp_path):
    first = row()
    second = row("Q2", "Autre question ?")
    second["gold_spans"] = [{"alternatives": [
        {"document_name": "rules.pdf", "page": 1, "text": "AAA"},
        {"document_name": "rules.pdf", "page": 1, "text": "BBB"},
    ]}]
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps([first, second, row("Q3", "Sans réponse ?", False)]))
    dataset = load_dataset(path)
    assert len(dataset.questions) == 3
    assert len(dataset.fingerprint) == 64
    assert len(dataset.questions[1].gold_spans[0].alternatives) == 2


@pytest.mark.parametrize("update", [
    {"answerable": "false"}, {"answerable": False}, {"gold_spans": []},
    {"question_id": " "}, {"question": " "}, {"unknown": True},
    {"gold_spans": [{"document_name": "rules.pdf", "page": 0, "text": "AAA"}]},
    {"gold_spans": [{"document_name": "rules.pdf", "page": 1, "text": " "}]},
    {"gold_spans": [{"alternatives": [{"document_name": "rules.pdf", "page": 1, "text": "AAA"}]}]},
])
def test_invalid_dataset_records_are_rejected(update):
    with pytest.raises(ValidationError):
        EvaluationQuestion.model_validate(row() | update)


@pytest.mark.parametrize("records", [[], [row(), row()], [row(), row("Q2")]])
def test_empty_or_duplicate_datasets_are_rejected(tmp_path, records):
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(records))
    with pytest.raises(ValueError):
        load_dataset(path)


def test_duplicate_alternatives_are_rejected():
    span = row()["gold_spans"][0]
    with pytest.raises(ValidationError):
        EvaluationQuestion.model_validate(row() | {"gold_spans": [{"alternatives": [span, span]}]})


@pytest.mark.parametrize("other", [row(), row("Q2", "  QUESTION   ?  ")])
def test_splits_cannot_share_ids_or_questions(tmp_path, other):
    first = tmp_path / "calibration.json"
    second = tmp_path / "evaluation.json"
    first.write_text(json.dumps([row()]))
    second.write_text(json.dumps([other]))
    with pytest.raises(ValueError, match="distincts"):
        validate_separation(load_dataset(first), load_dataset(second))


def test_separate_splits_can_share_documentary_sources(tmp_path):
    first = tmp_path / "calibration.json"
    second = tmp_path / "evaluation.json"
    first.write_text(json.dumps([row()]))
    second.write_text(json.dumps([row("Q2", "Une autre formulation ?")]))
    validate_separation(load_dataset(first), load_dataset(second))
