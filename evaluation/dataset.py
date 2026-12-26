import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class GoldSpan(StrictModel):
    document_name: str = Field(min_length=1)
    page: int = Field(ge=1)
    text: str = Field(min_length=1)

    @field_validator("document_name", "text")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Une annotation ne peut pas contenir un champ vide.")
        return value


class Alternatives(StrictModel):
    alternatives: list[GoldSpan] = Field(min_length=2)

    @model_validator(mode="after")
    def distinct(self) -> "Alternatives":
        keys = {(span.document_name, span.page, " ".join(span.text.split())) for span in self.alternatives}
        if len(keys) != len(self.alternatives):
            raise ValueError("Passages alternatifs dupliqués.")
        return self


class EvaluationQuestion(StrictModel):
    question_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    answerable: bool
    gold_spans: list[GoldSpan | Alternatives]

    @field_validator("question_id", "question")
    @classmethod
    def nonblank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Identifiant ou question vide.")
        return value

    @model_validator(mode="after")
    def consistent_answerability(self) -> "EvaluationQuestion":
        if self.answerable != bool(self.gold_spans):
            raise ValueError("Une question répondable exige des passages ; une non répondable exige une liste vide.")
        return self


@dataclass(frozen=True)
class Dataset:
    fingerprint: str
    questions: tuple[EvaluationQuestion, ...]


def load_dataset(path: Path) -> Dataset:
    raw = path.read_bytes()
    payload = json.loads(raw)
    adapter = TypeAdapter(Annotated[list[EvaluationQuestion], Field(min_length=1)])
    questions = adapter.validate_python(payload)
    ids = [question.question_id for question in questions]
    if len(set(ids)) != len(ids):
        raise ValueError("Les question_id doivent être uniques dans chaque dataset.")
    normalized = [" ".join(question.question.casefold().split()) for question in questions]
    if len(set(normalized)) != len(normalized):
        raise ValueError("Questions dupliquées dans le dataset.")
    return Dataset(hashlib.sha256(raw).hexdigest(), tuple(questions))


def validate_separation(calibration: Dataset, evaluation: Dataset) -> None:
    calibration_ids = {question.question_id for question in calibration.questions}
    evaluation_ids = {question.question_id for question in evaluation.questions}
    calibration_texts = {" ".join(question.question.casefold().split()) for question in calibration.questions}
    evaluation_texts = {" ".join(question.question.casefold().split()) for question in evaluation.questions}
    if calibration_ids & evaluation_ids or calibration_texts & evaluation_texts:
        raise ValueError("Calibration et évaluation doivent avoir des identifiants et des questions distincts.")
