import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import mean
from typing import Literal

from pydantic import BaseModel, JsonValue, TypeAdapter

from hr_assist.schemas import Chunk

from evaluation.dataset import Alternatives, GoldSpan
from evaluation.metrics import CUTOFFS, Coverage, StageResult
from evaluation.resolution import GoldRequirements


Split = Literal["calibration", "evaluation"]


@dataclass(frozen=True)
class QuestionResult:
    question_id: str
    question: str
    answerable: bool
    gold_spans: tuple[GoldSpan | Alternatives, ...]
    status: Literal["ok", "invalid_annotation", "retrieval_error"]
    error: str | None = None
    resolved_gold: GoldRequirements = ()
    stages: dict[str, StageResult] = field(default_factory=dict)
    local_abstention: bool | None = None


@dataclass(frozen=True)
class Rate:
    value: float | None
    question_count: int


@dataclass(frozen=True)
class MeanCoverage:
    question_count: int
    hit: float | None
    gold_span_recall: float | None
    complete_coverage: float | None


@dataclass(frozen=True)
class StageAggregate:
    mrr: Rate
    at_k: dict[int, MeanCoverage]
    coverage_all: MeanCoverage


@dataclass(frozen=True)
class Aggregate:
    total: int
    invalid_annotations: int
    retrieval_errors: int
    valid_answerable: int
    valid_unanswerable: int
    incorrect_local_abstention_rate: Rate
    correct_local_abstention_rate: Rate
    selection_despite_no_documentary_answer_rate: Rate
    stages: dict[str, StageAggregate]


@dataclass(frozen=True)
class EvaluationReport:
    schema_version: int
    split: Split
    metadata: dict[str, JsonValue]
    chunks: tuple[Chunk, ...]
    questions: tuple[QuestionResult, ...]
    aggregate: Aggregate


def rate(values: Sequence[float]) -> Rate:
    return Rate(float(mean(values)) if values else None, len(values))


def mean_coverage(values: Sequence[Coverage]) -> MeanCoverage:
    return MeanCoverage(len(values),
                        float(mean(value.hit for value in values)) if values else None,
                        float(mean(value.gold_span_recall for value in values)) if values else None,
                        float(mean(value.complete_coverage for value in values)) if values else None)


def aggregate(questions: Sequence[QuestionResult], capacities: dict[str, int]) -> Aggregate:
    answerable = [question for question in questions if question.status == "ok" and question.answerable]
    unanswerable = [question for question in questions if question.status == "ok" and not question.answerable]
    stages: dict[str, StageAggregate] = {}
    for name, capacity in capacities.items():
        results = [question.stages[name] for question in answerable]
        stages[name] = StageAggregate(
            mrr=rate([result.reciprocal_rank for result in results if result.reciprocal_rank is not None]),
            at_k={k: mean_coverage([result.at_k[k].coverage for result in results])
                  for k in CUTOFFS if k <= capacity},
            coverage_all=mean_coverage([result.coverage_all for result in results
                                       if result.coverage_all is not None]),
        )
    return Aggregate(
        total=len(questions),
        invalid_annotations=sum(question.status == "invalid_annotation" for question in questions),
        retrieval_errors=sum(question.status == "retrieval_error" for question in questions),
        valid_answerable=len(answerable), valid_unanswerable=len(unanswerable),
        incorrect_local_abstention_rate=rate([float(question.local_abstention is True) for question in answerable]),
        correct_local_abstention_rate=rate([float(question.local_abstention is True) for question in unanswerable]),
        selection_despite_no_documentary_answer_rate=rate([
            float(question.local_abstention is False) for question in unanswerable]),
        stages=stages,
    )


def serialize_model(value: object) -> JsonValue:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    raise TypeError(f"Type non sérialisable : {type(value).__name__}")


def write_payload(payload: dict[str, object], path: Path) -> None:
    content = json.dumps(payload, default=serialize_model, ensure_ascii=False,
                         sort_keys=True, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(content)


def write_report(report: EvaluationReport, path: Path) -> None:
    write_payload(asdict(report), path)


def read_report(path: Path) -> EvaluationReport:
    return TypeAdapter(EvaluationReport).validate_json(path.read_bytes())
