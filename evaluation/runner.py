from typing import Protocol

from pydantic import JsonValue

from hr_assist.config import Settings
from hr_assist.indexing import LocalIndex
from hr_assist.schemas import RetrievalResult

from evaluation.dataset import Dataset
from evaluation.metrics import STAGES, evaluate_stage
from evaluation.report import EvaluationReport, QuestionResult, Split, aggregate
from evaluation.resolution import GoldResolver, InvalidAnnotation


class SearchRetriever(Protocol):
    def search(self, question: str) -> RetrievalResult: ...


def stage_capacities(settings: Settings, index: LocalIndex) -> dict[str, int]:
    capacity = min(len(index.chunks), settings.retrieval_top_n)
    return {stage: min(capacity, settings.rerank_top_k) if stage == "selected" else capacity
            for stage in STAGES}


def evaluate_dataset(
    dataset: Dataset, split: Split, retriever: SearchRetriever, index: LocalIndex, settings: Settings,
    metadata: dict[str, JsonValue] | None = None,
) -> EvaluationReport:
    resolver = GoldResolver(index.pages)
    chunks = {chunk.chunk_id: chunk for chunk in index.chunks}
    capacities = stage_capacities(settings, index)
    questions: list[QuestionResult] = []
    for question in dataset.questions:
        identity = (question.question_id, question.question, question.answerable, tuple(question.gold_spans))
        try:
            requirements = resolver.resolve(question)
        except InvalidAnnotation as exc:
            questions.append(QuestionResult(*identity, status="invalid_annotation", error=str(exc)))
            continue
        try:
            result = retriever.search(question.question)
        except (ValueError, RuntimeError) as exc:
            questions.append(QuestionResult(*identity, status="retrieval_error",
                                            error=f"{type(exc).__name__}: {exc}", resolved_gold=requirements))
            continue
        stages = {name: evaluate_stage(getattr(result, name), chunks, requirements, capacities[name])
                  for name in STAGES}
        questions.append(QuestionResult(*identity, status="ok", resolved_gold=requirements,
                                        stages=stages, local_abstention=not result.selected))
    provenance: dict[str, JsonValue] = dict(metadata or {})
    provenance["dataset_sha256"] = dataset.fingerprint
    provenance["stage_capacities"] = dict(capacities)
    return EvaluationReport(1, split, provenance, tuple(index.chunks), tuple(questions),
                            aggregate(questions, capacities))
