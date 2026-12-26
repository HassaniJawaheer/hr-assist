import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from statistics import mean

from pydantic import JsonValue

from hr_assist.retrieval import select_passages

from evaluation.metrics import evaluate_stage
from evaluation.report import Aggregate, EvaluationReport, QuestionResult, aggregate


POLICY = (
    "Maximiser la moyenne de la couverture complète des questions répondables et de l’abstention "
    "correcte sur les questions non répondables, avec un poids égal pour les deux populations. "
    "Départager par le rappel des références, puis moins de passages moyens, un top-k inférieur "
    "et enfin un seuil supérieur. Aucune recommandation si une population manque."
)


@dataclass(frozen=True)
class ThresholdTrial:
    threshold: float
    top_k: int
    effective_top_k: int
    balanced_success: float | None
    mean_selected_passages: float
    metrics: Aggregate


@dataclass(frozen=True)
class CalibrationReport:
    schema_version: int
    source_report_sha256: str
    source_metadata: dict[str, JsonValue]
    selection_policy: str
    recommendation: ThresholdTrial | None
    trials: tuple[ThresholdTrial, ...]
    recommended_questions: tuple[QuestionResult, ...]


def candidate_thresholds(scores: Sequence[float]) -> tuple[float, ...]:
    if not scores or not all(math.isfinite(score) for score in scores):
        raise ValueError("La calibration nécessite au moins un score fini du reranker.")
    highest = math.nextafter(max(scores), math.inf)
    if not math.isfinite(highest):
        raise ValueError("Impossible de représenter un seuil fini supérieur au score maximal.")
    return tuple(sorted(set(scores) | {highest}))


def validate_calibration(report: EvaluationReport) -> int:
    if report.schema_version != 1 or report.split != "calibration":
        raise ValueError("Utiliser un rapport de calibration au format 1, jamais le jeu d’évaluation finale.")
    ids = [chunk.chunk_id for chunk in report.chunks]
    question_ids = [question.question_id for question in report.questions]
    if len(set(ids)) != len(ids) or len(set(question_ids)) != len(question_ids):
        raise ValueError("Identifiants dupliqués dans le rapport.")
    valid = [question for question in report.questions if question.status == "ok"]
    if not valid or not report.chunks:
        raise ValueError("Aucune question valide ou aucun chunk dans le rapport.")
    chunks = {chunk.chunk_id: chunk for chunk in report.chunks}
    capacities: set[int] = set()
    for question in valid:
        stage = question.stages.get("reranked")
        if stage is None or not 1 <= stage.capacity <= len(chunks):
            raise ValueError("Résultats de reranking absents ou capacité incohérente.")
        if question.answerable != bool(question.resolved_gold):
            raise ValueError("Références résolues incompatibles avec le statut répondable.")
        for alternatives in question.resolved_gold:
            if not alternatives or any(not span.required_intervals for span in alternatives):
                raise ValueError("Références résolues incomplètes.")
        evaluate_stage(stage.hits, chunks, question.resolved_gold, stage.capacity)
        capacities.add(stage.capacity)
    if len(capacities) != 1:
        raise ValueError("Les questions ne partagent pas la même capacité de reranking.")
    return capacities.pop()


def replay_selection(
    report: EvaluationReport, threshold: float, top_k: int, capacity: int,
) -> tuple[ThresholdTrial, tuple[QuestionResult, ...]]:
    chunks = {chunk.chunk_id: chunk for chunk in report.chunks}
    effective_top_k = min(capacity, top_k)
    questions: list[QuestionResult] = []
    counts: list[int] = []
    for question in report.questions:
        if question.status != "ok":
            questions.append(question)
            continue
        selected = select_passages(list(question.stages["reranked"].hits), threshold, top_k)
        stage = evaluate_stage(selected, chunks, question.resolved_gold, effective_top_k)
        questions.append(replace(question, stages={**question.stages, "selected": stage},
                                 local_abstention=not selected))
        counts.append(len(selected))
    metrics = aggregate(questions, {"selected": effective_top_k})
    complete = metrics.stages["selected"].coverage_all.complete_coverage
    abstention = metrics.correct_local_abstention_rate.value
    balanced = (complete + abstention) / 2 if complete is not None and abstention is not None else None
    trial = ThresholdTrial(threshold, top_k, effective_top_k, balanced, float(mean(counts)), metrics)
    return trial, tuple(questions)


def preference(trial: ThresholdTrial) -> tuple[float, float, float, int, float]:
    recall = trial.metrics.stages["selected"].coverage_all.gold_span_recall
    return (trial.balanced_success if trial.balanced_success is not None else -1.0,
            recall if recall is not None else -1.0, -trial.mean_selected_passages,
            -trial.top_k, trial.threshold)


def calibrate(
    report: EvaluationReport, top_ks: Sequence[int] = (3,), thresholds: Sequence[float] | None = None,
    source_report_sha256: str = "",
) -> CalibrationReport:
    capacity = validate_calibration(report)
    if not top_ks or any(type(k) is not int or k < 1 for k in top_ks):
        raise ValueError("Les valeurs de top-k doivent être des entiers strictement positifs.")
    if thresholds is None:
        values = candidate_thresholds([hit.score for question in report.questions if question.status == "ok"
                                       for hit in question.stages["reranked"].hits])
    else:
        if not thresholds or not all(math.isfinite(value) for value in thresholds):
            raise ValueError("Fournir au moins un seuil fini.")
        values = tuple(sorted(set(thresholds)))
    trials: list[ThresholdTrial] = []
    best: ThresholdTrial | None = None
    best_questions: tuple[QuestionResult, ...] = ()
    for top_k in sorted(set(top_ks)):
        for threshold in values:
            trial, questions = replay_selection(report, threshold, top_k, capacity)
            trials.append(trial)
            if trial.balanced_success is not None and (best is None or preference(trial) > preference(best)):
                best, best_questions = trial, questions
    return CalibrationReport(1, source_report_sha256, dict(report.metadata), POLICY, best,
                             tuple(trials), best_questions)
