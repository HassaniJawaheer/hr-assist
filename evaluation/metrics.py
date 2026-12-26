from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from hr_assist.schemas import Chunk, SearchHit

from evaluation.resolution import GoldRequirements, ResolvedSpan


CUTOFFS = (1, 3, 5, 10)
STAGES = ("bm25", "dense", "fused", "reranked", "selected")


@dataclass(frozen=True)
class Coverage:
    hit: int
    gold_span_recall: float
    complete_coverage: int


@dataclass(frozen=True)
class CutoffResult:
    effective_k: int
    coverage: Coverage


@dataclass(frozen=True)
class StageResult:
    capacity: int
    hits: tuple[SearchHit, ...]
    at_k: dict[int, CutoffResult]
    coverage_all: Coverage | None
    reciprocal_rank: float | None


def covers(span: ResolvedSpan, chunks: Sequence[Chunk]) -> bool:
    intervals = sorted((chunk.start, chunk.end) for chunk in chunks
                       if chunk.document_id == span.document_id and span.page in chunk.pages)
    merged: list[tuple[int, int]] = []
    for start, end in intervals:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return all(any(left <= start and end <= right for left, right in merged)
               for start, end in span.required_intervals)


def coverage(requirements: GoldRequirements, chunks: Sequence[Chunk]) -> Coverage:
    if not requirements or any(not alternatives for alternatives in requirements):
        raise ValueError("La couverture nécessite au moins une exigence documentaire non vide.")
    count = sum(any(covers(span, chunks) for span in alternatives) for alternatives in requirements)
    return Coverage(int(count > 0), count / len(requirements), int(count == len(requirements)))


def reciprocal_rank(requirements: GoldRequirements, chunks: Sequence[Chunk]) -> float:
    for rank, chunk in enumerate(chunks, start=1):
        if any(covers(span, [chunk]) for alternatives in requirements for span in alternatives):
            return 1.0 / rank
    return 0.0


def evaluate_stage(
    hits: Sequence[SearchHit], chunks: Mapping[str, Chunk], requirements: GoldRequirements, capacity: int,
) -> StageResult:
    identifiers = [hit.chunk_id for hit in hits]
    if len(set(identifiers)) != len(identifiers) or len(hits) > capacity:
        raise ValueError("Classement incohérent : doublons ou capacité dépassée.")
    if any(identifier not in chunks for identifier in identifiers):
        raise ValueError("Le classement référence un chunk absent de l’index.")
    selected = [chunks[identifier] for identifier in identifiers]
    at_k = {k: CutoffResult(min(k, len(selected)), coverage(requirements, selected[:k]))
            for k in CUTOFFS if k <= capacity} if requirements else {}
    return StageResult(capacity, tuple(hits), at_k,
                       coverage(requirements, selected) if requirements else None,
                       reciprocal_rank(requirements, selected) if requirements else None)
