import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from hr_assist.documents import document_text
from hr_assist.schemas import Page

from evaluation.dataset import Alternatives, EvaluationQuestion, GoldSpan


class InvalidAnnotation(ValueError):
    pass


@dataclass(frozen=True)
class ResolvedSpan:
    document_id: str
    document_name: str
    page: int
    start: int
    end: int
    required_intervals: tuple[tuple[int, int], ...]


GoldRequirements = tuple[tuple[ResolvedSpan, ...], ...]


def normalized_text(text: str) -> tuple[str, list[int]]:
    parts: list[str] = []
    offsets: list[int] = []
    for match in re.finditer(r"\S+", text):
        if parts:
            parts.append(" ")
            offsets.append(match.start() - 1)
        parts.append(match.group())
        offsets.extend(range(match.start(), match.end()))
    return "".join(parts), offsets


class GoldResolver:
    def __init__(self, pages: Sequence[Page]) -> None:
        self.pages: dict[tuple[str, int], tuple[Page, int]] = {}
        documents: dict[str, list[Page]] = defaultdict(list)
        for page in pages:
            documents[page.document_id].append(page)
        for document_pages in documents.values():
            ordered = sorted(document_pages, key=lambda page: page.page)
            _, spans = document_text(ordered)
            for page, (_, start, _) in zip(ordered, spans):
                key = (page.document_name, page.page)
                if key in self.pages:
                    raise ValueError("Pages canoniques dupliquées dans l’index.")
                self.pages[key] = (page, start)

    def resolve_span(self, span: GoldSpan) -> ResolvedSpan:
        entry = self.pages.get((span.document_name, span.page))
        if entry is None:
            raise InvalidAnnotation(f"Document ou page introuvable : {span.document_name}, page {span.page}.")
        page, page_start = entry
        canonical, offsets = normalized_text(page.text)
        target = " ".join(span.text.split())
        position = canonical.find(target)
        if position < 0:
            raise InvalidAnnotation(f"Texte introuvable : {span.document_name}, page {span.page}.")
        if canonical.find(target, position + 1) >= 0:
            raise InvalidAnnotation(f"Texte ambigu : {span.document_name}, page {span.page}.")
        start = offsets[position]
        end = offsets[position + len(target) - 1] + 1
        intervals = tuple((page_start + start + match.start(), page_start + start + match.end())
                          for match in re.finditer(r"\S+", page.text[start:end]))
        return ResolvedSpan(page.document_id, page.document_name, page.page,
                            page_start + start, page_start + end, intervals)

    def resolve(self, question: EvaluationQuestion) -> GoldRequirements:
        return tuple(tuple(self.resolve_span(span) for span in (
            requirement.alternatives if isinstance(requirement, Alternatives) else [requirement]
        )) for requirement in question.gold_spans)
