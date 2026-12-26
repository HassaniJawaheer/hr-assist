import pytest

from evaluation.dataset import EvaluationQuestion, GoldSpan
from evaluation.resolution import GoldResolver, InvalidAnnotation
from hr_assist.schemas import Page


def page(text, number=1, name="rules.pdf"):
    return Page(document_id=name, document_name=name, document_title="Règles", page=number, text=text)


def test_whitespace_normalization_preserves_canonical_offsets():
    pages = [page("Préface."), page("  Le délai\n  est de\u00a048 heures.  ", 2)]
    result = GoldResolver(pages).resolve_span(GoldSpan(
        document_name="rules.pdf", page=2, text="Le délai est de 48 heures."))
    start = len(pages[0].text) + 2 + 2
    assert result.start == start
    assert result.end == len(pages[0].text) + 2 + len(pages[1].text.rstrip())
    assert result.page == 2
    assert len(result.required_intervals) == 6


@pytest.mark.parametrize("span", [
    GoldSpan(document_name="missing.pdf", page=1, text="AAA"),
    GoldSpan(document_name="rules.pdf", page=2, text="AAA"),
    GoldSpan(document_name="rules.pdf", page=1, text="absent"),
    GoldSpan(document_name="rules.pdf", page=1, text="aaa"),
])
def test_missing_or_different_annotations_are_invalid(span):
    with pytest.raises(InvalidAnnotation):
        GoldResolver([page("AAA")]).resolve_span(span)


def test_repeated_annotation_on_the_same_page_is_ambiguous():
    with pytest.raises(InvalidAnnotation, match="ambigu"):
        GoldResolver([page("AAA BBB\nAAA   BBB")]).resolve_span(
            GoldSpan(document_name="rules.pdf", page=1, text="AAA BBB"))


def test_page_disambiguates_repeated_text():
    result = GoldResolver([page("AAA"), page("AAA", 2)]).resolve_span(
        GoldSpan(document_name="rules.pdf", page=2, text="AAA"))
    assert (result.start, result.end) == (5, 8)


def test_invalid_alternative_invalidates_the_question():
    question = EvaluationQuestion.model_validate({
        "question_id": "Q1", "question": "Question ?", "answerable": True,
        "gold_spans": [{"alternatives": [
            {"document_name": "rules.pdf", "page": 1, "text": "AAA"},
            {"document_name": "rules.pdf", "page": 1, "text": "missing"},
        ]}],
    })
    with pytest.raises(InvalidAnnotation):
        GoldResolver([page("AAA")]).resolve(question)


def test_duplicate_canonical_pages_are_rejected():
    with pytest.raises(ValueError, match="dupliquées"):
        GoldResolver([page("AAA"), page("BBB")])
