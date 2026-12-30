import pytest

from hr_assist.chunking import TokenBudget, chunk_document
from hr_assist.documents import document_text


def test_short_document_is_preserved(page, budget):
    chunks = chunk_document([page], budget)
    assert len(chunks) == 1
    assert chunks[0].text == page.text
    assert chunks[0].pages == [1]
    assert chunks[0].document_name == page.document_name


def test_long_unstructured_document_preserves_all_text(page, budget):
    page.text = "abcdefghij" * 50
    chunks = chunk_document([page], budget)
    coverage = set()
    for chunk in chunks:
        assert budget.fits(chunk.text)
        assert chunk.text == page.text[chunk.start:chunk.end]
        coverage.update(range(chunk.start, chunk.end))
    assert len(chunks) > 1
    assert coverage == set(range(len(page.text)))
    assert any(first.end > second.start for first, second in zip(chunks, chunks[1:]))


def test_multi_page_provenance_is_exact(page, budget):
    page.text = "Première règle."
    second = page.model_copy(update={"page": 2, "text": "Deuxième règle."})
    chunks = chunk_document([page, second], budget)
    assert len(chunks) == 1
    assert chunks[0].pages == [1, 2]
    assert chunks[0].text == document_text([page, second])[0]


def test_sections_and_fallback_preserve_provenance(page, budget):
    page.text = "Conditions\nLa validation est requise.\n\nExceptions\n" + "Une exception doit être motivée. " * 8
    page.headings = ["Conditions", "Exceptions"]
    chunks = chunk_document([page], budget)
    assert chunks[0].section_title == "Conditions"
    assert chunks[-1].section_title == "Exceptions"
    assert all(budget.fits(chunk.text) for chunk in chunks)
    covered = {index for chunk in chunks for index in range(chunk.start, chunk.end)}
    assert all(index in covered for index, character in enumerate(page.text) if not character.isspace())


def test_documents_are_not_merged(page, budget):
    other = page.model_copy(update={"document_id": "other"})
    with pytest.raises(ValueError):
        chunk_document([page, other], budget)


def test_long_question_is_rejected_without_truncation(budget):
    with pytest.raises(ValueError, match="Question trop longue"):
        budget.validate_question("x" * 33)


def test_second_tokenizer_limit_is_respected(page, budget):
    budget.reranker.model_max_length = 64
    constrained = TokenBudget(budget.embedding, budget.reranker, budget.settings)
    page.text = "x" * 60
    chunks = chunk_document([page], constrained)
    assert all(len(chunk.text) <= 28 for chunk in chunks)
    for chunk in chunks:
        constrained.validate_pair("q" * 32, chunk.text)


@pytest.mark.parametrize("passage_length", [28, 29])
def test_pair_budget_includes_question_and_special_tokens(budget, passage_length):
    budget.reranker_limit = 64
    question = "q" * 32
    passage = "p" * passage_length
    if passage_length == 28:
        budget.validate_pair(question, passage)
    else:
        with pytest.raises(ValueError, match="couple question-passage"):
            budget.validate_pair(question, passage)
