import pytest

from evaluation.dataset import EvaluationQuestion, GoldSpan
from evaluation.metrics import Coverage, coverage, covers, evaluate_stage, reciprocal_rank
from evaluation.resolution import GoldResolver
from hr_assist.schemas import Chunk, Page, SearchHit


def requirements(index, *texts):
    resolver = GoldResolver(index.pages)
    return tuple((resolver.resolve_span(GoldSpan(document_name="rules.pdf", page=1, text=text)),)
                 for text in texts)


def test_full_partial_and_distributed_coverage(evaluation_index):
    chunks = {chunk.chunk_id: chunk for chunk in evaluation_index.chunks}
    gold = requirements(evaluation_index, "AAA")
    assert coverage(gold, [chunks["full"]]) == Coverage(1, 1.0, 1)
    assert coverage(gold, [chunks["left"]]) == Coverage(0, 0.0, 0)
    assert coverage(gold, [chunks["left"], chunks["right"]]) == Coverage(1, 1.0, 1)
    assert reciprocal_rank(gold, [chunks["left"], chunks["right"]]) == 0.0


def test_missing_character_prevents_coverage(evaluation_index):
    gold = requirements(evaluation_index, "AAA")[0][0]
    chunk = evaluation_index.chunks[1]
    first = chunk.model_copy(update={"end": 1, "text": "A"})
    last = chunk.model_copy(update={"start": 2, "end": 3, "text": "A"})
    assert not covers(gold, [first, last])


def test_whitespace_gap_is_not_missing_content(evaluation_index):
    chunks = {chunk.chunk_id: chunk for chunk in evaluation_index.chunks}
    gold = requirements(evaluation_index, "AAA BBB")
    assert coverage(gold, [chunks["full"], chunks["alternative"]]) == Coverage(1, 1.0, 1)


def test_multiple_required_spans_and_known_ranking(evaluation_index):
    gold = requirements(evaluation_index, "AAA", "CCC")
    chunks = {chunk.chunk_id: chunk for chunk in evaluation_index.chunks}
    names = ["noise", "left", "right", "second", "full"]
    hits = [SearchHit(chunk_id=name, rank=rank, score=10.0 - rank)
            for rank, name in enumerate(names, 1)]
    result = evaluate_stage(hits, chunks, gold, capacity=6)
    assert set(result.at_k) == {1, 3, 5}
    assert result.at_k[1].coverage == Coverage(0, 0.0, 0)
    assert result.at_k[3].coverage == Coverage(1, 0.5, 0)
    assert result.at_k[5].coverage == Coverage(1, 1.0, 1)
    assert result.reciprocal_rank == 0.25


def test_alternatives_count_once_and_do_not_need_simultaneous_retrieval(evaluation_index):
    question = EvaluationQuestion.model_validate({
        "question_id": "Q1", "question": "Question ?", "answerable": True,
        "gold_spans": [
            {"alternatives": [{"document_name": "rules.pdf", "page": 1, "text": text}
                              for text in ("AAA", "BBB")]},
            {"document_name": "rules.pdf", "page": 1, "text": "CCC"},
        ],
    })
    gold = GoldResolver(evaluation_index.pages).resolve(question)
    chunks = {chunk.chunk_id: chunk for chunk in evaluation_index.chunks}
    assert coverage(gold, [chunks["alternative"]]) == Coverage(1, 0.5, 0)
    assert coverage(gold, [chunks["full"], chunks["alternative"]]) == Coverage(1, 0.5, 0)
    assert coverage(gold, [chunks["alternative"], chunks["second"]]) == Coverage(1, 1.0, 1)


def test_fewer_results_and_empty_rankings_are_not_excluded(evaluation_index):
    chunks = {chunk.chunk_id: chunk for chunk in evaluation_index.chunks}
    gold = requirements(evaluation_index, "AAA", "CCC")
    hit = SearchHit(chunk_id="full", rank=1, score=1.0)
    result = evaluate_stage([hit], chunks, gold, capacity=10)
    assert result.at_k[10].effective_k == 1
    assert result.at_k[10].coverage == Coverage(1, 0.5, 0)
    empty = evaluate_stage([], chunks, gold, capacity=3)
    assert empty.reciprocal_rank == 0.0
    assert empty.at_k[3].effective_k == 0
    assert empty.at_k[3].coverage == Coverage(0, 0.0, 0)


def test_unanswerable_questions_have_no_gold_ranking_metrics(evaluation_index):
    chunks = {chunk.chunk_id: chunk for chunk in evaluation_index.chunks}
    result = evaluate_stage([], chunks, (), capacity=3)
    assert result.at_k == {}
    assert result.coverage_all is None
    assert result.reciprocal_rank is None


def test_same_offsets_in_another_document_do_not_cover_gold(evaluation_index):
    gold = requirements(evaluation_index, "AAA")[0][0]
    other = evaluation_index.chunks[4].model_copy(update={"document_id": "another"})
    assert not covers(gold, [other])


def test_multi_page_chunk_covers_gold_on_second_page():
    pages = [Page(document_id="doc", document_name="rules.pdf", document_title="Règles", page=1, text="Intro"),
             Page(document_id="doc", document_name="rules.pdf", document_title="Règles", page=2, text="AAA BBB")]
    span = GoldResolver(pages).resolve_span(GoldSpan(document_name="rules.pdf", page=2, text="AAA"))
    chunk = Chunk(chunk_id="c", document_id="doc", document_name="rules.pdf", document_title="Règles",
                  page=1, pages=[1, 2], text="Intro\n\nAAA BBB", start=0, end=14)
    assert covers(span, [chunk])


@pytest.mark.parametrize("names,capacity", [(["missing"], 3), (["full", "full"], 3), (["full"], 0)])
def test_invalid_rankings_are_rejected(evaluation_index, names, capacity):
    chunks = {chunk.chunk_id: chunk for chunk in evaluation_index.chunks}
    hits = [SearchHit(chunk_id=name, rank=rank, score=1.0) for rank, name in enumerate(names, 1)]
    with pytest.raises(ValueError):
        evaluate_stage(hits, chunks, requirements(evaluation_index, "AAA"), capacity)
