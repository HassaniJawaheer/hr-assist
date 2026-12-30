from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from hr_assist.indexing import LocalIndex
from hr_assist.retrieval import Retriever, lexical_tokens, reciprocal_rank_fusion, select_passages
from hr_assist.schemas import GeneratedAnswer, SearchHit
from hr_assist.service import Assistant


def hit(identifier, rank, score):
    return SearchHit(chunk_id=identifier, rank=rank, score=score)


def test_rrf_uses_ranks_and_missing_contributions():
    result = reciprocal_rank_fusion([
        [hit("a", 1, 100), hit("b", 2, 1)],
        [hit("b", 1, .9), hit("c", 2, .8)],
    ], 60, 10)
    assert [item.chunk_id for item in result] == ["b", "a", "c"]
    assert result[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert result[1].score == pytest.approx(1 / 61)
    assert [item.rank for item in result] == [1, 2, 3]


@pytest.mark.parametrize("threshold,top_k,expected", [(0, 3, ["a", "b"]), (0, 1, ["a"]), (5, 3, [])])
def test_threshold_and_top_k(threshold, top_k, expected):
    results = [hit("c", 3, -1), hit("b", 2, 0), hit("a", 1, 2)]
    assert [item.chunk_id for item in select_passages(results, threshold, top_k)] == expected


def test_lexical_tokenization_is_consistent_for_french():
    assert lexical_tokens("CONGÉS, l’agent !") == lexical_tokens("conges l'agent")


def test_absence_of_lexical_match_does_not_contribute(chunk, settings, budget):
    embedding = Mock()
    embedding.get_sentence_embedding_dimension.return_value = 2
    index = LocalIndex([], [chunk], np.array([[1.0, 0.0]]), {})
    retriever = Retriever(settings, index, embedding, Mock(), budget)
    assert retriever.bm25("astronomie") == []


def test_retrieval_abstention_does_not_call_generator(budget):
    retriever = SimpleNamespace(budget=budget, search=Mock(return_value=SimpleNamespace(selected=[])))
    generator = Mock()
    result = Assistant(retriever, generator).ask("Une question ?")
    assert result.status == "insufficient_information"
    assert result.sources == []
    generator.generate.assert_not_called()


def test_full_retrieval_keeps_stages_and_filters_raw_logits(chunk, settings, budget):
    second = chunk.model_copy(update={"chunk_id": "second", "text": "Autre texte.", "end": 12})
    embedding = Mock()
    embedding.get_sentence_embedding_dimension.return_value = 2
    embedding.encode.return_value = np.array([1.0, 0.0])
    reranker = Mock()
    reranker.predict.return_value = np.array([-4.0, 2.0])
    index = LocalIndex([], [chunk, second], np.eye(2), {})
    retriever = Retriever(settings, index, embedding, reranker, budget)
    result = retriever.search("validation")
    assert len(result.fused) == 2
    assert len(result.reranked) == 2
    assert len(result.selected) == 1
    assert result.selected[0].score == 2.0
    assert reranker.predict.call_count == 1


def test_direct_search_rejects_long_question_before_inference(chunk, settings, budget):
    embedding = Mock()
    embedding.get_sentence_embedding_dimension.return_value = 2
    reranker = Mock()
    index = LocalIndex([], [chunk], np.array([[1.0, 0.0]]), {})
    retriever = Retriever(settings, index, embedding, reranker, budget)
    with pytest.raises(ValueError, match="Question trop longue"):
        retriever.search("x" * (settings.question_max_tokens + 1))
    embedding.encode.assert_not_called()
    reranker.predict.assert_not_called()


def test_loaded_index_must_match_current_embedding_dimension(chunk, settings, budget):
    embedding = Mock()
    embedding.get_sentence_embedding_dimension.return_value = 3
    index = LocalIndex([], [chunk], np.array([[1.0, 0.0]]), {})
    with pytest.raises(ValueError, match="Dimension de l'index incompatible"):
        Retriever(settings, index, embedding, Mock(), budget)
    embedding.encode.assert_not_called()


def test_assistant_validates_question_once_without_revalidating_chunks(chunk, settings, budget):
    budget.validate_question = Mock(wraps=budget.validate_question)
    budget.fits = Mock(side_effect=AssertionError("Les chunks sont déjà validés."))
    embedding = Mock()
    embedding.get_sentence_embedding_dimension.return_value = 2
    embedding.encode.return_value = np.array([1.0, 0.0])
    reranker = Mock()
    reranker.predict.return_value = np.array([2.0])
    index = LocalIndex([], [chunk], np.array([[1.0, 0.0]]), {})
    retriever = Retriever(settings, index, embedding, reranker, budget)
    generator = Mock()
    generator.generate.return_value = GeneratedAnswer(
        status="answered", answer="La validation est requise.", evidence_ids=["EVIDENCE_01"],
    )
    result = Assistant(retriever, generator).ask("validation")
    assert result.status == "answered"
    assert result.sources[0].document_name == chunk.document_name
    budget.validate_question.assert_called_once_with("validation")
    budget.fits.assert_not_called()
    embedding.encode.assert_called_once()
    reranker.predict.assert_called_once()
