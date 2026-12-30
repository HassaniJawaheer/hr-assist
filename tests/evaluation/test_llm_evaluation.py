import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from evaluation import llm_evaluation
from evaluation.dataset import Dataset, EvaluationQuestion
from hr_assist.schemas import GeneratedAnswer, SearchHit, ServiceError


@pytest.fixture
def question():
    return EvaluationQuestion(
        question_id="EVAL001", question="Qui valide la formation ?", answerable=True,
        gold_spans=[{"document_name": "fiche.pdf", "page": 1, "text": "La validation est requise."}],
    )


@pytest.fixture
def components(chunk):
    hit = SearchHit(chunk_id=chunk.chunk_id, score=2.0, rank=1)
    retriever = SimpleNamespace(chunks={chunk.chunk_id: chunk}, search=Mock(
        return_value=SimpleNamespace(selected=[hit]),
    ))
    generator = Mock()
    generator.generate.return_value = GeneratedAnswer(
        status="answered", answer="La validation est requise.", evidence_ids=["EVIDENCE_01"],
    )
    return retriever, generator


def test_records_exact_context_response_and_sources(question, chunk, components):
    retriever, generator = components
    result = llm_evaluation.evaluate_question(question, retriever, generator)
    generator.generate.assert_called_once_with(question.question, {"EVIDENCE_01": chunk})
    assert result["question"] == question.question
    assert result["answerable"] is True
    assert result["passages"] == [{"evidence_id": "EVIDENCE_01", **chunk.model_dump(), "reranker_score": 2.0}]
    assert result["generation_attempted"] is True
    assert result["evidence_ids"] == ["EVIDENCE_01"]
    assert result["response"]["status"] == "answered"
    assert result["response"]["sources"][0]["document_name"] == chunk.document_name
    assert result["response"]["sources"][0]["page"] == 1
    assert result["error"] is None


@pytest.mark.parametrize("has_passages", [False, True])
def test_distinguishes_local_and_llm_abstention(question, components, has_passages):
    retriever, generator = components
    if not has_passages:
        retriever.search.return_value.selected = []
    generator.generate.return_value = GeneratedAnswer(
        status="insufficient_information", answer="Information insuffisante.", evidence_ids=[],
    )
    result = llm_evaluation.evaluate_question(question, retriever, generator)
    assert result["generation_attempted"] is has_passages
    assert generator.generate.call_count == int(has_passages)
    assert bool(result["passages"]) is has_passages
    assert result["response"]["status"] == "insufficient_information"
    assert result["response"]["sources"] == []
    assert result["error"] is None


@pytest.mark.parametrize("stage", ["retrieval", "generation"])
def test_errors_are_recorded_without_becoming_abstentions(question, components, stage):
    retriever, generator = components
    if stage == "retrieval":
        retriever.search.side_effect = ValueError("Question trop longue")
    else:
        generator.generate.side_effect = ServiceError("Délai dépassé.", 504)
    result = llm_evaluation.evaluate_question(question, retriever, generator)
    assert result["response"] is None
    assert result["error"] is not None
    assert result["generation_attempted"] is (stage == "generation")
    if stage == "generation":
        assert result["passages"]
        assert result["error"]["status_code"] == 504
    else:
        generator.generate.assert_not_called()


def test_keeps_completed_answers_when_interrupted(question, components, tmp_path):
    retriever, generator = components
    retriever.search.side_effect = [retriever.search.return_value, KeyboardInterrupt()]
    second = question.model_copy(update={"question_id": "EVAL002", "question": "Autre question ?"})
    output = tmp_path / "responses.json"
    with pytest.raises(KeyboardInterrupt):
        llm_evaluation.collect_answers(Dataset("test", (question, second)), retriever, generator, output)
    saved = json.loads(output.read_text())
    assert len(saved) == 1
    assert saved[0]["question_id"] == question.question_id
    assert saved[0]["response"]["status"] == "answered"
    with pytest.raises(FileExistsError):
        llm_evaluation.collect_answers(Dataset("test", (question,)), retriever, generator, output)
    assert json.loads(output.read_text()) == saved


def test_cli_continues_after_generation_error_and_closes_client(question, components, settings, tmp_path, monkeypatch):
    retriever, generator = components
    generator.generate.side_effect = [ServiceError("Délai dépassé.", 504), generator.generate.return_value]
    second = question.model_copy(update={"question_id": "EVAL002", "question": "Autre question ?"})
    dataset_path = tmp_path / "evaluation.json"
    dataset_path.write_text(json.dumps([question.model_dump(), second.model_dump()]))
    output = tmp_path / "result" / "responses.json"
    monkeypatch.setattr("sys.argv", ["llm_evaluation", "--dataset", str(dataset_path), "--output", str(output)])
    monkeypatch.setattr(llm_evaluation, "Settings", lambda: settings)
    monkeypatch.setattr(llm_evaluation, "build_retriever", lambda settings: retriever)
    monkeypatch.setattr(llm_evaluation, "Generator", lambda settings: generator)
    assert llm_evaluation.main() == 2
    generator.close.assert_called_once()
    saved = json.loads(output.read_text())
    assert saved[0]["error"]["status_code"] == 504
    assert saved[1]["response"]["status"] == "answered"
