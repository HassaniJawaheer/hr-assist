import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from evaluation.dataset import Dataset, EvaluationQuestion
from evaluation.report import write_report
from evaluation.runner import evaluate_dataset
from evaluation.runtime import runtime_metadata
from hr_assist.schemas import RetrievalResult, SearchHit


def question(identifier, answerable=True, text="AAA"):
    return EvaluationQuestion.model_validate({
        "question_id": identifier, "question": f"Question {identifier} ?", "answerable": answerable,
        "gold_spans": [{"document_name": "rules.pdf", "page": 1, "text": text}] if answerable else [],
    })


def result(name=None):
    hits = [SearchHit(chunk_id=name, rank=1, score=1.0)] if name else []
    return RetrievalResult(bm25=hits, dense=hits, fused=hits, reranked=hits, selected=hits)


def test_aggregation_excludes_invalid_annotations_and_errors(settings, evaluation_index):
    questions = (question("A1"), question("A2"), question("U1", False), question("U2", False),
                 question("INVALID", text="absent"), question("ERROR"))
    retriever = Mock()
    retriever.search.side_effect = [result("full"), result(), result("noise"), result(), ValueError("too long")]
    report = evaluate_dataset(Dataset("synthetic", questions), "evaluation", retriever, evaluation_index, settings)
    totals = report.aggregate
    assert (totals.total, totals.valid_answerable, totals.valid_unanswerable) == (6, 2, 2)
    assert (totals.invalid_annotations, totals.retrieval_errors) == (1, 1)
    assert retriever.search.call_count == 5
    assert report.questions[4].status == "invalid_annotation"
    assert report.questions[4].stages == {}
    assert report.questions[5].status == "retrieval_error"
    for value in (totals.incorrect_local_abstention_rate, totals.correct_local_abstention_rate,
                  totals.selection_despite_no_documentary_answer_rate):
        assert value.value == 0.5
        assert value.question_count == 2
    for stage in totals.stages.values():
        assert stage.mrr.value == 0.5
        assert stage.mrr.question_count == 2
        assert stage.at_k[1].hit == 0.5
        assert stage.at_k[1].gold_span_recall == 0.5
        assert stage.at_k[1].complete_coverage == 0.5
        assert stage.at_k[1].question_count == 2
    assert set(totals.stages["selected"].at_k) == {1, 3}
    assert set(totals.stages["dense"].at_k) == {1, 3, 5}


def test_macro_recall_weights_questions_equally(settings, evaluation_index):
    first = question("A1")
    second = EvaluationQuestion.model_validate({
        "question_id": "A2", "question": "Deux exigences ?", "answerable": True,
        "gold_spans": [{"document_name": "rules.pdf", "page": 1, "text": text} for text in ("AAA", "CCC")],
    })
    retriever = Mock()
    retriever.search.side_effect = [result("full"), result("full")]
    report = evaluate_dataset(Dataset("synthetic", (first, second)), "calibration", retriever, evaluation_index, settings)
    assert report.aggregate.stages["dense"].at_k[1].gold_span_recall == 0.75
    assert report.aggregate.stages["dense"].at_k[1].complete_coverage == 0.5


def test_no_valid_annotations_produce_null_means(settings, evaluation_index):
    retriever = Mock()
    report = evaluate_dataset(Dataset("synthetic", (question("BAD", text="absent"),)),
                              "evaluation", retriever, evaluation_index, settings)
    retriever.search.assert_not_called()
    assert report.aggregate.incorrect_local_abstention_rate.value is None
    assert report.aggregate.stages["dense"].mrr.value is None
    assert report.aggregate.stages["dense"].at_k[1].question_count == 0


def test_reports_are_deterministic_and_do_not_overwrite(settings, evaluation_index, tmp_path):
    dataset = Dataset("synthetic", (question("Q1"),))
    retriever = Mock()
    retriever.search.return_value = result("full")
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    for path in (first, second):
        report = evaluate_dataset(dataset, "evaluation", retriever, evaluation_index, settings)
        write_report(report, path)
    assert first.read_bytes() == second.read_bytes()
    saved = json.loads(first.read_text())
    assert saved["questions"][0]["stages"]["dense"]["hits"][0]["chunk_id"] == "full"
    assert saved["questions"][0]["resolved_gold"][0][0]["start"] == 0
    assert saved["chunks"][0]["document_name"] == "rules.pdf"
    with pytest.raises(FileExistsError):
        write_report(report, first)


def test_provenance_records_retrieval_settings_without_credentials(settings, evaluation_index):
    from pydantic import SecretStr

    settings.llm_api_key = SecretStr("secret-not-for-report")
    fake = SimpleNamespace(
        embedding_model=[SimpleNamespace(auto_model=SimpleNamespace(config=SimpleNamespace(_commit_hash="embed-revision")))],
        reranker=SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(_commit_hash="rerank-revision"))),
    )
    metadata = runtime_metadata(settings, evaluation_index, fake)
    serialized = json.dumps(metadata)
    assert "secret-not-for-report" not in serialized
    assert "llm_api_key" not in serialized
    assert metadata["configuration"]["rerank_threshold"] == settings.rerank_threshold
    assert metadata["model_revisions"]["embedding"] == "embed-revision"
