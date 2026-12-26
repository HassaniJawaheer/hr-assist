import socket

import numpy as np
import pytest

from hr_assist.indexing import LocalIndex
from hr_assist.schemas import Chunk, Page


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def reject(*args, **kwargs):
        raise AssertionError("Les tests d’évaluation ne doivent pas accéder au réseau.")

    monkeypatch.setattr(socket.socket, "connect", reject)


@pytest.fixture
def evaluation_index():
    page = Page(document_id="rules", document_name="rules.pdf", document_title="Règles",
                page=1, text="AAA BBB CCC DDD")
    spans = [("noise", 12, 15), ("left", 0, 2), ("right", 2, 7),
             ("second", 8, 11), ("full", 0, 3), ("alternative", 4, 7)]
    chunks = [Chunk(chunk_id=name, document_id=page.document_id, document_name=page.document_name,
                    document_title=page.document_title, page=1, pages=[1],
                    text=page.text[start:end], start=start, end=end) for name, start, end in spans]
    return LocalIndex([page], chunks, np.array([[1.0, 0.0]] * len(chunks)), {})


@pytest.fixture
def calibration_factory(settings, evaluation_index):
    from unittest.mock import Mock

    from evaluation.dataset import Dataset, EvaluationQuestion
    from evaluation.runner import evaluate_dataset
    from hr_assist.schemas import RetrievalResult, SearchHit

    def build(answer_hits=None, unanswerable_hits=None, gold_spans=None):
        if answer_hits is None:
            answer_hits = [("full", 0.5)]
        if unanswerable_hits is None:
            unanswerable_hits = [("noise", 0.1)]
        if gold_spans is None:
            gold_spans = [{"document_name": "rules.pdf", "page": 1, "text": "AAA"}]
        questions = tuple(EvaluationQuestion.model_validate({
            "question_id": identifier, "question": f"Question {identifier}",
            "answerable": answerable, "gold_spans": gold_spans if answerable else [],
        }) for identifier, answerable in (("A", True), ("U", False)))
        results = []
        for pairs in (answer_hits, unanswerable_hits):
            hits = [SearchHit(chunk_id=name, rank=rank, score=score)
                    for rank, (name, score) in enumerate(pairs, 1)]
            results.append(RetrievalResult(bm25=hits, dense=hits, fused=hits, reranked=hits, selected=[]))
        retriever = Mock()
        retriever.search.side_effect = results
        return evaluate_dataset(Dataset("synthetic", questions), "calibration", retriever,
                                evaluation_index, settings)

    return build
