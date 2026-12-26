from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from hr_assist.api import create_app
from hr_assist.indexing import LocalIndex
from hr_assist.retrieval import Retriever
from hr_assist.service import Assistant
from hr_assist.schemas import AskResponse, ServiceError


def assistant_stub():
    return SimpleNamespace(
        generator=SimpleNamespace(client=None, close=Mock()),
        ask=Mock(return_value=AskResponse(status="insufficient_information", answer="Information insuffisante.", sources=[])),
    )


def test_lifespan_loads_once_and_swagger_is_available():
    assistant = assistant_stub()
    factory = Mock(return_value=assistant)
    with TestClient(create_app(factory)) as client:
        assert client.get("/health").json()["generation_configured"] is False
        assistant.generator.client = object()
        assert client.get("/health").json()["generation_configured"] is True
        assert client.get("/docs").status_code == 200
        for _ in range(2):
            assert client.post("/ask", json={"question": "Une question ?"}).status_code == 200
        factory.assert_called_once()
    assistant.generator.close.assert_called_once()


@pytest.mark.parametrize("question", ["", "   ", "x" * 2001, None, 123])
def test_invalid_questions_are_rejected(question):
    assistant = assistant_stub()
    with TestClient(create_app(lambda settings: assistant)) as client:
        assert client.post("/ask", json={"question": question}).status_code == 422
    assistant.ask.assert_not_called()


def test_technical_error_is_not_a_functional_abstention():
    assistant = assistant_stub()
    assistant.ask.side_effect = ServiceError("Délai dépassé.", 504)
    with TestClient(create_app(lambda settings: assistant)) as client:
        result = client.post("/ask", json={"question": "Une question ?"})
    assert result.status_code == 504
    assert "status" not in result.json()


def test_internal_errors_do_not_leak_details():
    assistant = assistant_stub()
    assistant.ask.side_effect = RuntimeError("private internal detail")
    with TestClient(create_app(lambda settings: assistant)) as client:
        result = client.post("/ask", json={"question": "Une question ?"})
    assert result.status_code == 500
    assert "private internal detail" not in result.text


@pytest.mark.parametrize("question,vector,status", [
    ("x" * 33, [1.0, 0.0], 422),
    ("validation", [float("nan"), 0.0], 500),
])
def test_question_budget_and_internal_errors_stay_distinct(chunk, settings, budget, question, vector, status):
    embedding = Mock()
    embedding.get_sentence_embedding_dimension.return_value = 2
    embedding.encode.return_value = np.array(vector)
    reranker = Mock()
    generator = Mock(client=None)
    index = LocalIndex([], [chunk], np.array([[1.0, 0.0]]), {})
    retriever = Retriever(settings, index, embedding, reranker, budget)
    assistant = Assistant(retriever, generator)
    with TestClient(create_app(lambda settings: assistant)) as client:
        response = client.post("/ask", json={"question": question})
    assert response.status_code == status
    if status == 422:
        assert "Question trop longue" in response.json()["detail"]
        embedding.encode.assert_not_called()
    else:
        embedding.encode.assert_called_once()
        assert "Embedding" not in response.text
    reranker.predict.assert_not_called()
    generator.generate.assert_not_called()
