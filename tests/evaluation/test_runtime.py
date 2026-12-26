import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from evaluation import runtime
from evaluation.dataset import Dataset, EvaluationQuestion
from evaluation.runner import evaluate_dataset


def test_runtime_connects_existing_retriever_without_generation(evaluation_index, settings, budget, monkeypatch):
    torch = SimpleNamespace(manual_seed=Mock(), use_deterministic_algorithms=Mock())
    monkeypatch.setitem(sys.modules, "torch", torch)
    embedding = Mock()
    embedding.get_sentence_embedding_dimension.return_value = 2
    embedding.encode.return_value = np.array([1.0, 0.0])
    reranker = Mock(tokenizer=SimpleNamespace(model_max_length=512))
    reranker.predict.side_effect = lambda pairs, **kwargs: [2.0 if "AAA" in passage else -2.0
                                                           for _, passage in pairs]
    monkeypatch.setattr(runtime, "load_index", lambda settings: evaluation_index)
    monkeypatch.setattr(runtime, "load_embedding_model", lambda settings: embedding)
    monkeypatch.setattr(runtime, "load_budget", lambda settings, model: budget)
    monkeypatch.setattr(runtime, "load_reranker", lambda settings: reranker)
    before = settings.model_dump()
    retriever = runtime.build_retriever(settings)
    dataset = Dataset("synthetic", (EvaluationQuestion.model_validate({
        "question_id": "Q1", "question": "AAA ?", "answerable": True,
        "gold_spans": [{"document_name": "rules.pdf", "page": 1, "text": "AAA"}],
    }),))
    first = evaluate_dataset(dataset, "evaluation", retriever, evaluation_index, settings)
    second = evaluate_dataset(dataset, "evaluation", retriever, evaluation_index, settings)
    assert first == second
    assert first.aggregate.stages["selected"].coverage_all.complete_coverage == 1.0
    assert settings.model_dump() == before
    torch.manual_seed.assert_called_once_with(0)
    torch.use_deterministic_algorithms.assert_called_once_with(True)
    assert embedding.encode.call_count == 2
    assert reranker.predict.call_count == 2
