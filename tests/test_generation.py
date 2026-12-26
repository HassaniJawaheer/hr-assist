import json
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from openai import OpenAI

from hr_assist.generation import Generator, validate_output
from hr_assist.schemas import ServiceError
from hr_assist.service import resolve_sources


@pytest.mark.parametrize("content", [
    "not json",
    '{"status":"answered","answer":"Oui","evidence_ids":[]}',
    '{"status":"unknown","answer":"Oui","evidence_ids":[]}',
    '{"status":"answered","answer":"  ","evidence_ids":["EVIDENCE_01"]}',
    '{"status":"answered","answer":"Oui","evidence_ids":["unknown"]}',
    '{"status":"insufficient_information","answer":"Non","evidence_ids":["EVIDENCE_01"]}',
    '{"status":"answered","answer":"<think>analyse</think>","evidence_ids":["EVIDENCE_01"]}',
])
def test_invalid_outputs_are_technical_errors(content, chunk):
    with pytest.raises(ServiceError) as error:
        validate_output(content, {"EVIDENCE_01": chunk})
    assert error.value.status_code == 502


def test_only_cited_sources_are_resolved_without_duplicate_pages(chunk):
    other = chunk.model_copy(update={"document_id": "other", "document_name": "other.pdf"})
    multi_page = chunk.model_copy(update={"pages": [1, 2]})
    evidence = {"EVIDENCE_01": chunk, "EVIDENCE_02": multi_page, "EVIDENCE_03": other}
    result = validate_output(json.dumps({"status": "answered", "answer": "La validation est requise.",
                                        "evidence_ids": ["EVIDENCE_01", "EVIDENCE_02", "EVIDENCE_01"]}), evidence)
    sources = resolve_sources(result, evidence)
    assert [source.page for source in sources] == [1, 2]
    assert all(source.document_name == "fiche.pdf" for source in sources)


def test_generation_abstention_has_no_sources(chunk):
    result = validate_output('{"status":"insufficient_information","answer":"Information insuffisante.","evidence_ids":[]}',
                             {"EVIDENCE_01": chunk})
    assert resolve_sources(result, {"EVIDENCE_01": chunk}) == []


def test_sdk_request_uses_constrained_sources_and_token_budget(settings, chunk):
    captured = []

    def respond(request):
        captured.append(json.loads(request.content))
        answer = {"status": "answered", "answer": "La validation est requise.", "evidence_ids": ["EVIDENCE_01"]}
        return httpx.Response(200, json={
            "id": "test", "object": "chat.completion", "created": 0, "model": settings.llm_model,
            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": json.dumps(answer), "reasoning_content": "ignored",
            }}],
        })

    client = OpenAI(api_key="unused-test-placeholder", max_retries=0,
                    http_client=httpx.Client(transport=httpx.MockTransport(respond)))
    generator = Generator(settings, client)
    try:
        result = generator.generate("Question", {"EVIDENCE_01": chunk})
    finally:
        generator.close()
    assert result.status == "answered"
    assert len(captured) == 1
    request = captured[0]
    assert request["max_completion_tokens"] == 1024
    assert request["reasoning_effort"] == "none"
    assert request["response_format"]["json_schema"]["schema"]["properties"]["evidence_ids"]["items"]["enum"] == ["EVIDENCE_01"]
    assert chunk.document_name not in request["messages"][1]["content"]


@pytest.mark.parametrize("status,expected", [(401, 503), (403, 503), (429, 503), (500, 502)])
def test_upstream_errors_are_not_abstentions(settings, chunk, status, expected):
    client = OpenAI(api_key="unused-test-placeholder", max_retries=0,
                    http_client=httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(status, json={"error": "test"}))))
    generator = Generator(settings, client)
    try:
        with pytest.raises(ServiceError) as error:
            generator.generate("Question", {"EVIDENCE_01": chunk})
        assert error.value.status_code == expected
    finally:
        generator.close()


def test_missing_api_key_is_a_configuration_error(settings, chunk):
    with pytest.raises(ServiceError) as error:
        Generator(settings).generate("Question", {"EVIDENCE_01": chunk})
    assert error.value.status_code == 503


def test_truncated_generation_is_rejected(settings, chunk):
    client = Mock()
    client.chat.completions.create.return_value = SimpleNamespace(choices=[SimpleNamespace(
        finish_reason="length", message=SimpleNamespace(content='{}', refusal=None),
    )])
    with pytest.raises(ServiceError) as error:
        Generator(settings, client).generate("Question", {"EVIDENCE_01": chunk})
    assert error.value.status_code == 502
