import json

import pytest
import requests

from geopulse.genai.provider import ProviderError, select_json


@pytest.fixture(autouse=True)
def independent_provider_budget(monkeypatch):
    monkeypatch.setattr("geopulse.genai.provider.reserve_provider_request", lambda: True)


class Response:
    def __init__(self, status=200, document=None):
        self.status_code = status
        self.document = document

    def json(self):
        return self.document


def test_documented_interactions_response_and_stateless_request(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-secret")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.8-flash")
    captured = {}

    def fake_post(url, **kwargs):
        captured.update(url=url, **kwargs)
        return Response(document={"status": "completed", "steps": [
            {"type": "thought", "content": [{"type": "text", "text": "not output"}]},
            {"type": "model_output", "content": [{"type": "text", "text": '{"status":"insufficient","fact_ids":[]}'}]},
        ]})

    monkeypatch.setattr("geopulse.genai.provider.requests.post", fake_post)
    raw, model = select_json("test", {"type": "object"})
    assert json.loads(raw)["status"] == "insufficient"
    assert model == "gemini-3.8-flash"
    assert captured["url"].endswith("/v1beta/interactions")
    assert captured["headers"]["x-goog-api-key"] == "test-secret"
    assert captured["json"]["store"] is False
    assert captured["json"]["stream"] is False
    assert captured["json"]["response_format"]["mime_type"] == "application/json"
    assert "tools" not in captured["json"]
    assert captured["allow_redirects"] is False


@pytest.mark.parametrize(("status", "code"), [
    (400, "provider_rejected"), (401, "credentials_rejected"), (403, "credentials_rejected"),
    (429, "quota_exceeded"), (503, "provider_unavailable"), (302, "provider_rejected"),
])
def test_provider_http_failures_are_sanitized(monkeypatch, status, code):
    monkeypatch.setenv("GEMINI_API_KEY", "test-secret")
    monkeypatch.setattr("geopulse.genai.provider.requests.post",
                        lambda *args, **kwargs: Response(status, {"secret": "not exposed"}))
    with pytest.raises(ProviderError) as error:
        select_json("test", {})
    assert error.value.code == code
    assert "secret" not in str(error.value)


@pytest.mark.parametrize("document", [
    {"status": "incomplete", "steps": []},
    {"status": "completed", "steps": []},
    {"status": "completed", "steps": "invalid"},
    {"status": "completed", "steps": [{"type": "model_output", "content": [{"type": "text", "text": 1}]}]},
])
def test_invalid_or_incomplete_provider_output(monkeypatch, document):
    monkeypatch.setenv("GEMINI_API_KEY", "test-secret")
    monkeypatch.setattr("geopulse.genai.provider.requests.post",
                        lambda *args, **kwargs: Response(document=document))
    with pytest.raises(ProviderError):
        select_json("test", {})


def test_missing_key_and_timeout(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ProviderError, match="not_configured"):
        select_json("test", {})
    monkeypatch.setenv("GEMINI_API_KEY", "test-secret")

    def timeout(*args, **kwargs):
        raise requests.Timeout("private detail")

    monkeypatch.setattr("geopulse.genai.provider.requests.post", timeout)
    with pytest.raises(ProviderError, match="timeout"):
        select_json("test", {})
