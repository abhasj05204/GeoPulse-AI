"""Stateless Gemini Interactions transport; never expose provider errors or keys."""
import os
import re
from threading import BoundedSemaphore

import requests

from geopulse.genai.budget import reserve_provider_request

MODEL_DEFAULT = "gemini-3.8-flash"
ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/interactions"
_slots = BoundedSemaphore(2)


class ProviderError(RuntimeError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def provider_configured():
    return bool(os.getenv("GEMINI_API_KEY", "").strip())


def _output_text(document):
    if not isinstance(document, dict) or document.get("status") != "completed":
        raise ProviderError("incomplete_response")
    # REST returns steps; output_text is an SDK convenience, not a required REST field.
    steps = document.get("steps", [])
    if not isinstance(steps, list):
        raise ProviderError("invalid_response")
    parts = []
    for step in steps:
        if not isinstance(step, dict) or step.get("type") != "model_output":
            continue
        content = step.get("content", [])
        if not isinstance(content, list):
            raise ProviderError("invalid_response")
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                if not isinstance(item.get("text"), str):
                    raise ProviderError("invalid_response")
                parts.append(item["text"])
    output = "".join(parts)
    if not output or len(output) > 8000:
        raise ProviderError("invalid_response")
    return output


def select_json(prompt, schema):
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise ProviderError("not_configured")
    model = os.getenv("GEMINI_MODEL", MODEL_DEFAULT).strip()
    if not re.fullmatch(r"[a-zA-Z0-9._-]{1,128}", model):
        raise ProviderError("invalid_model_config")
    if not _slots.acquire(blocking=False):
        raise ProviderError("busy")
    try:
        try:
            allowed = reserve_provider_request()
        except ValueError as exc:
            raise ProviderError("invalid_budget_config") from exc
        if not allowed:
            raise ProviderError("local_budget_exhausted")
        # No tools, no history, no automatic retries or redirect of credentials.
        response = requests.post(
            ENDPOINT,
            headers={"x-goog-api-key": key, "Content-Type": "application/json",
                     "Api-Revision": "2026-05-20"},
            json={
                "model": model, "input": prompt, "store": False, "stream": False,
                "generation_config": {"max_output_tokens": 1024, "thinking_level": "low"},
                "response_format": {"type": "text", "mime_type": "application/json", "schema": schema},
            },
            timeout=(5, 45), allow_redirects=False,
        )
        code = response.status_code
        if code in (401, 403):
            raise ProviderError("credentials_rejected")
        if code == 429:
            raise ProviderError("quota_exceeded")
        if code >= 500:
            raise ProviderError("provider_unavailable")
        if code != 200:
            raise ProviderError("provider_rejected")
        try:
            return _output_text(response.json()), model
        except ValueError as exc:
            raise ProviderError("invalid_response") from exc
    except requests.Timeout as exc:
        raise ProviderError("timeout") from exc
    except requests.RequestException as exc:
        raise ProviderError("network_error") from exc
    finally:
        _slots.release()
