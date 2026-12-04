from concurrent.futures import ThreadPoolExecutor

import pytest

from geopulse.genai.budget import RequestBudget
from geopulse.genai.provider import ProviderError, select_json


def test_budget_rolling_windows_and_disabled_provider():
    clock = [0]
    budget = RequestBudget(lambda: clock[0])
    assert not budget.reserve(0, 3)
    assert budget.reserve(2, 3)
    assert budget.reserve(2, 3)
    assert not budget.reserve(2, 3)
    clock[0] = 60
    assert budget.reserve(2, 3)
    assert not budget.reserve(2, 3)
    clock[0] = 86400
    assert budget.reserve(2, 3)


def test_budget_is_atomic_under_concurrent_requests():
    budget = RequestBudget(lambda: 0)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: budget.reserve(3, 10), range(30)))
    assert sum(results) == 3


def test_provider_budget_rejection_does_not_contact_provider(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    monkeypatch.setattr("geopulse.genai.provider.reserve_provider_request", lambda: False)
    monkeypatch.setattr("geopulse.genai.provider.requests.post",
                        lambda *a, **k: pytest.fail("unexpected paid request"))
    with pytest.raises(ProviderError, match="local_budget_exhausted"):
        select_json("question", {})
