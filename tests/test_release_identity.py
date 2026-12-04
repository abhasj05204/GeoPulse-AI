from fastapi.testclient import TestClient

from backend.main import create_app


def test_release_identity_only_exposes_commit(monkeypatch):
    client = TestClient(create_app())
    monkeypatch.setenv("RENDER_GIT_COMMIT", "a" * 40)
    assert client.get("/api/release").json() == {"commit": "a" * 40}
    monkeypatch.setenv("RENDER_GIT_COMMIT", "not-a-commit")
    assert client.get("/api/release").json() == {"commit": None}
