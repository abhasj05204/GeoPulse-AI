from fastapi.testclient import TestClient

from backend.main import app
from backend.middleware import MAX_BODY_BYTES


def test_body_limit_rejects_oversize_with_correlation_id():
    client = TestClient(app)
    response = client.post("/api/ai/ask", content=b"x" * (MAX_BODY_BYTES + 1))
    assert response.status_code == 413
    assert response.headers["X-Request-ID"]


def test_body_limit_rejects_streaming_body_without_content_length():
    client = TestClient(app)

    def chunks():
        for _ in range(3):
            yield b"x" * (1024 * 1024)

    response = client.post("/api/predict", content=chunks())
    assert response.status_code == 413


def test_small_body_still_reaches_request_validation():
    response = TestClient(app).post("/api/ai/ask", json={"question": ""})
    assert response.status_code == 422


def test_negative_or_conflicting_content_length_rejected():
    client = TestClient(app)
    assert client.post("/api/ai/ask", content=b"{}", headers={"Content-Length": "-1"}).status_code == 400
    assert client.post("/api/ai/ask", content=b"{}", headers=[("Content-Length", "2"), ("Content-Length", "3")]).status_code == 400
