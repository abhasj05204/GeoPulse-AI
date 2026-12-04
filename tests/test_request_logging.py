from fastapi.testclient import TestClient

from backend.main import create_app


def test_request_correlation_and_validation_does_not_echo_input(caplog):
    client = TestClient(create_app())
    good = client.get("/api/health")
    invalid = client.post("/api/predict/location", json={
        "latitude": "private-token", "longitude": 75,
    })
    unknown = client.get("/api/health?dataset=not-a-dataset")
    assert good.status_code == 200 and invalid.status_code == 422 and unknown.status_code == 404
    assert len({r.headers["X-Request-ID"] for r in (good, invalid, unknown)}) == 3
    assert "private-token" not in invalid.text
    assert invalid.json()["detail"][0]["loc"] == ["body", "latitude"]


def test_unexpected_error_is_sanitized():
    app = create_app()

    @app.get("/test-error")
    def error():
        raise RuntimeError("internal credentials or file paths")

    response = TestClient(app).get("/test-error")
    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error"}
    assert response.headers["X-Request-ID"]
