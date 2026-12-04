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


def test_unknown_fields_and_unmatched_paths_are_not_reflected(caplog):
    import logging

    caplog.set_level(logging.INFO, logger="geopulse.api")
    client = TestClient(create_app())
    response = client.post("/api/ai/ask", json={"question": "hello", "private-secret": 1})
    assert response.status_code == 422
    assert "private-secret" not in response.text
    assert response.headers["Cache-Control"] == "no-store"
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    client.get("/private-path-token")
    assert "private-path-token" not in " ".join(
        record.message for record in caplog.records if record.name == "geopulse.api"
    )


def test_registry_failure_is_correlated_and_sanitized(monkeypatch):
    def broken():
        raise OSError("private filesystem location")

    monkeypatch.setattr("backend.main._dataset_ids", broken)
    response = TestClient(create_app()).get("/api/health")
    assert response.status_code == 500
    assert response.headers["X-Request-ID"]
    assert "private filesystem" not in response.text
