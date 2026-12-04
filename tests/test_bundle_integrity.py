"""Published bundle verification and concurrent generation boundaries."""
import json

from fastapi.testclient import TestClient

from backend import core
from backend.main import create_app
from geopulse.data.publication import MANIFEST, MARKER, sha256_file


def test_published_report_hash_and_marker(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "ARTIFACTS", tmp_path)
    report = tmp_path / "evaluation.json"
    report.write_text('{"value": 1}')
    manifest = {"schema_version": 1, "dataset_id": "nyc311", "generation": "one",
                "files": {"artifacts": {"evaluation.json": sha256_file(report)}}}
    (tmp_path / MANIFEST).write_text(json.dumps(manifest))
    client = TestClient(create_app())
    assert client.get("/api/performance").json() == {"value": 1}
    report.write_text('{"value": 2}')
    assert client.get("/api/performance").status_code == 503
    manifest["files"]["artifacts"]["evaluation.json"] = sha256_file(report)
    (tmp_path / MANIFEST).write_text(json.dumps(manifest))
    assert client.get("/api/performance").json() == {"value": 2}
    (tmp_path / MARKER).touch()
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/performance").status_code == 503


def test_generation_change_during_request_is_not_served(monkeypatch):
    generations = iter(["first", "second"])
    monkeypatch.setattr("backend.main.publication_signature", lambda: next(generations))
    app = create_app()

    @app.get("/api/test-generation")
    def endpoint():
        return {"result": "mixed generation"}

    response = TestClient(app).get("/api/test-generation")
    assert response.status_code == 503
    assert "mixed generation" not in response.text
