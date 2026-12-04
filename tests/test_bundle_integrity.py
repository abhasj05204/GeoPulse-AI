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


def test_catalog_verifies_each_dataset_in_its_own_context(tmp_path, monkeypatch):
    processed = tmp_path / "processed"
    artifacts = tmp_path / "artifacts"
    monkeypatch.setattr(core, "DATA_PROCESSED", processed)
    monkeypatch.setattr(core, "ARTIFACTS", artifacts)
    for dataset, label in [("nyc311", "NYC event"), ("chicago311", "Chicago event")]:
        directory = processed if dataset == "nyc311" else processed / dataset
        output = artifacts if dataset == "nyc311" else artifacts / dataset
        directory.mkdir(parents=True, exist_ok=True)
        output.mkdir(parents=True, exist_ok=True)
        metadata = directory / "spatial_metadata.json"
        metadata.write_text(json.dumps({"dataset_id": dataset, "event_name": label}))
        (output / MANIFEST).write_text(json.dumps({
            "schema_version": 1, "dataset_id": dataset,
            "files": {"processed": {"spatial_metadata.json": sha256_file(metadata)}},
        }))
    client = TestClient(create_app())
    for selected in ("nyc311", "chicago311"):
        response = client.get("/api/datasets", params={"dataset": selected})
        assert response.status_code == 200
        items = {item["dataset_id"]: item["event_name"] for item in response.json()["datasets"]}
        assert items["nyc311"] == "NYC event"
        assert items["chicago311"] == "Chicago event"
    assert client.get("/api/health").json()["dataset_id"] == "nyc311"
