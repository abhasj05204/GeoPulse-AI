import json
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient

import backend.main as api
import backend.core as core
import backend.services.models as models


def test_dataset_scoping_and_no_cross_dataset_fallback(tmp_path, monkeypatch):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "chicago311").mkdir()
    (artifacts / "evaluation.json").write_text(json.dumps({"city": "NYC"}))
    (artifacts / "chicago311" / "evaluation.json").write_text(json.dumps({"city": "Chicago"}))
    monkeypatch.setattr(core, "ARTIFACTS", artifacts)
    client = TestClient(api.app)
    assert client.get("/api/performance").json()["city"] == "NYC"
    assert client.get("/api/performance?dataset=chicago311").json()["city"] == "Chicago"
    assert client.get("/api/performance?dataset=../private").status_code == 404
    with ThreadPoolExecutor(max_workers=4) as executor:
        ids = ["nyc311", "chicago311"] * 4
        cities = list(executor.map(lambda value: client.get("/api/performance",
                                                           params={"dataset": value}).json()["city"], ids))
    assert cities == ["NYC", "Chicago"] * 4
    (artifacts / "chicago311" / "evaluation.json").unlink()
    assert client.get("/api/performance?dataset=chicago311").status_code == 503


def test_registry_discovers_custom_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "DATA_PROCESSED", tmp_path)
    folder = tmp_path / "indore"
    folder.mkdir()
    (folder / "spatial_metadata.json").write_text(json.dumps({
        "dataset_id": "indore", "crs": "EPSG:32643", "timezone": "Asia/Kolkata",
        "event_name": "road event",
    }))
    items = TestClient(api.app).get("/api/datasets").json()["datasets"]
    assert {item["dataset_id"] for item in items} >= {"nyc311", "chicago311", "indore"}
    assert next(item for item in items if item["dataset_id"] == "indore")["crs"] == "EPSG:32643"


def test_wrong_dataset_model_is_rejected(tmp_path, monkeypatch):
    artifacts = tmp_path / "artifacts"
    (artifacts / "chicago311").mkdir(parents=True)
    (artifacts / "chicago311" / "recurrence_model.joblib").touch()
    monkeypatch.setattr(core, "ARTIFACTS", artifacts)

    class Predictor:
        spatial_metadata = {"dataset_id": "nyc311"}
        def __init__(self, path):
            pass

    monkeypatch.setattr(models, "RecurrencePredictor", Predictor)
    client = TestClient(api.app)
    response = client.get("/api/model?dataset=chicago311")
    assert response.status_code == 503
    assert "another dataset" in response.json()["detail"]
