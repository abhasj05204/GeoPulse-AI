import json
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient

import backend.main as api


def test_dataset_scoping_and_no_cross_dataset_fallback(tmp_path, monkeypatch):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "chicago311").mkdir()
    (artifacts / "evaluation.json").write_text(json.dumps({"city": "NYC"}))
    (artifacts / "chicago311" / "evaluation.json").write_text(json.dumps({"city": "Chicago"}))
    monkeypatch.setattr(api, "ARTIFACTS", artifacts)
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
    monkeypatch.setattr(api, "DATA_PROCESSED", tmp_path)
    folder = tmp_path / "indore"
    folder.mkdir()
    (folder / "spatial_metadata.json").write_text(json.dumps({
        "dataset_id": "indore", "crs": "EPSG:32643", "timezone": "Asia/Kolkata",
        "event_name": "road event",
    }))
    items = TestClient(api.app).get("/api/datasets").json()["datasets"]
    assert {item["dataset_id"] for item in items} >= {"nyc311", "chicago311", "indore"}
    assert next(item for item in items if item["dataset_id"] == "indore")["crs"] == "EPSG:32643"
