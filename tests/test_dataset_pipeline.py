"""Train a mapped, non-NYC dataset and serve its independent artifacts."""
import json
import sys

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from pyproj import Transformer

import backend.main as api
import backend.core as core
import scripts.train as cli
from geopulse.data.storage import DatasetPaths


def test_custom_dataset_training_and_api_isolation(tmp_path, monkeypatch):
    rng = np.random.default_rng(42)
    rows = []
    transformer = Transformer.from_crs("EPSG:32643", "EPSG:4326", always_xy=True)
    for cell in range(6):
        lon, lat = transformer.transform(585500 + cell * 10000, 2506500)
        for day in pd.date_range("2025-01-01", periods=100):
            if rng.random() < 0.06 + cell * 0.045:
                rows.append({"when": str(day), "kind": "road", "lat": lat, "lon": lon,
                             "id": str(len(rows))})
    path = tmp_path / "events.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    config = tmp_path / "profile.json"
    config.write_text(json.dumps({
        "timezone": "Asia/Kolkata", "crs": "EPSG:32643", "event_name": "road event",
        "columns": {"created_date": "when", "complaint_type": "kind",
                    "latitude": "lat", "longitude": "lon", "unique_key": "id"},
        "categories": ["road"],
    }))
    processed = tmp_path / "processed"
    artifacts = tmp_path / "artifacts"
    paths = DatasetPaths(tmp_path / "raw" / "indore", processed / "indore",
                         artifacts / "indore", artifacts / "indore" / "recurrence_model.joblib")
    monkeypatch.setattr(cli, "dataset_paths", lambda _: paths)
    monkeypatch.setattr(sys, "argv", ["train", "--dataset", "indore", "--dataset-config",
                                     str(config), "--input", str(path),
                                     "--cell-size-m", "1000", "--horizon-days", "5",
                                     "--observation-start", "2024-12-30", "--observation-end", "2025-04-12"])
    cli.main()
    assert paths.model.exists()
    assert not (artifacts / "recurrence_model.joblib").exists()
    metadata = json.loads((paths.processed / "spatial_metadata.json").read_text())
    assert metadata["dataset_id"] == "indore"
    assert metadata["timezone"] == "Asia/Kolkata"
    assert metadata["event_categories"] == ["road"]
    assert metadata["observation_start"] == "2024-12-30"
    assert metadata["observed_through"] == "2025-04-12"
    assert metadata["as_of"] == "2025-04-13"
    monkeypatch.setattr(core, "ARTIFACTS", artifacts)
    monkeypatch.setattr(core, "DATA_PROCESSED", processed)
    monkeypatch.setattr(core, "MODEL_PATH", artifacts / "recurrence_model.joblib")
    client = TestClient(api.app)
    assert client.get("/api/health").json()["model_available"] is False
    assert client.get("/api/health?dataset=indore").json()["model_available"] is True
    risks = client.get("/api/risks?dataset=indore")
    assert risks.status_code == 200
    assert risks.json()["dataset_id"] == "indore"
    assert risks.json()["crs"] == "EPSG:32643"
    sample = client.get("/api/features/sample?dataset=indore").json()
    predicted = client.post("/api/predict?dataset=indore", json={"features": sample["features"]})
    assert predicted.status_code == 200
    assert predicted.json()["dataset_id"] == "indore"
    location = client.post("/api/predict/location?dataset=indore", json={
        "latitude": sample["latitude"], "longitude": sample["longitude"],
        "include_explanation": True,
    })
    assert location.status_code == 200
    assert location.json()["prediction"]["recurrence_probability"] == predicted.json()["recurrence_probability"]
    assert location.json()["explanation"]["additivity_error"] < 1e-6
    assert client.get("/api/anomalies?dataset=indore").status_code == 200
    assert client.get("/api/explain/shap?dataset=indore").status_code == 200
    assert client.get("/api/performance").status_code == 503
