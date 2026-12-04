import hashlib
from math import floor
import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pyproj import Transformer

import backend.main as api
import backend.core as core
import backend.services.models as models


@pytest.fixture
def spatial_artifacts(tmp_path, monkeypatch):
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:32643", always_xy=True).transform(75.86, 22.72)
    cx, cy = floor(x / 1000), floor(y / 1000)
    x, y = (cx + 0.5) * 1000, (cy + 0.5) * 1000
    snapshot = tmp_path / "inference_snapshot.csv"
    pd.DataFrame({
        "cx": [cx], "cy": [cy], "created_date": ["2025-01-11"],
        "x_km": [x / 1000], "y_km": [y / 1000], "count_7d": [3],
    }).to_csv(snapshot, index=False)
    metadata = {
        "as_of": "2025-01-11", "observed_through": "2025-01-10",
        "crs": "EPSG:32643", "cell_size_m": 1000, "horizon_days": 5,
        "sampling_method": "daily_random_block",
        "snapshot_sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
    }
    meta_path = tmp_path / "spatial_metadata.json"
    meta_path.write_text(json.dumps(metadata))
    model_path = tmp_path / "model.joblib"
    model_path.touch()

    class Predictor:
        def __init__(self, path):
            assert path == model_path
            self.spatial_metadata = metadata

        def predict(self, rows):
            assert rows[0]["count_7d"] == 3
            return [{"recurrence_probability": 0.6, "risk_level": "High", "risk_score": 60}]

    monkeypatch.setattr(core, "DATA_PROCESSED", tmp_path)
    monkeypatch.setattr(core, "MODEL_PATH", model_path)
    monkeypatch.setattr(models, "RecurrencePredictor", Predictor)
    return snapshot, meta_path


def test_risk_api_uses_latest_snapshot_and_correct_crs(spatial_artifacts):
    response = TestClient(api.app).get("/api/risks")
    assert response.status_code == 200
    data = response.json()
    assert data["observed_through"] == "2025-01-10"
    assert data["as_of"] == "2025-01-11"
    assert data["forecast_start"] == "2025-01-12"
    assert data["forecast_end"] == "2025-01-16"
    assert data["horizon_days"] == 5
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:32643", always_xy=True).transform(75.86, 22.72)
    lon, lat = Transformer.from_crs("EPSG:32643", "EPSG:4326", always_xy=True).transform(
        (floor(x / 1000) + 0.5) * 1000, (floor(y / 1000) + 0.5) * 1000
    )
    assert data["cells"][0]["longitude"] == pytest.approx(lon)
    assert data["cells"][0]["latitude"] == pytest.approx(lat)


def test_risk_api_rejects_tampered_snapshot(spatial_artifacts):
    snapshot, _ = spatial_artifacts
    snapshot.write_text(snapshot.read_text().replace(",3", ",4"))
    response = TestClient(api.app).get("/api/risks")
    assert response.status_code == 503
    assert "fingerprint" in response.json()["detail"]


def test_risk_api_rejects_mismatched_metadata(spatial_artifacts):
    _, metadata = spatial_artifacts
    original = json.loads(metadata.read_text())
    original["cell_size_m"] = 500
    metadata.write_text(json.dumps(original))
    response = TestClient(api.app).get("/api/risks")
    assert response.status_code == 503
    assert "do not match" in response.json()["detail"]


def test_risk_api_never_falls_back_to_labelled_panel(spatial_artifacts):
    snapshot, _ = spatial_artifacts
    snapshot.unlink()
    snapshot.with_name("cell_day_panel.csv").write_text("created_date,count\n2024-01-01,2\n")
    assert TestClient(api.app).get("/api/risks").status_code == 503


def test_trends_prefer_observed_history(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "DATA_PROCESSED", tmp_path)
    (tmp_path / "cell_day_panel.csv").write_text("created_date,count\n2025-01-01,1\n")
    (tmp_path / "observed_panel.csv").write_text("created_date,count\n2025-01-01,1\n2025-01-02,3\n")
    result = TestClient(api.app).get("/api/analytics/trends").json()
    assert result["data_scope"] == "observed"
    assert result["daily"][-1]["complaint_count"] == 3


def test_hotspot_api_rejects_out_of_range_coordinates():
    response = TestClient(api.app).post("/api/hotspots", json={
        "points": [{"latitude": 91, "longitude": 75}, {"latitude": 22, "longitude": 75}],
    })
    assert response.status_code == 422


def test_risk_pagination_and_filter(spatial_artifacts):
    client = TestClient(api.app)
    response = client.get("/api/risks?risk_level=High&limit=1")
    assert response.status_code == 200
    assert response.json()["total_cells"] == 1
    assert response.json()["returned_cells"] == 1
    response = client.get("/api/risks?risk_level=Low")
    assert response.json()["matched_cells"] == 0
    assert response.json()["cells"] == []
    assert client.get("/api/risks?limit=0").status_code == 422
    assert client.get("/api/risks?offset=1").json()["cells"] == []


def test_grid_geometry_rejects_misaligned_centres():
    from backend.services.spatial import validate_grid_geometry

    frame = pd.DataFrame({"cx": [1], "cy": [2], "x_km": [1.5], "y_km": [2.5]})
    validate_grid_geometry(frame, {"cell_size_m": 1000})
    frame.loc[0, "x_km"] = 3.5
    with pytest.raises(ValueError, match="centres"):
        validate_grid_geometry(frame, {"cell_size_m": 1000})
