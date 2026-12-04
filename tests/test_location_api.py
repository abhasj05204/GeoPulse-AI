from math import floor

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pyproj import Transformer

from backend.main import app
from backend.services import location


@pytest.fixture
def known_cell(monkeypatch):
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:32643", always_xy=True).transform(75.86, 22.72)
    cx, cy = floor(x / 1000), floor(y / 1000)
    lon, lat = Transformer.from_crs("EPSG:32643", "EPSG:4326", always_xy=True).transform(
        (cx + 0.5) * 1000, (cy + 0.5) * 1000
    )

    class Predictor:
        features = ["count_7d"]
        explanation_background = True

        def predict(self, rows):
            assert rows == [{"count_7d": 3.0}]
            return [{"recurrence_probability": 0.6, "risk_score": 60, "risk_level": "High",
                     "predicted_recurrence": True, "decision_threshold": 0.5, "model_name": "test"}]

        def explain(self, row):
            return {"predicted_probability": 0.6}

    latest = pd.DataFrame({"cx": [cx], "cy": [cy], "count_7d": [3]})
    metadata = {"crs": "EPSG:32643", "cell_size_m": 1000,
                "as_of": "2025-01-11", "observed_through": "2025-01-10",
                "bounds": [75.0, 22.0, 76.5, 23.5]}
    monkeypatch.setattr(location, "_spatial_snapshot", lambda: (
        Predictor(), latest, metadata, [lon], [lat], pd.Timestamp("2025-01-11"), 5,
    ))
    return cx, cy


def test_location_uses_trained_cell_and_snapshot_features(known_cell):
    result = TestClient(app).post("/api/predict/location", json={
        "latitude": 22.72, "longitude": 75.86, "include_explanation": True,
    })
    assert result.status_code == 200
    body = result.json()
    assert (body["cell"]["cx"], body["cell"]["cy"]) == known_cell
    assert body["features"] == {"count_7d": 3.0}
    assert body["prediction"]["recurrence_probability"] == 0.6
    assert body["explanation"]["predicted_probability"] == 0.6
    assert body["forecast_start"] == "2025-01-12"
    assert body["forecast_end"] == "2025-01-16"


def test_unknown_cell_and_outside_bounds_are_not_extrapolated(known_cell):
    client = TestClient(app)
    assert client.post("/api/predict/location", json={"latitude": 22.8, "longitude": 75.9}).status_code == 404
    assert client.post("/api/predict/location", json={"latitude": 40.7, "longitude": -73.9}).status_code == 422
    assert client.post("/api/predict/location", json={"latitude": 91, "longitude": 75}).status_code == 422
