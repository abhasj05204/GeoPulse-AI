import json

from fastapi.testclient import TestClient

import backend.main as api
import backend.core as core
import backend.routes.spatial as spatial
import backend.services.models as models


def test_advanced_reports_and_missing_artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "ARTIFACTS", tmp_path)
    client = TestClient(api.app)
    assert client.get("/api/evaluation/curves").status_code == 503
    assert client.get("/api/explain/shap").status_code == 503
    for filename, endpoint in [
        ("evaluation_curves.json", "/api/evaluation/curves"),
        ("shap_importance.json", "/api/explain/shap"),
    ]:
        (tmp_path / filename).write_text(json.dumps({"method": "test"}))
        assert client.get(endpoint).json() == {"method": "test"}


def test_local_explanation_endpoint(monkeypatch, tmp_path):
    model = tmp_path / "model.joblib"
    model.touch()
    monkeypatch.setattr(core, "MODEL_PATH", model)
    class Predictor:
        explanation_background = True
        features = ["count_7d"]

        def __init__(self, path):
            pass

        def explain(self, row):
            return {"predicted_probability": row["count_7d"] / 10}

    monkeypatch.setattr(models, "RecurrencePredictor", Predictor)
    response = TestClient(api.app).post("/api/explain/prediction", json={"features": {"count_7d": 3}})
    assert response.status_code == 200
    assert response.json()["predicted_probability"] == 0.3


def test_anomaly_endpoint_preserves_spatial_identity(monkeypatch):
    import pandas as pd

    class Predictor:
        anomaly_detector = {"threshold": 0.5, "reference_quantile": 0.95}

        def anomalies(self, rows):
            return [{"anomaly_score": 0.4, "is_anomaly": False},
                    {"anomaly_score": 0.8, "is_anomaly": True}]

    frame = pd.DataFrame({"cx": [1, 2], "cy": [3, 4]})
    metadata = {"as_of": "2025-01-11", "observed_through": "2025-01-10"}
    monkeypatch.setattr(spatial, "_spatial_snapshot", lambda: (
        Predictor(), frame, metadata, [75.0, 76.0], [22.0, 23.0], None, 30,
    ))
    response = TestClient(api.app).get("/api/anomalies")
    assert response.status_code == 200
    assert response.json()["flagged_cells"] == 1
    assert response.json()["cells"][0]["cx"] == 2
    assert response.json()["cells"][0]["longitude"] == 76
