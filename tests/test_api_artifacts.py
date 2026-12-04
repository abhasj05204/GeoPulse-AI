import json

from fastapi.testclient import TestClient

from backend import core
from backend.main import app
from backend.services import models


def test_corrupt_json_and_model_return_503(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "ARTIFACTS", tmp_path)
    monkeypatch.setattr(core, "MODEL_PATH", tmp_path / "model.joblib")
    (tmp_path / "evaluation.json").write_text('{"value": NaN}')
    (tmp_path / "model.joblib").write_bytes(b"not a trusted model")
    client = TestClient(app)
    assert client.get("/api/performance").status_code == 503
    response = client.get("/api/model")
    assert response.status_code == 503
    assert str(tmp_path) not in response.text
    (tmp_path / "evaluation.json").write_text(json.dumps({"value": 1}))
    assert client.get("/api/performance").json() == {"value": 1}


def test_model_cache_invalidates_for_replaced_artifact(tmp_path, monkeypatch):
    path = tmp_path / "model.joblib"
    path.write_text("first")
    monkeypatch.setattr(core, "MODEL_PATH", path)
    calls = []

    class Predictor:
        spatial_metadata = None
        calibration = None
        features = ["count_7d"]
        decision_threshold = 0.5
        risk_thresholds = {"medium": 0.4, "high": 0.7}

        def __init__(self, path):
            calls.append(path)
            self.model_name = path.read_text()

    monkeypatch.setattr(models, "RecurrencePredictor", Predictor)
    client = TestClient(app)
    assert client.get("/api/model").json()["model_name"] == "first"
    assert client.get("/api/model").json()["model_name"] == "first"
    assert len(calls) == 1
    replacement = tmp_path / "replacement"
    replacement.write_text("second")
    replacement.replace(path)
    assert client.get("/api/model").json()["model_name"] == "second"
    assert len(calls) == 2
