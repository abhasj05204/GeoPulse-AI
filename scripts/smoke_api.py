"""Smoke test a saved, independently trained real-data artifact without deployment."""
import json

from fastapi.testclient import TestClient

from backend.main import app
from backend.services.models import model_cache


def main():
    client = TestClient(app)
    dataset = {"dataset": "usgs_socal"}
    for route in ("health", "ready", "datasets/metadata", "model", "performance",
                  "analytics/summary", "analytics/trends", "risks", "anomalies",
                  "features/sample", "explain/shap", "evaluation/curves"):
        response = client.get(f"/api/{route}", params=dataset)
        assert response.status_code == 200, (route, response.text[:300])
        assert response.headers["X-Request-ID"]

    sample = client.get("/api/features/sample", params=dataset).json()
    direct = client.post("/api/predict", params=dataset, json={"features": sample["features"]})
    located = client.post("/api/predict/location", params=dataset, json={
        "latitude": sample["latitude"], "longitude": sample["longitude"],
        "include_explanation": True,
    })
    assert direct.status_code == located.status_code == 200
    output = located.json()
    assert abs(direct.json()["recurrence_probability"] - output["prediction"]["recurrence_probability"]) < 1e-10
    assert output["explanation"]["additivity_error"] < 1e-6
    assert output["dataset_id"] == dataset["dataset"]
    assert client.get("/api/ready").status_code == 503
    assert len(model_cache._entries) == 1
    print(json.dumps({"dataset": dataset["dataset"], "status": "passed",
                      "coordinate_prediction_parity": True,
                      "shap_additivity_error": output["explanation"]["additivity_error"],
                      "cached_models": len(model_cache._entries)}, indent=2))


if __name__ == "__main__":
    main()
