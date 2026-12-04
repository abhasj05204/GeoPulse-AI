"""Verify the grounded analyst on a saved real dataset and optional live Gemini."""
import json
import os
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.main import app


def main():
    client = TestClient(app)
    params = {"dataset": "usgs_socal"}
    sample = client.get("/api/features/sample", params=params)
    assert sample.status_code == 200
    point = sample.json()
    queries = [
        ("risk", "Which known cells have the highest recurrence probability?", "risk.top1", {}),
        ("trends", "What are the historical recorded event counts?", "trends.total",
         {"start": "2024-12-01", "end": "2024-12-31"}),
        ("model", "How did the selected model perform?", "model.metrics", {}),
        ("importance", "What is global feature importance?", "shap.1", {}),
        ("anomalies", "How many unusual cells are flagged?", "anomaly.count", {}),
        ("location", "Explain the recurrence estimate at this known cell.", "location.prediction",
         {"location": {"latitude": point["latitude"], "longitude": point["longitude"]}}),
    ]
    for topic, question, expected, scope in queries:
        selection = json.dumps({"status": "answered", "fact_ids": [expected]})
        with patch("geopulse.genai.grounding.select_json", return_value=(selection, "mock-test")):
            response = client.post("/api/ai/ask", params=params,
                                   json={"question": question, "topic": topic, **scope})
        assert response.status_code == 200, (topic, response.text[:300])
        body = response.json()
        assert body["status"] == "answered", (topic, body["status"], body["evidence_used"]["unavailable"])
        assert body["citations"][0]["id"] == expected
        assert body["citations"][0]["text"] in body["summary"]
        assert "USGS catalogue experiment only" in body["summary"]
        print(f"Real-artifact grounded evidence check passed: {topic}")

    if not os.getenv("GEMINI_API_KEY", "").strip():
        print("LIVE_GEMINI_SKIPPED: GitHub Actions secret not configured")
        return
    response = client.post("/api/ai/ask", params=params,
                           json={"question": "Which model was selected?", "topic": "model"})
    assert response.status_code == 200
    body = response.json()
    if body["mode"] != "gemini" or body["status"] != "answered":
        raise RuntimeError(f"Live Gemini did not answer: {body['provider_error'] or body['status']}")
    assert body["citations"]
    assert all(citation in body["evidence_used"]["facts"] for citation in body["citations"])
    print("LIVE_GEMINI_PASSED: validated evidence selection")


if __name__ == "__main__":
    main()
