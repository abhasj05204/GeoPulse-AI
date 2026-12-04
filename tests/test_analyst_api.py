from fastapi import HTTPException
from fastapi.testclient import TestClient

from backend.main import app
from backend.services import analyst
from backend.schemas import AnalystQuestionRequest

client = TestClient(app)


def test_date_filtered_trend_context_and_dataset_isolation(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    calls = []

    def trends(start, end):
        calls.append((str(start), str(end)))
        return {"dataset_id": "chicago311", "data_scope": "observed",
                "daily": [{"created_date": "2025-01-02", "complaint_count": 7}]}

    monkeypatch.setattr(analyst, "daily_trends", trends)
    response = client.post("/api/ai/ask?dataset=chicago311", json={
        "question": "How many events?", "topic": "trends",
        "start": "2025-01-02", "end": "2025-01-02",
    })
    assert response.status_code == 200
    assert calls == [("2025-01-02", "2025-01-02")]
    body = response.json()
    assert "Recorded events: 7" in body["summary"]
    assert "chicago311" in body["summary"]
    other = client.post("/api/ai/ask", json={"question": "Events?", "topic": "trends"})
    assert other.json()["status"] == "insufficient"
    assert other.json()["evidence_used"]["unavailable"] == ["trends"]


def test_location_uses_verified_prediction_and_handles_missing_shap(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    calls = []

    def location(lat, lon, explain):
        calls.append((lat, lon, explain))
        if explain:
            raise HTTPException(503, "SHAP unavailable")
        return {"cell": {"cx": 1, "cy": 2, "latitude": 34.0, "longitude": -117.0},
                "prediction": {"recurrence_probability": 0.4, "risk_level": "Medium", "model_name": "rf"},
                "forecast_start": "2025-01-02", "forecast_end": "2025-01-15"}

    monkeypatch.setattr(analyst, "predict_location", location)
    response = client.post("/api/ai/ask?dataset=usgs_socal", json={
        "question": "Explain this cell", "topic": "location",
        "location": {"latitude": 34, "longitude": -117},
    })
    assert response.status_code == 200
    assert calls == [(34, -117, True), (34, -117, False)]
    data = response.json()
    assert "40.00%" in data["summary"]
    assert "not earthquake forecasting" in data["summary"]
    assert "local_shap" in data["evidence_used"]["unavailable"]


def test_invalid_scope_rejected_and_unknown_cell_not_invented(monkeypatch):
    for payload in [
        {"topic": "location"}, {"topic": "risk", "start": "2025-01-01"},
        {"start": "2025-02-01", "end": "2025-01-01"},
        {"location": {"latitude": 100, "longitude": 0}},
    ]:
        assert client.post("/api/ai/ask", json={"question": "Explain", **payload}).status_code == 422

    def missing(*args):
        raise HTTPException(404, "Unknown cell")

    monkeypatch.setattr(analyst, "predict_location", missing)
    assert client.post("/api/ai/ask", json={"question": "Explain",
                       "location": {"latitude": 40.7, "longitude": -73.9}}).status_code == 404


def test_auto_topic_selection_and_caller_evidence_label(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert analyst.topics_for(AnalystQuestionRequest(question="Compare weekly trends")) == ("trends",)
    result = client.post("/api/ai/summary", json={"question": "What is the count?",
                         "evidence": {"count": 42}}).json()
    assert "Caller-supplied data is not verified" in result["summary"]
    assert result["citations"][0]["source"] == "caller-supplied"
    assert client.get("/api/ai/status").json()["configured"] is False
