from fastapi.testclient import TestClient
import logging
import pandas as pd
import backend.main as api
import backend.core as core
import backend.services.analyst as analyst
client=TestClient(api.app)

def test_health(caplog):
    caplog.set_level(logging.INFO,logger="geopulse.api")
    response=client.get("/api/health")
    assert response.status_code==200 and response.json()["status"]=="ok"
    assert any("request_complete" in record.message for record in caplog.records)

def test_hotspot_endpoint_clusters_coordinates():
    points=[{"latitude":40.7,"longitude":-73.9},{"latitude":40.7001,"longitude":-73.9001},{"latitude":40.8,"longitude":-73.8}]
    response=client.post("/api/hotspots",json={"points":points,"eps_m":100,"min_samples":2})
    assert response.status_code==200 and response.json()["cluster_count"]==1

def test_ai_ask_passes_current_evidence(monkeypatch):
    risk_data={"as_of":"2025-01-01","cells":[
      {"cx":1,"cy":2,"latitude":40.7,"longitude":-73.9,"risk_level":"High","recurrence_probability":0.8},
      {"cx":3,"cy":4,"latitude":40.8,"longitude":-73.8,"risk_level":"Low","recurrence_probability":0.1}]}
    monkeypatch.setattr(analyst,"latest_risks",lambda:risk_data)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    response=client.post("/api/ai/ask",json={"question":"Which cell is highest risk?", "topic":"risk"})
    assert response.status_code==200
    data = response.json()
    assert data["status"] == "fallback"
    facts = {item["id"]: item["text"] for item in data["evidence_used"]["facts"]}
    assert "grid (1, 2)" in facts["risk.top1"]
    assert "1 high" in facts["risk.counts"]

def test_trends_endpoint_returns_daily_aggregates(tmp_path,monkeypatch):
    monkeypatch.setattr(core, "DATA_PROCESSED",tmp_path)
    pd.DataFrame({"created_date":["2025-01-01","2025-01-01","2025-01-02"],"count":[2,3,4]}).to_csv(tmp_path/"cell_day_panel.csv",index=False)
    response=client.get("/api/analytics/trends")
    assert response.status_code==200
    assert response.json()["daily"][0]["complaint_count"]==5
