from fastapi.testclient import TestClient

from backend import core
from backend.main import app


def test_trends_date_filter_is_inclusive_and_empty_is_valid(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "DATA_PROCESSED", tmp_path)
    (tmp_path / "observed_panel.csv").write_text(
        "created_date,count\n2025-01-01,2\n2025-01-02,4\n2025-01-03,6\n"
    )
    client = TestClient(app)
    response = client.get("/api/analytics/trends?start=2025-01-02&end=2025-01-02")
    assert response.status_code == 200
    assert response.json()["daily"] == [{"created_date": "2025-01-02", "complaint_count": 4}]
    assert client.get("/api/analytics/trends?start=2026-01-01").json()["daily"] == []
    assert client.get("/api/analytics/trends?start=2025-01-03&end=2025-01-01").status_code == 422


def test_bad_panel_data_returns_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "DATA_PROCESSED", tmp_path)
    (tmp_path / "observed_panel.csv").write_text("created_date,count\n2025-01-01,-2\n")
    assert TestClient(app).get("/api/analytics/trends").status_code == 503
