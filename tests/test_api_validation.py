from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_invalid_hotspot_parameters_are_rejected():
    points = [{"latitude": 40.7, "longitude": -73.9}] * 2
    for extra in [{"eps_m": 0}, {"min_samples": 1}, {"eps_m": 100001}]:
        assert client.post("/api/hotspots", json={"points": points, **extra}).status_code == 422


def test_nonfinite_prediction_and_empty_features_rejected():
    assert client.post("/api/predict", json={"features": {}}).status_code == 422
    assert client.post("/api/predict", json={"features": {"count_7d": "NaN"}}).status_code == 422


def test_whitespace_question_rejected_before_provider_call():
    assert client.post("/api/ai/ask", json={"question": "   "}).status_code == 422


def test_hotspot_does_not_echo_uploaded_extra_properties():
    points = [{"latitude": 40.7, "longitude": -73.9, "private_note": "not needed"}] * 2
    result = client.post("/api/hotspots", json={"points": points, "min_samples": 2})
    assert result.status_code == 200
    assert "private_note" not in result.json()["points"][0]
