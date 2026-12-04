"""Smoke test advanced dashboard views without a live backend."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

from geopulse.models.diagnostics import evaluation_diagnostics


def test_dashboard_renders_advanced_artifacts(monkeypatch):
    diagnostics = evaluation_diagnostics([0, 0, 1, 1], [0.2, 0.6, 0.4, 0.8],
                                         [0.1, 0.4, 0.7, 0.9], 0.5)
    responses = {
        "/api/datasets/metadata": {"dataset_id": "nyc311", "spatial_metadata": {"crs": "EPSG:32618"},
                                    "source_quality": {"raw_rows": 12, "valid_rows": 10}},
        "/api/ai/status": {"configured": False},
        "/api/datasets": {"datasets": [{"dataset_id": "nyc311", "event_name": "service request", "crs": "EPSG:32618"}]},
        "/api/health": {"status": "ok", "model_available": True},
        "/api/analytics/summary": {
            "panel_rows": 10, "spatial_cells": 2, "panel_events": 3,
            "date_end": "2025-01-10", "observed_events": 4,
        },
        "/api/performance": {
            "best_model": "xgboost", "temporal_cutoff": "2025-01-05",
            "metrics": {"xgboost": {"pr_auc": 0.7}},
            "baseline": {"pr_auc": 0.4},
        },
        "/api/model": {"decision_threshold": 0.5},
        "/api/analytics/trends": {
            "daily": [{"created_date": "2025-01-10", "complaint_count": 4}],
        },
        "/api/explain": {"features": [
            {"feature": "count_7d", "importance_mean": 0.1, "importance_std": 0.01}
        ]},
        "/api/risks": {"as_of": "2025-01-11", "total_cells": 2, "matched_cells": 2, "cells": [
            {"cx": 1, "cy": 2, "latitude": 40.7, "longitude": -73.9, "risk_level": "High",
             "recurrence_probability": 0.8},
            {"cx": 2, "cy": 2, "latitude": 40.8, "longitude": -73.9, "risk_level": "Low",
             "recurrence_probability": 0.2},
        ]},
        "/api/evaluation/curves": diagnostics,
        "/api/explain/shap": {
            "features": [{"feature": "count_7d", "mean_abs_shap": 0.1}],
            "sample_rows": 4, "reference_rows": 4, "limitations": "Approximate",
        },
        "/api/anomalies": {
            "as_of": "2025-01-11", "observed_through": "2025-01-10",
            "flagged_cells": 1, "cell_count": 2,
            "interpretation": "Unusual activity, not verified incidents",
            "cells": [
                {"cx": 1, "cy": 2, "latitude": 40.7, "longitude": -73.9,
                 "anomaly_score": 0.8, "is_anomaly": True},
                {"cx": 2, "cy": 2, "latitude": 40.8, "longitude": -73.9,
                 "anomaly_score": 0.3, "is_anomaly": False},
            ],
        },
    }

    responses["/api/datasets"]["datasets"].append({
        "dataset_id": "chicago311", "event_name": "street infrastructure request", "crs": "EPSG:32616",
    })
    requests_made = []

    def fake_get(base, path, timeout):
        requests_made.append(path)
        if path.startswith("/api/features/sample"):
            return {"as_of": "2025-01-11", "latitude": 40.7, "longitude": -73.9,
                    "features": {"x_km": 450.0, "y_km": 4640.0}}
        return responses[path.split("?", 1)[0]]

    monkeypatch.setattr("dashboard.api_client.get_json", fake_get)
    monkeypatch.setattr("dashboard.session.get_json", fake_get)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py")).run(timeout=30)
    assert not app.exception
    assert len(app.get("plotly_chart")) == 1
    assert not any(path.startswith("/api/risks") for path in requests_made)

    def visit(page):
        app.sidebar.radio[0].set_value(page).run(timeout=30)
        assert not app.exception, (page, app.exception)

    visit("Dataset Explorer")
    assert app.dataframe
    visit("Spatial Intelligence")
    assert len(app.get("plotly_chart")) == 1
    next(box for box in app.selectbox if box.label == "Map layer").select("Probability-weighted density").run(timeout=30)
    assert not app.exception
    next(button for button in app.button if button.label == "Open cell prediction").click().run(timeout=30)
    assert not app.exception
    assert app.sidebar.radio[0].value == "Risk Prediction"
    assert next(field for field in app.number_input if field.label == "Latitude").value == 40.7
    assert next(field for field in app.number_input if field.label == "Longitude").value == -73.9
    visit("Hotspot Detection")
    visit("Anomaly Detection")
    assert app.get("download_button")[0].proto.label == "Download all anomalies (2 rows)"
    next(box for box in app.checkbox if box.label == "Show flagged cells only").check().run(timeout=30)
    assert not app.exception
    assert app.get("download_button")[0].proto.label == "Download flagged anomalies (1 rows)"
    assert len(app.dataframe[0].value) == 1
    visit("Temporal Analytics")
    assert len(app.get("plotly_chart")) == 1
    visit("Model Lab")
    assert len(app.get("plotly_chart")) == 5
    visit("Explainable AI")
    assert len(app.get("plotly_chart")) == 2

    app.sidebar.selectbox[0].select("chicago311").run(timeout=30)
    requests_made.clear()
    visit("Risk Prediction")
    assert "/api/features/sample?dataset=chicago311" in requests_made
    assert all("?dataset=chicago311" in path for path in requests_made if path != "/api/datasets")
    next(radio for radio in app.radio if radio.label == "Prediction mode").set_value("Engineered features").run(timeout=30)
    assert not app.exception
    assert app.number_input[0].value == 450.0

    sent = []

    def fake_post(base, path, payload, timeout):
        sent.append((path, payload))
        return {"summary": "Recorded event evidence.", "status": "fallback",
                "provider_error": "not_configured", "citations": [],
                "evidence_used": {"facts": []}}

    monkeypatch.setattr("dashboard.session.post_json", fake_post)
    visit("AI Analyst")
    next(box for box in app.selectbox if box.label == "Analysis topic").select("trends").run(timeout=30)
    next(button for button in app.button if button.label == "Ask GeoPulse").click().run(timeout=30)
    assert not app.exception
    assert sent[0][0] == "/api/ai/ask?dataset=chicago311"
    assert sent[0][1]["topic"] == "trends"
    assert any("Local evidence fallback" in warning.value for warning in app.warning)
