"""Exercise the actual projected-event to trained-probability pipeline."""
import json

import numpy as np
import pytest
import pandas as pd
from pyproj import Transformer

from geopulse.features.panel import build_panels
from geopulse.models.inference import RecurrencePredictor
from geopulse.models.train import train_models


def test_projected_events_train_and_predict_latest_cells(tmp_path):
    rng = np.random.default_rng(42)
    rows = []
    transformer = Transformer.from_crs("EPSG:32618", "EPSG:4326", always_xy=True)
    for cell in range(6):
        x = 580500 + cell * 10000
        lon, lat = transformer.transform(x, 4506500)
        for day in pd.date_range("2025-01-01", periods=100):
            if rng.random() < 0.06 + cell * 0.045:
                rows.append({"created_date": day, "longitude": lon, "latitude": lat})
    events = pd.DataFrame(rows)
    panel, history, latest = build_panels(
        events, 1000, 5, observation_start="2025-01-01", observation_end="2025-04-10"
    )
    report = train_models(panel, output_dir=tmp_path, horizon_days=5)
    assert report["spatial_validation"]["status"] == "ok"
    assert report["calibration"]["oof_rows"] > 0
    assert history["count"].sum() == len(events)
    assert latest.created_date.max() == pd.Timestamp("2025-04-11")
    predictor = RecurrencePredictor(tmp_path / "recurrence_model.joblib")
    result = predictor.predict(latest.to_dict(orient="records"))
    assert len(result) == len(latest)
    assert all(0 <= row["recurrence_probability"] <= 1 for row in result)
    assert "xgboost" in report["metrics"]
    assert report["anomaly_detection"]["holdout_rows"] == report["test_rows"]
    curves = json.loads((tmp_path / "evaluation_curves.json").read_text())
    assert sum(map(sum, curves["confusion_matrix"])) == report["test_rows"]
    shap_report = json.loads((tmp_path / "shap_importance.json").read_text())
    assert shap_report["max_additivity_error"] < 1e-6
    row = latest.to_dict(orient="records")[0]
    explanation = predictor.explain(row)
    assert explanation["predicted_probability"] == pytest.approx(result[0]["recurrence_probability"])
    assert explanation["additivity_error"] < 1e-6
    anomaly = predictor.anomalies([row])[0]
    assert isinstance(anomaly["is_anomaly"], bool)
    assert np.isfinite(anomaly["anomaly_score"])
