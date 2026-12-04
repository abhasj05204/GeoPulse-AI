"""Translate WGS84 positions to the exact trained grid cell; never extrapolate."""
from math import floor

import pandas as pd
from fastapi import HTTPException

from backend.core import _dataset
from backend.services.spatial import _spatial_snapshot
from geopulse.spatial.projection import project_points


def predict_location(latitude: float, longitude: float, include_explanation: bool = False):
    predictor, latest, metadata, lon, lat, as_of, horizon = _spatial_snapshot()
    try:
        x, y = project_points(pd.DataFrame({"latitude": [latitude], "longitude": [longitude]}),
                              metadata["crs"], metadata.get("bounds"))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc

    size = int(metadata["cell_size_m"])
    if size <= 0:
        raise HTTPException(503, "Invalid grid size in model metadata")
    cx, cy = floor(float(x[0]) / size), floor(float(y[0]) / size)
    matches = (latest.cx == cx) & (latest.cy == cy)
    if not matches.any():
        raise HTTPException(404, "No recorded history for this grid cell; recurrence estimate unavailable")
    position = int(matches.to_numpy().nonzero()[0][0])
    row = latest.iloc[position]
    features = {name: float(row[name]) for name in predictor.features}
    try:
        prediction = predictor.predict([features])[0]
        explanation = None
        if include_explanation:
            if predictor.explanation_background is None:
                raise HTTPException(503, "SHAP reference unavailable; retrain the model")
            explanation = predictor.explain(features)
    except ValueError as exc:
        raise HTTPException(503, "Invalid model features or explanation artifact") from exc
    return {
        "dataset_id": _dataset.get(),
        "event_name": metadata.get("event_name", "recorded event"),
        "requested_location": {"latitude": latitude, "longitude": longitude},
        "cell": {"cx": cx, "cy": cy, "latitude": float(lat[position]),
                 "longitude": float(lon[position]), "cell_size_m": size, "crs": metadata["crs"]},
        "as_of": metadata["as_of"],
        "observed_through": metadata["observed_through"],
        "forecast_start": (as_of + pd.Timedelta(days=1)).date().isoformat(),
        "forecast_end": (as_of + pd.Timedelta(days=horizon)).date().isoformat(),
        "horizon_days": horizon,
        "sampling_method": metadata.get("sampling_method", "unknown"),
        "features": features,
        "prediction": prediction,
        "explanation": explanation,
    }
