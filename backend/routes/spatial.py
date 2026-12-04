from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query

from backend.core import _dataset
from backend.schemas import HotspotRequest, LocationPredictionRequest, LocationPredictionResponse
from backend.services.location import predict_location
from backend.services.spatial import _spatial_snapshot
from geopulse.spatial.hotspots import detect_hotspots

router = APIRouter(tags=["Spatial intelligence"])

@router.get("/api/risks")
def latest_risks(
    risk_level: Literal["Low", "Medium", "High"] | None = None,
    limit: Annotated[int | None, Query(ge=1, le=10000)] = None,
    offset: Annotated[int, Query(ge=0)] = 0,
):
    import pandas as pd

    predictor, latest, metadata, lon, lat, as_of, horizon_days = _spatial_snapshot()
    try:
        predictions = predictor.predict(latest.to_dict(orient="records"))
    except ValueError as exc:
        raise HTTPException(503, f"Invalid spatial features: {exc}") from exc
    cells = [
        {"cx": int(row.cx), "cy": int(row.cy), "latitude": float(la),
         "longitude": float(lo), **pred}
        for (_, row), la, lo, pred in zip(latest.iterrows(), lat, lon, predictions)
    ]
    total = len(cells)
    if risk_level is not None:
        cells = [cell for cell in cells if cell["risk_level"] == risk_level]
    cells.sort(key=lambda cell: (-cell["recurrence_probability"], cell["cx"], cell["cy"]))
    matched = len(cells)
    cells = cells[offset:offset + limit] if limit is not None else cells[offset:]
    return {
        "total_cells": total,
        "matched_cells": matched,
        "returned_cells": len(cells),
        "dataset_id": _dataset.get(),
        "event_name": metadata.get("event_name", "infrastructure service request"),
        "as_of": metadata["as_of"],
        "observed_through": metadata["observed_through"],
        "forecast_start": (as_of + pd.Timedelta(days=1)).date().isoformat(),
        "forecast_end": (as_of + pd.Timedelta(days=horizon_days)).date().isoformat(),
        "horizon_days": horizon_days,
        "crs": metadata["crs"],
        "cell_size_m": metadata["cell_size_m"],
        "sampling_method": metadata.get("sampling_method", "unknown"),
        "cells": cells,
    }


@router.get("/api/features/sample")
def sample_features():
    predictor, latest, metadata, lon, lat, _, _ = _spatial_snapshot()
    row = latest.iloc[0]
    return {
        "dataset_id": _dataset.get(),
        "as_of": metadata["as_of"],
        "latitude": float(lat[0]),
        "longitude": float(lon[0]),
        "features": {name: float(row[name]) for name in predictor.features},
    }


@router.get("/api/anomalies")
def latest_anomalies():
    predictor, latest, metadata, lon, lat, _, _ = _spatial_snapshot()
    if predictor.anomaly_detector is None:
        raise HTTPException(503, "Anomaly detector unavailable; retrain the model")
    try:
        scores = predictor.anomalies(latest.to_dict(orient="records"))
    except ValueError as exc:
        raise HTTPException(503, f"Invalid anomaly features: {exc}") from exc
    cells = [
        {"cx": int(row.cx), "cy": int(row.cy), "latitude": float(la),
         "longitude": float(lo), **score}
        for (_, row), la, lo, score in zip(latest.iterrows(), lat, lon, scores)
    ]
    cells.sort(key=lambda row: row["anomaly_score"], reverse=True)
    return {
        "as_of": metadata["as_of"],
        "observed_through": metadata["observed_through"],
        "threshold": predictor.anomaly_detector["threshold"],
        "reference_quantile": predictor.anomaly_detector["reference_quantile"],
        "flagged_cells": sum(row["is_anomaly"] for row in cells),
        "cell_count": len(cells),
        "cells": cells,
        "interpretation": "Unusual activity relative to development observations, not verified incidents.",
    }


@router.post("/api/hotspots")
def hotspots(payload: HotspotRequest):
    try:
        import pandas as pd

        result = detect_hotspots(
            pd.DataFrame([point.model_dump() for point in payload.points]), payload.eps_m, payload.min_samples, crs=payload.crs
        )
        return {
            "points": result.to_dict(orient="records"),
            "cluster_count": int(result.loc[result.cluster >= 0, "cluster"].nunique()),
            "noise_count": int((result.cluster == -1).sum()),
        }
    except (ValueError, KeyError) as exc:
        raise HTTPException(422, str(exc)) from exc




@router.post("/api/predict/location", response_model=LocationPredictionResponse)
def location_prediction(payload: LocationPredictionRequest):
    return predict_location(payload.latitude, payload.longitude, payload.include_explanation)
