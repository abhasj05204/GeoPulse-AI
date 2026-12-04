"""FastAPI service for inference, analytics, hotspots, and grounded GenAI."""
import hashlib
import io
import json
import logging
import os
import time
from math import isfinite
from contextvars import ContextVar
import re

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from geopulse.config import ARTIFACTS, DATA_PROCESSED, MODEL_PATH
from geopulse.data.profiles import PROFILES
from geopulse.data.storage import DatasetPaths
from geopulse.genai.analyst import summarize
from geopulse.models.inference import RecurrencePredictor
from geopulse.spatial.hotspots import detect_hotspots
from geopulse.spatial.projection import cell_centers

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("geopulse.api")
app = FastAPI(
    title="GeoPulse AI API",
    version="0.5.1",
    description="Geospatial complaint recurrence analytics",
)


_dataset = ContextVar("dataset_id", default="nyc311")


def _paths(dataset_id=None):
    selected = dataset_id or _dataset.get()
    if selected == "nyc311":
        return DatasetPaths(DATA_PROCESSED.parent / "raw", DATA_PROCESSED, ARTIFACTS, MODEL_PATH)
    artifacts = ARTIFACTS / selected
    return DatasetPaths(DATA_PROCESSED.parent / "raw" / selected, DATA_PROCESSED / selected,
                        artifacts, artifacts / "recurrence_model.joblib")


def _predictor():
    predictor = RecurrencePredictor(_paths().model)
    metadata = getattr(predictor, "spatial_metadata", None) or {}
    if metadata.get("dataset_id", "nyc311") != _dataset.get():
        raise HTTPException(503, "Model belongs to another dataset")
    return predictor


def _dataset_ids():
    ids = set(PROFILES)
    if DATA_PROCESSED.exists():
        for path in DATA_PROCESSED.iterdir():
            if path.is_dir() and re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", path.name):
                if (path / "spatial_metadata.json").is_file():
                    ids.add(path.name)
    return sorted(ids, key=lambda value: (value != "nyc311", value))


@app.get("/api/datasets")
def datasets():
    results = []
    for dataset_id in _dataset_ids():
        paths = _paths(dataset_id)
        metadata_path = paths.processed / "spatial_metadata.json"
        metadata = {}
        if metadata_path.is_file():
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                pass
        profile = PROFILES.get(dataset_id)
        results.append({
            "dataset_id": dataset_id,
            "event_name": metadata.get("event_name", profile.event_name if profile else "recorded event"),
            "crs": metadata.get("crs", profile.crs if profile else None),
            "timezone": metadata.get("timezone", profile.timezone if profile else None),
            "model_available": paths.model.is_file(),
            "observed_through": metadata.get("observed_through"),
        })
    return {"datasets": results}


@app.middleware("http")
async def request_logging(request: Request, call_next):
    started = time.perf_counter()
    dataset_id = request.query_params.get("dataset", "nyc311")
    if dataset_id not in _dataset_ids():
        return JSONResponse(status_code=404, content={"detail": "Unknown dataset"})
    token = _dataset.set(dataset_id)
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("request_failed method=%s path=%s", request.method, request.url.path)
        raise
    finally:
        _dataset.reset(token)
    logger.info(
        "request_complete method=%s path=%s status=%s duration_ms=%.1f",
        request.method, request.url.path, response.status_code,
        (time.perf_counter() - started) * 1000,
    )
    return response


class PredictionRequest(BaseModel):
    features: dict[str, float] = Field(...)


class HotspotRequest(BaseModel):
    points: list[dict] = Field(..., min_length=2, max_length=10000)
    eps_m: float = 500
    min_samples: int = 10
    crs: str | None = None


class AnalystRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    evidence: dict = Field(...)


class AnalystQuestionRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)


@app.get("/api/health")
def health():
    return {"status": "ok", "model_available": _paths().model.exists(), "dataset_id": _dataset.get()}


@app.get("/api/model")
def model_info():
    if not _paths().model.exists():
        raise HTTPException(503, "Train a model first")
    predictor = _predictor()
    return {
        "dataset_id": _dataset.get(),
        "model_name": predictor.model_name,
        "features": predictor.features,
        "decision_threshold": predictor.decision_threshold,
        "risk_thresholds": predictor.risk_thresholds,
        "spatial_metadata": predictor.spatial_metadata,
        "calibration": predictor.calibration,
    }


@app.get("/api/performance")
def performance():
    path = _paths().artifacts / "evaluation.json"
    if not path.exists():
        raise HTTPException(503, "Evaluation report not found; train a model first")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/explain")
def explain():
    path = _paths().artifacts / "feature_importance.json"
    if not path.exists():
        raise HTTPException(503, "Feature importance report not found; train a model first")
    return json.loads(path.read_text(encoding="utf-8"))


def _advanced_report(filename: str):
    path = _paths().artifacts / filename
    if not path.exists():
        raise HTTPException(503, "Advanced model report missing; retrain the model")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/evaluation/curves")
def evaluation_curves():
    return _advanced_report("evaluation_curves.json")


@app.get("/api/explain/shap")
def shap_importance():
    return _advanced_report("shap_importance.json")


@app.post("/api/explain/prediction")
def explain_prediction(payload: PredictionRequest):
    try:
        predictor = _predictor()
        if predictor.explanation_background is None:
            raise HTTPException(503, "SHAP reference unavailable; retrain the model")
        if not all(isfinite(value) for value in payload.features.values()):
            raise ValueError("Prediction features must be finite")
        return predictor.explain(payload.features)
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/analytics/summary")
def analytics_summary():
    import pandas as pd

    path = _paths().processed / "cell_day_panel.csv"
    if not path.exists():
        raise HTTPException(503, "Processed panel not found; run the training pipeline first")
    df = pd.read_csv(path)
    observed = _paths().processed / "observed_panel.csv"
    history = pd.read_csv(observed) if observed.exists() else df
    return {
        "dataset_id": _dataset.get(),
        "observed_rows": len(history),
        "observed_events": int(history["count"].sum()),
        "observed_through": str(history.created_date.max()),
        "panel_rows": len(df),
        "spatial_cells": int(df[["cx", "cy"]].drop_duplicates().shape[0]),
        "date_start": str(df.created_date.min()),
        "date_end": str(df.created_date.max()),
        "panel_events": int(df["count"].sum()),
    }


@app.get("/api/analytics/trends")
def analytics_trends():
    import pandas as pd

    path = _paths().processed / "cell_day_panel.csv"
    if not path.exists():
        raise HTTPException(503, "Processed panel not found; run the training pipeline first")
    observed = _paths().processed / "observed_panel.csv"
    df = pd.read_csv(observed if observed.exists() else path)
    daily = df.groupby("created_date", as_index=False)["count"].sum().sort_values("created_date")
    return {
        "dataset_id": _dataset.get(),
        "daily": daily.rename(columns={"count": "complaint_count"}).to_dict(orient="records"),
        "data_scope": "observed" if observed.exists() else "labelled",
    }


def _spatial_snapshot():
    import pandas as pd

    snapshot_path = _paths().processed / "inference_snapshot.csv"
    metadata_path = _paths().processed / "spatial_metadata.json"
    if not snapshot_path.exists() or not metadata_path.exists() or not _paths().model.exists():
        raise HTTPException(503, "Spatial snapshot or model missing; rerun the training pipeline")

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        predictor = _predictor()
        if predictor.spatial_metadata != metadata:
            raise ValueError("Model and spatial snapshot metadata do not match")
        contents = snapshot_path.read_bytes()
        if hashlib.sha256(contents).hexdigest() != metadata["snapshot_sha256"]:
            raise ValueError("Inference snapshot fingerprint does not match")
        latest = pd.read_csv(io.BytesIO(contents))
        latest["created_date"] = pd.to_datetime(latest.created_date)
        if (
            latest.empty
            or latest.created_date.isna().any()
            or latest.created_date.nunique() != 1
            or latest.created_date.max().date().isoformat() != metadata["as_of"]
            or latest.duplicated(["cx", "cy"]).any()
        ):
            raise ValueError("Invalid inference snapshot dates or cells")
        lon, lat = cell_centers(latest, metadata["crs"])
        as_of = pd.Timestamp(metadata["as_of"])
        horizon_days = int(metadata["horizon_days"])
        if horizon_days <= 0 or as_of != pd.Timestamp(metadata["observed_through"]) + pd.Timedelta(days=1):
            raise ValueError("Invalid inference date or horizon metadata")
    except (ValueError, KeyError, TypeError, FileNotFoundError) as exc:
        raise HTTPException(503, f"Invalid spatial artifacts: {exc}; rerun training") from exc

    return predictor, latest, metadata, lon, lat, as_of, horizon_days


@app.get("/api/risks")
def latest_risks():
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
    return {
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


@app.get("/api/features/sample")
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


@app.get("/api/anomalies")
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


@app.post("/api/predict")
def predict(payload: PredictionRequest):
    try:
        predictor = _predictor()
        result = predictor.predict([payload.features])[0]
        result["dataset_id"] = _dataset.get()
        if predictor.spatial_metadata is not None:
            result["horizon_days"] = predictor.spatial_metadata["horizon_days"]
        return result
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/api/hotspots")
def hotspots(payload: HotspotRequest):
    try:
        import pandas as pd

        result = detect_hotspots(
            pd.DataFrame(payload.points), payload.eps_m, payload.min_samples, crs=payload.crs
        )
        return {
            "points": result.to_dict(orient="records"),
            "cluster_count": int(result.loc[result.cluster >= 0, "cluster"].nunique()),
            "noise_count": int((result.cluster == -1).sum()),
        }
    except (ValueError, KeyError) as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/api/ai/summary")
def ai_summary(payload: AnalystRequest):
    if len(str(payload.evidence)) > 12000:
        raise HTTPException(413, "Evidence context exceeds 12,000 characters")
    try:
        return {"summary": summarize(payload.question, payload.evidence)}
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/api/ai/ask")
def ai_ask(payload: AnalystQuestionRequest):
    try:
        risk_data = latest_risks()
        risks = risk_data["cells"]
        report = performance()
        importance = explain()
        counts = {
            level: sum(1 for row in risks if row["risk_level"] == level)
            for level in ("High", "Medium", "Low")
        }
        top = sorted(risks, key=lambda row: row["recurrence_probability"], reverse=True)[:10]
        evidence = {
            "dataset_id": _dataset.get(),
            "event_name": risk_data.get("event_name", "infrastructure service request"),
            "as_of": risk_data["as_of"],
            "observed_through": risk_data.get("observed_through"),
            "forecast_start": risk_data.get("forecast_start"),
            "forecast_end": risk_data.get("forecast_end"),
            "sampling_method": risk_data.get("sampling_method", "unknown"),
            "cell_count": len(risks),
            "risk_band_counts": counts,
            "top_10_recurrence_cells": top,
            "model_evaluation": report,
            "top_feature_importance": importance["features"][:8],
        }
        if len(str(evidence)) > 12000:
            evidence["top_10_recurrence_cells"] = top[:5]
        if len(str(evidence)) > 12000:
            raise HTTPException(413, "Generated evidence context exceeds 12,000 characters")
        return {"summary": summarize(payload.question, evidence), "evidence_used": evidence}
    except HTTPException:
        raise
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
