from fastapi import APIRouter, HTTPException

from backend.core import _dataset, _paths
from backend.schemas import ManualPredictionResponse, PredictionRequest
from backend.services.artifacts import read_json
from backend.services.models import _predictor, validate_features

router = APIRouter(tags=["Models and explanations"])

@router.get("/api/model")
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


@router.get("/api/performance")
def performance():
    path = _paths().artifacts / "evaluation.json"
    if not path.exists():
        raise HTTPException(503, "Evaluation report not found; train a model first")
    return read_json(path)


@router.get("/api/explain")
def explain():
    path = _paths().artifacts / "feature_importance.json"
    if not path.exists():
        raise HTTPException(503, "Feature importance report not found; train a model first")
    return read_json(path)


def _advanced_report(filename: str):
    path = _paths().artifacts / filename
    if not path.exists():
        raise HTTPException(503, "Advanced model report missing; retrain the model")
    return read_json(path)


@router.get("/api/evaluation/curves")
def evaluation_curves():
    return _advanced_report("evaluation_curves.json")


@router.get("/api/explain/shap")
def shap_importance():
    return _advanced_report("shap_importance.json")


@router.post("/api/explain/prediction")
def explain_prediction(payload: PredictionRequest):
    try:
        predictor = _predictor()
        if predictor.explanation_background is None:
            raise HTTPException(503, "SHAP reference unavailable; retrain the model")
        validate_features(payload.features, predictor.features)
        return predictor.explain(payload.features)
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/api/predict", response_model=ManualPredictionResponse, response_model_exclude_none=True)
def predict(payload: PredictionRequest):
    try:
        predictor = _predictor()
        validate_features(payload.features, predictor.features)
        result = predictor.predict([payload.features])[0]
        result["dataset_id"] = _dataset.get()
        if predictor.spatial_metadata is not None:
            result["horizon_days"] = predictor.spatial_metadata["horizon_days"]
        return result
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


