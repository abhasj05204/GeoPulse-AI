"""Load trusted local model artifacts and enforce dataset identity."""
import logging

from fastapi import HTTPException

from backend.cache import ArtifactCache
from backend.core import _dataset, _paths
from backend.services.integrity import verify_managed_file
from geopulse.models.inference import RecurrencePredictor

logger = logging.getLogger("geopulse.api")
model_cache = ArtifactCache(capacity=4)


def _predictor():
    path = _paths().model
    verify_managed_file(path)
    try:
        # Only server-managed model files may be loaded; joblib is not an upload format.
        predictor = model_cache.get(path, RecurrencePredictor)
    except FileNotFoundError as exc:
        raise HTTPException(503, "Model artifact missing; train the selected dataset") from exc
    except Exception as exc:
        logger.warning("model_load_failed dataset=%s error_type=%s", _dataset.get(), type(exc).__name__)
        raise HTTPException(503, "Model artifact unavailable or invalid; retrain the dataset") from exc
    metadata = getattr(predictor, "spatial_metadata", None) or {}
    if metadata.get("dataset_id", "nyc311") != _dataset.get():
        raise HTTPException(503, "Model belongs to another dataset")
    return predictor


def validate_features(features: dict, expected: list[str]):
    missing = set(expected) - set(features)
    extra = set(features) - set(expected)
    if missing:
        raise ValueError(f"Missing features: {sorted(missing)}")
    if extra:
        raise ValueError("Unexpected features; use the selected model feature contract")
    for name in ("count_7d", "count_30d", "count_90d", "mean_daily_30d",
                 "neighbor_count_30d", "days_since_last"):
        if name in features and features[name] < 0:
            raise ValueError(f"{name} cannot be negative")
    if all(name in features for name in ("count_7d", "count_30d", "count_90d")):
        if not features["count_7d"] <= features["count_30d"] <= features["count_90d"]:
            raise ValueError("Historical counts must be nondecreasing across windows")
    for name, lower, upper in (("day_of_week", 0, 6), ("month", 1, 12)):
        if name in features and not (lower <= features[name] <= upper and float(features[name]).is_integer()):
            raise ValueError(f"{name} must be an integer from {lower} to {upper}")
