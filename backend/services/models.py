"""Load trusted local model artifacts and enforce dataset identity."""
import logging

from fastapi import HTTPException

from backend.cache import ArtifactCache
from backend.core import _dataset, _paths
from geopulse.models.inference import RecurrencePredictor

logger = logging.getLogger("geopulse.api")
model_cache = ArtifactCache(capacity=4)


def _predictor():
    path = _paths().model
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
