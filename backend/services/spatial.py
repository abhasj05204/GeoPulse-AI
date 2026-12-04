"""Load a verified spatial snapshot and its matching model."""
import hashlib
import io

import numpy as np
import pandas as pd
from fastapi import HTTPException

from backend.cache import ArtifactCache
from backend.core import _paths
from backend.services.artifacts import read_json
from backend.services.models import _predictor
from backend.services.integrity import verify_managed_file
from geopulse.spatial.projection import cell_centers

snapshot_cache = ArtifactCache(4)


def _read_snapshot(path):
    contents = path.read_bytes()
    frame = pd.read_csv(io.BytesIO(contents))
    frame["created_date"] = pd.to_datetime(frame.created_date)
    return hashlib.sha256(contents).hexdigest(), frame


def validate_grid_geometry(frame, metadata, features=()):
    required = {"cx", "cy", "x_km", "y_km", *features}
    if not required.issubset(frame):
        raise ValueError("Missing spatial grid or model feature columns")
    values = frame[list(required)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite grid or feature values")
    size = int(metadata["cell_size_m"])
    if size <= 0 or size != metadata["cell_size_m"]:
        raise ValueError("Grid size must be a positive integer")
    for cell, center in (("cx", "x_km"), ("cy", "y_km")):
        if not np.equal(frame[cell], np.floor(frame[cell])).all():
            raise ValueError("Grid cell indices must be integers")
        if not np.allclose(frame[center], (frame[cell] + 0.5) * size / 1000, rtol=0, atol=1e-8):
            raise ValueError("Grid cell centres do not match model geometry")


def _spatial_snapshot():
    snapshot_path = _paths().processed / "inference_snapshot.csv"
    metadata_path = _paths().processed / "spatial_metadata.json"
    if not snapshot_path.exists() or not metadata_path.exists() or not _paths().model.exists():
        raise HTTPException(503, "Spatial snapshot or model missing; rerun the training pipeline")

    try:
        metadata = read_json(metadata_path)
        predictor = _predictor()
        if predictor.spatial_metadata != metadata:
            raise ValueError("Model and spatial snapshot metadata do not match")
        verify_managed_file(snapshot_path)
        digest, latest = snapshot_cache.get(snapshot_path, _read_snapshot)
        if digest != metadata["snapshot_sha256"]:
            raise ValueError("Inference snapshot fingerprint does not match")
        if (
            latest.empty
            or latest.created_date.isna().any()
            or latest.created_date.nunique() != 1
            or latest.created_date.max().date().isoformat() != metadata["as_of"]
            or latest.duplicated(["cx", "cy"]).any()
        ):
            raise ValueError("Invalid inference snapshot dates or cells")
        validate_grid_geometry(latest, metadata, getattr(predictor, "features", ()))
        lon, lat = cell_centers(latest, metadata["crs"])
        as_of = pd.Timestamp(metadata["as_of"])
        horizon_days = int(metadata["horizon_days"])
        if horizon_days <= 0 or as_of != pd.Timestamp(metadata["observed_through"]) + pd.Timedelta(days=1):
            raise ValueError("Invalid inference date or horizon metadata")
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, AttributeError) as exc:
        # Never expose filesystem paths or arbitrary malformed artifact values.
        detail = "Invalid spatial artifacts; rerun training"
        if isinstance(exc, ValueError) and str(exc) in {
            "Model and spatial snapshot metadata do not match",
            "Inference snapshot fingerprint does not match",
        }:
            detail = str(exc)
        raise HTTPException(503, detail) from exc

    return predictor, latest, metadata, lon, lat, as_of, horizon_days


