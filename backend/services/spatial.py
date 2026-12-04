"""Load a verified spatial snapshot and its matching model."""
import hashlib
import io

import pandas as pd
from fastapi import HTTPException

from backend.cache import ArtifactCache
from backend.core import _paths
from backend.services.artifacts import read_json
from backend.services.models import _predictor
from geopulse.spatial.projection import cell_centers

snapshot_cache = ArtifactCache(4)


def _read_snapshot(path):
    contents = path.read_bytes()
    frame = pd.read_csv(io.BytesIO(contents))
    frame["created_date"] = pd.to_datetime(frame.created_date)
    return hashlib.sha256(contents).hexdigest(), frame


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
        lon, lat = cell_centers(latest, metadata["crs"])
        as_of = pd.Timestamp(metadata["as_of"])
        horizon_days = int(metadata["horizon_days"])
        if horizon_days <= 0 or as_of != pd.Timestamp(metadata["observed_through"]) + pd.Timedelta(days=1):
            raise ValueError("Invalid inference date or horizon metadata")
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
        raise HTTPException(503, f"Invalid spatial artifacts: {exc}; rerun training") from exc

    return predictor, latest, metadata, lon, lat, as_of, horizon_days


