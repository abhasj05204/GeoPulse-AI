import os
import re

from fastapi import APIRouter, HTTPException

from backend.core import _dataset, _paths, _dataset_ids
from backend.services.artifacts import read_json
from backend.schemas import DatasetCatalog, HealthResponse
from geopulse.data.profiles import PROFILES

router = APIRouter(tags=["Datasets"])

@router.get("/api/datasets", response_model=DatasetCatalog)
def datasets():
    results = []
    for dataset_id in _dataset_ids():
        paths = _paths(dataset_id)
        metadata_path = paths.processed / "spatial_metadata.json"
        metadata = {}
        if metadata_path.is_file():
            token = _dataset.set(dataset_id)
            try:
                candidate = read_json(metadata_path)
                if candidate.get("dataset_id", dataset_id) == dataset_id:
                    metadata = candidate
            except HTTPException:
                pass
            finally:
                _dataset.reset(token)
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


@router.get("/api/health", response_model=HealthResponse)
def health():
    return {"status": "ok", "model_available": _paths().model.exists(), "dataset_id": _dataset.get()}




@router.get("/api/datasets/metadata")
def dataset_metadata():
    paths = _paths()
    metadata = read_json(paths.processed / "spatial_metadata.json")
    if metadata.get("dataset_id", "nyc311") != _dataset.get():
        raise HTTPException(503, "Spatial metadata belongs to another dataset")
    audit = read_json(paths.processed / "source_audit.json")
    if audit.get("dataset_id", "nyc311") != _dataset.get():
        raise HTTPException(503, "Source audit belongs to another dataset")
    if metadata.get("source_sha256") != audit.get("sha256"):
        raise HTTPException(503, "Source audit and spatial metadata do not match")
    fields = ("raw_rows", "valid_rows", "dropped_rows", "invalid_rows",
              "duplicate_rows_removed", "cohort_rows", "cohort_categories",
              "date_min", "date_max", "latitude_coverage", "longitude_coverage",
              "valid_rows_missing_id")
    return {"dataset_id": _dataset.get(), "spatial_metadata": metadata,
            "source_quality": {key: audit[key] for key in fields if key in audit}}


@router.get("/api/ready")
def readiness():
    from backend.services.spatial import _spatial_snapshot

    _spatial_snapshot()
    paths = _paths()
    for filename in ("evaluation.json", "feature_importance.json"):
        read_json(paths.artifacts / filename)
    return {"status": "ready", "dataset_id": _dataset.get()}


@router.get("/api/release")
def release_identity():
    commit = os.getenv("RENDER_GIT_COMMIT", "")
    return {"commit": commit if re.fullmatch(r"[a-f0-9]{40}", commit) else None}
