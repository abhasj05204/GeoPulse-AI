from fastapi import APIRouter, HTTPException

from backend.core import _dataset, _paths, _dataset_ids
from backend.services.artifacts import read_json
from geopulse.data.profiles import PROFILES

router = APIRouter(tags=["Datasets"])

@router.get("/api/datasets")
def datasets():
    results = []
    for dataset_id in _dataset_ids():
        paths = _paths(dataset_id)
        metadata_path = paths.processed / "spatial_metadata.json"
        metadata = {}
        if metadata_path.is_file():
            try:
                metadata = read_json(metadata_path)
            except HTTPException:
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


@router.get("/api/health")
def health():
    return {"status": "ok", "model_available": _paths().model.exists(), "dataset_id": _dataset.get()}


