"""Isolate model and data outputs per dataset, preserving legacy NYC paths."""
from dataclasses import dataclass
from pathlib import Path
import re

from geopulse.config import ARTIFACTS, DATA_PROCESSED, DATA_RAW, MODEL_PATH


@dataclass(frozen=True)
class DatasetPaths:
    raw: Path
    processed: Path
    artifacts: Path
    model: Path


def dataset_paths(dataset_id: str) -> DatasetPaths:
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", dataset_id):
        raise ValueError("Invalid dataset identifier")
    if dataset_id == "nyc311":
        return DatasetPaths(DATA_RAW, DATA_PROCESSED, ARTIFACTS, MODEL_PATH)
    artifacts = ARTIFACTS / dataset_id
    return DatasetPaths(DATA_RAW / dataset_id, DATA_PROCESSED / dataset_id,
                        artifacts, artifacts / "recurrence_model.joblib")
