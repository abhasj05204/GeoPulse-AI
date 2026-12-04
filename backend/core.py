"""Request-local dataset identity and artifact location resolution."""
from contextvars import ContextVar
import re

from geopulse.config import ARTIFACTS, DATA_PROCESSED, MODEL_PATH
from geopulse.data.profiles import PROFILES
from geopulse.data.storage import DatasetPaths

_dataset = ContextVar("dataset_id", default="nyc311")


def _paths(dataset_id=None):
    selected = dataset_id or _dataset.get()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", selected):
        raise ValueError("Invalid dataset identifier")
    if selected == "nyc311":
        return DatasetPaths(DATA_PROCESSED.parent / "raw", DATA_PROCESSED, ARTIFACTS, MODEL_PATH)
    artifacts = ARTIFACTS / selected
    return DatasetPaths(DATA_PROCESSED.parent / "raw" / selected, DATA_PROCESSED / selected,
                        artifacts, artifacts / "recurrence_model.joblib")


def _dataset_ids():
    ids = set(PROFILES)
    if DATA_PROCESSED.exists():
        for path in DATA_PROCESSED.iterdir():
            if not path.is_symlink() and path.is_dir() and re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", path.name):
                if (path / "spatial_metadata.json").is_file():
                    ids.add(path.name)
    return sorted(ids, key=lambda value: (value != "nyc311", value))


