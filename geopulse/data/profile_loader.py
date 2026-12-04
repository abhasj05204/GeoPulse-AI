"""Load explicit dataset configuration without guessing field semantics."""
import json
from pathlib import Path

from geopulse.data.profiles import DatasetProfile, PROFILES


def resolve_profile(dataset_id: str, config: str | Path | None = None) -> DatasetProfile:
    if config is None:
        if dataset_id not in PROFILES:
            raise ValueError("Custom datasets require --dataset-config")
        return PROFILES[dataset_id]
    if dataset_id in PROFILES:
        raise ValueError("Built-in dataset IDs cannot be overridden by custom configuration")
    values = json.loads(Path(config).read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise ValueError("Dataset configuration must be a JSON object")
    allowed = {"timezone", "crs", "columns", "categories", "event_name", "bounds"}
    if set(values) - allowed:
        raise ValueError("Unknown dataset configuration keys")
    if not {"timezone", "crs", "event_name"}.issubset(values):
        raise ValueError("Custom dataset requires timezone, CRS and event name")
    if "categories" in values:
        if not isinstance(values["categories"], list):
            raise ValueError("Categories must be a JSON array")
        values["categories"] = tuple(values["categories"])
    if values.get("bounds") is not None:
        if not isinstance(values["bounds"], list):
            raise ValueError("Bounds must be a JSON array")
        values["bounds"] = tuple(values["bounds"])
    return DatasetProfile(dataset_id, **values)
