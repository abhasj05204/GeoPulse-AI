"""Read native CSV or RFC 7946 Point GeoJSON into canonical event columns."""
import json
from pathlib import Path

import pandas as pd

from geopulse.data.profiles import CANONICAL, DatasetProfile
from geopulse.data.validation import REQUIRED, validate_with_audit


def read_events(path: str | Path, profile: DatasetProfile) -> pd.DataFrame:
    source = Path(path)
    mapping = {key: profile.columns.get(key, key) for key in CANONICAL}
    if source.suffix.lower() == ".csv":
        frame = pd.read_csv(source, low_memory=False, dtype={mapping["unique_key"]: "string"})
    elif source.suffix.lower() in {".geojson", ".json"}:
        document = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(document, dict) or document.get("type") != "FeatureCollection":
            raise ValueError("Expected a GeoJSON FeatureCollection")
        if "crs" in document:
            raise ValueError("GeoJSON must use RFC 7946 longitude/latitude coordinates")
        features = document.get("features")
        if not isinstance(features, list):
            raise ValueError("GeoJSON features must be a list")
        rows = []
        for feature in features:
            if not isinstance(feature, dict) or feature.get("type") != "Feature":
                raise ValueError("Invalid GeoJSON feature")
            geometry = feature.get("geometry")
            properties = feature.get("properties") or {}
            if not isinstance(properties, dict):
                raise ValueError("GeoJSON properties must be an object")
            if geometry is None:
                coords = [None, None]
            elif isinstance(geometry, dict) and geometry.get("type") == "Point":
                coords = geometry.get("coordinates")
                if not isinstance(coords, list) or len(coords) not in (2, 3):
                    raise ValueError("Point requires longitude and latitude")
            else:
                raise ValueError("Only Point geometries are supported")
            row = dict(properties)
            row[mapping["longitude"]], row[mapping["latitude"]] = coords[:2]
            if mapping["unique_key"] not in row:
                row[mapping["unique_key"]] = feature.get("id")
            rows.append(row)
        frame = pd.DataFrame(rows)
    else:
        raise ValueError("Supported input formats: CSV and Point GeoJSON")

    if profile.dataset_id == "usgs_socal":
        if "mag" not in frame or not pd.to_numeric(frame["mag"], errors="coerce").ge(2.0).fillna(False).all():
            raise ValueError("USGS profile requires magnitude >= 2.0 for every record")
    missing = {mapping[key] for key in REQUIRED} - set(frame.columns)
    if missing:
        raise ValueError(f"Missing mapped source columns: {sorted(missing)}")
    selected = {key: frame[source] for key, source in mapping.items() if source in frame}
    return pd.DataFrame(selected)


def normalize_events(path, profile):
    clean, report = validate_with_audit(read_events(path, profile), timezone=profile.timezone)
    report["dataset_id"] = profile.dataset_id
    report["timezone"] = profile.timezone
    report["column_mapping"] = profile.columns
    return clean, report


def select_categories(frame, categories):
    if not categories:
        return frame.copy()
    wanted = {value.strip().casefold() for value in categories if value.strip()}
    result = frame[frame.complaint_type.str.casefold().isin(wanted)].copy()
    if result.empty:
        raise ValueError(f"No records matched categories {list(categories)}")
    return result.reset_index(drop=True)
