import json

import pandas as pd
import pytest

from geopulse.data.adapters import normalize_events, read_events
from geopulse.data.profiles import CHICAGO, DatasetProfile
from geopulse.data.profile_loader import resolve_profile
from geopulse.data.quality import inspect_source
from geopulse.data.storage import dataset_paths


def test_chicago_csv_native_fields_and_timezone(tmp_path):
    path = tmp_path / "events.csv"
    pd.DataFrame({
        "sr_number": ["001", "001", "002"],
        "sr_type": ["Pothole in Street Complaint"] * 3,
        "created_date": ["2025-01-01 23:30"] * 3,
        "latitude": [41.88] * 3, "longitude": [-87.63] * 3,
    }).to_csv(path, index=False)
    clean, audit = inspect_source(path, CHICAGO)
    assert clean.unique_key.tolist() == ["001", "002"]
    assert clean.created_date.iloc[0] == pd.Timestamp("2025-01-02T05:30:00Z")
    assert audit["duplicate_rows_removed"] == 1
    assert audit["dataset_id"] == "chicago311"


def test_custom_geojson_point_mapping(tmp_path):
    profile = DatasetProfile("custom", "Asia/Kolkata", "EPSG:32643",
                             columns={"created_date": "when", "complaint_type": "kind"})
    path = tmp_path / "events.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "id": "a", "properties": {"when": "2025-01-01 10:00", "kind": "road"},
         "geometry": {"type": "Point", "coordinates": [75.86, 22.72]}},
        {"type": "Feature", "id": "b", "properties": {"when": "2025-01-02", "kind": "road"},
         "geometry": None},
    ]}))
    clean, report = normalize_events(path, profile)
    assert len(clean) == 1
    assert clean.iloc[0].longitude == 75.86
    assert clean.iloc[0].latitude == 22.72
    assert clean.iloc[0].created_date == pd.Timestamp("2025-01-01T04:30:00Z")
    assert report["invalid_latitude_rows"] == 1


def test_geojson_rejects_non_point_geometry(tmp_path):
    path = tmp_path / "events.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {},
         "geometry": {"type": "LineString", "coordinates": [[75, 22], [76, 23]]}}
    ]}))
    with pytest.raises(ValueError, match="Point"):
        read_events(path, CHICAGO)


def test_custom_config_and_storage_are_isolated(tmp_path):
    config = tmp_path / "profile.json"
    config.write_text(json.dumps({"timezone": "Asia/Kolkata", "crs": "EPSG:32643",
                                  "event_name": "road event", "categories": ["road"]}))
    profile = resolve_profile("indore", config)
    assert profile.categories == ("road",)
    assert dataset_paths("indore").model != dataset_paths("nyc311").model
    assert dataset_paths("chicago311").processed != dataset_paths("nyc311").processed
    with pytest.raises(ValueError):
        dataset_paths("../outside")
    with pytest.raises(ValueError):
        resolve_profile("nyc311", config)


def test_missing_mapped_field_is_rejected(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("created_date,latitude,longitude\n2025-01-01,41.8,-87.6\n")
    with pytest.raises(ValueError, match="sr_type"):
        read_events(path, CHICAGO)


def test_invalid_custom_profile_rejects_bad_schema():
    with pytest.raises(ValueError, match="distinct"):
        DatasetProfile("custom", "UTC", "EPSG:32643", columns={"latitude": "longitude"})
    with pytest.raises(ValueError, match="bounds"):
        DatasetProfile("custom", "UTC", "EPSG:32643", bounds=(76, 22, 75, 23))


def test_manifest_cannot_be_reused_for_another_dataset(tmp_path):
    import hashlib

    path = tmp_path / "events.csv"
    path.write_text("sr_number,sr_type,created_date,latitude,longitude\n001,road,2025-01-01,41.8,-87.6\n")
    path.with_suffix(".manifest.json").write_text(json.dumps({
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "dataset_id": "nyc311",
    }))
    with pytest.raises(ValueError, match="dataset"):
        inspect_source(path, CHICAGO)
