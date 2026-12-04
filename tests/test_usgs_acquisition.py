from datetime import date
import json

import pandas as pd
import pytest

from geopulse.data.profiles import USGS_SOCAL
from geopulse.data.quality import inspect_source
from geopulse.data.usgs import download_usgs_socal


def test_catalogue_native_schema_and_half_open_coverage(tmp_path, monkeypatch):
    queries = []
    def fetch(params):
        queries.append(params)
        return pd.DataFrame({
            "time": [params["starttime"] + "T12:00:00Z", params["endtime"] + "T00:00:00Z"],
            "id": [f"event-{len(queries)}", f"boundary-{len(queries)}"],
            "type": ["earthquake"] * 2, "latitude": [34.0] * 2,
            "longitude": [-117.0] * 2, "mag": [2.4, 3.1],
        })

    monkeypatch.setattr("geopulse.data.usgs._download", fetch)
    path = download_usgs_socal(tmp_path / "events.csv", date(2024, 1, 1), date(2024, 5, 1))
    assert len(queries) == 2
    assert all(query["eventtype"] == "earthquake" and query["minmagnitude"] == 2 for query in queries)
    clean, audit = inspect_source(path, USGS_SOCAL)
    assert len(clean) == 2
    assert clean.unique_key.tolist() == ["event-1", "event-2"]
    assert clean.complaint_type.unique().tolist() == ["earthquake"]
    assert str(clean.created_date.dt.tz) == "UTC"
    manifest = json.loads(path.with_suffix(".manifest.json").read_text())
    assert manifest["sampling_method"] == "catalog_query"
    assert manifest["dataset_id"] == USGS_SOCAL.dataset_id
    assert manifest["saved_rows"] == 2
    assert audit["sha256"] == manifest["sha256"]


def test_empty_catalogue_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr("geopulse.data.usgs._download", lambda _: pd.DataFrame(
        columns=["time", "id", "type", "latitude", "longitude", "mag"]))
    with pytest.raises(ValueError, match="no matching events"):
        download_usgs_socal(tmp_path / "empty.csv", date(2024, 1, 1), date(2024, 1, 2))


def test_catalogue_profile_rejects_magnitude_outside_scope(tmp_path):
    path = tmp_path / "events.csv"
    pd.DataFrame({
        "time": ["2024-01-01T12:00:00Z"], "id": ["event"],
        "type": ["earthquake"], "latitude": [34.0], "longitude": [-117.0], "mag": [1.5],
    }).to_csv(path, index=False)
    with pytest.raises(ValueError, match="magnitude"):
        inspect_source(path, USGS_SOCAL)
