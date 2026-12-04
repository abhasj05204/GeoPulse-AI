import json
from datetime import date

import pandas as pd
import pytest
import requests

from geopulse.data.nyc311 import download_nyc311, validate_complaints, validate_with_audit
from geopulse.data.quality import inspect_source, write_audit


def test_mixed_timezone_and_dst_validation():
    frame = pd.DataFrame({
        "created_date": [
            "2025-01-01 12:00", "2025-01-01T17:00:00Z",
            "2025-03-09 02:30", "2025-11-02 01:30",
        ],
        "complaint_type": ["Sewer"] * 4,
        "latitude": [40.7] * 4,
        "longitude": [-73.9] * 4,
    })
    result = validate_complaints(frame)
    assert len(result) == 2
    assert result.created_date.nunique() == 1


def test_missing_identifiers_and_blank_categories():
    frame = pd.DataFrame({
        "created_date": ["2025-01-01"] * 5,
        "complaint_type": ["Sewer", "Sewer", "Sewer", "Sewer", " "],
        "latitude": [40.7] * 5,
        "longitude": [-73.9] * 5,
        "unique_key": [None, None, "1", "1", "2"],
    })
    assert len(validate_complaints(frame)) == 3


def test_audit_counts_overlapping_invalid_fields_and_duplicates(tmp_path):
    frame = pd.DataFrame({
        "created_date": ["2025-01-01", "2025-01-01", "bad", "2025-01-02"],
        "complaint_type": ["Sewer", "Sewer", "Sewer", ""],
        "latitude": [40.7, 40.7, 999, 40.7],
        "longitude": [-73.9] * 4,
        "unique_key": ["001", "001", "002", "003"],
    })
    path = tmp_path / "source.csv"
    frame.to_csv(path, index=False)
    clean, audit = inspect_source(path)
    assert clean.unique_key.tolist() == ["001"]
    assert audit["invalid_timestamp_rows"] == 1
    assert audit["invalid_latitude_rows"] == 1
    assert audit["invalid_category_rows"] == 1
    assert audit["invalid_rows"] == 2
    assert audit["duplicate_rows_removed"] == 1
    assert audit["dropped_rows"] == 3
    assert audit["latitude_coverage"] == 0.75
    output = tmp_path / "audit.json"
    write_audit(audit, output)
    assert json.loads(output.read_text()) == audit


def test_empty_source_audit():
    empty = pd.DataFrame(columns=["created_date", "complaint_type", "latitude", "longitude"])
    clean, audit = validate_with_audit(empty)
    assert clean.empty
    assert audit["valid_rows"] == 0
    assert audit["date_min"] is None
    assert audit["latitude_coverage"] == 0.0


def test_manifest_detects_changed_source(tmp_path):
    path = tmp_path / "source.csv"
    pd.DataFrame({
        "created_date": ["2025-01-01"], "complaint_type": ["Sewer"],
        "latitude": [40.7], "longitude": [-73.9],
    }).to_csv(path, index=False)
    path.with_suffix(".manifest.json").write_text(json.dumps({"sha256": "wrong"}))
    with pytest.raises(ValueError, match="does not match"):
        inspect_source(path)


class SourceResponse:
    def __init__(self, rows):
        self.rows = rows

    def raise_for_status(self):
        pass

    def json(self):
        return self.rows


def test_full_acquisition_paginates_and_retries(tmp_path, monkeypatch):
    from geopulse.data import nyc311

    monkeypatch.setattr(nyc311, "PAGE_SIZE", 2)
    monkeypatch.setattr(nyc311.time, "sleep", lambda _: None)
    offsets = []
    attempts = 0

    def fake_get(url, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise requests.Timeout("temporary timeout")
        params = kwargs["params"]
        if params["$select"] == "count(*) AS total":
            return SourceResponse([{"total": "3"}])
        offset = params["$offset"]
        offsets.append(offset)
        return SourceResponse([
            {"unique_key": str(i), "created_date": "2025-01-01", "complaint_type": "Sewer",
             "latitude": "40.7", "longitude": "-73.9"}
            for i in range(offset, offset + params["$limit"])
        ])

    monkeypatch.setattr(nyc311.requests, "get", fake_get)
    path = download_nyc311(tmp_path / "full.csv", date(2025, 1, 1), date(2025, 1, 2), None)
    assert offsets == [0, 2]
    assert attempts == 4
    clean, audit = inspect_source(path)
    assert len(clean) == 3
    assert audit["acquisition"]["sampling_method"] == "full_geocoded"


def test_incomplete_page_does_not_publish_source(tmp_path, monkeypatch):
    from geopulse.data import nyc311

    def fake_get(url, **kwargs):
        if kwargs["params"]["$select"] == "count(*) AS total":
            return SourceResponse([{"total": "3"}])
        return SourceResponse([])

    monkeypatch.setattr(nyc311.requests, "get", fake_get)
    path = tmp_path / "incomplete.csv"
    with pytest.raises(RuntimeError, match="incomplete page"):
        download_nyc311(path, date(2025, 1, 1), date(2025, 1, 2), None)
    assert not path.exists()


def test_source_changed_during_normalization_is_rejected(tmp_path, monkeypatch):
    from geopulse.data import quality

    path = tmp_path / "source.csv"
    path.write_text("before")

    def changed(source, profile):
        source.write_text("after")
        return pd.DataFrame(), {}

    monkeypatch.setattr(quality, "normalize_events", changed)
    with pytest.raises(ValueError, match="changed during normalization"):
        inspect_source(path)
