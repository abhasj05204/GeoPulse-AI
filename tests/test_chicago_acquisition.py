"""Verify the second native acquisition schema without external requests."""
from datetime import date
import json

from geopulse.data.chicago311 import download_chicago311, SOURCE_URL
from geopulse.data.profiles import CHICAGO
from geopulse.data.quality import inspect_source


def test_chicago_acquisition_preserves_native_schema_and_manifest(tmp_path, monkeypatch):
    queries = []
    def request(url, headers, params):
        assert url == SOURCE_URL
        assert headers == {"X-App-Token": "chicago-test-token"}
        if params["$select"] == "count(*) AS total":
            return [{"total": "10"}]
        queries.append(params)
        return [{"sr_number": f"{len(queries)}-{i}", "sr_type": "Pothole in Street Complaint",
                 "created_date": "2025-01-01T10:00:00", "latitude": "41.88",
                 "longitude": "-87.63"} for i in range(params["$limit"])]

    monkeypatch.setenv("CHICAGO_SOCRATA_APP_TOKEN", "chicago-test-token")
    monkeypatch.setenv("SOCRATA_APP_TOKEN", "nyc-test-token")
    monkeypatch.setattr("geopulse.data.nyc311._request_rows", request)
    path = download_chicago311(tmp_path / "chicago.csv", date(2025, 1, 1),
                               date(2025, 1, 3), 4, seed=7)
    assert len(queries) == 2
    assert all(query["$order"] == "created_date ASC, sr_number ASC" for query in queries)
    clean, report = inspect_source(path, CHICAGO)
    assert len(clean) == 4
    assert report["dataset_id"] == "chicago311"
    manifest = json.loads(path.with_suffix(".manifest.json").read_text())
    assert manifest["dataset_id"] == "chicago311"
    assert manifest["seed"] == 7
    assert manifest["saved_rows"] == 4
    assert "chicago-test-token" not in json.dumps(manifest)
