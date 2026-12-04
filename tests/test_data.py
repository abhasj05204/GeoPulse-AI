import pandas as pd
import pytest
from datetime import date
from geopulse.data.nyc311 import validate_complaints,filter_infrastructure_complaints,download_nyc311

def test_validation_removes_invalid_rows():
    df=pd.DataFrame({"created_date":["2024-01-01","bad"],"complaint_type":["Street Condition","Noise"],
      "latitude":["40.7","999"],"longitude":["-73.9","-73.9"]})
    out=validate_complaints(df); assert len(out)==1

def test_validation_requires_columns():
    with pytest.raises(ValueError): validate_complaints(pd.DataFrame({"latitude":[1]}))

def test_infrastructure_filter_is_explicit():
    df=pd.DataFrame({"complaint_type":["Street Condition","Noise - Residential","Sewer"]})
    out=filter_infrastructure_complaints(df,["Street Condition","Sewer"])
    assert set(out.complaint_type)=={"Street Condition","Sewer"}

def test_infrastructure_filter_reports_unmatched_categories():
    with pytest.raises(ValueError): filter_infrastructure_complaints(pd.DataFrame({"complaint_type":["Noise"]}),["Street Condition"])

def test_downloader_samples_multiple_days(tmp_path, monkeypatch):
    import json
    from hashlib import sha256

    calls = []

    class Response:
        def __init__(self, payload):
            self.payload = payload

        def raise_for_status(self):
            pass

        def json(self):
            return self.payload

    def fake_get(url, **kwargs):
        params = kwargs["params"]
        if params["$select"] == "count(*) AS total":
            return Response([{"total": "100"}])
        calls.append(params)
        return Response([
            {"unique_key": str(len(calls) * 100 + i), "created_date": "2024-01-01",
             "complaint_type": "Street Condition", "latitude": "40.7", "longitude": "-73.9"}
            for i in range(params["$limit"])
        ])

    monkeypatch.setattr("geopulse.data.nyc311.requests.get", fake_get)
    path = download_nyc311(tmp_path / "raw.csv", date(2024, 1, 1), date(2024, 1, 4), limit=6)
    assert len(pd.read_csv(path)) == 6
    assert len(calls) == 3
    assert len({c["$where"] for c in calls}) == 3
    assert all(c["$order"] == "created_date ASC, unique_key ASC" for c in calls)
    manifest = json.loads(path.with_suffix(".manifest.json").read_text())
    assert manifest["saved_rows"] == 6
    assert manifest["sha256"] == sha256(path.read_bytes()).hexdigest()
    assert manifest["sampling_method"] == "daily_random_block"
