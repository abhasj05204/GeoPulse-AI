import json

from fastapi.testclient import TestClient

from backend import core
from backend.main import app


def test_dataset_metadata_reports_only_audited_fields(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "DATA_PROCESSED", tmp_path)
    metadata = {"dataset_id": "nyc311", "source_sha256": "abc"}
    (tmp_path / "spatial_metadata.json").write_text(json.dumps(metadata))
    audit = {"dataset_id": "nyc311", "sha256": "abc", "valid_rows": 20,
             "cohort_rows": 15, "acquisition": {"strata": [1, 2, 3]}}
    path = tmp_path / "source_audit.json"
    path.write_text(json.dumps(audit))
    client = TestClient(app)
    data = client.get("/api/datasets/metadata").json()
    assert data["source_quality"] == {"valid_rows": 20, "cohort_rows": 15}
    audit["sha256"] = "different"
    path.write_text(json.dumps(audit))
    assert client.get("/api/datasets/metadata").status_code == 503


def test_readiness_distinguishes_missing_model_from_liveness(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "DATA_PROCESSED", tmp_path)
    monkeypatch.setattr(core, "MODEL_PATH", tmp_path / "missing.joblib")
    client = TestClient(app)
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/ready").status_code == 503
