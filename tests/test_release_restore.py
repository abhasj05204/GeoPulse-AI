import zipfile

import pytest

from scripts.restore_reference import extract_archive, permitted_names


def test_reference_archive_rejects_traversal(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("../outside", "invalid")
    with pytest.raises(ValueError, match="Unexpected archive"):
        extract_archive(archive, tmp_path / "target")
    assert not (tmp_path / "outside").exists()


def test_reference_archive_rejects_unmanaged_data(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("data/raw/private.csv", "not allowed")
    with pytest.raises(ValueError, match="Unexpected archive"):
        extract_archive(archive, tmp_path / "target")


def test_reference_paths_are_separated():
    names = permitted_names()
    assert "artifacts/recurrence_model.joblib" in names
    assert "artifacts/usgs_socal/recurrence_model.joblib" in names
    assert "data/processed/usgs_socal/inference_snapshot.csv" in names
    assert not any(name.startswith("data/raw") for name in names)
