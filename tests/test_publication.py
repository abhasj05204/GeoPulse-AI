import json
from pathlib import Path

import pytest

from geopulse.data.publication import (
    PROCESSED_FILES, REQUIRED_ARTIFACTS, MANIFEST, MARKER, publish_dataset, sha256_file,
)
from geopulse.data.storage import DatasetPaths


def paths(root):
    return DatasetPaths(root / "raw", root / "processed", root / "artifacts",
                        root / "artifacts" / "recurrence_model.joblib")


def populate(staged):
    for group, names in (("processed", PROCESSED_FILES), ("artifacts", REQUIRED_ARTIFACTS)):
        directory = getattr(staged, group)
        directory.mkdir(parents=True)
        for name in names:
            (directory / name).write_text(name)


def test_publish_records_exact_file_hashes_and_removes_stale_optional_reports(tmp_path):
    staged, target = paths(tmp_path / "stage"), paths(tmp_path / "target")
    populate(staged)
    target.artifacts.mkdir(parents=True)
    (target.artifacts / "shap_importance.json").write_text("stale")
    manifest = publish_dataset(staged, target, "nyc311")
    assert json.loads((target.artifacts / MANIFEST).read_text()) == manifest
    assert not (target.artifacts / MARKER).exists()
    assert not (target.artifacts / "shap_importance.json").exists()
    for group, hashes in manifest["files"].items():
        for name, digest in hashes.items():
            assert sha256_file(getattr(target, group) / name) == digest


def test_failed_staging_does_not_touch_existing_bundle(tmp_path):
    staged, target = paths(tmp_path / "stage"), paths(tmp_path / "target")
    populate(staged)
    target.artifacts.mkdir(parents=True)
    target.model.write_text("existing")
    staged.model.unlink()
    with pytest.raises(FileNotFoundError):
        publish_dataset(staged, target, "nyc311")
    assert target.model.read_text() == "existing"
    assert not (target.artifacts / MARKER).exists()


def test_interrupted_publication_keeps_marker_and_blocks_second_writer(tmp_path, monkeypatch):
    staged, target = paths(tmp_path / "stage"), paths(tmp_path / "target")
    populate(staged)

    def interrupted(source: Path, destination: Path):
        raise OSError("simulated write failure")

    monkeypatch.setattr("geopulse.data.publication.atomic_copy", interrupted)
    with pytest.raises(OSError):
        publish_dataset(staged, target, "nyc311")
    assert (target.artifacts / MARKER).exists()
    with pytest.raises(FileExistsError):
        publish_dataset(staged, target, "nyc311")
