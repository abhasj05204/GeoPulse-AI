"""Stage training before publication; bind the resulting files to one manifest.

Hashes detect accidental corruption, not malicious writers with access to storage.
A failed publication leaves a marker and is never silently served.
"""
import hashlib
import json
import os
import shutil
import tempfile
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

PROCESSED_FILES = ("source_audit.json", "cell_day_panel.csv", "observed_panel.csv",
                   "inference_snapshot.csv", "spatial_metadata.json")
REQUIRED_ARTIFACTS = ("recurrence_model.joblib", "evaluation.json",
                      "feature_importance.json", "evaluation_curves.json")
OPTIONAL_ARTIFACTS = ("shap_importance.json", "optimization.json", "rf_optimization.json")
MANIFEST = "bundle_manifest.json"
MARKER = ".publishing"


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_copy(source, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".geopulse-", dir=destination.parent)
    os.close(fd)
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, destination)
    finally:
        Path(temporary).unlink(missing_ok=True)


def publish_dataset(staged, destination, dataset_id):
    files = {"processed": PROCESSED_FILES,
             "artifacts": REQUIRED_ARTIFACTS + tuple(
                 name for name in OPTIONAL_ARTIFACTS if (staged.artifacts / name).is_file()
             )}
    hashes = {
        group: {name: sha256_file(getattr(staged, group) / name) for name in names}
        for group, names in files.items()
    }
    manifest = {"schema_version": 1, "dataset_id": dataset_id, "generation": uuid4().hex,
                "files": hashes, "versions": {package: version(package) for package in
                ("numpy", "pandas", "scikit-learn", "joblib", "xgboost", "shap", "pyproj")}}
    manifest_path = staged.artifacts / MANIFEST
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    destination.artifacts.mkdir(parents=True, exist_ok=True)
    marker = destination.artifacts / MARKER
    # Exclusive creation prevents simultaneous publication of the same dataset.
    with marker.open("x", encoding="utf-8") as stream:
        stream.write(manifest["generation"])
    for group, names in files.items():
        for name in names:
            target = destination.model if name == "recurrence_model.joblib" else getattr(destination, group) / name
            atomic_copy(getattr(staged, group) / name, target)
    for name in OPTIONAL_ARTIFACTS:
        if name not in files["artifacts"]:
            (destination.artifacts / name).unlink(missing_ok=True)
    atomic_copy(manifest_path, destination.artifacts / MANIFEST)
    marker.unlink()
    return manifest
