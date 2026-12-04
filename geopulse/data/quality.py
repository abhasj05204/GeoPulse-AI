"""Shared source audit for inspection and training."""
import hashlib
import json
from pathlib import Path

import pandas as pd

from geopulse.data.adapters import normalize_events
from geopulse.data.profiles import DatasetProfile, NYC


def inspect_source(path: str | Path, profile: DatasetProfile = NYC) -> tuple[pd.DataFrame, dict]:
    source = Path(path)
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    clean, report = normalize_events(source, profile)
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest.hexdigest():
            raise ValueError("Source changed during normalization; retry with a stable file")
    report["source_file"] = source.name
    report["sha256"] = digest.hexdigest()
    manifest_path = source.with_suffix(".manifest.json")
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("sha256") != report["sha256"]:
            raise ValueError("Source file does not match acquisition manifest")
        if manifest.get("dataset_id", profile.dataset_id) != profile.dataset_id:
            raise ValueError("Acquisition manifest dataset does not match selected profile")
        report["acquisition"] = manifest
    return clean, report


def write_audit(report: dict, output: str | Path) -> None:
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
