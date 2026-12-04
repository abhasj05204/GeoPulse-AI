"""Validate published bundles while retaining legacy read-only artifact support."""
import json
from pathlib import Path

from fastapi import HTTPException

from backend.cache import ArtifactCache, fingerprint
from backend.core import _dataset, _paths
from geopulse.data.publication import MANIFEST, MARKER, sha256_file

manifest_cache = ArtifactCache(8)
digest_cache = ArtifactCache(32)


def publication_signature():
    paths = _paths()
    if (paths.artifacts / MARKER).exists():
        raise HTTPException(503, "Dataset publication incomplete; retry after maintenance")
    try:
        return fingerprint(paths.artifacts / MANIFEST)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise HTTPException(503, "Dataset publication unavailable") from exc


def _load_manifest(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_managed_file(path):
    paths = _paths()
    signature = publication_signature()
    if signature is None:
        return  # Historical bundles did not include a manifest.
    path = Path(path)
    try:
        manifest = manifest_cache.get(paths.artifacts / MANIFEST, _load_manifest)
        if manifest["schema_version"] != 1 or manifest["dataset_id"] != _dataset.get():
            raise ValueError("Invalid bundle identity")
        if path == paths.model:
            group, name = "artifacts", "recurrence_model.joblib"
        elif path.parent == paths.processed:
            group, name = "processed", path.name
        elif path.parent == paths.artifacts:
            group, name = "artifacts", path.name
        else:
            raise ValueError("Unexpected artifact location")
        expected = manifest["files"][group][name]
        if digest_cache.get(path, sha256_file) != expected:
            raise ValueError("Artifact digest mismatch")
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        raise HTTPException(503, "Published artifact missing or inconsistent; rerun training") from exc
    if publication_signature() != signature:
        raise HTTPException(503, "Dataset publication changed; retry")
