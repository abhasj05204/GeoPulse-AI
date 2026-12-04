"""Restore only the two trusted historical reference bundles from a pinned release."""
import hashlib
import json
import re
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

import requests

from geopulse.config import STORAGE_ROOT
from geopulse.data.publication import (
    MANIFEST, MARKER, OPTIONAL_ARTIFACTS, PROCESSED_FILES, REQUIRED_ARTIFACTS,
    atomic_copy, sha256_file,
)

ROOT = Path(__file__).resolve().parents[1]
RELEASE_CONFIG = ROOT / "configs" / "release-reference.json"
MAX_ARCHIVE_BYTES = 20 * 1024 * 1024
MAX_UNPACKED_BYTES = 160 * 1024 * 1024
DATASETS = ("nyc311", "usgs_socal")
URL = ("https://github.com/abhasj05204/GeoPulse-AI/releases/download/"
       "geopulse-models-v1/geopulse-reference.zip")


def dataset_directories(root, dataset):
    suffix = Path() if dataset == "nyc311" else Path(dataset)
    return {"artifacts": root / "artifacts" / suffix,
            "processed": root / "data/processed" / suffix}


def verify_tree(root):
    for dataset in DATASETS:
        directories = dataset_directories(root, dataset)
        manifest_path = directories["artifacts"] / MANIFEST
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (directories["artifacts"] / MARKER).exists():
            raise ValueError("Incomplete publication")
        if manifest["schema_version"] != 1 or manifest["dataset_id"] != dataset:
            raise ValueError("Invalid bundle identity")
        for group, required, optional in (
            ("processed", PROCESSED_FILES, ()),
            ("artifacts", REQUIRED_ARTIFACTS, OPTIONAL_ARTIFACTS),
        ):
            hashes = manifest["files"][group]
            if not set(required).issubset(hashes) or not set(hashes).issubset((*required, *optional)):
                raise ValueError("Invalid manifest filenames")
            for name, digest in hashes.items():
                if sha256_file(directories[group] / name) != digest:
                    raise ValueError("Reference bundle checksum mismatch")


def permitted_names():
    result = set()
    for dataset in DATASETS:
        for group, directory in dataset_directories(Path(), dataset).items():
            names = PROCESSED_FILES if group == "processed" else (*REQUIRED_ARTIFACTS, *OPTIONAL_ARTIFACTS, MANIFEST)
            result.update((directory / name).as_posix() for name in names)
    return result


def extract_archive(archive, target):
    allowed = permitted_names()
    with zipfile.ZipFile(archive) as source:
        entries = source.infolist()
        names = [entry.filename for entry in entries]
        if len(set(names)) != len(names) or not set(names).issubset(allowed):
            raise ValueError("Unexpected archive members")
        if sum(entry.file_size for entry in entries) > MAX_UNPACKED_BYTES:
            raise ValueError("Archive exceeds unpacked size limit")
        for entry in entries:
            destination = target / PurePosixPath(entry.filename)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with source.open(entry) as stream, destination.open("wb") as output:
                while chunk := stream.read(1024 * 1024):
                    output.write(chunk)
    verify_tree(target)


def restore(root, config):
    expected = config["sha256"]
    if not re.fullmatch(r"[a-f0-9]{64}", expected):
        raise ValueError("Missing or invalid pinned reference checksum")
    # The release is fetched only from the fixed repository/tag; never accept an arbitrary URL.
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="geopulse-release-") as directory:
        folder = Path(directory)
        archive = folder / "reference.zip"
        digest = hashlib.sha256()
        size = 0
        with requests.get(URL, stream=True, timeout=(10, 90)) as response:
            response.raise_for_status()
            with archive.open("wb") as output:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    size += len(chunk)
                    if size > MAX_ARCHIVE_BYTES:
                        raise ValueError("Reference archive too large")
                    digest.update(chunk)
                    output.write(chunk)
        if digest.hexdigest() != expected:
            raise ValueError("Pinned release archive checksum mismatch")
        staged = folder / "staged"
        extract_archive(archive, staged)
        for dataset in DATASETS:
            source = dataset_directories(staged, dataset)
            destination = dataset_directories(root, dataset)
            destination["artifacts"].mkdir(parents=True, exist_ok=True)
            marker = destination["artifacts"] / MARKER
            marker.write_text("reference restore", encoding="utf-8")
            for group, directory_path in source.items():
                for path in directory_path.iterdir():
                    if path.is_file() and path.name != MANIFEST:
                        atomic_copy(path, destination[group] / path.name)
            atomic_copy(source["artifacts"] / MANIFEST, destination["artifacts"] / MANIFEST)
            marker.unlink()
        verify_tree(root)
        (root / ".geopulse-reference-sha256").write_text(expected, encoding="utf-8")


def main():
    config = json.loads(RELEASE_CONFIG.read_text(encoding="utf-8"))
    stamp = STORAGE_ROOT / ".geopulse-reference-sha256"
    try:
        if stamp.read_text().strip() == config["sha256"]:
            verify_tree(STORAGE_ROOT)
            print("Verified reference bundles already present")
            return
    except (OSError, ValueError, KeyError, TypeError):
        pass
    restore(STORAGE_ROOT, config)
    print("Verified reference bundles restored: nyc311, usgs_socal")


if __name__ == "__main__":
    main()
