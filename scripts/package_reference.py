"""Package the independently verified reference artifacts for deployment."""
import argparse
import json
import shutil
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from geopulse.data.publication import publish_dataset, sha256_file
from geopulse.data.storage import DatasetPaths


def paths(root, dataset):
    suffix = Path() if dataset == "nyc311" else Path(dataset)
    artifacts = root / "artifacts" / suffix
    return DatasetPaths(root / "data/raw" / suffix, root / "data/processed" / suffix,
                        artifacts, artifacts / "recurrence_model.joblib")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nyc", type=Path, required=True)
    parser.add_argument("--usgs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as folder:
        root = Path(folder)
        publish_dataset(paths(args.nyc, "nyc311"), paths(root, "nyc311"), "nyc311")
        source = paths(args.usgs, "usgs_socal")
        manifest = json.loads((source.artifacts / "bundle_manifest.json").read_text())
        for group, files in manifest["files"].items():
            for name, digest in files.items():
                if sha256_file(getattr(source, group) / name) != digest:
                    raise ValueError(f"USGS reference digest mismatch: {name}")
        target = paths(root, "usgs_socal")
        shutil.copytree(source.artifacts, target.artifacts)
        shutil.copytree(source.processed, target.processed)
        archive = args.output / "geopulse-reference.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as output:
            for file in sorted(root.rglob("*")):
                if file.is_file():
                    output.write(file, file.relative_to(root))
        digest = sha256_file(archive)
        (args.output / "geopulse-reference.sha256").write_text(digest + "\n")
        print(f"RELEASE_BUNDLE_SHA256={digest}")


if __name__ == "__main__":
    main()
