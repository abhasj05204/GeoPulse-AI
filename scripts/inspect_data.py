"""Print a source-quality and complaint-category audit for a raw CSV."""
import argparse
import json
from pathlib import Path

from geopulse.data.profile_loader import resolve_profile
from geopulse.data.storage import dataset_paths
from geopulse.data.quality import inspect_source, write_audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("--output")
    parser.add_argument("--dataset", default="nyc311")
    parser.add_argument("--dataset-config")
    args = parser.parse_args()
    profile = resolve_profile(args.dataset, args.dataset_config)
    _, report = inspect_source(args.input, profile)
    path = Path(args.output) if args.output else dataset_paths(profile.dataset_id).processed / "source_audit.json"
    write_audit(report, path)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
