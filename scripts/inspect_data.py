"""Print a source-quality and complaint-category audit for a raw CSV."""
import argparse
import json
from pathlib import Path

from geopulse.config import DATA_PROCESSED
from geopulse.data.quality import inspect_source, write_audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("--output")
    args = parser.parse_args()
    _, report = inspect_source(args.input)
    path = Path(args.output) if args.output else DATA_PROCESSED / "source_audit.json"
    write_audit(report, path)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
