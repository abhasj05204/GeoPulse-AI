"""Train a separate model for a built-in or custom geographic event dataset."""
import argparse
import hashlib
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from geopulse.data.chicago311 import download_chicago311
from geopulse.data.usgs import download_usgs_socal
from geopulse.data.adapters import select_categories
from geopulse.data.profile_loader import resolve_profile
from geopulse.data.storage import DatasetPaths, dataset_paths
from geopulse.data.publication import publish_dataset
from geopulse.data.nyc311 import (
    download_nyc311,
    filter_infrastructure_complaints,
)
from geopulse.data.quality import inspect_source, write_audit
from geopulse.features.panel import build_panels
from geopulse.models.optimize import optimize_hist_gradient_boosting, optimize_random_forest
from geopulse.models.train import train_models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="nyc311")
    parser.add_argument("--dataset-config", help="JSON profile for a custom dataset")
    parser.add_argument("--input", help="Existing CSV or Point GeoJSON; otherwise acquire built-in dataset")
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default="2024-01-01")
    parser.add_argument("--observation-start", type=date.fromisoformat, help="Known local file coverage start, inclusive")
    parser.add_argument("--observation-end", type=date.fromisoformat, help="Known local file coverage end, inclusive")
    acquisition = parser.add_mutually_exclusive_group()
    acquisition.add_argument("--limit", type=int, default=100000)
    acquisition.add_argument("--full", action="store_true", help="Download all geocoded records")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cell-size-m", type=int, default=500)
    parser.add_argument("--crs", help="Override the dataset projected metre-based CRS")
    parser.add_argument("--bounds", type=float, nargs=4, metavar=("WEST", "SOUTH", "EAST", "NORTH"))
    parser.add_argument("--horizon-days", type=int, default=30)
    parser.add_argument("--complaint-types", help="Comma-separated source complaint_type values")
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--trials", type=int, default=15)
    args = parser.parse_args()

    if (args.observation_start is None) != (args.observation_end is None):
        parser.error("Provide both observation boundaries together")
    if args.observation_start is not None and not args.input:
        parser.error("Explicit observation coverage applies only to local input files")
    profile = resolve_profile(args.dataset, args.dataset_config)
    paths = dataset_paths(profile.dataset_id)
    crs = args.crs or profile.crs
    bounds = args.bounds if args.bounds is not None else profile.bounds
    paths.raw.mkdir(parents=True, exist_ok=True)
    paths.processed.mkdir(parents=True, exist_ok=True)
    paths.artifacts.mkdir(parents=True, exist_ok=True)

    path = args.input
    if path is None and profile.dataset_id == "usgs_socal":
        if not args.full:
            parser.error("USGS catalogue acquisition requires --full for the fixed query scope")
        path = download_usgs_socal(paths.raw / "usgs_socal.csv", date.fromisoformat(args.start), date.fromisoformat(args.end))
    if path is None:
        downloaders = {"nyc311": download_nyc311, "chicago311": download_chicago311}
        if profile.dataset_id not in downloaders:
            parser.error("Custom datasets require --input")
        path = downloaders[profile.dataset_id](
            paths.raw / f"{profile.dataset_id}.csv",
            date.fromisoformat(args.start), date.fromisoformat(args.end),
            None if args.full else args.limit, seed=args.seed,
        )
    # Do expensive work away from the currently served dataset.
    with TemporaryDirectory(prefix="geopulse-training-") as folder:
        root = Path(folder)
        staged = DatasetPaths(paths.raw, root / "processed", root / "artifacts",
                              root / "artifacts" / "recurrence_model.joblib")
        staged.processed.mkdir()
        staged.artifacts.mkdir()
        _train_into(args, profile, staged, crs, bounds, path)
        publish_dataset(staged, paths, profile.dataset_id)


def _train_into(args, profile, paths, crs, bounds, path):
    clean, audit = inspect_source(path, profile)
    audit_path = paths.processed / "source_audit.json"
    write_audit(audit, audit_path)
    categories = (
        [value.strip() for value in args.complaint_types.split(",")]
        if args.complaint_types
        else None
    )
    if profile.dataset_id == "usgs_socal" and categories is not None and {value.casefold() for value in categories} != {"earthquake"}:
        raise ValueError("USGS earthquake profile cannot change the event category")
    if profile.dataset_id == "nyc311":
        clean = filter_infrastructure_complaints(clean, categories)
    else:
        clean = select_categories(clean, categories or profile.categories)
    if clean.empty:
        raise ValueError("No valid events in selected dataset")
    audit["cohort_rows"] = len(clean)
    audit["cohort_categories"] = clean.complaint_type.value_counts().to_dict()
    audit["cell_size_m"] = args.cell_size_m
    audit["horizon_days"] = args.horizon_days
    write_audit(audit, audit_path)
    acquisition = audit.get("acquisition", {})
    # The unfiltered source defines observation coverage, not the last cohort event.
    if acquisition:
        start = pd.Timestamp(acquisition["start_inclusive"])
        end = pd.Timestamp(acquisition["end_exclusive"]) - pd.Timedelta(days=1)
    else:
        start = pd.Timestamp(audit["date_min"]).tz_convert(profile.timezone).normalize().tz_localize(None)
        end = pd.Timestamp(audit["date_max"]).tz_convert(profile.timezone).normalize().tz_localize(None)
    if args.observation_start is not None:
        explicit_start = pd.Timestamp(args.observation_start)
        explicit_end = pd.Timestamp(args.observation_end)
        if acquisition and (explicit_start != start or explicit_end != end):
            raise ValueError("Explicit observation dates conflict with the acquisition manifest")
        if explicit_start > start or explicit_end < end:
            raise ValueError("Explicit coverage must contain all valid source event dates")
        start, end = explicit_start, explicit_end
    panel, history, latest = build_panels(
        clean, args.cell_size_m, args.horizon_days, crs=crs,
        timezone=profile.timezone, bounds=bounds, observation_start=start, observation_end=end,
    )
    panel.to_csv(paths.processed / "cell_day_panel.csv", index=False)
    history.to_csv(paths.processed / "observed_panel.csv", index=False)
    snapshot = paths.processed / "inference_snapshot.csv"
    latest.to_csv(snapshot, index=False)
    with snapshot.open("rb") as stream:
        snapshot_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    metadata = {
        "dataset_id": profile.dataset_id,
        "event_name": profile.event_name,
        "event_categories": sorted(clean.complaint_type.unique().tolist()),
        "crs": crs,
        "cell_size_m": args.cell_size_m,
        "horizon_days": args.horizon_days,
        "timezone": profile.timezone,
        "bounds": list(bounds) if bounds is not None else None,
        "observation_start": start.date().isoformat(),
        "observed_through": end.date().isoformat(),
        "as_of": latest.created_date.max().date().isoformat(),
        "source_sha256": audit["sha256"],
        "snapshot_sha256": snapshot_hash,
        "sampling_method": acquisition.get("sampling_method", "unknown"),
    }
    write_audit(metadata, paths.processed / "spatial_metadata.json")

    tuned = (
        optimize_hist_gradient_boosting(panel, args.trials, output_dir=paths.artifacts, horizon_days=args.horizon_days)["best_params"]
        if args.tune
        else None
    )
    rf_params = (
        optimize_random_forest(panel, args.trials, output_dir=paths.artifacts, horizon_days=args.horizon_days)["best_params"]
        if args.tune
        else None
    )
    print(train_models(
        panel, output_dir=paths.artifacts, tuned_params=tuned, rf_params=rf_params,
        spatial_metadata=metadata, horizon_days=args.horizon_days,
    ))


if __name__ == "__main__":
    main()
