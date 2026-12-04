"""Train GeoPulse from a local CSV or stratified NYC 311 download."""
import argparse
from datetime import date

from geopulse.config import DATA_PROCESSED, DATA_RAW
from geopulse.data.nyc311 import (
    download_nyc311,
    filter_infrastructure_complaints,
)
from geopulse.data.quality import inspect_source, write_audit
from geopulse.features.panel import build_panel
from geopulse.models.optimize import optimize_hist_gradient_boosting
from geopulse.models.train import train_models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", help="Existing raw CSV; otherwise download from NYC Open Data")
    parser.add_argument("--start", default="2023-01-01")
    parser.add_argument("--end", default="2024-01-01")
    acquisition = parser.add_mutually_exclusive_group()
    acquisition.add_argument("--limit", type=int, default=100000)
    acquisition.add_argument("--full", action="store_true", help="Download all geocoded records")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cell-size-m", type=int, default=500)
    parser.add_argument("--horizon-days", type=int, default=30)
    parser.add_argument("--complaint-types", help="Comma-separated source complaint_type values")
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--trials", type=int, default=15)
    args = parser.parse_args()

    DATA_RAW.mkdir(parents=True, exist_ok=True)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    path = args.input or download_nyc311(
        DATA_RAW / "nyc311.csv",
        date.fromisoformat(args.start),
        date.fromisoformat(args.end),
        None if args.full else args.limit,
        seed=args.seed,
    )
    clean, audit = inspect_source(path)
    audit_path = DATA_PROCESSED / "source_audit.json"
    write_audit(audit, audit_path)
    categories = (
        [value.strip() for value in args.complaint_types.split(",")]
        if args.complaint_types
        else None
    )
    clean = filter_infrastructure_complaints(clean, categories)
    audit["cohort_rows"] = len(clean)
    audit["cohort_categories"] = clean.complaint_type.value_counts().to_dict()
    audit["cell_size_m"] = args.cell_size_m
    audit["horizon_days"] = args.horizon_days
    write_audit(audit, audit_path)
    panel = build_panel(clean, args.cell_size_m, args.horizon_days)
    panel.to_csv(DATA_PROCESSED / "cell_day_panel.csv", index=False)

    tuned = (
        optimize_hist_gradient_boosting(panel, args.trials)["best_params"]
        if args.tune
        else None
    )
    print(train_models(panel, tuned_params=tuned))


if __name__ == "__main__":
    main()
