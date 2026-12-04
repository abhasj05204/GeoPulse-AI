"""Repeat the Phase 4 evaluation on its exact saved panel, without reacquisition."""
import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from geopulse.models.optimize import optimize_random_forest
from geopulse.models.train import train_models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()
    processed = args.reference / "data" / "processed"
    reference_artifacts = args.reference / "artifacts"
    panel_path = processed / "cell_day_panel.csv"
    panel = pd.read_csv(panel_path, parse_dates=["created_date"])
    metadata = json.loads((processed / "spatial_metadata.json").read_text())
    reference = json.loads((reference_artifacts / "evaluation.json").read_text())
    optimization = json.loads((reference_artifacts / "optimization.json").read_text())
    if reference["spatial_metadata"] != metadata:
        raise ValueError("Reference report metadata does not match the saved spatial metadata")
    snapshot = processed / "inference_snapshot.csv"
    if hashlib.sha256(snapshot.read_bytes()).hexdigest() != metadata["snapshot_sha256"]:
        raise ValueError("Reference snapshot checksum mismatch")
    horizon = metadata["horizon_days"]
    rf = optimize_random_forest(panel, args.trials, args.output, horizon_days=horizon)
    report = train_models(
        panel, output_dir=args.output, tuned_params=optimization["best_params"],
        rf_params=rf["best_params"], spatial_metadata=metadata, horizon_days=horizon,
    )
    for key in ["train_rows", "test_rows", "purged_rows", "temporal_cutoff"]:
        if report[key] != reference[key]:
            raise ValueError(f"Comparison cohort changed: {key}")
    comparison = {
        "reference_workflow_run": 47323650092,
        "reference_panel_sha256": hashlib.sha256(panel_path.read_bytes()).hexdigest(),
        "same_cohort": True,
        "note": "Reused holdout for development comparison, not a new independent test.",
        "phase4": {
            "model": reference["best_model"],
            **reference["selected_model_probability_metrics"],
        },
        "phase5": {
            "model": report["best_model"],
            **report["selected_model_probability_metrics"],
        },
        "candidate_metrics": report["metrics"],
        "anomaly_detection": report["anomaly_detection"],
    }
    (args.output / "phase5_comparison.json").write_text(json.dumps(comparison, indent=2))
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
