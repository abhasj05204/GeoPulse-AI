"""Causality and split invariants independent of a fitted model."""
import numpy as np
import pandas as pd
import pytest
from pyproj import Transformer

from geopulse.features.panel import FEATURES, build_panels
from geopulse.models.validation import chronological_holdout, _folds


def events(seed=42):
    rng = np.random.default_rng(seed)
    transformer = Transformer.from_crs("EPSG:32618", "EPSG:4326", always_xy=True)
    records = []
    for cell in range(3):
        lon, lat = transformer.transform(585500 + cell * 1000, 4506500)
        for day in pd.date_range("2025-01-01", periods=100):
            if rng.random() < .18 + .09 * cell:
                records.append({"created_date": day, "latitude": lat, "longitude": lon})
    return pd.DataFrame(records)


@pytest.mark.parametrize("cutoff", ["2025-02-01", "2025-03-01"])
def test_future_events_cannot_change_existing_cell_historical_features(cutoff):
    original = events()
    date = pd.Timestamp(cutoff)
    past = original[original.created_date < date]
    _, before, latest = build_panels(past, 1000, 5, observation_end=date - pd.Timedelta(days=1))
    _, full, _ = build_panels(original, 1000, 5)
    keys = ["cx", "cy", "created_date"]
    comparison = latest.merge(full, on=keys, suffixes=("_past", "_full"), validate="one_to_one")
    assert len(comparison) == len(latest)
    for feature in FEATURES:
        np.testing.assert_allclose(comparison[f"{feature}_past"], comparison[f"{feature}_full"])
    assert before["count"].sum() == len(past)


def test_label_matches_independent_future_window_oracle():
    labelled, history, latest = build_panels(events(), 1000, 7)
    for row in labelled.itertuples():
        future = history[(history.cx == row.cx) & (history.cy == row.cy)
                         & (history.created_date > row.created_date)
                         & (history.created_date <= row.created_date + pd.Timedelta(days=7))]
        assert len(future) == 7
        assert row.target == int(future["count"].sum() > 0)
    assert "target" not in latest


@pytest.mark.parametrize("horizon", [1, 5, 14])
def test_all_cv_and_holdout_labels_end_before_evaluation(horizon):
    # Periodic cells include both classes even at the longest horizon.
    records = []
    transformer = Transformer.from_crs("EPSG:32618", "EPSG:4326", always_xy=True)
    for cell, period in enumerate([23, 11, 7]):
        lon, lat = transformer.transform(585500 + cell * 1000, 4506500)
        for day in pd.date_range("2025-01-01", periods=220)[::period]:
            records.append({"created_date": day, "latitude": lat, "longitude": lon})
    panel, _, _ = build_panels(pd.DataFrame(records), 1000, horizon)
    train, test, cutoff, _ = chronological_holdout(panel, horizon)
    assert train.created_date.max() + pd.Timedelta(days=horizon) < cutoff
    assert test.created_date.min() == cutoff
    folds = list(_folds(train, 3, horizon))
    assert folds
    for development, evaluation in folds:
        assert development.created_date.max() + pd.Timedelta(days=horizon) < evaluation.created_date.min()
        assert evaluation.created_date.max() < cutoff
