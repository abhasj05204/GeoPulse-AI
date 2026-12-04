import numpy as np
import pandas as pd
import pytest

from geopulse.features.panel import FEATURES
from geopulse.models.validation import _folds, chronological_holdout, validate_model_panel


def make_panel():
    days = pd.date_range("2025-01-01", periods=100, freq="2D")
    return pd.DataFrame({
        "created_date": np.repeat(days, 2),
        "target": np.tile([0, 1], len(days)),
    })


def test_holdout_purges_calendar_days_not_row_counts():
    train, test, cutoff, purged = chronological_holdout(make_panel(), 15)
    assert train.created_date.max() + pd.Timedelta(days=15) < cutoff
    assert test.created_date.min() == cutoff
    assert purged == 14
    assert not set(train.created_date) & set(test.created_date)


def test_purged_cv_keeps_dates_together():
    folds = list(_folds(make_panel(), 3, 15))
    assert len(folds) == 3
    for train, valid in folds:
        assert train.created_date.max() + pd.Timedelta(days=15) < valid.created_date.min()
        assert train.groupby("created_date").size().eq(2).all()
        assert valid.groupby("created_date").size().eq(2).all()


def test_holdout_rejects_insufficient_history():
    with pytest.raises(ValueError, match="purging"):
        chronological_holdout(make_panel().head(8), 30)


def test_model_input_rejects_nonbinary_labels_and_duplicate_cells():
    frame = make_panel()
    for feature in FEATURES:
        frame[feature] = 0.0
    frame["cx"] = np.tile([0, 1], len(frame) // 2)
    frame["cy"] = 0
    validate_model_panel(frame)
    with pytest.raises(ValueError, match="unique"):
        validate_model_panel(pd.concat([frame, frame.iloc[:1]]))
    frame.loc[0, "target"] = 2
    with pytest.raises(ValueError, match="binary"):
        validate_model_panel(frame)


def test_model_input_rejects_infinite_predictors():
    frame = make_panel()
    for feature in FEATURES:
        frame[feature] = 0.0
    frame.loc[0, FEATURES[0]] = np.inf
    with pytest.raises(ValueError, match="infinity"):
        validate_model_panel(frame)
