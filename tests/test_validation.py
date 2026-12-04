import numpy as np
import pandas as pd
import pytest

from geopulse.models.validation import _folds, chronological_holdout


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
