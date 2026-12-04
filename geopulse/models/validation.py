"""Calendar-based validation with explicit label-window purging."""
from collections.abc import Iterator

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from sklearn.model_selection import TimeSeriesSplit

from geopulse.features.panel import FEATURES


def _dates(frame: pd.DataFrame) -> pd.Series:
    dates = pd.to_datetime(frame["created_date"], errors="raise").dt.normalize()
    if dates.isna().any():
        raise ValueError("Validation dates cannot be missing")
    return dates


def validate_model_panel(frame: pd.DataFrame) -> None:
    required = set(FEATURES) | {"created_date", "target"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing model columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Model panel is empty")
    if not frame.target.isin([0, 1]).all():
        raise ValueError("Model target must contain binary 0/1 labels")
    dates = _dates(frame)
    if {"cx", "cy"}.issubset(frame):
        keys = frame[["cx", "cy"]].assign(created_date=dates)
        if keys.isna().any().any() or keys.duplicated().any():
            raise ValueError("Model panel must contain unique, nonmissing cell/day keys")
    values = frame[FEATURES].to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError("Model features cannot contain infinity")


def chronological_holdout(
    frame: pd.DataFrame, horizon_days: int, fraction: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp, int]:
    """Hold out the last fraction of distinct dates and purge overlapping labels."""
    if horizon_days < 1 or not 0 < fraction < 1:
        raise ValueError("Invalid prediction horizon or holdout fraction")
    dates = _dates(frame)
    unique = np.sort(dates.unique())
    if len(unique) < 2:
        raise ValueError("At least two observation dates are required")
    cutoff = pd.Timestamp(unique[max(1, int(len(unique) * (1 - fraction)))])
    train_mask = dates + pd.Timedelta(days=horizon_days) < cutoff
    test_mask = dates >= cutoff
    train, test = frame.loc[train_mask], frame.loc[test_mask]
    if train.empty or test.empty or train.target.nunique() != 2:
        raise ValueError("Insufficient data after purging the chronological holdout")
    purged = int((~train_mask & ~test_mask).sum())
    return train, test, cutoff, purged


def _folds(
    frame: pd.DataFrame, n_splits: int, horizon_days: int = 30
) -> Iterator[tuple[pd.DataFrame, pd.DataFrame]]:
    if horizon_days < 1 or n_splits < 2:
        raise ValueError("Invalid validation horizon or split count")
    dates = _dates(frame)
    unique_dates = np.sort(dates.unique())
    if len(unique_dates) < n_splits + 2:
        return

    splitter = TimeSeriesSplit(n_splits=n_splits)
    for train_idx, val_idx in splitter.split(unique_dates):
        train_dates = unique_dates[train_idx]
        val_dates = unique_dates[val_idx]
        cutoff = pd.Timestamp(val_dates[0])
        train_mask = dates.isin(train_dates) & (
            dates + pd.Timedelta(days=horizon_days) < cutoff
        )
        train = frame.loc[train_mask]
        valid = frame.loc[dates.isin(val_dates)]
        if not train.empty and not valid.empty and train.target.nunique() == 2:
            if valid.target.nunique() == 2:
                yield train, valid


def temporal_cv_scores(
    estimator, frame: pd.DataFrame, n_splits: int = 3, *, horizon_days: int = 30
) -> list[float]:
    scores = []
    for train, valid in _folds(frame, n_splits, horizon_days):
        model = clone(estimator)
        model.fit(train[FEATURES], train.target.astype(int))
        probability = model.predict_proba(valid[FEATURES])[:, 1]
        scores.append(float(average_precision_score(valid.target.astype(int), probability)))
    return scores


def temporal_oof_predictions(
    estimator, frame: pd.DataFrame, n_splits: int = 3, *, horizon_days: int = 30
) -> tuple[np.ndarray, np.ndarray]:
    """Return labels and predictions from purged chronological folds."""
    labels = []
    probabilities = []
    for train, valid in _folds(frame, n_splits, horizon_days):
        model = clone(estimator)
        model.fit(train[FEATURES], train.target.astype(int))
        labels.extend(valid.target.astype(int).tolist())
        probabilities.extend(model.predict_proba(valid[FEATURES])[:, 1].tolist())
    return np.asarray(labels, dtype=int), np.asarray(probabilities, dtype=float)
