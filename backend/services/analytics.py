"""Dataset-scoped historical analytics with validated date and count fields."""
from datetime import date

import numpy as np
import pandas as pd
from fastapi import HTTPException

from backend.core import _dataset, _paths
from backend.services.artifacts import read_panel


def load_history(path, *, require_cells=False):
    required = ("created_date", "count", "cx", "cy") if require_cells else ("created_date", "count")
    frame = read_panel(path, required)
    dates = pd.to_datetime(frame.created_date, errors="coerce")
    counts = pd.to_numeric(frame["count"], errors="coerce")
    if dates.isna().any() or counts.isna().any() or not np.isfinite(counts).all() or (counts < 0).any():
        raise HTTPException(503, "Invalid dates or counts in processed history")
    return frame.assign(created_date=dates.dt.strftime("%Y-%m-%d"), count=counts)


def summarize_history():
    path = _paths().processed / "cell_day_panel.csv"
    if not path.exists():
        raise HTTPException(503, "Processed panel not found; run the training pipeline first")
    df = load_history(path, require_cells=True)
    observed = _paths().processed / "observed_panel.csv"
    history = load_history(observed) if observed.exists() else df
    return {
        "dataset_id": _dataset.get(),
        "observed_rows": len(history),
        "observed_events": int(history["count"].sum()),
        "observed_through": str(history.created_date.max()),
        "panel_rows": len(df),
        "spatial_cells": int(df[["cx", "cy"]].drop_duplicates().shape[0]),
        "date_start": str(df.created_date.min()),
        "date_end": str(df.created_date.max()),
        "panel_events": int(df["count"].sum()),
    }



def daily_trends(start: date | None = None, end: date | None = None):
    if start and end and start > end:
        raise HTTPException(422, "Start date must not follow end date")
    folder = _paths().processed
    observed = folder / "observed_panel.csv"
    labelled = folder / "cell_day_panel.csv"
    source = observed if observed.exists() else labelled
    df = load_history(source)
    if start is not None:
        df = df[df.created_date >= start.isoformat()]
    if end is not None:
        df = df[df.created_date <= end.isoformat()]
    daily = df.groupby("created_date", as_index=False)["count"].sum().sort_values("created_date")
    return {
        "dataset_id": _dataset.get(),
        "daily": daily.rename(columns={"count": "complaint_count"}).to_dict(orient="records"),
        "data_scope": "observed" if source == observed else "labelled",
    }
