from fastapi import APIRouter, HTTPException

from backend.core import _dataset, _paths
from backend.services.artifacts import read_panel

router = APIRouter(tags=["Analytics"])

@router.get("/api/analytics/summary")
def analytics_summary():
    path = _paths().processed / "cell_day_panel.csv"
    if not path.exists():
        raise HTTPException(503, "Processed panel not found; run the training pipeline first")
    df = read_panel(path, ("created_date", "count", "cx", "cy"))
    observed = _paths().processed / "observed_panel.csv"
    history = read_panel(observed, ("created_date", "count")) if observed.exists() else df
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


@router.get("/api/analytics/trends")
def analytics_trends():
    import pandas as pd

    path = _paths().processed / "cell_day_panel.csv"
    if not path.exists():
        raise HTTPException(503, "Processed panel not found; run the training pipeline first")
    observed = _paths().processed / "observed_panel.csv"
    df = read_panel(observed if observed.exists() else path, ("created_date", "count"))
    daily = df.groupby("created_date", as_index=False)["count"].sum().sort_values("created_date")
    return {
        "dataset_id": _dataset.get(),
        "daily": daily.rename(columns={"count": "complaint_count"}).to_dict(orient="records"),
        "data_scope": "observed" if observed.exists() else "labelled",
    }


