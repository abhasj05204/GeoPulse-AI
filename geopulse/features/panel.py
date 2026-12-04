"""Construct historical cell-day features and a separate inference snapshot."""
import numpy as np
import pandas as pd

from geopulse.config import FEATURE_COLUMNS
from geopulse.spatial.projection import DEFAULT_CRS, project_points

FEATURES = FEATURE_COLUMNS
CELL_KEYS = ["cx", "cy"]
MAX_PANEL_ROWS = 5_000_000


def build_feature_panel(
    complaints: pd.DataFrame, cell_size_m: int = 500, *,
    crs: str = DEFAULT_CRS, timezone: str = "America/New_York",
    bounds=None, observation_start=None, observation_end=None,
) -> pd.DataFrame:
    """Include one extra feature-only day after the observed data window."""
    if cell_size_m <= 0:
        raise ValueError("Cell size must be positive")
    required = {"created_date", "latitude", "longitude"}
    if not required.issubset(complaints):
        raise ValueError(f"Missing columns: {sorted(required - set(complaints))}")
    if complaints.empty:
        raise ValueError("No valid complaint records were supplied")

    df = complaints.copy()
    parsed = pd.to_datetime(df.created_date, errors="coerce")
    if parsed.dt.tz is None:
        parsed = parsed.dt.tz_localize(timezone, ambiguous="NaT", nonexistent="NaT")
    else:
        parsed = parsed.dt.tz_convert(timezone)
    if parsed.isna().any():
        raise ValueError("Invalid or ambiguous complaint timestamps")
    df["created_date"] = parsed.dt.normalize().dt.tz_localize(None)

    x, y = project_points(df, crs, bounds)
    df["cx"] = np.floor(np.asarray(x) / cell_size_m).astype(int)
    df["cy"] = np.floor(np.asarray(y) / cell_size_m).astype(int)

    daily = df.groupby(CELL_KEYS + ["created_date"]).size().rename("count").reset_index()
    first = daily.created_date.min()
    last = daily.created_date.max()
    start = first if observation_start is None else pd.Timestamp(observation_start).normalize()
    end = last if observation_end is None else pd.Timestamp(observation_end).normalize()
    if start.tzinfo is not None or end.tzinfo is not None:
        raise ValueError("Observation boundaries must be local calendar dates")
    if start > first or end < last or start > end:
        raise ValueError("Observation boundaries must contain all complaint dates")

    dates = pd.date_range(start, end + pd.Timedelta(days=1), freq="D")
    cells = daily[CELL_KEYS].drop_duplicates()
    if len(cells) * len(dates) > MAX_PANEL_ROWS:
        raise ValueError("Spatial panel exceeds row limit; use a larger grid or shorter interval")
    grid = cells.merge(pd.DataFrame({"created_date": dates}), how="cross")
    panel = grid.merge(daily, on=CELL_KEYS + ["created_date"], how="left")
    panel["count"] = panel["count"].fillna(0).astype(int)
    panel = panel.sort_values(CELL_KEYS + ["created_date"]).reset_index(drop=True)

    grouped = panel.groupby(["cx", "cy"], sort=False)["count"]
    prior = grouped.shift(1).fillna(0)
    for window in (7, 30, 90):
        panel[f"count_{window}d"] = prior.groupby([panel.cx, panel.cy]).transform(
            lambda s: s.rolling(window, min_periods=1).sum()
        )
    panel["mean_daily_30d"] = panel.count_30d / 30

    last = (
        panel.created_date.where(panel["count"].gt(0))
        .groupby([panel.cx, panel.cy])
        .ffill()
    )
    last = last.groupby([panel.cx, panel.cy]).shift(1)
    panel["days_since_last"] = (panel.created_date - last).dt.days.fillna(999).clip(upper=999)

    # Sum historical counts from the eight adjacent cells.
    keys = panel[["cx", "cy", "created_date"]]
    base = panel[["cx", "cy", "created_date", "count_30d"]]
    nearby = np.zeros(len(panel), dtype=float)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            neighbor = base.copy()
            neighbor["cx"] = neighbor.cx - dx
            neighbor["cy"] = neighbor.cy - dy
            neighbor = neighbor.rename(columns={"count_30d": "neighbor_count"})
            aligned = keys.merge(
                neighbor, on=["cx", "cy", "created_date"], how="left"
            )["neighbor_count"].fillna(0)
            nearby += aligned.to_numpy()

    panel["neighbor_count_30d"] = nearby
    panel["day_of_week"] = panel.created_date.dt.dayofweek
    panel["month"] = panel.created_date.dt.month
    panel["x_km"] = (panel.cx + 0.5) * cell_size_m / 1000
    panel["y_km"] = (panel.cy + 0.5) * cell_size_m / 1000

    return panel


def label_panel(history: pd.DataFrame, horizon_days: int = 30) -> pd.DataFrame:
    if horizon_days <= 0:
        raise ValueError("Prediction horizon must be positive")
    required = set(CELL_KEYS + ["created_date", "count", *FEATURES])
    if not required.issubset(history):
        raise ValueError("Incomplete history columns")
    panel = history.sort_values(CELL_KEYS + ["created_date"]).reset_index(drop=True).copy()
    if panel.duplicated(CELL_KEYS + ["created_date"]).any():
        raise ValueError("History contains duplicate cell-day keys")
    gaps = panel.groupby(CELL_KEYS)["created_date"].diff().dropna()
    if not gaps.eq(pd.Timedelta(days=1)).all():
        raise ValueError("History must contain consecutive calendar days per cell")
    future = panel.groupby(CELL_KEYS, sort=False)["count"].transform(
        lambda s: s.shift(-1).iloc[::-1].rolling(horizon_days, min_periods=1).sum().iloc[::-1]
    )
    panel["target"] = future.gt(0).astype("int8")
    remaining = panel.groupby(CELL_KEYS).cumcount(ascending=False)
    # A cell is eligible only after its first recorded event is observable.
    # This avoids using future cell discovery to populate earlier training rows.
    cumulative = panel.groupby(CELL_KEYS, sort=False)["count"].cumsum()
    known_before_date = (cumulative - panel["count"]) > 0
    eligible = (remaining >= horizon_days) & known_before_date
    return panel.loc[eligible].dropna(subset=FEATURES).reset_index(drop=True)


def build_panels(
    complaints: pd.DataFrame, cell_size_m: int = 500, horizon_days: int = 30,
    **kwargs,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return labelled training data, observed history and latest feature-only rows."""
    features = build_feature_panel(complaints, cell_size_m, **kwargs)
    snapshot_date = features.created_date.max()
    history = features[features.created_date < snapshot_date].reset_index(drop=True)
    latest = features[features.created_date == snapshot_date].drop(columns="count").reset_index(drop=True)
    return label_panel(history, horizon_days), history, latest


def build_panel(
    complaints: pd.DataFrame, cell_size_m: int = 500, horizon_days: int = 30,
    **kwargs,
) -> pd.DataFrame:
    training, _, _ = build_panels(complaints, cell_size_m, horizon_days, **kwargs)
    return training
