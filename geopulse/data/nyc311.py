"""Monthly-stratified NYC 311 Socrata ingestion and source validation."""
import os
from datetime import date
from pathlib import Path

import pandas as pd
import requests

REQUIRED = {"created_date", "complaint_type", "latitude", "longitude"}
DEFAULT_INFRA_TYPES = [
    "Street Condition",
    "Street Light Condition",
    "Sidewalk Condition",
    "Sewer",
    "Water System",
    "Highway Condition",
    "Traffic Signal Condition",
    "Water Leak",
]


def download_nyc311(
    output: str | Path, start: date, end: date, limit: int = 100000
) -> Path:
    """Download a bounded sample spread across months and early/middle/late time slices."""
    if start >= end or limit < 1:
        raise ValueError("Require start < end and a positive limit")

    base = os.getenv("NYC311_API_BASE", "https://data.cityofnewyork.us").rstrip("/")
    dataset = os.getenv("NYC311_DATASET_ID", "erm2-nwe9")
    token = os.getenv("SOCRATA_APP_TOKEN")
    headers = {"X-App-Token": token} if token else {}
    first = pd.Timestamp(start).replace(day=1)
    last = pd.Timestamp(end - pd.Timedelta(days=1)).replace(day=1)
    months = pd.date_range(first, last, freq="MS")
    budgets = [
        limit // len(months) + (1 if i < limit % len(months) else 0)
        for i in range(len(months))
    ]

    rows = []
    for month, budget in zip(months, budgets):
        if budget == 0:
            continue
        month_start = max(start, month.date())
        month_end = min(end, (month + pd.offsets.MonthBegin(1)).date())
        if month_start >= month_end:
            continue

        begin = pd.Timestamp(month_start)
        finish = pd.Timestamp(month_end)
        samples = min(3, budget)
        duration = finish - begin
        for i in range(samples):
            chunk = budget // samples + (1 if i < budget % samples else 0)
            seg_start = begin + duration * i / samples
            seg_end = begin + duration * (i + 1) / samples
            start_text = seg_start.strftime("%Y-%m-%dT%H:%M:%S")
            end_text = seg_end.strftime("%Y-%m-%dT%H:%M:%S")
            where = (
                f"created_date >= '{start_text}' AND created_date < '{end_text}' "
                "AND latitude IS NOT NULL AND longitude IS NOT NULL"
            )
            response = requests.get(
                f"{base}/resource/{dataset}.json",
                headers=headers,
                timeout=60,
                params={
                    "$select": "unique_key,created_date,complaint_type,latitude,longitude",
                    "$where": where,
                    "$limit": chunk,
                    "$order": "created_date ASC",
                },
            )
            response.raise_for_status()
            rows.extend(response.json())

    frame = pd.DataFrame(rows)
    if "unique_key" in frame:
        frame = frame.drop_duplicates("unique_key")
    frame = frame.head(limit)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def validate_complaints(frame: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = frame.copy()
    # Naive source timestamps are NYC local time. Ambiguous DST times are rejected
    # rather than silently assigning an incorrect instant.
    def parse_timestamp(value):
        try:
            timestamp = pd.Timestamp(value)
            if pd.isna(timestamp):
                return pd.NaT
            if timestamp.tzinfo is None:
                timestamp = timestamp.tz_localize(
                    "America/New_York", ambiguous="NaT", nonexistent="NaT"
                )
            return timestamp.tz_convert("UTC")
        except (ValueError, TypeError, OverflowError):
            return pd.NaT

    df["created_date"] = pd.to_datetime(
        df.created_date.map(parse_timestamp), utc=True, errors="coerce"
    )

    for col in ("latitude", "longitude"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["complaint_type"] = df.complaint_type.astype("string").str.strip()
    df = df.dropna(subset=["created_date", "latitude", "longitude", "complaint_type"])
    df = df[
        df.latitude.between(-90, 90)
        & df.longitude.between(-180, 180)
        & df.complaint_type.ne("")
    ]
    if "unique_key" in df:
        # Missing identifiers do not establish that two records are duplicates.
        keys = df["unique_key"].astype("string").str.strip()
        known = keys.notna() & keys.ne("")
        df = df.loc[~(known & keys.duplicated())]
    return df.sort_values("created_date").reset_index(drop=True)


def filter_infrastructure_complaints(
    frame: pd.DataFrame, complaint_types: list[str] | None = None
) -> pd.DataFrame:
    configured = os.getenv("GEOPULSE_INFRA_TYPES")
    selected = complaint_types or (
        [value.strip() for value in configured.split(",") if value.strip()]
        if configured
        else DEFAULT_INFRA_TYPES
    )
    wanted = {value.casefold() for value in selected}
    filtered = frame[frame.complaint_type.astype("string").str.casefold().isin(wanted)].copy()
    if filtered.empty:
        available = frame.complaint_type.value_counts().head(20).to_dict()
        raise ValueError(
            f"No records matched infrastructure categories {selected}. "
            f"Inspect source categories first. Top available: {available}"
        )
    return filtered.reset_index(drop=True)
