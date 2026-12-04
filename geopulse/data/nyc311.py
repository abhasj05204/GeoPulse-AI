"""Monthly-stratified NYC 311 Socrata ingestion and source validation."""
import hashlib
import json
import os
import random
import time
from datetime import date, datetime, timedelta, timezone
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


SOURCE_COLUMNS = ["unique_key", "created_date", "complaint_type", "latitude", "longitude"]
PAGE_SIZE = 10000


def _request_rows(url: str, headers: dict, params: dict) -> list[dict]:
    for attempt in range(4):
        try:
            response = requests.get(url, headers=headers, timeout=60, params=params)
            response.raise_for_status()
            rows = response.json()
            if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
                raise ValueError("Unexpected Socrata response")
            return rows
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 3:
                raise
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if attempt == 3 or status not in {429, 500, 502, 503, 504}:
                raise
        time.sleep(2 ** attempt)
    raise RuntimeError("Request retry loop exhausted")


def download_nyc311(
    output: str | Path, start: date, end: date, limit: int | None = 100000,
    *, seed: int = 42,
) -> Path:
    """Acquire daily-stratified blocks, or all geocoded records when limit is None.

    A bounded sample is not a census and cannot establish true absence of events.
    """
    if start >= end or (limit is not None and limit < 1):
        raise ValueError("Require start < end and a positive limit")

    base = os.getenv("NYC311_API_BASE", "https://data.cityofnewyork.us").rstrip("/")
    dataset = os.getenv("NYC311_DATASET_ID", "erm2-nwe9")
    token = os.getenv("SOCRATA_APP_TOKEN")
    headers = {"X-App-Token": token} if token else {}
    url = f"{base}/resource/{dataset}.json"
    n_days = (end - start).days
    rng = random.Random(seed)
    rows = []
    strata = []

    for i in range(n_days):
        day = start + timedelta(days=i)
        next_day = day + timedelta(days=1)
        # Distribute small budgets over the entire interval, not just its start.
        budget = None if limit is None else (
            (i + 1) * limit // n_days - i * limit // n_days
        )
        if budget == 0:
            strata.append({"day": day.isoformat(), "requested": 0, "returned": 0})
            continue

        where = (
            f"created_date >= '{day.isoformat()}T00:00:00' "
            f"AND created_date < '{next_day.isoformat()}T00:00:00' "
            "AND latitude IS NOT NULL AND longitude IS NOT NULL"
        )
        count_rows = _request_rows(url, headers, {"$select": "count(*) AS total", "$where": where})
        total = int(count_rows[0]["total"])
        size = total if budget is None else min(budget, total)
        offset = 0 if size == total else rng.randint(0, total - size)
        received = 0

        while received < size:
            page_size = min(PAGE_SIZE, size - received)
            page = _request_rows(
                url, headers,
                {
                    "$select": ",".join(SOURCE_COLUMNS),
                    "$where": where,
                    "$limit": page_size,
                    "$offset": offset + received,
                    "$order": "created_date ASC, unique_key ASC",
                },
            )
            if len(page) != page_size:
                raise RuntimeError(f"Source changed or returned an incomplete page for {day}")
            rows.extend(page)
            received += len(page)
        strata.append({
            "day": day.isoformat(), "source_rows": total, "requested": size,
            "offset": offset, "returned": received,
        })

    frame = pd.DataFrame(rows, columns=SOURCE_COLUMNS)
    keys = frame["unique_key"].astype("string").str.strip()
    known = keys.notna() & keys.ne("")
    frame = frame.loc[~(known & keys.duplicated())]
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    with path.open("rb") as stream:
        fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest = {
        "source": url, "start_inclusive": start.isoformat(), "end_exclusive": end.isoformat(),
        "acquired_at_utc": datetime.now(timezone.utc).isoformat(),
        "sampling_method": "daily_random_block" if limit is not None else "full_geocoded",
        "seed": seed, "requested_limit": limit, "downloaded_rows": len(rows),
        "saved_rows": len(frame), "sha256": fingerprint,
        "strata": strata,
    }
    path.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return path


def validate_with_audit(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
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
    timestamp_ok = df.created_date.notna()
    latitude_ok = df.latitude.between(-90, 90).fillna(False)
    longitude_ok = df.longitude.between(-180, 180).fillna(False)
    category_ok = df.complaint_type.notna() & df.complaint_type.ne("").fillna(False)
    valid = timestamp_ok & latitude_ok & longitude_ok & category_ok
    report = {
        "raw_rows": len(frame),
        "invalid_timestamp_rows": int((~timestamp_ok).sum()),
        "invalid_latitude_rows": int((~latitude_ok).sum()),
        "invalid_longitude_rows": int((~longitude_ok).sum()),
        "invalid_category_rows": int((~category_ok).sum()),
        "invalid_rows": int((~valid).sum()),
        "latitude_coverage": float(latitude_ok.mean()) if len(df) else 0.0,
        "longitude_coverage": float(longitude_ok.mean()) if len(df) else 0.0,
    }
    df = df.loc[valid].copy()
    before_dedup = len(df)
    missing_ids = before_dedup
    if "unique_key" in df:
        # Missing identifiers do not establish that two records are duplicates.
        keys = df["unique_key"].astype("string").str.strip()
        known = keys.notna() & keys.ne("")
        missing_ids = int((~known).sum())
        df = df.loc[~(known & keys.duplicated())]
    df = df.sort_values("created_date").reset_index(drop=True)
    report.update({
        "duplicate_rows_removed": before_dedup - len(df),
        "valid_rows": len(df),
        "dropped_rows": len(frame) - len(df),
        "valid_rows_missing_id": missing_ids,
        "unique_complaint_types": int(df.complaint_type.nunique()),
        "date_min": None if df.empty else str(df.created_date.min()),
        "date_max": None if df.empty else str(df.created_date.max()),
        "top_complaint_types": df.complaint_type.value_counts().head(50).to_dict(),
    })
    return df, report


def validate_complaints(frame: pd.DataFrame) -> pd.DataFrame:
    clean, _ = validate_with_audit(frame)
    return clean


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
