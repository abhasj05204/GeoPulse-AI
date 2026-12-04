"""Common validation for normalized geographic event records."""
from zoneinfo import ZoneInfo

import pandas as pd

REQUIRED = {"created_date", "complaint_type", "latitude", "longitude"}


def validate_with_audit(frame: pd.DataFrame, *, timezone: str = "America/New_York") -> tuple[pd.DataFrame, dict]:
    ZoneInfo(timezone)
    missing = REQUIRED - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = frame.copy()
    # Naive source timestamps use the dataset's local time. Ambiguous DST times are rejected
    # rather than silently assigning an incorrect instant.
    def parse_timestamp(value):
        try:
            timestamp = pd.Timestamp(value)
            if pd.isna(timestamp):
                return pd.NaT
            if timestamp.tzinfo is None:
                timestamp = timestamp.tz_localize(
                    timezone, ambiguous="NaT", nonexistent="NaT"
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


