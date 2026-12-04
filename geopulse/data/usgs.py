"""Bounded USGS catalogue acquisition for a historical recorded-event experiment."""
from datetime import date, datetime, timedelta, timezone
import hashlib
import io
import json
from pathlib import Path
import time

import pandas as pd
import requests

from geopulse.data.profiles import USGS_SOCAL

SOURCE_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"
MIN_MAGNITUDE = 2.0
COLUMNS = ["time", "id", "type", "latitude", "longitude", "mag"]


def _download(params):
    for attempt in range(4):
        try:
            response = requests.get(SOURCE_URL, params=params, timeout=90)
            response.raise_for_status()
            if response.status_code == 204:
                return pd.DataFrame(columns=COLUMNS)
            frame = pd.read_csv(io.BytesIO(response.content), dtype={"id": "string"})
            if not set(COLUMNS).issubset(frame):
                raise ValueError("Unexpected USGS catalogue CSV schema")
            if len(frame) >= 20000:
                raise ValueError("USGS result may be truncated; use a shorter query window")
            return frame[COLUMNS]
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 3:
                raise
        except requests.HTTPError as exc:
            code = exc.response.status_code if exc.response is not None else None
            if attempt == 3 or code not in {429, 500, 502, 503, 504}:
                raise
        time.sleep(2 ** attempt)
    raise RuntimeError("USGS request retries exhausted")


def download_usgs_socal(output: str | Path, start: date, end: date) -> Path:
    """Retrieve all returned M>=2 earthquake catalogue records in the fixed area."""
    if start >= end:
        raise ValueError("Require start < end")
    west, south, east, north = USGS_SOCAL.bounds
    chunks = []
    windows = []
    day = start
    while day < end:
        finish = min(end, day + timedelta(days=90))
        params = {
            "format": "csv", "starttime": day.isoformat(), "endtime": finish.isoformat(),
            "minlatitude": south, "maxlatitude": north, "minlongitude": west,
            "maxlongitude": east, "minmagnitude": MIN_MAGNITUDE, "eventtype": "earthquake",
            "orderby": "time-asc",
        }
        frame = _download(params)
        stamps = pd.to_datetime(frame.time, utc=True, errors="raise", format="ISO8601")
        if stamps.isna().any():
            raise ValueError("Missing USGS origin time")
        # USGS endtime is inclusive; enforce the half-open observation interval.
        frame = frame.loc[(stamps >= pd.Timestamp(day, tz="UTC"))
                          & (stamps < pd.Timestamp(finish, tz="UTC"))]
        chunks.append(frame)
        windows.append({"start": day.isoformat(), "end_exclusive": finish.isoformat(),
                        "returned_rows": len(frame)})
        day = finish
    frame = pd.concat(chunks, ignore_index=True)
    if frame.empty:
        raise ValueError("USGS catalogue returned no matching events")
    if frame["id"].isna().any():
        raise ValueError("Missing catalogue event identifiers")
    frame = frame.drop_duplicates("id").sort_values("time")
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    manifest = {
        "source": SOURCE_URL, "dataset_id": USGS_SOCAL.dataset_id,
        "start_inclusive": start.isoformat(), "end_exclusive": end.isoformat(),
        "acquired_at_utc": datetime.now(timezone.utc).isoformat(),
        "sampling_method": "catalog_query", "min_magnitude": MIN_MAGNITUDE,
        "event_type": "earthquake", "bounds": list(USGS_SOCAL.bounds),
        "saved_rows": len(frame), "windows": windows,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    path.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2))
    return path
