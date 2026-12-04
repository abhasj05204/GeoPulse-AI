"""City of Chicago 311 acquisition using its native event schema."""
import os
from datetime import date
from pathlib import Path

from geopulse.data.nyc311 import download_socrata_events

SOURCE_URL = "https://data.cityofchicago.org/resource/v6vf-nfxy.json"
SOURCE_COLUMNS = ["sr_number", "created_date", "sr_type", "latitude", "longitude"]


def download_chicago311(
    output: str | Path, start: date, end: date, limit: int | None = 30000,
    *, seed: int = 42,
) -> Path:
    return download_socrata_events(
        output, start, end, limit, seed=seed, url=SOURCE_URL,
        token=os.getenv("CHICAGO_SOCRATA_APP_TOKEN"),
        columns=SOURCE_COLUMNS, identifier="sr_number", dataset_id="chicago311",
    )
