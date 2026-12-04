"""Dataset-specific schema, geography and event interpretation."""
from dataclasses import dataclass, field
from math import isfinite
import re
from zoneinfo import ZoneInfo

from geopulse.spatial.projection import DEFAULT_CRS, metric_crs

CANONICAL = ("created_date", "complaint_type", "latitude", "longitude", "unique_key")


@dataclass(frozen=True)
class DatasetProfile:
    dataset_id: str
    timezone: str
    crs: str
    columns: dict[str, str] = field(default_factory=dict)
    categories: tuple[str, ...] = ()
    event_name: str = "recorded event"
    bounds: tuple[float, float, float, float] | None = None

    def __post_init__(self):
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", self.dataset_id):
            raise ValueError("Dataset ID must be a lowercase safe path component")
        ZoneInfo(self.timezone)
        metric_crs(self.crs)
        if not isinstance(self.event_name, str) or not self.event_name.strip():
            raise ValueError("Event name must be nonempty")
        if not isinstance(self.columns, dict):
            raise ValueError("Column mapping must be an object")
        if any(not isinstance(value, str) or not value.strip() for value in self.categories):
            raise ValueError("Categories must be nonempty strings")
        if self.bounds is not None:
            if len(self.bounds) != 4 or not all(isfinite(v) for v in self.bounds):
                raise ValueError("Bounds require four finite coordinates")
            west, south, east, north = self.bounds
            if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
                raise ValueError("Invalid geographic bounds")
        if set(self.columns) - set(CANONICAL):
            raise ValueError("Unknown canonical field in column mapping")
        mapped = [self.columns.get(key, key) for key in CANONICAL]
        if len(set(mapped)) != len(mapped) or any(not isinstance(v, str) or not v for v in mapped):
            raise ValueError("Column mappings must be distinct nonempty names")


NYC = DatasetProfile("nyc311", "America/New_York", DEFAULT_CRS,
                     event_name="infrastructure service request")
CHICAGO = DatasetProfile(
    "chicago311", "America/Chicago", "EPSG:32616",
    columns={"unique_key": "sr_number", "complaint_type": "sr_type"},
    categories=("Pothole in Street Complaint", "Street Light Out Complaint",
                "Alley Light Out Complaint", "Street Light All Out Complaint"),
    event_name="street infrastructure service request",
    bounds=(-88.0, 41.6, -87.4, 42.1),
)
USGS_SOCAL = DatasetProfile(
    "usgs_socal", "UTC", "EPSG:32611",
    columns={"created_date": "time", "unique_key": "id", "complaint_type": "type"},
    categories=("earthquake",),
    event_name="catalogued earthquake with magnitude at least 2.0",
    bounds=(-119.99, 32.0, -114.01, 37.0),
)
PROFILES = {profile.dataset_id: profile for profile in (NYC, CHICAGO, USGS_SOCAL)}
