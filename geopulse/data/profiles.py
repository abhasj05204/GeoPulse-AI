"""Dataset-specific schema, geography and event interpretation."""
from dataclasses import dataclass, field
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
PROFILES = {profile.dataset_id: profile for profile in (NYC, CHICAGO)}
