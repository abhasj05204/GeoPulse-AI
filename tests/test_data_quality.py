import pandas as pd

from geopulse.data.nyc311 import validate_complaints


def test_mixed_timezone_and_dst_validation():
    frame = pd.DataFrame({
        "created_date": [
            "2025-01-01 12:00", "2025-01-01T17:00:00Z",
            "2025-03-09 02:30", "2025-11-02 01:30",
        ],
        "complaint_type": ["Sewer"] * 4,
        "latitude": [40.7] * 4,
        "longitude": [-73.9] * 4,
    })
    result = validate_complaints(frame)
    assert len(result) == 2
    assert result.created_date.nunique() == 1


def test_missing_identifiers_and_blank_categories():
    frame = pd.DataFrame({
        "created_date": ["2025-01-01"] * 5,
        "complaint_type": ["Sewer", "Sewer", "Sewer", "Sewer", " "],
        "latitude": [40.7] * 5,
        "longitude": [-73.9] * 5,
        "unique_key": [None, None, "1", "1", "2"],
    })
    assert len(validate_complaints(frame)) == 3
