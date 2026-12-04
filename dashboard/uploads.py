"""Bounded local CSV/GeoJSON preview for point-clustering; no artifact uploads."""
import io
import json

import numpy as np
import pandas as pd

MAX_BYTES = 5 * 1024 * 1024
MAX_POINTS = 10000


def read_points(contents, filename):
    if len(contents) > MAX_BYTES:
        raise ValueError("File exceeds the 5 MiB upload limit.")
    if filename.lower().endswith(".csv"):
        frame = pd.read_csv(io.BytesIO(contents))
    elif filename.lower().endswith((".geojson", ".json")):
        document = json.loads(contents)
        if not isinstance(document, dict) or document.get("type") != "FeatureCollection" or "crs" in document:
            raise ValueError("Use a WGS84 GeoJSON FeatureCollection.")
        features = document.get("features")
        if not isinstance(features, list):
            raise ValueError("Invalid feature collection.")
        rows = []
        for feature in features:
            geometry = feature.get("geometry") if isinstance(feature, dict) else None
            if geometry is None:
                rows.append((None, None))
                continue
            if not isinstance(geometry, dict) or geometry.get("type") != "Point":
                raise ValueError("Only Point geometries are supported.")
            coords = geometry.get("coordinates")
            if not isinstance(coords, list) or len(coords) not in (2, 3):
                raise ValueError("Point coordinates must be longitude, latitude.")
            rows.append((coords[1], coords[0]))
        frame = pd.DataFrame(rows, columns=["latitude", "longitude"])
    else:
        raise ValueError("Use CSV or Point GeoJSON.")
    if not {"latitude", "longitude"}.issubset(frame):
        raise ValueError("CSV requires latitude and longitude columns.")
    total = len(frame)
    points = frame[["latitude", "longitude"]].apply(pd.to_numeric, errors="coerce")
    valid = np.isfinite(points).all(axis=1) & points.latitude.between(-90, 90) & points.longitude.between(-180, 180)
    points = points.loc[valid].reset_index(drop=True)
    return points.head(MAX_POINTS), {"input_rows": total, "invalid_rows": int((~valid).sum()),
                                     "omitted_rows": max(0, len(points) - MAX_POINTS)}
