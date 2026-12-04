"""Coordinate validation and metre-based grid geometry."""
from math import isfinite

import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
from pyproj.exceptions import ProjError

DEFAULT_CRS = "EPSG:32618"


def coordinates(frame: pd.DataFrame, bounds=None) -> tuple[np.ndarray, np.ndarray]:
    if not {"latitude", "longitude"}.issubset(frame):
        raise ValueError("latitude and longitude are required")
    if frame.empty:
        raise ValueError("No coordinates supplied")
    lat = pd.to_numeric(frame["latitude"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    lon = pd.to_numeric(frame["longitude"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    valid = np.isfinite(lat) & np.isfinite(lon) & (abs(lat) <= 90) & (abs(lon) <= 180)
    if not valid.all():
        raise ValueError("Coordinates must be finite and within latitude/longitude ranges")
    if bounds is not None:
        if len(bounds) != 4 or not all(isfinite(v) for v in bounds):
            raise ValueError("Bounds must contain four finite values")
        west, south, east, north = bounds
        if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
            raise ValueError("Bounds must be ordered west, south, east, north")
        if not ((lon >= west) & (lon <= east) & (lat >= south) & (lat <= north)).all():
            raise ValueError("Coordinates fall outside the configured geographic bounds")
    return lat, lon


def metric_crs(value: str) -> CRS:
    try:
        crs = CRS.from_user_input(value)
    except ProjError as exc:
        raise ValueError(f"Invalid coordinate reference system: {value}") from exc
    if not crs.is_projected or len(crs.axis_info) < 2 or any(
        not np.isclose(axis.unit_conversion_factor, 1.0)
        for axis in crs.axis_info[:2]
    ):
        raise ValueError("Grid CRS must be projected with metre units")
    return crs


def project_points(frame: pd.DataFrame, crs: str = DEFAULT_CRS, bounds=None):
    lat, lon = coordinates(frame, bounds)
    projected = metric_crs(crs)
    area = projected.area_of_use
    if area is not None:
        west, south, east, north = area.bounds
        longitude_ok = ((lon >= west) & (lon <= east)) if west <= east else (
            (lon >= west) | (lon <= east)
        )
        if not (longitude_ok & (lat >= south) & (lat <= north)).all():
            raise ValueError("Coordinates fall outside the projected CRS area of use")
    transformer = Transformer.from_crs("EPSG:4326", projected, always_xy=True)
    x, y = transformer.transform(lon, lat)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Coordinate projection produced non-finite values")
    return x, y


def cell_centers(frame: pd.DataFrame, crs: str):
    transformer = Transformer.from_crs(metric_crs(crs), "EPSG:4326", always_xy=True)
    lon, lat = transformer.transform(frame.x_km.to_numpy() * 1000, frame.y_km.to_numpy() * 1000)
    if not (np.isfinite(lon).all() and np.isfinite(lat).all()):
        raise ValueError("Invalid projected cell centres")
    return lon, lat
