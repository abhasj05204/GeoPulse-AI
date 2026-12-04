"""DBSCAN hotspots using geographic or explicitly projected distances."""
from math import isfinite

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

from geopulse.spatial.projection import coordinates, project_points

EARTH_RADIUS_M = 6371008.8


def detect_hotspots(
    frame: pd.DataFrame, eps_m: float = 500, min_samples: int = 10,
    *, crs: str | None = None,
) -> pd.DataFrame:
    if not isfinite(eps_m) or eps_m <= 0 or min_samples < 2:
        raise ValueError("eps_m must be positive and min_samples >= 2")
    lat, lon = coordinates(frame)
    if crs is None:
        points = np.radians(np.column_stack([lat, lon]))
        model = DBSCAN(eps=eps_m / EARTH_RADIUS_M, min_samples=min_samples,
                       metric="haversine", algorithm="ball_tree")
    else:
        x, y = project_points(frame, crs)
        points = np.column_stack([x, y])
        model = DBSCAN(eps=eps_m, min_samples=min_samples)

    result = frame.copy()
    result["latitude"] = lat
    result["longitude"] = lon
    result["cluster"] = model.fit_predict(points)
    return result
