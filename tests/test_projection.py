import pandas as pd
import pytest

from geopulse.spatial.hotspots import detect_hotspots
from geopulse.spatial.projection import cell_centers, project_points


def test_projected_grid_round_trip():
    frame = pd.DataFrame({"latitude": [22.72], "longitude": [75.86]})
    x, y = project_points(frame, "EPSG:32643")
    centers = pd.DataFrame({"x_km": x / 1000, "y_km": y / 1000})
    lon, lat = cell_centers(centers, "EPSG:32643")
    assert lat[0] == pytest.approx(22.72)
    assert lon[0] == pytest.approx(75.86)


@pytest.mark.parametrize("crs", ["EPSG:4326", "EPSG:2263", "EPSG:32618"])
def test_unsuitable_grid_crs(crs):
    frame = pd.DataFrame({"latitude": [22.72], "longitude": [75.86]})
    with pytest.raises(ValueError):
        project_points(frame, crs)


def test_configured_bounds_reject_outside_points():
    frame = pd.DataFrame({"latitude": [22.72], "longitude": [75.86]})
    with pytest.raises(ValueError, match="bounds"):
        project_points(frame, "EPSG:32643", (75, 22, 75.5, 23))


def test_hotspots_outside_nyc_and_across_dateline():
    frame = pd.DataFrame({"latitude": [0.0, 0.0, 1.0],
                          "longitude": [179.9999, -179.9999, 179.0]})
    out = detect_hotspots(frame, eps_m=100, min_samples=2)
    assert out.cluster.tolist() == [0, 0, -1]


@pytest.mark.parametrize("latitude", [float("nan"), float("inf"), 91, "bad"])
def test_invalid_hotspot_coordinates(latitude):
    frame = pd.DataFrame({"latitude": [latitude], "longitude": [75.86]})
    with pytest.raises(ValueError):
        detect_hotspots(frame)
