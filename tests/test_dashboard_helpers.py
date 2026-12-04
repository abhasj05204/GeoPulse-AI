"""Dashboard helpers retain scope, map semantics and upload privacy."""
import json

import pandas as pd
import pytest

from dashboard.maps import map_zoom, risk_map
from dashboard.session import DashboardSession, dataset_url
from dashboard.uploads import read_points


def test_dataset_url_merges_existing_filters_and_replaces_dataset():
    assert dataset_url("/api/risks?limit=100&dataset=nyc311", "chicago311", risk_level="High") == (
        "/api/risks?limit=100&risk_level=High&dataset=chicago311"
    )
    assert dataset_url("/api/risks?dataset=chicago311", "nyc311") == "/api/risks"
    with pytest.raises(ValueError):
        dataset_url("https://external.example/api/risks", "nyc311")


def test_dashboard_request_cache_lasts_only_one_session(monkeypatch):
    calls = []

    def get(base, path, timeout):
        calls.append(path)
        return {"path": path}

    monkeypatch.setattr("dashboard.session.get_json", get)
    a = DashboardSession("http://api", "nyc311")
    b = DashboardSession("http://api", "chicago311")
    assert a.get("/api/risks") == a.get("/api/risks")
    b.get("/api/risks")
    DashboardSession("http://api", "nyc311").get("/api/risks")
    assert calls == ["/api/risks", "/api/risks?dataset=chicago311", "/api/risks"]


def test_csv_upload_keeps_only_valid_coordinates():
    points, audit = read_points(
        b"latitude,longitude,private\n40.7,-73.9,secret\n91,0,bad\nNaN,2,bad\n0,0,ok\n",
        "sample.csv",
    )
    assert list(points.columns) == ["latitude", "longitude"]
    assert points.to_dict(orient="records") == [
        {"latitude": 40.7, "longitude": -73.9}, {"latitude": 0.0, "longitude": 0.0}
    ]
    assert audit == {"input_rows": 4, "invalid_rows": 2, "omitted_rows": 0}


def test_geojson_upload_coordinate_order_and_invalid_geometries():
    doc = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"private": "secret"},
         "geometry": {"type": "Point", "coordinates": [75.8, 22.7]}},
        {"type": "Feature", "geometry": None},
    ]}
    points, audit = read_points(json.dumps(doc).encode(), "points.geojson")
    assert points.iloc[0].to_dict() == {"latitude": 22.7, "longitude": 75.8}
    assert audit["invalid_rows"] == 1
    doc["features"][0]["geometry"]["type"] = "Polygon"
    with pytest.raises(ValueError, match="Point"):
        read_points(json.dumps(doc).encode(), "points.geojson")


def test_upload_limits_and_required_fields():
    with pytest.raises(ValueError, match="5 MiB"):
        read_points(b"x" * (5 * 1024 * 1024 + 1), "data.csv")
    with pytest.raises(ValueError, match="latitude"):
        read_points(b"x,y\n1,2\n", "data.csv")
    points, audit = read_points(b"latitude,longitude\n" + b"1,2\n" * 10001, "data.csv")
    assert len(points) == 10000 and audit["omitted_rows"] == 1


def test_risk_maps_use_maplibre_and_keep_probability_weights():
    frame = pd.DataFrame({"latitude": [40.7, 40.8], "longitude": [-73.9, -73.8],
                          "cx": [1, 2], "cy": [3, 4], "risk_level": ["High", "Low"],
                          "recurrence_probability": [0.8, 0.1]})
    assert 1 <= map_zoom(frame) <= 12
    scatter = risk_map(frame)
    assert all(trace.type == "scattermap" for trace in scatter.data)
    density = risk_map(frame, mode="Probability-weighted density")
    assert density.data[0].type == "densitymap"
    assert list(density.data[0].z) == [0.8, 0.1]
