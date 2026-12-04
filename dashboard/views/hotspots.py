"""Interactive clustering of bounded, explicitly uploaded point coordinates."""
import hashlib

import pandas as pd
import requests
import streamlit as st

from dashboard.maps import point_map
from dashboard.theme import chart, metrics
from dashboard.uploads import read_points


def render_hotspots(session, selected):
    st.caption("Upload WGS84 points for exploratory DBSCAN clustering. This does not train or modify a model.")
    upload = st.file_uploader("Upload point data", type=["csv", "geojson", "json"],
                              key=f"hotspot_upload_{session.dataset_id}")
    if upload is None:
        st.info("Choose a CSV with latitude/longitude or a Point GeoJSON file.")
        return
    contents = upload.getvalue()
    try:
        points, audit = read_points(contents, upload.name)
    except (ValueError, UnicodeError, TypeError) as exc:
        st.error(f"Cannot read point data: {exc}")
        return
    metrics([("Input rows", f"{audit['input_rows']:,}"), ("Invalid rows", f"{audit['invalid_rows']:,}"),
             ("Valid points displayed", f"{len(points):,}")])
    if audit["omitted_rows"]:
        st.warning(f"Only the first 10,000 valid points are used; {audit['omitted_rows']:,} omitted.")
    st.dataframe(points.head(50), hide_index=True, use_container_width=True)
    if len(points) < 2:
        st.warning("At least two valid points are required.")
        return
    left, middle, right = st.columns(3)
    eps = left.number_input("Neighbourhood radius (m)", min_value=1, max_value=100000, value=500)
    minimum = middle.number_input("Minimum cluster points", min_value=2, max_value=10000, value=8)
    crs = right.text_input("Projected metre CRS", value=selected.get("crs") or "")
    scope = (hashlib.sha256(contents).hexdigest(), eps, minimum, crs)
    key = f"hotspot_result_{session.dataset_id}"
    if st.button("Run DBSCAN", type="primary"):
        st.session_state.pop(key, None)
        try:
            with st.spinner("Clustering uploaded coordinates..."):
                result = session.post("/api/hotspots", {"points": points.to_dict(orient="records"),
                                     "eps_m": eps, "min_samples": minimum, "crs": crs.strip() or None}, timeout=90)
            st.session_state[key] = (scope, result)
        except requests.RequestException as exc:
            st.error(f"Clustering failed: {exc}")
    saved = st.session_state.get(key)
    if saved is None or saved[0] != scope:
        return
    result = saved[1]
    metrics([("Clusters", result["cluster_count"]), ("Noise points", result["noise_count"])])
    frame = pd.DataFrame(result["points"])
    frame["cluster_label"] = frame.cluster.map(lambda value: "Noise" if value == -1 else f"Cluster {value}")
    chart(point_map(frame, color="cluster_label", color_map={"Noise": "#8292aa"}), "hotspot_map", height=550)
    st.download_button("Download clustered points", frame.to_csv(index=False),
                       file_name="clustered-points.csv", mime="text/csv")
    st.caption("Density clusters describe the uploaded points, not confirmed infrastructure incidents.")
