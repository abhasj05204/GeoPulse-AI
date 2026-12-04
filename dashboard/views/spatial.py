"""Risk and anomaly intelligence with explicit historical scope."""
import pandas as pd
import requests
import streamlit as st

from dashboard.maps import point_map, risk_map
from dashboard.theme import chart, metrics

def open_prediction(dataset_id, latitude, longitude):
    st.session_state["workspace"] = "Risk Prediction"
    st.session_state[f"prediction_mode_{dataset_id}"] = "Geographic location"
    st.session_state[f"prediction_lat_{dataset_id}"] = float(latitude)
    st.session_state[f"prediction_lon_{dataset_id}"] = float(longitude)


MAP_STYLES = {"Dark": "carto-darkmatter", "Light": "carto-positron", "Street": "open-street-map"}


def render_risk(session):
    left, middle, right = st.columns(3)
    band = left.selectbox("Risk band", ["All", "High", "Medium", "Low"])
    mode = middle.selectbox("Map layer", ["Risk bands", "Probability-weighted density"])
    style = MAP_STYLES[right.selectbox("Basemap", list(MAP_STYLES))]
    limit = st.select_slider("Maximum displayed cells", [100, 500, 1000, 3000, 10000], value=3000)
    try:
        data = session.get("/api/risks", risk_level=None if band == "All" else band, limit=limit)
    except requests.RequestException:
        st.info("Risk predictions are unavailable. Train the selected dataset.")
        return
    frame = pd.DataFrame(data["cells"])
    metrics([("Known cells", f"{data.get('total_cells', len(frame)):,}"),
             ("Matching cells", f"{data.get('matched_cells', len(frame)):,}"),
             ("Displayed cells", f"{len(frame):,}")])
    st.caption(f"Snapshot: {data['as_of']} · observed through {data.get('observed_through', 'unknown')}.")
    if data.get("forecast_start"):
        st.caption(f"Historical target window: {data['forecast_start']} to {data['forecast_end']}.")
    st.info("Risk bands are relative recurrence estimates, not severity. Density aggregates displayed probabilities spatially; it is not a calibrated probability surface.")
    if frame.empty:
        st.info("No cells match these filters.")
        return
    with st.container(border=True):
        chart(risk_map(frame, mode=mode, style=style), "risk_map", height=560)
    with st.container(border=True):
        st.subheader("Inspect a known cell")
        rows = frame.reset_index(drop=True)
        index = st.selectbox("Grid cell", list(range(len(rows))),
                             format_func=lambda i: f"({rows.iloc[i].cx}, {rows.iloc[i].cy}) · {rows.iloc[i].recurrence_probability:.1%}",
                             key=f"risk_cell_{session.dataset_id}")
        cell = rows.iloc[index]
        st.button("Open cell prediction", type="primary", on_click=open_prediction,
                  args=(session.dataset_id, cell.latitude, cell.longitude))
    st.dataframe(frame, hide_index=True, use_container_width=True)
    st.download_button("Download displayed risk cells", frame.to_csv(index=False),
                       file_name=f"{session.dataset_id}-risk-cells.csv", mime="text/csv")
    st.caption("When capped, the API returns highest-probability cells first; this is not a representative sample.")


def render_anomalies(session):
    try:
        data = session.get("/api/anomalies")
    except requests.RequestException:
        st.info("Anomaly model unavailable for this dataset.")
        return
    metrics([("Flagged cells", f"{data['flagged_cells']:,}"),
             ("Known cells", f"{data['cell_count']:,}"),
             ("Snapshot", data["as_of"])])
    st.caption(data["interpretation"])
    st.caption(f"Observed through {data.get('observed_through', 'unknown')}.")
    frame = pd.DataFrame(data["cells"])
    if frame.empty:
        st.info("No anomaly scores are available.")
        return
    frame["status"] = frame.is_anomaly.map({True: "Flagged", False: "Typical"})
    flagged = st.checkbox("Show flagged cells only")
    shown = frame[frame.is_anomaly] if flagged else frame
    if shown.empty:
        st.info("No cells exceed the reference threshold.")
        return
    with st.container(border=True):
        chart(point_map(shown, color="status", color_map={"Flagged": "#ff758c", "Typical": "#55d8ed"},
                        hover_data=["cx", "cy", "anomaly_score"]), "anomaly_map", height=550)
    st.dataframe(shown, hide_index=True, use_container_width=True)
    scope = "flagged" if flagged else "all"
    st.caption(f"Showing {len(shown):,} {scope} cells. The export contains exactly these rows.")
    st.download_button(f"Download {scope} anomalies ({len(shown):,} rows)", shown.to_csv(index=False),
                       file_name=f"{session.dataset_id}-{scope}-anomalies.csv", mime="text/csv",
                       key=f"anomaly_export_{session.dataset_id}_{scope}")
