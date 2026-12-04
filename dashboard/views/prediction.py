"""Coordinate and manual predictions backed by the selected trained model."""
import math

import requests
import streamlit as st

from dashboard.ml_charts import shap_local_chart
from dashboard.theme import metrics


def render_prediction(session):
    dataset_id = session.dataset_id
    try:
        sample = session.get("/api/features/sample")
    except requests.RequestException:
        st.info("Train this dataset before generating predictions.")
        return
    st.caption(f"Feature snapshot: {sample['as_of']}. These are historical estimates, not live forecasts.")
    mode = st.radio("Prediction mode", ["Geographic location", "Engineered features"], horizontal=True,
                    key=f"prediction_mode_{dataset_id}")
    if mode == "Geographic location":
        lat_key, lon_key = f"prediction_lat_{dataset_id}", f"prediction_lon_{dataset_id}"
        st.session_state.setdefault(lat_key, float(sample["latitude"]))
        st.session_state.setdefault(lon_key, float(sample["longitude"]))
        with st.form(f"location_prediction_{dataset_id}"):
            left, right = st.columns(2)
            latitude = left.number_input("Latitude", min_value=-90.0, max_value=90.0,
                                         format="%.6f", key=lat_key)
            longitude = right.number_input("Longitude", min_value=-180.0, max_value=180.0,
                                           format="%.6f", key=lon_key)
            include = st.checkbox("Include SHAP explanation", value=True)
            submitted = st.form_submit_button("Estimate risk at coordinates", type="primary")
        if submitted:
            try:
                with st.spinner("Resolving the trained grid cell..."):
                    result = session.post("/api/predict/location", {
                        "latitude": latitude, "longitude": longitude, "include_explanation": include,
                    }, timeout=120)
                show_prediction(result["prediction"], result["horizon_days"])
                st.caption(f"Cell: {result['cell']['cx']}, {result['cell']['cy']} · "
                           f"Target window: {result['forecast_start']} to {result['forecast_end']}")
                with st.expander("Verified cell and feature values"):
                    st.json({"cell": result["cell"], "features": result["features"]})
                if result["explanation"]:
                    shap_local_chart(result["explanation"], key="location_shap")
            except requests.RequestException as exc:
                st.error(f"Location prediction unavailable: {exc}")
        st.caption("Only known cells can be predicted; the model never substitutes a nearby unknown cell.")
    else:
        defaults = sample["features"]
        st.caption("Editing these engineered values creates a hypothetical scenario, not an observed location.")
        with st.form(f"prediction_{dataset_id}"):
            cols = st.columns(3)
            features = {name: cols[i % 3].number_input(name, value=float(value),
                        key=f"{dataset_id}_{name}") for i, (name, value) in enumerate(defaults.items())}
            include = st.checkbox("Include local SHAP explanation", value=True)
            submitted = st.form_submit_button("Estimate recurrence risk", type="primary")
        if submitted:
            if not all(math.isfinite(value) for value in features.values()):
                st.warning("All feature values must be finite.")
                return
            try:
                with st.spinner("Computing recurrence probability..."):
                    result = session.post("/api/predict", {"features": features})
                show_prediction(result, result.get("horizon_days"))
                with st.expander("Prediction response"):
                    st.json(result)
                if include:
                    try:
                        explanation = session.post("/api/explain/prediction", {"features": features}, timeout=120)
                        shap_local_chart(explanation, key="manual_shap")
                    except requests.RequestException as exc:
                        st.info(f"Local explanation unavailable: {exc}")
            except requests.RequestException as exc:
                st.error(f"Prediction unavailable: {exc}")


def show_prediction(result, horizon):
    with st.container(border=True):
        metrics([(f"{horizon}-day recurrence" if horizon else "Recurrence probability",
                  f"{result['recurrence_probability']:.1%}"),
                 ("Relative risk band", result["risk_level"]),
                 ("Model", result["model_name"].replace("_", " ").title())])
        st.progress(float(result["recurrence_probability"]))
        st.caption("A probability of another recorded event, not engineering severity.")
