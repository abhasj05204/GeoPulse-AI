"""Streamlit analytical dashboard consuming GeoPulse API results."""
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from dotenv import load_dotenv
from urllib.parse import urlencode

from dashboard.api_client import api_base_url, get_json, post_json
from dashboard.ml_charts import evaluation_charts, shap_global_chart, shap_local_chart

load_dotenv()
st.set_page_config(page_title="GeoPulse AI", page_icon="🗺️", layout="wide")
st.title("GeoPulse AI")
st.caption("Predict. Prioritize. Prevent. · Geospatial recorded-event recurrence intelligence")
api = api_base_url()


def dataset_url(path):
    return path if dataset_id == "nyc311" else f"{path}?{urlencode({'dataset': dataset_id})}"


def get(path, timeout=20):
    return get_json(api, dataset_url(path), timeout)


def post(path, payload, timeout=30):
    return post_json(api, dataset_url(path), payload, timeout)


try:
    catalog = get_json(api, "/api/datasets", 20)["datasets"]
    choices = {item["dataset_id"]: item for item in catalog}
    dataset_id = st.sidebar.selectbox("Dataset", list(choices), format_func=lambda key: key)
    selected = choices[dataset_id]
    st.caption(f"Dataset: {dataset_id} · {selected['event_name']} · {selected.get('crs') or 'Unspecified CRS'}")
    if dataset_id == "usgs_socal":
        st.warning("Historical catalogue recurrence experiment only. Not an earthquake forecast, hazard map or safety alert.")
    health = get("/api/health")
    a, b = st.columns(2)
    a.metric("API", health["status"])
    b.metric("Trained model", "Available" if health["model_available"] else "Not trained")
except requests.RequestException:
    st.error("FastAPI is unavailable. Start the backend to load live analytics.")
    st.stop()

tabs = st.tabs(["Overview & model", "Risk map", "Hotspot explorer", "Prediction", "AI analyst", "Model diagnostics", "Anomalies"])

with tabs[0]:
    try:
        summary = get("/api/analytics/summary")
        cards = st.columns(4)
        cards[0].metric("Panel rows", f"{summary['panel_rows']:,}")
        cards[1].metric("Spatial cells", f"{summary['spatial_cells']:,}")
        cards[2].metric("Observed events", f"{summary.get('observed_events', summary['panel_events']):,}")
        cards[3].metric("Observed through", summary.get("observed_through", summary["date_end"]))
        report = get("/api/performance")
        model = get("/api/model")
        st.subheader("Model selection and holdout evaluation")
        st.caption(
            f"Selected by temporal-CV PR-AUC: {report['best_model']} · "
            f"holdout starts {report['temporal_cutoff']}"
        )
        st.dataframe(pd.DataFrame(report["metrics"]).T, use_container_width=True)
        base, threshold, holdout = st.columns(3)
        baseline_ap = report["baseline"]["pr_auc"]
        base.metric("Prior baseline PR-AUC", f"{baseline_ap:.3f}" if baseline_ap is not None else "N/A")
        threshold.metric("Chosen operating threshold", f"{model['decision_threshold']:.3f}")
        selected_metrics = report.get("selected_model_probability_metrics", report["metrics"][report["best_model"]])
        selected_ap = selected_metrics["pr_auc"]
        holdout.metric("Selected model holdout PR-AUC", f"{selected_ap:.3f}" if selected_ap is not None else "N/A")
        calibration = report.get("calibration")
        if calibration:
            st.caption(
                f"Holdout Brier score: raw {calibration['raw_holdout_brier']:.3f} · "
                f"calibrated {calibration['calibrated_holdout_brier']:.3f}"
            )
        st.caption("Low/Medium/High are relative bands from temporal out-of-fold probabilities, not absolute severity levels.")
        trends = get("/api/analytics/trends")
        trend = pd.DataFrame(trends["daily"])
        st.subheader("Daily recorded event activity")
        st.caption(f"Data scope: {trends.get('data_scope', 'labelled')} panel")
        st.plotly_chart(
            px.line(trend, x="created_date", y="complaint_count",
                    labels={"created_date": "Date", "complaint_count": "Event count"}),
            use_container_width=True,
        )
        importance = get("/api/explain")
        imp = pd.DataFrame(importance["features"])
        st.subheader("Permutation feature importance")
        st.plotly_chart(
            px.bar(imp.sort_values("importance_mean"), x="importance_mean",
                   y="feature", orientation="h", error_x="importance_std"),
            use_container_width=True,
        )
    except requests.RequestException as exc:
        st.info(f"Run the data and model pipeline to populate this view. ({exc})")

with tabs[1]:
    st.subheader("Latest cell-level recurrence risk")
    try:
        risks = get("/api/risks")
        risk = pd.DataFrame(risks["cells"])
        st.caption(
            f"Feature date: {risks['as_of']} · Observed through: {risks.get('observed_through', risks['as_of'])} · "
            "Risk bands are cohort-relative; recurrence probability is not defect severity."
        )
        if risks.get("forecast_start"):
            st.caption(f"Forecast: {risks['forecast_start']} to {risks['forecast_end']} · {risks['horizon_days']} days")
        if risks.get("sampling_method", "unknown") != "full_geocoded":
            st.info("Estimates describe recorded events within the selected source coverage, not a complete inventory of real-world events.")
        if not risk.empty:
            fig = px.scatter_mapbox(
                risk, lat="latitude", lon="longitude", color="risk_level", size="risk_score",
                hover_data=["recurrence_probability", "risk_score", "cx", "cy"],
                color_discrete_map={"High": "#d62728", "Medium": "#ff7f0e", "Low": "#2ca02c"},
                zoom=10, mapbox_style="open-street-map", height=650,
            )
            st.plotly_chart(fig, use_container_width=True)
    except requests.RequestException as exc:
        st.info(f"Risk map unavailable until data and model artifacts are generated. ({exc})")

with tabs[2]:
    st.subheader("Explore event locations with DBSCAN")
    upload = st.file_uploader("Upload CSV with latitude and longitude", type=["csv"], key="geo")
    if upload:
        data = pd.read_csv(upload)
        if not {"latitude", "longitude"}.issubset(data):
            st.error("CSV must contain latitude and longitude columns.")
        else:
            points = data.dropna(subset=["latitude", "longitude"]).head(3000).to_dict(orient="records")
            try:
                result = post("/api/hotspots", {"points": points, "eps_m": 500, "min_samples": 8}, timeout=60)
                spatial = pd.DataFrame(result["points"])
                st.write(f"Clusters: {result['cluster_count']} · Noise points: {result['noise_count']}")
                fig = px.scatter_mapbox(
                    spatial, lat="latitude", lon="longitude", color=spatial["cluster"].astype(str),
                    zoom=10, mapbox_style="open-street-map", height=600,
                )
                st.plotly_chart(fig, use_container_width=True)
            except requests.RequestException as exc:
                st.error(f"Hotspot analysis failed: {exc}")

with tabs[3]:
    st.subheader("Cell-level recurrence estimate")
    st.caption("Sample values are illustrative inputs; use features from the training pipeline.")
    defaults = {
        "count_7d": 2.0, "count_30d": 8.0, "count_90d": 18.0,
        "mean_daily_30d": 0.267, "days_since_last": 4.0, "neighbor_count_30d": 12.0,
        "day_of_week": 1.0, "month": 6.0, "x_km": 580.0, "y_km": 4500.0,
    }
    if dataset_id != "nyc311":
        try:
            sample = get("/api/features/sample")
            defaults = sample["features"]
            st.caption(f"Feature defaults from {dataset_id} snapshot on {sample['as_of']}.")
        except requests.RequestException:
            defaults = {}
            st.info("Train this dataset before generating predictions.")
    with st.form(f"prediction_{dataset_id}"):

        cols = st.columns(3)
        features = {}
        for i, (name, value) in enumerate(defaults.items()):
            features[name] = cols[i % 3].number_input(name, value=float(value), key=f"{dataset_id}_{name}")
        submitted = st.form_submit_button("Estimate recurrence risk", disabled=not defaults)
    if submitted:
        try:
            out = post("/api/predict", {"features": features})
            horizon = out.get("horizon_days")
            label = f"{horizon}-day recurrence probability" if horizon else "Recurrence probability"
            st.metric(label, f"{out['recurrence_probability']:.1%}")
            st.metric("Risk band", out["risk_level"])
            st.json(out)
            try:
                explanation = post("/api/explain/prediction", {"features": features}, timeout=90)
                shap_local_chart(explanation)
            except requests.RequestException as exc:
                st.info(f"Local explanation unavailable: {exc}")
        except requests.RequestException as exc:
            st.error(str(exc))

    st.subheader("Predict using a geographic location")
    st.caption("Use coordinates inside a known grid cell of the selected dataset. Results use its saved historical snapshot.")
    with st.form(f"location_prediction_{dataset_id}"):
        left, right = st.columns(2)
        latitude = left.text_input("Latitude", placeholder="Decimal degrees")
        longitude = right.text_input("Longitude", placeholder="Decimal degrees")
        include = st.checkbox("Include SHAP explanation", key=f"location_shap_{dataset_id}")
        locate = st.form_submit_button("Estimate risk at coordinates")
    if locate:
        try:
            result = post("/api/predict/location", {
                "latitude": float(latitude), "longitude": float(longitude),
                "include_explanation": include,
            }, timeout=90)
            prediction = result["prediction"]
            st.metric(f"{result['horizon_days']}-day recurrence probability",
                      f"{prediction['recurrence_probability']:.1%}")
            st.caption(f"Cell: {result['cell']['cx']}, {result['cell']['cy']} · "
                       f"Forecast window: {result['forecast_start']} to {result['forecast_end']}")
            st.json(result["cell"])
            if result["explanation"]:
                shap_local_chart(result["explanation"], key="location_shap_chart")
        except ValueError:
            st.error("Enter valid numeric latitude and longitude.")
        except requests.RequestException as exc:
            st.error(f"Location prediction unavailable: {exc}")

with tabs[4]:
    st.subheader("GeoPulse AI analyst")
    question = st.text_input("Ask about current risk zones, trends, or model performance")
    if st.button("Ask GeoPulse"):
        if not question.strip():
            st.warning("Enter a question first.")
        else:
            try:
                answer = post("/api/ai/ask", {"question": question}, timeout=60)
                st.write(answer["summary"])
                with st.expander("View evidence supplied to the model"):
                    st.json(answer["evidence_used"])
            except requests.RequestException as exc:
                st.error(f"AI analyst unavailable: {exc}")


with tabs[5]:
    st.subheader("Holdout model diagnostics")
    try:
        evaluation_charts(get("/api/evaluation/curves"))
    except requests.RequestException as exc:
        st.info(f"Train the advanced model to generate diagnostics. ({exc})")
    st.subheader("Global SHAP explanations")
    try:
        shap_global_chart(get("/api/explain/shap"))
    except requests.RequestException as exc:
        st.info(f"SHAP report unavailable: {exc}")

with tabs[6]:
    st.subheader("Unusual cell activity")
    try:
        result = get("/api/anomalies")
        st.metric("Flagged cells", f"{result['flagged_cells']} / {result['cell_count']}")
        st.caption(f"Feature date: {result['as_of']} · observed through {result['observed_through']}")
        st.caption(result["interpretation"])
        frame = pd.DataFrame(result["cells"])
        if not frame.empty:
            frame["status"] = frame.is_anomaly.map({True: "Flagged", False: "Typical"})
            flagged_only = st.checkbox("Show flagged cells only")
            shown = frame[frame.is_anomaly] if flagged_only else frame
            if shown.empty:
                st.info("No cells exceed the reference threshold.")
            else:
                st.plotly_chart(px.scatter_mapbox(
                    shown, lat="latitude", lon="longitude", color="status",
                    size="anomaly_score", hover_data=["cx", "cy", "anomaly_score"],
                    zoom=10, mapbox_style="open-street-map", height=550,
                ), use_container_width=True, key="anomaly_map")
                st.dataframe(shown[["cx", "cy", "anomaly_score", "status"]], use_container_width=True)
    except requests.RequestException as exc:
        st.info(f"Anomaly report unavailable: {exc}")
