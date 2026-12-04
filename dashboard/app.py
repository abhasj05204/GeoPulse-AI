"""GeoPulse dashboard shell; render only the active analytical workspace."""
import requests
import streamlit as st
from dotenv import load_dotenv

from dashboard.analyst_view import render_analyst
from dashboard.api_client import api_base_url, get_json
from dashboard.session import DashboardSession
from dashboard.theme import apply_theme, hero
from dashboard.views.hotspots import render_hotspots
from dashboard.views.model_lab import render_explainability, render_model_lab
from dashboard.views.overview import render_dataset, render_overview
from dashboard.views.prediction import render_prediction
from dashboard.views.spatial import render_anomalies, render_risk
from dashboard.views.temporal import render_temporal

PAGES = {
    "Overview": ("Geospatial intelligence", "Explore recorded events, spatial coverage and validated model performance."),
    "Dataset Explorer": ("Understand your data", "Inspect audited source quality, observation coverage and spatial configuration."),
    "Spatial Intelligence": ("Recurrence risk map", "Explore known grid cells, relative risk bands and historical probability density."),
    "Hotspot Detection": ("Discover spatial clusters", "Upload point data and explore density-based clustering with DBSCAN."),
    "Risk Prediction": ("Estimate recurrence", "Resolve an exact known geographic cell or examine a hypothetical feature scenario."),
    "Anomaly Detection": ("Investigate unusual activity", "Review statistical anomaly flags against the development reference."),
    "Temporal Analytics": ("Understand recorded activity", "Filter historical dates and compare recorded-event counts across periods."),
    "Model Lab": ("Evaluate the models", "Compare development CV, holdout metrics, calibration and operating diagnostics."),
    "Explainable AI": ("Understand model behavior", "Explore global SHAP attributions and holdout permutation importance."),
    "AI Analyst": ("Ask GeoPulse", "Select an analytical topic and inspect grounded answers with evidence references."),
}

load_dotenv()
st.set_page_config(page_title="GeoPulse AI", page_icon="🌐", layout="wide", initial_sidebar_state="expanded")
apply_theme()
base = api_base_url()
with st.sidebar:
    st.markdown('<div class="gp-brand">GeoPulse<span> AI</span></div>', unsafe_allow_html=True)
    st.caption("GEOSPATIAL INTELLIGENCE STUDIO")
    st.divider()
    try:
        catalog = get_json(base, "/api/datasets", 20)["datasets"]
    except requests.RequestException:
        st.error("Backend connection unavailable.")
        st.button("Retry connection")
        st.stop()
    if not catalog:
        st.info("No dataset profiles are available.")
        st.button("Refresh datasets")
        st.stop()
    choices = {item["dataset_id"]: item for item in catalog}
    dataset_id = st.selectbox("Dataset", list(choices),
                              format_func=lambda key: key.replace("_", " ").upper())
    selected = choices[dataset_id]
    session = DashboardSession(base, dataset_id)
    try:
        health = session.get("/api/health")
        st.caption("API connected" if health["status"] == "ok" else "API status unknown")
        st.caption("Trained model available" if health["model_available"] else "Model not trained")
    except requests.RequestException:
        st.warning("Dataset health unavailable.")
    st.divider()
    page = st.radio("Workspace", list(PAGES), label_visibility="collapsed", key="workspace")
    st.divider()
    st.button("Refresh data", help="Reload the selected workspace from the API.")
    st.caption("Research portfolio · Historical evidence")

title, description = PAGES[page]
hero(title, description, page)
st.text(f"{dataset_id} · {selected['event_name']} · {selected.get('crs') or 'CRS not reported'}")
if dataset_id == "usgs_socal":
    st.warning("Historical catalogue recurrence experiment only. Not an earthquake forecast, hazard map or safety alert.")

views = {
    "Overview": render_overview, "Dataset Explorer": render_dataset,
    "Spatial Intelligence": render_risk, "Anomaly Detection": render_anomalies,
    "Temporal Analytics": render_temporal, "Model Lab": render_model_lab,
    "Explainable AI": render_explainability,
}
if page == "Hotspot Detection":
    render_hotspots(session, selected)
elif page == "Risk Prediction":
    render_prediction(session)
elif page == "AI Analyst":
    render_analyst(dataset_id, session.get, session.post)
else:
    views[page](session)
