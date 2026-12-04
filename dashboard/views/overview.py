"""Dataset overview and source-quality explorer."""
import json

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

from dashboard.theme import PALETTE, chart, format_score, metrics


def render_overview(session):
    try:
        summary = session.get("/api/analytics/summary")
        metrics([
            ("Recorded events", f"{summary.get('observed_events', summary['panel_events']):,}"),
            ("Known spatial cells", f"{summary['spatial_cells']:,}"),
            ("Labelled cell-days", f"{summary['panel_rows']:,}"),
            ("Observed through", summary.get("observed_through", summary["date_end"])),
        ])
    except requests.RequestException:
        st.info("Dataset history is unavailable. Train or import this dataset first.")
    left, right = st.columns([3, 2])
    with left:
        with st.container(border=True):
            st.subheader("Recorded activity")
            try:
                data = session.get("/api/analytics/trends")
                frame = pd.DataFrame(data["daily"])
                if frame.empty:
                    st.info("No daily activity in the available history.")
                else:
                    fig = px.area(frame, x="created_date", y="complaint_count",
                                  labels={"created_date": "Date", "complaint_count": "Recorded events"},
                                  color_discrete_sequence=PALETTE)
                    chart(fig, "overview_activity")
                    st.caption(f"Source: {data.get('data_scope', 'labelled')} panel.")
            except requests.RequestException:
                st.info("Daily activity is not available.")
    with right:
        with st.container(border=True):
            st.subheader("Selected model")
            try:
                report = session.get("/api/performance")
                best = report["best_model"]
                selected = report.get("selected_model_probability_metrics") or report["metrics"][best]
                st.metric("Model", best.replace("_", " ").title())
                st.metric("Holdout average precision", format_score(selected.get("pr_auc")))
                st.metric("Holdout ROC-AUC", format_score(selected.get("roc_auc")))
                st.caption(f"Chronological holdout: {report['temporal_cutoff']}. Selection uses development CV.")
            except requests.RequestException:
                st.info("Train a model to populate evaluation metrics.")
    st.caption("Historical recorded-event intelligence. Results are not live hazard or severity assessments.")


def render_dataset(session):
    try:
        result = session.get("/api/datasets/metadata")
    except requests.RequestException:
        st.info("Audited metadata is unavailable for this dataset. Run its training pipeline.")
        return
    metadata = result["spatial_metadata"]
    quality = result["source_quality"]
    metrics([(label, f"{quality[key]:,}" if key in quality and quality[key] is not None else "N/A")
             for label, key in [("Raw records", "raw_rows"), ("Valid records", "valid_rows"),
                                ("Cohort events", "cohort_rows"), ("Duplicates removed", "duplicate_rows_removed")]])
    with st.container(border=True):
        st.subheader("Dataset definition")
        rows = [("Dataset", result["dataset_id"]), ("Event", metadata.get("event_name")),
                ("Timezone", metadata.get("timezone")), ("Projection", metadata.get("crs")),
                ("Grid size (m)", metadata.get("cell_size_m")), ("Horizon (days)", metadata.get("horizon_days")),
                ("Observed through", metadata.get("observed_through")), ("Sampling", metadata.get("sampling_method"))]
        st.dataframe(pd.DataFrame(rows, columns=["Field", "Value"]).astype(str), hide_index=True,
                     use_container_width=True)
        categories = metadata.get("event_categories") or quality.get("cohort_categories") or []
        st.text("Cohort categories: " + (", ".join(map(str, categories)) if categories else "Not reported"))
    with st.expander("Source audit and reproducibility metadata"):
        st.json(result)
    st.download_button("Download dataset metadata", json.dumps(result, indent=2, ensure_ascii=False),
                       file_name=f"{session.dataset_id}-metadata.json", mime="application/json")
    st.caption("Training custom CSV/Point GeoJSON datasets remains a CLI operation. The dashboard explores existing audited artifacts.")
