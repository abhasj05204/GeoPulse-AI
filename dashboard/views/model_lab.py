"""Model comparison, diagnostics and explainable AI views."""
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

from dashboard.ml_charts import evaluation_charts, shap_global_chart
from dashboard.theme import PALETTE, chart, format_score, metrics


def render_model_lab(session):
    try:
        report = session.get("/api/performance")
        model = session.get("/api/model")
        name = report["best_model"]
        selected = report.get("selected_model_probability_metrics") or report["metrics"][name]
        metrics([("Selected model", name.replace("_", " ").title()),
                 ("Holdout AP", format_score(selected.get("pr_auc"))),
                 ("Prior baseline AP", format_score(report["baseline"].get("pr_auc"))),
                 ("Decision threshold", format_score(model["decision_threshold"]))])
        st.caption(f"Holdout starts {report['temporal_cutoff']}. Selection uses purged development CV, not holdout scores.")
        frame = pd.DataFrame(report["metrics"]).T.rename_axis("Model").reset_index()
        scores = [column for column in ("cv_pr_auc_mean", "pr_auc", "roc_auc") if column in frame]
        if scores:
            fig = px.bar(frame, x="Model", y=scores, barmode="group",
                         color_discrete_sequence=PALETTE, labels={"value": "Score", "variable": "Metric"})
            chart(fig, "model_comparison")
        st.dataframe(frame, hide_index=True, use_container_width=True)
        st.download_button("Download model evaluation", frame.to_csv(index=False),
                           file_name=f"{session.dataset_id}-model-evaluation.csv", mime="text/csv")
        if report.get("calibration"):
            calibration = report["calibration"]
            st.caption(f"Raw holdout Brier: {format_score(calibration.get('raw_holdout_brier'))} · "
                       f"Calibrated: {format_score(calibration.get('calibrated_holdout_brier'))}. Lower is better.")
        with st.expander("Full evaluation and validation report"):
            st.json(report)
    except requests.RequestException:
        st.info("Model evaluation is unavailable.")
    st.subheader("Holdout diagnostics")
    try:
        evaluation_charts(session.get("/api/evaluation/curves"))
    except requests.RequestException:
        st.info("Train the advanced pipeline to generate diagnostic curves.")


def render_explainability(session):
    with st.container(border=True):
        st.subheader("Global SHAP attribution")
        try:
            shap_global_chart(session.get("/api/explain/shap"))
        except requests.RequestException:
            st.info("Global SHAP report is unavailable.")
    with st.container(border=True):
        st.subheader("Permutation importance")
        try:
            frame = pd.DataFrame(session.get("/api/explain")["features"])
            if frame.empty:
                st.info("No feature importance values available.")
            else:
                fig = px.bar(frame.sort_values("importance_mean"), x="importance_mean", y="feature",
                             orientation="h", error_x="importance_std", color_discrete_sequence=PALETTE)
                chart(fig, "permutation_importance")
                st.dataframe(frame, hide_index=True, use_container_width=True)
        except requests.RequestException:
            st.info("Permutation importance report is unavailable.")
    st.caption("Feature importance and SHAP describe the fitted model, not causal relationships. For local SHAP, use Risk Prediction.")
