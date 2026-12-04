"""Advanced ML charts using persisted holdout and explanation artifacts."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.theme import chart, PALETTE


def evaluation_charts(report):
    specs = [
        ("roc", "false_positive_rate", "true_positive_rate", "ROC curve"),
        ("precision_recall", "recall", "precision", "Precision-recall curve"),
        ("calibration", "mean_probability", "observed_rate", "Reliability diagram"),
    ]
    for key, x, y, title in specs:
        fig = go.Figure()
        for name, curves in report["curves"].items():
            points = curves[key]
            if points:
                fig.add_trace(go.Scatter(
                    x=[p[x] for p in points], y=[p[y] for p in points],
                    name=name, mode="lines+markers" if key == "calibration" else "lines",
                ))
        if key in {"roc", "calibration"}:
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                                     name="Reference", line={"dash": "dash"}))
        else:
            rate = report["positive_rate"]
            fig.add_trace(go.Scatter(x=[0, 1], y=[rate, rate], mode="lines",
                                     name="Positive prevalence", line={"dash": "dash"}))
        if not any(curves[key] for curves in report["curves"].values()):
            st.info(f"{title} unavailable for this holdout.")
            continue
        fig.update_layout(title=title, xaxis_title=x.replace("_", " "),
                          yaxis_title=y.replace("_", " "))
        fig.update_xaxes(range=[0, 1])
        fig.update_yaxes(range=[0, 1])
        chart(fig, f"diagnostic_{key}")

    fig = px.imshow(report["confusion_matrix"], text_auto=True,
                    x=["Predicted no", "Predicted yes"], y=["Actual no", "Actual yes"],
                    color_continuous_scale="Blues", title="Confusion matrix at operating threshold")
    chart(fig, "diagnostic_confusion", height=340)
    st.caption(report["curve_note"])


def shap_global_chart(report):
    frame = pd.DataFrame(report["features"]).sort_values("mean_abs_shap")
    chart(px.bar(frame, x="mean_abs_shap", y="feature", orientation="h",
                 color_discrete_sequence=PALETTE, title="Mean absolute SHAP contribution"), "global_shap")
    st.caption(f"Holdout sample: {report['sample_rows']} · reference: {report['reference_rows']} development rows.")
    st.caption(report["limitations"])


def shap_local_chart(report, *, key="local_shap"):
    frame = pd.DataFrame(report["contributions"]).sort_values("shap_value")
    frame["direction"] = frame.shap_value.apply(lambda value: "Increases" if value >= 0 else "Decreases")
    st.caption(
        f"Reference probability: {report['base_probability']:.1%} · "
        f"Explained probability: {report['predicted_probability']:.1%}"
    )
    fig = px.bar(frame, x="shap_value", y="feature", color="direction",
                 orientation="h", hover_data=["value"], color_discrete_map={"Increases": "#ff758c", "Decreases": "#55d8ed"},
                 title="Feature contributions to calibrated probability")
    chart(fig, key)
    st.caption(report["limitations"])
