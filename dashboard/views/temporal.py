"""Date-filtered recorded event history and period summaries."""
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

from dashboard.theme import PALETTE, chart, metrics


def render_temporal(session):
    left, right, third = st.columns(3)
    start = left.date_input("From", value=None, key=f"history_start_{session.dataset_id}")
    end = right.date_input("Through", value=None, key=f"history_end_{session.dataset_id}")
    interval = third.selectbox("Aggregation", ["Daily", "Weekly", "Monthly"])
    if start and end and start > end:
        st.warning("Start date must not follow end date.")
        return
    try:
        data = session.get("/api/analytics/trends",
                           start=start.isoformat() if start else None,
                           end=end.isoformat() if end else None)
    except requests.RequestException:
        st.info("Historical trends are unavailable.")
        return
    frame = pd.DataFrame(data["daily"])
    if frame.empty:
        st.info("No recorded history in this range.")
        return
    frame["date"] = pd.to_datetime(frame["created_date"])
    frame = frame.sort_values("date")
    metrics([("Recorded events", f"{frame.complaint_count.sum():,}"),
             ("Reported days", f"{len(frame):,}"),
             ("Peak daily count", f"{frame.complaint_count.max():,}")])
    period = {"Daily": "D", "Weekly": "W-SUN", "Monthly": "M"}[interval]
    grouped = frame.assign(period=frame.date.dt.to_period(period).astype(str)).groupby(
        "period", as_index=False).complaint_count.sum()
    with st.container(border=True):
        fig = px.bar(grouped, x="period", y="complaint_count", color_discrete_sequence=PALETTE,
                     labels={"period": interval, "complaint_count": "Recorded events"})
        chart(fig, "temporal_counts")
        st.caption(f"{data.get('data_scope', 'labelled')} panel. Periods may be partial; missing days are not imputed.")
    st.dataframe(grouped, hide_index=True, use_container_width=True)
    st.download_button("Download selected history", frame[["created_date", "complaint_count"]].to_csv(index=False),
                       file_name=f"{session.dataset_id}-history.csv", mime="text/csv")
