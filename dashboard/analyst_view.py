"""Interactive grounded analyst; keep results isolated by dataset."""
import requests
import streamlit as st

TOPICS = {
    "auto": "Automatic", "risk": "Risk zones", "trends": "Historical trends",
    "model": "Model performance", "importance": "Feature importance",
    "anomalies": "Unusual activity", "location": "Explain a location",
}
PROMPTS = {
    "auto": "Summarize the available evidence.",
    "risk": "Which known cells have the highest recurrence probability?",
    "trends": "What do the recorded event trends show?",
    "model": "How did the selected model perform on the holdout?",
    "importance": "Which features have the highest importance?",
    "anomalies": "Which known cells have unusual recorded activity?",
    "location": "Explain this cell's recurrence estimate.",
}


def render_analyst(dataset_id, get, post):
    st.subheader("Evidence-grounded analyst")
    st.caption("Historical evidence only. Gemini selects relevant facts; the server renders them with source references.")
    try:
        status = get("/api/ai/status")
        if not status["configured"]:
            st.info("Gemini is not configured. Local evidence remains available.")
    except requests.RequestException:
        st.info("Provider configuration status is unavailable.")

    topic = st.selectbox("Analysis topic", list(TOPICS), format_func=TOPICS.get,
                         key=f"analyst_topic_{dataset_id}")
    question = st.text_area("Ask a question", value=PROMPTS[topic], max_chars=1000,
                            key=f"analyst_question_{dataset_id}_{topic}")
    payload = {"question": question, "topic": topic}
    if topic == "trends":
        left, right = st.columns(2)
        start = left.date_input("From (optional)", value=None, key=f"analyst_start_{dataset_id}")
        end = right.date_input("Through (optional)", value=None, key=f"analyst_end_{dataset_id}")
        if start:
            payload["start"] = start.isoformat()
        if end:
            payload["end"] = end.isoformat()
    if topic == "location":
        left, right = st.columns(2)
        latitude = left.text_input("Cell latitude", key=f"analyst_lat_{dataset_id}")
        longitude = right.text_input("Cell longitude", key=f"analyst_lon_{dataset_id}")

    scope = (topic, question, payload.get("start"), payload.get("end"),
             latitude if topic == "location" else None, longitude if topic == "location" else None)
    result_key = f"analyst_result_{dataset_id}"
    if st.button("Ask GeoPulse", key=f"analyst_submit_{dataset_id}"):
        st.session_state.pop(result_key, None)
        if not question.strip():
            st.warning("Enter a question first.")
        else:
            try:
                if topic == "location":
                    payload["location"] = {"latitude": float(latitude), "longitude": float(longitude)}
                with st.spinner("Retrieving evidence and selecting relevant facts..."):
                    result = post("/api/ai/ask", payload, timeout=120)
                st.session_state[result_key] = (scope, result)
            except ValueError:
                st.error("Enter valid numeric coordinates.")
            except requests.RequestException as exc:
                st.error(f"Analyst request failed: {exc}")

    saved = st.session_state.get(result_key)
    if saved is None or saved[0] != scope:
        return
    answer = saved[1]
    if answer["status"] == "fallback":
        st.warning("Local evidence fallback, not a Gemini-generated answer. Provider: "
                   + str(answer.get("provider_error") or "unavailable"))
    elif answer["status"] == "insufficient":
        st.info("The available evidence cannot answer this question.")
    else:
        st.caption("Gemini evidence selection · " + str(answer.get("provider_model")))
    # Plain text: do not interpret evidence values as Markdown, links or HTML.
    with st.container(border=True):
        st.caption("Grounded response")
        st.text(answer["summary"])
    with st.expander("Source references and evidence"):
        for citation in answer["citations"]:
            st.text(f"[{citation['id']}] {citation['source']} — {citation['text']}")
        st.json(answer["evidence_used"])
