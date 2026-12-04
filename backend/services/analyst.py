"""Retrieve dataset-scoped evidence from existing deterministic analytical services."""
import re

from fastapi import HTTPException

from backend.core import _dataset, _paths
from backend.routes.models import performance, explain, shap_importance
from backend.routes.spatial import latest_risks, latest_anomalies
from backend.schemas import AnalystQuestionRequest
from backend.services.analytics import daily_trends
from backend.services.artifacts import read_json
from backend.services.location import predict_location
from geopulse.genai.facts import (
    anomaly_facts, importance_facts, location_facts, model_facts, risk_facts, trend_facts,
)
from geopulse.genai.grounding import Evidence, Fact

TOPICS = ("risk", "trends", "model", "importance", "anomalies")
LIMITATIONS = (
    "Historical recorded-event recurrence, not a live forecast or an assessment of severity.",
    "Sampled or incomplete source coverage may omit real events.",
    "Risk bands are relative; anomaly scores are not verified incidents; SHAP is not causal evidence.",
)


def topics_for(payload):
    if payload.location is not None:
        return ("location",)
    if payload.start or payload.end:
        return ("trends",)
    if payload.topic != "auto":
        return (payload.topic,)
    question = payload.question.casefold()
    keywords = {
        "risk": r"risk|highest|zone|cell|recurrence|probability",
        "trends": r"trend|daily|weekly|monthly|increase|decrease|count|events",
        "model": r"model|accuracy|precision|recall|auc|baseline|calibrat|performance",
        "importance": r"shap|feature|importance|factor|explain",
        "anomalies": r"anomal|unusual|outlier",
    }
    selected = tuple(topic for topic in TOPICS if re.search(keywords[topic], question))
    return selected or TOPICS


def collect_evidence(payload: AnalystQuestionRequest):
    dataset = _dataset.get()
    topics = topics_for(payload)
    facts = []
    unavailable = []
    limits = list(LIMITATIONS)
    if dataset == "usgs_socal":
        limits.append("USGS catalogue experiment only; not earthquake forecasting, hazard mapping or safety advice.")

    def add(topic, loader, builder):
        try:
            result = loader()
            if result.get("dataset_id", dataset) != dataset:
                raise HTTPException(503, "Evidence dataset mismatch")
            metadata = result.get("spatial_metadata")
            if metadata is not None:
                current = read_json(_paths().processed / "spatial_metadata.json")
                if metadata != current:
                    raise HTTPException(503, "Evidence metadata mismatch")
            items = builder(result)
            if not items:
                unavailable.append(topic)
            facts.extend(items)
            if topic == "risk" and items:
                limits.append(items[0].text)
        except HTTPException as exc:
            if exc.status_code != 503:
                raise
            unavailable.append(topic)

    for topic in topics:
        if topic == "risk":
            add(topic, latest_risks, risk_facts)
        elif topic == "trends":
            add(topic, lambda: daily_trends(payload.start, payload.end), trend_facts)
        elif topic == "model":
            add(topic, performance, model_facts)
        elif topic == "importance":
            add("permutation_importance", explain, importance_facts)
            add("global_shap", shap_importance, lambda data: importance_facts(data, shap=True))
        elif topic == "anomalies":
            add(topic, latest_anomalies, anomaly_facts)
        elif topic == "location":
            point = payload.location
            try:
                result = predict_location(point.latitude, point.longitude, True)
            except HTTPException as exc:
                if exc.status_code != 503:
                    raise
                result = predict_location(point.latitude, point.longitude, False)
                unavailable.append("local_shap")
            facts.extend(location_facts(result))
    if facts:
        limits.insert(0, f"Dataset: {dataset}.")
        facts.insert(0, Fact("dataset.identity", "/api/datasets",
                             f"Selected dataset: {dataset}. Retrieved topics: {', '.join(topics)}."))
    return Evidence(tuple(facts), tuple(limits), tuple(unavailable))
