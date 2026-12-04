from fastapi import APIRouter, HTTPException

from backend.core import _dataset
from backend.schemas import AnalystRequest, AnalystQuestionRequest
from backend.routes.models import performance, explain
from backend.routes.spatial import latest_risks
from geopulse.genai.analyst import summarize

router = APIRouter(tags=["AI analyst"])

@router.post("/api/ai/summary")
def ai_summary(payload: AnalystRequest):
    if len(str(payload.evidence)) > 12000:
        raise HTTPException(413, "Evidence context exceeds 12,000 characters")
    try:
        return {"summary": summarize(payload.question, payload.evidence)}
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/api/ai/ask")
def ai_ask(payload: AnalystQuestionRequest):
    try:
        risk_data = latest_risks()
        risks = risk_data["cells"]
        report = performance()
        importance = explain()
        counts = {
            level: sum(1 for row in risks if row["risk_level"] == level)
            for level in ("High", "Medium", "Low")
        }
        top = sorted(risks, key=lambda row: row["recurrence_probability"], reverse=True)[:10]
        evidence = {
            "dataset_id": _dataset.get(),
            "event_name": risk_data.get("event_name", "infrastructure service request"),
            "as_of": risk_data["as_of"],
            "observed_through": risk_data.get("observed_through"),
            "forecast_start": risk_data.get("forecast_start"),
            "forecast_end": risk_data.get("forecast_end"),
            "sampling_method": risk_data.get("sampling_method", "unknown"),
            "cell_count": len(risks),
            "risk_band_counts": counts,
            "top_10_recurrence_cells": top,
            "model_evaluation": report,
            "top_feature_importance": importance["features"][:8],
        }
        if len(str(evidence)) > 12000:
            evidence["top_10_recurrence_cells"] = top[:5]
        if len(str(evidence)) > 12000:
            raise HTTPException(413, "Generated evidence context exceeds 12,000 characters")
        return {"summary": summarize(payload.question, evidence), "evidence_used": evidence}
    except HTTPException:
        raise
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
