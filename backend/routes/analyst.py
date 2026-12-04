"""Dataset-scoped AI explanations; no model-generated factual text is trusted."""
from fastapi import APIRouter, HTTPException

from backend.schemas import AnalystRequest, AnalystQuestionRequest, AnalystResponse, AnalystStatus
from backend.services.analyst import collect_evidence
from geopulse.genai.analyst import supplied_evidence
from geopulse.genai.grounding import answer_question
from geopulse.genai.provider import provider_configured

router = APIRouter(tags=["AI analyst"])


@router.get("/api/ai/status", response_model=AnalystStatus)
def ai_status():
    return {"configured": provider_configured(), "fallback_available": True,
            "grounding": "validated_evidence_selection"}


@router.post("/api/ai/summary", response_model=AnalystResponse)
def ai_summary(payload: AnalystRequest):
    try:
        return answer_question(payload.question, supplied_evidence(payload.evidence))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/api/ai/ask", response_model=AnalystResponse)
def ai_ask(payload: AnalystQuestionRequest):
    try:
        evidence = collect_evidence(payload)
        return answer_question(payload.question, evidence)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
