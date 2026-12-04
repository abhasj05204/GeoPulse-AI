"""Bounded request contracts for public analytical endpoints."""
from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StringConstraints, model_validator

Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


class RequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PredictionRequest(RequestModel):
    features: dict[str, FiniteFloat] = Field(min_length=1, max_length=64)


class Coordinate(RequestModel):
    latitude: FiniteFloat = Field(ge=-90, le=90)
    longitude: FiniteFloat = Field(ge=-180, le=180)


class HotspotPoint(Coordinate):
    # Existing CSV clients can supply extra columns; only coordinates are processed.
    model_config = ConfigDict(extra="ignore")


class HotspotRequest(RequestModel):
    points: list[HotspotPoint] = Field(min_length=2, max_length=10000)
    eps_m: FiniteFloat = Field(default=500, gt=0, le=100000)
    min_samples: int = Field(default=10, ge=2, le=10000)
    crs: str | None = Field(default=None, max_length=128)


class AnalystRequest(RequestModel):
    question: Question
    evidence: dict


class AnalystQuestionRequest(RequestModel):
    question: Question
    topic: Literal["auto", "risk", "trends", "model", "importance", "anomalies", "location"] = "auto"
    start: date | None = None
    end: date | None = None
    location: Coordinate | None = None

    @model_validator(mode="after")
    def validate_scope(self):
        if self.start and self.end and self.start > self.end:
            raise ValueError("Start date must not follow end date")
        if (self.start or self.end) and self.topic not in ("auto", "trends"):
            raise ValueError("Date filters apply only to historical trends")
        if self.location is not None and (self.start or self.end):
            raise ValueError("Location prediction uses the saved snapshot, not historical date filters")
        if self.location is not None and self.topic not in ("auto", "location"):
            raise ValueError("Coordinates apply only to location explanations")
        if self.topic == "location" and self.location is None:
            raise ValueError("Location explanations require coordinates")
        return self


class LocationPredictionRequest(Coordinate):
    include_explanation: bool = False


class PredictionResult(BaseModel):
    recurrence_probability: FiniteFloat = Field(ge=0, le=1)
    risk_score: FiniteFloat = Field(ge=0, le=100)
    risk_level: Annotated[str, StringConstraints(pattern="^(Low|Medium|High)$")]
    predicted_recurrence: bool
    decision_threshold: FiniteFloat = Field(ge=0, le=1)
    model_name: str


class GridCell(Coordinate):
    cx: int
    cy: int
    cell_size_m: int
    crs: str


class LocationPredictionResponse(BaseModel):
    dataset_id: str
    event_name: str
    requested_location: Coordinate
    cell: GridCell
    as_of: str
    observed_through: str
    forecast_start: str
    forecast_end: str
    horizon_days: int
    sampling_method: str
    features: dict[str, FiniteFloat]
    prediction: PredictionResult
    explanation: dict | None


class HealthResponse(BaseModel):
    status: str
    model_available: bool
    dataset_id: str


class DatasetEntry(BaseModel):
    dataset_id: str
    event_name: str
    crs: str | None
    timezone: str | None
    model_available: bool
    observed_through: str | None


class DatasetCatalog(BaseModel):
    datasets: list[DatasetEntry]


class ManualPredictionResponse(PredictionResult):
    dataset_id: str
    horizon_days: int | None = None


class EvidenceFact(BaseModel):
    id: str
    source: str
    text: str


class EvidenceInventory(BaseModel):
    facts: list[EvidenceFact]
    limitations: list[str]
    unavailable: list[str]


class AnalystResponse(BaseModel):
    summary: str
    status: Literal["answered", "insufficient", "fallback"]
    mode: Literal["gemini", "local"]
    provider_model: str | None
    provider_error: str | None
    citations: list[EvidenceFact]
    evidence_used: EvidenceInventory


class AnalystStatus(BaseModel):
    configured: bool
    fallback_available: bool
    grounding: Literal["validated_evidence_selection"]
