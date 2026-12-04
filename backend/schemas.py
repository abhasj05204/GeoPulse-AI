"""Bounded request contracts for public analytical endpoints."""
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StringConstraints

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
