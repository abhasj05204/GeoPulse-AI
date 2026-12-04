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
