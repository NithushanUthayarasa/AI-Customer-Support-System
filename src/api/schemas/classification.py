"""Pydantic schemas for POST /api/v1/classify."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ClassifyRequest(BaseModel):
    """Validated intake request for ML classification."""

    model_config = ConfigDict(extra="forbid")

    subject: str = Field(default="", max_length=300)
    description: str = Field(..., min_length=1, max_length=5000)

    @field_validator("description")
    @classmethod
    def description_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("description must not be empty or whitespace-only.")
        return value


class IntentPrediction(BaseModel):
    """Intent classification prediction (LogisticRegression probability)."""

    model_config = ConfigDict(extra="forbid")

    label: str
    confidence: float


class SentimentPrediction(BaseModel):
    """Sentiment prediction (LinearSVC decision_function margin, not a probability)."""

    model_config = ConfigDict(extra="forbid")

    label: str
    score: float
    score_type: Literal["decision_function_margin"] = "decision_function_margin"


class PriorityPrediction(BaseModel):
    """Supporting-only ML priority prediction."""

    model_config = ConfigDict(extra="forbid")

    label: str
    confidence: float
    supporting_only: Literal[True] = True


class ClassifyResponse(BaseModel):
    """Structured ML classification response."""

    model_config = ConfigDict(extra="forbid")

    intent: IntentPrediction
    sentiment: SentimentPrediction
    priority: PriorityPrediction
