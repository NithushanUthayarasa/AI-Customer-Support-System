"""Pydantic schemas for POST /api/v1/decision."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class DecisionRequest(BaseModel):
    """Validated intake request for Decision Engine routing (no client ML overrides)."""

    model_config = ConfigDict(extra="forbid")

    subject: str = Field(default="", max_length=300)
    description: str = Field(..., min_length=1, max_length=5000)

    @field_validator("description")
    @classmethod
    def description_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("description must not be empty or whitespace-only.")
        return value


class DecisionResponse(BaseModel):
    """Structured Decision Engine output matching DecisionOutput."""

    model_config = ConfigDict(extra="forbid")

    operational_priority: str
    routing_team: str
    escalation_required: bool
    escalation_level: str
    needs_review: bool
    escalation_reason_type: Literal["BUSINESS_ESCALATION", "ML_CONFIDENCE_REVIEW", "NONE"]
    secondary_intents: list[str]
    recommended_action: list[str]
    decision_reason: list[str]
    decision_source: list[str]
    ml_supporting_summary: dict[str, Any]
