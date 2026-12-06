"""Pydantic schemas for POST /api/v1/tickets/process."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.api.schemas.classification import ClassifyResponse
from src.api.schemas.decision import DecisionResponse
from src.api.schemas.rag import ResolveResponse


class TicketProcessRequest(BaseModel):
    """Validated end-to-end ticket processing request."""

    model_config = ConfigDict(extra="forbid")

    subject: str = Field(default="", max_length=300)
    description: str = Field(..., min_length=1, max_length=5000)
    ticket_id: str | None = Field(default=None, max_length=100)

    @field_validator("description")
    @classmethod
    def description_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("description must not be empty or whitespace-only.")
        return value


class TicketProcessResponse(BaseModel):
    """Unified response combining classification, Decision Engine, and RAG resolution."""

    model_config = ConfigDict(extra="forbid")

    ticket_id: str | None
    correlation_id: str
    classification: ClassifyResponse
    decision: DecisionResponse
    resolution: ResolveResponse
    processing_latency_ms: float
