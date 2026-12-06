"""Pydantic response schemas for read-only analytics endpoints (Task 4.4B)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class TicketHistoryRecord(BaseModel):
    """PII-free persisted ticket outcome record."""

    model_config = ConfigDict(extra="forbid")

    correlation_id: str
    ticket_id: str | None
    timestamp_utc: str
    intent_label: str
    sentiment_label: str
    priority_label: str
    operational_priority: str
    routing_team: str
    escalation_required: bool
    escalation_level: str
    needs_review: bool
    rag_status: str
    citation_document_ids: list[str]
    processing_latency_ms: float


class AnalyticsSummaryResponse(BaseModel):
    """Aggregate live ticket analytics summary."""

    model_config = ConfigDict(extra="forbid")

    total_tickets: int
    intent_counts: dict[str, int]
    sentiment_counts: dict[str, int]
    priority_counts: dict[str, int]
    operational_priority_counts: dict[str, int]
    routing_team_counts: dict[str, int]
    escalation_count: int
    human_review_count: int
    rag_status_counts: dict[str, int]
    citation_document_counts: dict[str, int]
    average_processing_latency_ms: float


class AnalyticsTicketsResponse(BaseModel):
    """Recent PII-free ticket history response."""

    model_config = ConfigDict(extra="forbid")

    count: int
    tickets: list[TicketHistoryRecord]
