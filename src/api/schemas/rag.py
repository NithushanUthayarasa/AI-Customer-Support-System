"""Pydantic schemas for POST /api/v1/resolve matching RAGPipelineResult."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ResolveRequest(BaseModel):
    """Validated customer-support query for RAG resolution."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=1, max_length=2000)

    @field_validator("query")
    @classmethod
    def query_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must not be empty or whitespace-only.")
        return value


class RetrievedDocumentSchema(BaseModel):
    """Retrieved KB candidate summary from TFIDFRetriever."""

    model_config = ConfigDict(extra="forbid")

    document_id: str
    title: str
    domain: str
    score: float


class CitationSchema(BaseModel):
    """Verifiable citation traceable to a KB article."""

    model_config = ConfigDict(extra="forbid")

    document_id: str
    document_title: str
    source: str


class SupportedClaimSchema(BaseModel):
    """Validated claim unit attributed to a KB document."""

    model_config = ConfigDict(extra="forbid")

    claim: str
    document_id: str


class ResolveResponse(BaseModel):
    """Structured RAG resolution response matching all 13 RAGPipelineResult fields."""

    model_config = ConfigDict(extra="forbid")

    query: str
    normalized_query: str
    retrieved_documents: list[RetrievedDocumentSchema]
    evidence_decision: Literal["ANSWER", "ABSTAIN", "ESCALATE"]
    status: Literal["ANSWERED", "ABSTAINED", "ESCALATED"]
    response: str
    citations: list[CitationSchema]
    used_document_ids: list[str]
    grounding_confidence: float
    supported_claims: list[SupportedClaimSchema]
    unsupported_claims: list[str]
    abstention_reason: str | None
    latency_ms: float
