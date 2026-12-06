"""Common health and sanitized error schemas."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class HealthResponse(BaseModel):
    """Readiness and health status response for GET /health."""

    model_config = ConfigDict(extra="forbid")

    status: str  # "ok" | "degraded"
    app_ready: bool
    ml_ready: bool
    rag_ready: bool
    rag_backend: str
    kb_document_count: int
    version: str


class ErrorResponse(BaseModel):
    """Sanitized error payload (never leaks paths, secrets, or stack traces)."""

    model_config = ConfigDict(extra="forbid")

    error: str
    detail: str
