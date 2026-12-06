"""Health and readiness endpoint."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Response, status

from src.api.dependencies import get_model_registry
from src.api.schemas.common import HealthResponse
from src.api.services.model_registry import ModelRegistry

router = APIRouter(tags=["health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    responses={503: {"model": HealthResponse}},
)
def health_check(
    response: Response,
    registry: ModelRegistry = Depends(get_model_registry),
) -> HealthResponse:
    """Return application, ML, and RAG readiness (200 ok or 503 degraded)."""
    payload = registry.health_status()
    if payload["status"] != "ok":
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return HealthResponse(**payload)
