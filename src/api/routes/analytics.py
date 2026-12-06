"""Read-only analytics endpoints for dashboard consumption (Task 4.4B)."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, Query

from src.api.dependencies import get_analytics_service
from src.api.schemas.analytics import AnalyticsSummaryResponse, AnalyticsTicketsResponse
from src.api.schemas.common import ErrorResponse
from src.api.services.analytics_service import AnalyticsService

router = APIRouter(prefix="/api/v1/analytics", tags=["analytics"])


@router.get(
    "/summary",
    response_model=AnalyticsSummaryResponse,
    responses={503: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)
def get_analytics_summary(
    service: AnalyticsService = Depends(get_analytics_service),
) -> AnalyticsSummaryResponse:
    """Return aggregate PII-free ticket outcome statistics."""
    return AnalyticsSummaryResponse(**service.get_summary())


@router.get(
    "/tickets",
    response_model=AnalyticsTicketsResponse,
    responses={503: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)
def get_analytics_tickets(
    limit: int = Query(default=50, ge=1, le=500),
    order: Literal["desc", "asc"] = Query(default="desc"),
    service: AnalyticsService = Depends(get_analytics_service),
) -> AnalyticsTicketsResponse:
    """Return recent PII-free ticket outcome records."""
    return AnalyticsTicketsResponse(**service.get_recent_tickets(limit=limit, order=order))
