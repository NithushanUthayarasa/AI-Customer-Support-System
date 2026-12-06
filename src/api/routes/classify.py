"""ML classification endpoint: POST /api/v1/classify."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from src.api.dependencies import get_decision_service
from src.api.schemas.classification import ClassifyRequest, ClassifyResponse
from src.api.schemas.common import ErrorResponse
from src.api.services.decision_service import DecisionService

router = APIRouter(prefix="/api/v1", tags=["classification"])


@router.post(
    "/classify",
    response_model=ClassifyResponse,
    responses={503: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)
def classify_ticket(
    payload: ClassifyRequest,
    service: DecisionService = Depends(get_decision_service),
) -> ClassifyResponse:
    """Predict Intent, Sentiment (margin), and Priority (supporting-only)."""
    result = service.classify(payload.subject, payload.description)
    return ClassifyResponse(**result)
