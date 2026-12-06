"""Decision Engine endpoint: POST /api/v1/decision."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from src.api.dependencies import get_decision_service
from src.api.schemas.common import ErrorResponse
from src.api.schemas.decision import DecisionRequest, DecisionResponse
from src.api.services.decision_service import DecisionService

router = APIRouter(prefix="/api/v1", tags=["decision"])


@router.post(
    "/decision",
    response_model=DecisionResponse,
    responses={503: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)
def decide_ticket(
    payload: DecisionRequest,
    service: DecisionService = Depends(get_decision_service),
) -> DecisionResponse:
    """Run trusted frozen ML predictions and deterministic Decision Engine rules."""
    result = service.decide(payload.subject, payload.description)
    return DecisionResponse(**result)
