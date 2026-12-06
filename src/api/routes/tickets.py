"""End-to-end ticket processing endpoint: POST /api/v1/tickets/process."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Header

from src.api.dependencies import get_ticket_service
from src.api.schemas.common import ErrorResponse
from src.api.schemas.ticket import TicketProcessRequest, TicketProcessResponse
from src.api.services.ticket_service import TicketService

router = APIRouter(prefix="/api/v1/tickets", tags=["tickets"])


@router.post(
    "/process",
    response_model=TicketProcessResponse,
    responses={503: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)
def process_ticket(
    payload: TicketProcessRequest,
    service: TicketService = Depends(get_ticket_service),
    x_request_id: str | None = Header(default=None, max_length=100),
) -> TicketProcessResponse:
    """Process a customer ticket through ML classification, Decision Engine, and RAG."""
    result = service.process_ticket(
        subject=payload.subject,
        description=payload.description,
        ticket_id=payload.ticket_id,
        correlation_id=x_request_id,
    )
    return TicketProcessResponse(**result)
