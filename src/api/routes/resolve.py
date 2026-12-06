"""RAG resolution endpoint: POST /api/v1/resolve."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from src.api.dependencies import get_rag_service
from src.api.schemas.common import ErrorResponse
from src.api.schemas.rag import ResolveRequest, ResolveResponse
from src.api.services.rag_service import RAGService

router = APIRouter(prefix="/api/v1", tags=["rag"])


@router.post(
    "/resolve",
    response_model=ResolveResponse,
    responses={503: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)
def resolve_query(
    payload: ResolveRequest,
    service: RAGService = Depends(get_rag_service),
) -> ResolveResponse:
    """Resolve a customer query using the initialized TF-IDF RAG pipeline."""
    result = service.resolve(payload.query)
    return ResolveResponse(**result)
