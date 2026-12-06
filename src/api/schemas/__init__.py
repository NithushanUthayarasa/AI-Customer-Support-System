"""Pydantic schemas for the FastAPI layer."""

from src.api.schemas.analytics import (
    AnalyticsSummaryResponse,
    AnalyticsTicketsResponse,
    TicketHistoryRecord,
)
from src.api.schemas.classification import (
    ClassifyRequest,
    ClassifyResponse,
    IntentPrediction,
    PriorityPrediction,
    SentimentPrediction,
)
from src.api.schemas.common import ErrorResponse, HealthResponse
from src.api.schemas.decision import DecisionRequest, DecisionResponse
from src.api.schemas.rag import (
    CitationSchema,
    ResolveRequest,
    ResolveResponse,
    RetrievedDocumentSchema,
    SupportedClaimSchema,
)
from src.api.schemas.ticket import TicketProcessRequest, TicketProcessResponse

__all__ = [
    "AnalyticsSummaryResponse",
    "AnalyticsTicketsResponse",
    "CitationSchema",
    "ClassifyRequest",
    "ClassifyResponse",
    "DecisionRequest",
    "DecisionResponse",
    "ErrorResponse",
    "HealthResponse",
    "IntentPrediction",
    "PriorityPrediction",
    "ResolveRequest",
    "ResolveResponse",
    "RetrievedDocumentSchema",
    "SentimentPrediction",
    "SupportedClaimSchema",
    "TicketHistoryRecord",
    "TicketProcessRequest",
    "TicketProcessResponse",
]
