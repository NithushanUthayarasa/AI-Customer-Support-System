"""FastAPI dependency-injection providers."""

from __future__ import annotations

from fastapi import Depends, Request

from src.api.services.analytics_service import AnalyticsService
from src.api.services.audit_logger import AuditLogger
from src.api.services.decision_service import DecisionService
from src.api.services.history_store import HistoryStoreUnavailableError, TicketHistoryStore
from src.api.services.model_registry import ModelRegistry, ServiceNotReadyError
from src.api.services.rag_service import RAGService
from src.api.services.ticket_service import TicketService
from src.decision.decision_engine import DecisionEngine
from src.rag.pipeline import RAGPipeline


def get_model_registry(request: Request) -> ModelRegistry:
    """Return the application ModelRegistry from app.state."""
    registry = getattr(request.app.state, "registry", None)
    if registry is None:
        raise ServiceNotReadyError("Application registry is not initialized.")
    return registry


def get_decision_engine(request: Request) -> DecisionEngine:
    """Return initialized DecisionEngine or raise ServiceNotReadyError (503)."""
    registry = get_model_registry(request)
    if not registry.ml_ready or registry.decision_engine is None:
        raise ServiceNotReadyError("ML classification subsystem is not ready.")
    return registry.decision_engine


def get_rag_pipeline(request: Request) -> RAGPipeline:
    """Return initialized RAGPipeline or raise ServiceNotReadyError (503)."""
    registry = get_model_registry(request)
    if not registry.rag_ready or registry.rag_pipeline is None:
        raise ServiceNotReadyError("RAG resolution subsystem is not ready.")
    return registry.rag_pipeline


def get_decision_service(
    engine: DecisionEngine = Depends(get_decision_engine),
) -> DecisionService:
    """Provide DecisionService backed by the initialized DecisionEngine."""
    return DecisionService(decision_engine=engine)


def get_rag_service(
    pipeline: RAGPipeline = Depends(get_rag_pipeline),
) -> RAGService:
    """Provide RAGService backed by the initialized RAGPipeline."""
    return RAGService(rag_pipeline=pipeline)


def get_audit_logger(request: Request) -> AuditLogger:
    """Return the application AuditLogger from app.state (or fallback instance)."""
    audit_logger = getattr(request.app.state, "audit_logger", None)
    if audit_logger is None:
        audit_logger = AuditLogger()
        request.app.state.audit_logger = audit_logger
    return audit_logger


def get_history_store_optional(request: Request) -> TicketHistoryStore | None:
    """Return initialized TicketHistoryStore if available, else None."""
    store = getattr(request.app.state, "history_store", None)
    if store is not None and getattr(store, "is_ready", False):
        return store
    return None


def get_history_store(request: Request) -> TicketHistoryStore:
    """Return initialized TicketHistoryStore or raise HistoryStoreUnavailableError (503)."""
    store = getattr(request.app.state, "history_store", None)
    if store is None or not getattr(store, "is_ready", False):
        raise HistoryStoreUnavailableError("Ticket history store is not ready.")
    return store


def get_analytics_service(
    history_store: TicketHistoryStore = Depends(get_history_store),
) -> AnalyticsService:
    """Provide AnalyticsService backed by the initialized TicketHistoryStore."""
    return AnalyticsService(history_store=history_store)


def get_ticket_service(
    decision_service: DecisionService = Depends(get_decision_service),
    rag_service: RAGService = Depends(get_rag_service),
    audit_logger: AuditLogger = Depends(get_audit_logger),
    history_store: TicketHistoryStore | None = Depends(get_history_store_optional),
) -> TicketService:
    """Provide TicketService requiring ML and RAG readiness, with optional history store."""
    return TicketService(
        decision_service=decision_service,
        rag_service=rag_service,
        audit_logger=audit_logger,
        history_store=history_store,
    )
