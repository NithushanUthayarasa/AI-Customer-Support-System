"""FastAPI dependency-injection providers."""

from __future__ import annotations

from fastapi import Depends, Request

from src.api.services.decision_service import DecisionService
from src.api.services.model_registry import ModelRegistry, ServiceNotReadyError
from src.api.services.rag_service import RAGService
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
