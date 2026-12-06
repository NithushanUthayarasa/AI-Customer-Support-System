"""Model and pipeline lifecycle registry for FastAPI startup and readiness checks."""

from __future__ import annotations

import logging
from typing import Any, Callable

from src.api.config import APISettings, DEFAULT_SETTINGS
from src.decision.decision_engine import DecisionEngine
from src.rag.pipeline import RAGPipeline

logger = logging.getLogger(__name__)


class ServiceNotReadyError(RuntimeError):
    """Raised when a required ML or RAG subsystem is not ready."""


class ModelRegistry:
    """Manages independent startup initialization and readiness of ML and RAG subsystems."""

    def __init__(
        self,
        settings: APISettings = DEFAULT_SETTINGS,
        decision_engine_factory: Callable[[], DecisionEngine] | None = None,
        rag_pipeline_factory: Callable[[], RAGPipeline] | None = None,
    ) -> None:
        self.settings = settings
        self._decision_engine_factory = decision_engine_factory or DecisionEngine
        self._rag_pipeline_factory = rag_pipeline_factory or (
            lambda: RAGPipeline(retrieval_backend=self.settings.rag_backend)
        )

        self.app_ready: bool = False
        self.ml_ready: bool = False
        self.rag_ready: bool = False
        self.kb_document_count: int = 0

        self.decision_engine: DecisionEngine | None = None
        self.rag_pipeline: RAGPipeline | None = None
        self.ml_error: str | None = None
        self.rag_error: str | None = None

    def initialize(self) -> None:
        """Initialize ML and RAG subsystems independently; never crash on partial failure."""
        if self.app_ready:
            return

        # 1. Initialize DecisionEngine (frozen ML models)
        try:
            engine = self._decision_engine_factory()
            engine.load_models()
            if not engine.is_ready:
                raise RuntimeError("DecisionEngine reported not ready after load_models().")
            self.decision_engine = engine
            self.ml_ready = True
            self.ml_error = None
        except Exception:
            logger.exception("ML subsystem initialization failed during startup.")
            self.decision_engine = None
            self.ml_ready = False
            self.ml_error = "ml_initialization_failed"

        # 2. Initialize RAGPipeline (default TF-IDF backend only)
        try:
            if self.settings.rag_backend != "tfidf":
                raise ValueError(f"Unsupported default rag_backend: {self.settings.rag_backend}")
            pipeline = self._rag_pipeline_factory()
            docs = getattr(getattr(pipeline, "retriever", None), "documents", [])
            self.kb_document_count = len(docs)
            self.rag_pipeline = pipeline
            self.rag_ready = True
            self.rag_error = None
        except Exception:
            logger.exception("RAG subsystem initialization failed during startup.")
            self.rag_pipeline = None
            self.rag_ready = False
            self.kb_document_count = 0
            self.rag_error = "rag_initialization_failed"

        self.app_ready = True

    def health_status(self) -> dict[str, Any]:
        """Return sanitized health & readiness summary for GET /health."""
        all_ready = self.app_ready and self.ml_ready and self.rag_ready
        return {
            "status": "ok" if all_ready else "degraded",
            "app_ready": self.app_ready,
            "ml_ready": self.ml_ready,
            "rag_ready": self.rag_ready,
            "rag_backend": self.settings.rag_backend,
            "kb_document_count": self.kb_document_count,
            "version": self.settings.app_version,
        }
