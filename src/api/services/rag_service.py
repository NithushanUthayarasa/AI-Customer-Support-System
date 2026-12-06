"""Thin service layer wrapping the initialized RAGPipeline."""

from __future__ import annotations

from typing import Any

from src.rag.pipeline import RAGPipeline


class RAGService:
    """Delegates query resolution to the pre-initialized TF-IDF RAGPipeline."""

    def __init__(self, rag_pipeline: RAGPipeline) -> None:
        self.rag_pipeline = rag_pipeline

    def resolve(self, query: str) -> dict[str, Any]:
        """Execute end-to-end RAG resolution without modifying pipeline behavior."""
        return self.rag_pipeline.resolve(query).to_dict()
