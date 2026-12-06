"""Configuration settings for the FastAPI service."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class APISettings:
    """Immutable application settings with production-safe defaults."""

    app_title: str = "Customer Support Intelligence & RAG API"
    app_version: str = "1.0.0"
    rag_backend: str = "tfidf"


DEFAULT_SETTINGS = APISettings()
