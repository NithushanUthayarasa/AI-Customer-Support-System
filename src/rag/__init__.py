"""RAG Knowledge Base and Resolution Pipeline package (Tasks 4.2A-4.2G)."""

from src.rag.knowledge_base import (
    DEFAULT_KB_PATH,
    get_document_by_id,
    load_knowledge_base,
    validate_knowledge_base,
)
from src.rag.pipeline import RAGPipeline, RAGPipelineResult, evaluate_pipeline
from src.rag.schemas import KBDocument, REQUIRED_KB_FIELDS, VALID_KB_DOMAINS
from src.rag.semantic_retriever import DEFAULT_SEMANTIC_MODEL, SemanticRetriever

__all__ = [
    "DEFAULT_KB_PATH",
    "DEFAULT_SEMANTIC_MODEL",
    "KBDocument",
    "RAGPipeline",
    "RAGPipelineResult",
    "REQUIRED_KB_FIELDS",
    "SemanticRetriever",
    "VALID_KB_DOMAINS",
    "evaluate_pipeline",
    "get_document_by_id",
    "load_knowledge_base",
    "validate_knowledge_base",
]
