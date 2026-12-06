"""RAG Knowledge Base foundation package (Task 4.2A)."""

from src.rag.knowledge_base import (
    DEFAULT_KB_PATH,
    get_document_by_id,
    load_knowledge_base,
    validate_knowledge_base,
)
from src.rag.schemas import KBDocument, REQUIRED_KB_FIELDS, VALID_KB_DOMAINS

__all__ = [
    "DEFAULT_KB_PATH",
    "KBDocument",
    "REQUIRED_KB_FIELDS",
    "VALID_KB_DOMAINS",
    "get_document_by_id",
    "load_knowledge_base",
    "validate_knowledge_base",
]
