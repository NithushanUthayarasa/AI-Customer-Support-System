"""Knowledge-base loading, validation, and deterministic lookup (Task 4.2A)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.rag.schemas import (
    KB_ID_PATTERN,
    KBDocument,
    REQUIRED_KB_FIELDS,
    VALID_KB_DOMAINS,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_KB_PATH = PROJECT_ROOT / "data" / "knowledge_base" / "knowledge_base.jsonl"


def load_knowledge_base(path: Path = DEFAULT_KB_PATH) -> list[KBDocument]:
    """Load KB documents from UTF-8 JSONL in deterministic file order."""
    kb_path = Path(path)
    if not kb_path.exists():
        raise FileNotFoundError(f"Knowledge base file not found: {kb_path}")

    docs: list[KBDocument] = []
    with kb_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {kb_path}: {exc}") from exc

            missing = [f for f in REQUIRED_KB_FIELDS if f not in record]
            if missing:
                raise KeyError(f"Line {line_no} missing required fields: {missing}")

            docs.append(
                KBDocument(
                    document_id=str(record["document_id"]),
                    domain=str(record["domain"]),
                    title=str(record["title"]),
                    summary=str(record["summary"]),
                    content=str(record["content"]),
                    keywords=list(record["keywords"]),
                    source=str(record["source"]),
                    version=str(record["version"]),
                    department=str(record.get("department", "")),
                    last_updated=str(record.get("last_updated", "")),
                )
            )
    return docs


def validate_knowledge_base(docs: list[KBDocument]) -> dict[str, Any]:
    """Validate schema, IDs, domains, non-empty fields, duplicates, and ordering."""
    if not docs:
        raise ValueError("Knowledge base is empty.")

    seen_ids: set[str] = set()
    seen_contents: set[tuple[str, str]] = set()
    domain_counts: dict[str, int] = {d: 0 for d in VALID_KB_DOMAINS}

    for doc in docs:
        if not KB_ID_PATTERN.match(doc.document_id):
            raise ValueError(f"Invalid document_id format: {doc.document_id}")
        if doc.document_id in seen_ids:
            raise ValueError(f"Duplicate document_id detected: {doc.document_id}")
        seen_ids.add(doc.document_id)

        if doc.domain not in VALID_KB_DOMAINS:
            raise ValueError(f"Invalid domain '{doc.domain}' in {doc.document_id}")
        domain_counts[doc.domain] += 1

        for field_name in ["title", "summary", "content", "source", "version"]:
            val = getattr(doc, field_name)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"Empty required field '{field_name}' in {doc.document_id}")

        if not doc.keywords or any(not str(k).strip() for k in doc.keywords):
            raise ValueError(f"Empty or invalid keywords in {doc.document_id}")

        content_key = (doc.title.strip().lower(), doc.content.strip().lower())
        if content_key in seen_contents:
            raise ValueError(f"Duplicate document content detected for {doc.document_id}")
        seen_contents.add(content_key)

    missing_domains = [d for d, cnt in domain_counts.items() if cnt == 0]
    if missing_domains:
        raise ValueError(f"Missing required domains: {missing_domains}")

    doc_ids = [d.document_id for d in docs]
    is_sorted = doc_ids == sorted(doc_ids)

    return {
        "valid": True,
        "total_documents": len(docs),
        "domain_counts": domain_counts,
        "document_ids": doc_ids,
        "deterministic_id_order": is_sorted,
    }


def get_document_by_id(docs: list[KBDocument], document_id: str) -> KBDocument:
    """Retrieve a single KBDocument by its exact document_id or raise KeyError."""
    for doc in docs:
        if doc.document_id == document_id:
            return doc
    raise KeyError(f"Document ID not found in knowledge base: {document_id}")
