"""Automated tests for Task 4.2A: RAG Knowledge Base Foundation."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.knowledge_base import (
    DEFAULT_KB_PATH,
    get_document_by_id,
    load_knowledge_base,
    validate_knowledge_base,
)
from src.rag.schemas import REQUIRED_KB_FIELDS, VALID_KB_DOMAINS


def test_1_kb_loads() -> None:
    """Test 1: KB loads successfully with 15-20 documents."""
    assert DEFAULT_KB_PATH.exists()
    docs = load_knowledge_base()
    assert 15 <= len(docs) <= 20


def test_2_required_fields() -> None:
    """Test 2: Every document contains all required non-empty fields."""
    docs = load_knowledge_base()
    for doc in docs:
        for field_name in REQUIRED_KB_FIELDS:
            assert hasattr(doc, field_name)
            val = getattr(doc, field_name)
            if isinstance(val, str):
                assert val.strip() != ""
            elif isinstance(val, list):
                assert len(val) > 0


def test_3_unique_ids() -> None:
    """Test 3: No duplicate document IDs."""
    docs = load_knowledge_base()
    ids = [d.document_id for d in docs]
    assert len(ids) == len(set(ids))


def test_4_valid_domains() -> None:
    """Test 4: Every document belongs to the 5 valid domains."""
    docs = load_knowledge_base()
    assert set(d.domain for d in docs).issubset(set(VALID_KB_DOMAINS))


def test_5_domain_coverage() -> None:
    """Test 5: All five domains exist with balanced coverage."""
    docs = load_knowledge_base()
    summary = validate_knowledge_base(docs)
    assert summary["valid"] is True
    for domain in VALID_KB_DOMAINS:
        assert summary["domain_counts"][domain] >= 3


def test_6_document_lookup() -> None:
    """Test 6: Known document ID resolves; unknown ID fails cleanly with KeyError."""
    docs = load_knowledge_base()
    doc = get_document_by_id(docs, "KB-BILL-001")
    assert doc.domain == "Billing"
    assert doc.source == "internal_support_kb"

    with pytest.raises(KeyError):
        get_document_by_id(docs, "KB-UNKNOWN-999")


def test_7_determinism() -> None:
    """Test 7: Repeated loading/validation produces identical ordering and IDs."""
    docs_1 = load_knowledge_base()
    docs_2 = load_knowledge_base()
    assert [d.document_id for d in docs_1] == [d.document_id for d in docs_2]
    assert validate_knowledge_base(docs_1) == validate_knowledge_base(docs_2)


def test_8_no_duplicate_documents() -> None:
    """Test 8: No exact duplicate articles exist."""
    docs = load_knowledge_base()
    keys = [(d.title.strip().lower(), d.content.strip().lower()) for d in docs]
    assert len(keys) == len(set(keys))
