"""Unit and architectural isolation tests for Task 4.4D Streamlit Dashboard UI."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import httpx
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dashboard.api_client import DashboardAPIClient, DashboardAPIError
from src.dashboard.views.overview import sanitize_recent_tickets_for_display
from src.dashboard.views.ticket_submit import format_ticket_result


def test_01_dashboard_modules_import_cleanly() -> None:
    """All dashboard app and view modules import without side effects."""
    for mod_name in (
        "src.dashboard.app",
        "src.dashboard.views",
        "src.dashboard.views.overview",
        "src.dashboard.views.classification",
        "src.dashboard.views.routing",
        "src.dashboard.views.rag_analytics",
        "src.dashboard.views.ticket_submit",
    ):
        mod = importlib.import_module(mod_name)
        assert mod is not None


def test_02_format_ticket_result_and_sanitize_recent_strip_pii() -> None:
    """Rendering helpers project safe fields and never expose raw subject/description/PII."""
    sample_api_response = {
        "ticket_id": "TKT-55",
        "correlation_id": "corr-55",
        "processing_latency_ms": 4.25,
        "classification": {
            "intent": {"label": "Billing", "confidence": 0.98},
            "sentiment": {"label": "Negative", "score": 0.85, "score_type": "decision_function_margin"},
            "priority": {"label": "High", "confidence": 0.44, "supporting_only": True},
        },
        "decision": {
            "operational_priority": "High",
            "routing_team": "Finance",
            "escalation_required": True,
            "escalation_level": "Human Review",
            "needs_review": False,
            "recommended_action": ["Verify duplicate transaction"],
            "decision_reason": ["Financial-risk rule matched"],
        },
        "resolution": {
            "status": "ANSWERED",
            "evidence_decision": "ANSWER",
            "response": "Refunds return in 5 to 10 business days.",
            "citations": [{"document_id": "KB-BILL-001", "document_title": "Duplicate Charges", "source": "internal_support_kb"}],
            "used_document_ids": ["KB-BILL-001"],
            "grounding_confidence": 0.88,
            "abstention_reason": None,
        },
        "customer_email": "alice@example.com",
        "subject": "SECRET_SUBJECT",
        "description": "SECRET_DESCRIPTION",
    }

    formatted = format_ticket_result(sample_api_response)
    dumped = json.dumps(formatted)
    for forbidden in ("alice@example.com", "SECRET_SUBJECT", "SECRET_DESCRIPTION"):
        assert forbidden not in dumped
    assert formatted["classification"]["sentiment_score_type"] == "decision_function_margin"
    assert formatted["classification"]["priority_supporting_only"] is True
    assert formatted["rag"]["status"] == "ANSWERED"

    dirty_recent = [
        {
            "correlation_id": "c1",
            "ticket_id": "T1",
            "timestamp_utc": "2026-12-06T00:00:00Z",
            "intent_label": "Billing",
            "sentiment_label": "Negative",
            "priority_label": "High",
            "operational_priority": "High",
            "routing_team": "Finance",
            "escalation_required": True,
            "escalation_level": "Human Review",
            "needs_review": False,
            "rag_status": "ANSWERED",
            "citation_document_ids": ["KB-BILL-001"],
            "processing_latency_ms": 2.1,
            "customer_name": "Alice",
            "customer_email": "alice@example.com",
            "subject": "RAW_SUBJ",
            "description": "RAW_DESC",
        }
    ]
    cleaned = sanitize_recent_tickets_for_display(dirty_recent)
    assert len(cleaned) == 1
    assert "customer_name" not in cleaned[0]
    assert "customer_email" not in cleaned[0]
    assert "subject" not in cleaned[0]
    assert "description" not in cleaned[0]


def test_03_process_ticket_api_failure_sanitized() -> None:
    """Submitting tickets through DashboardAPIClient surfaces sanitized errors on failure."""

    def _conn_fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    c_down = DashboardAPIClient(base_url="http://test:8000", client=httpx.Client(transport=httpx.MockTransport(_conn_fail)))
    with pytest.raises(DashboardAPIError) as exc_conn:
        c_down.process_ticket("Subj", "Desc")
    assert exc_conn.value.error_code == "connection_error"

    c_503 = DashboardAPIClient(
        base_url="http://test:8000",
        client=httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(503, json={"detail": "down"}))),
    )
    with pytest.raises(DashboardAPIError) as exc_503:
        c_503.process_ticket("Subj", "Desc")
    assert exc_503.value.error_code == "service_unavailable"


def test_04_no_sqlite_or_ml_rag_imports_in_dashboard_code() -> None:
    """Dashboard source files must never import sqlite3, joblib, faiss, SentenceTransformer, or backend engines."""
    dashboard_dir = PROJECT_ROOT / "src" / "dashboard"
    forbidden_tokens = (
        "import sqlite3",
        "from sqlite3",
        "import joblib",
        "import faiss",
        "SentenceTransformer",
        "TFIDFRetriever",
        "DecisionEngine",
        "RAGPipeline",
    )
    for py_file in dashboard_dir.rglob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        for token in forbidden_tokens:
            assert token not in content, f"Forbidden '{token}' found in {py_file}"
