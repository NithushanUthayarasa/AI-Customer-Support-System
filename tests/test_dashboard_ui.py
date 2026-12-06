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


def test_05_dashboard_charts_and_tables_preserve_zero_count_canonical_categories() -> None:
    """Chart and table builders must retain zero-count canonical categories (General, Positive, Low, Customer Support)."""
    from src.dashboard.views.classification import build_classification_count_tables
    from src.dashboard.views.overview import _dict_to_chart_df
    from src.dashboard.views.routing import ROUTING_MAPPING_REFERENCE, build_routing_chart_dfs
    from src.dashboard.data_loaders import (
        CANONICAL_INTENTS,
        CANONICAL_PRIORITIES,
        CANONICAL_ROUTING_TEAMS,
        CANONICAL_SENTIMENTS,
    )

    partial_summary = {
        "intent_counts": {"Billing": 14, "Technical": 62, "Account": 12, "Service": 7},
        "sentiment_counts": {"Neutral": 79, "Negative": 16},
        "priority_counts": {"Critical": 29, "High": 32, "Medium": 22, "Low": 12},
        "operational_priority_counts": {"Critical": 10, "High": 34, "Medium": 51},
        "routing_team_counts": {"Finance": 36, "Technical Support": 40, "Account Support": 12, "Service Operations": 7},
    }

    df_int = _dict_to_chart_df(partial_summary["intent_counts"], "Intent", CANONICAL_INTENTS)
    assert list(df_int["Intent"]) == ["Billing", "Technical", "Account", "Service", "General"]
    assert int(df_int.loc[df_int["Intent"] == "General", "count"].iloc[0]) == 0

    df_sent = _dict_to_chart_df(partial_summary["sentiment_counts"], "Sentiment", CANONICAL_SENTIMENTS)
    assert list(df_sent["Sentiment"]) == ["Positive", "Neutral", "Negative"]
    assert int(df_sent.loc[df_sent["Sentiment"] == "Positive", "count"].iloc[0]) == 0

    df_prio = _dict_to_chart_df(partial_summary["priority_counts"], "Priority", CANONICAL_PRIORITIES)
    assert list(df_prio["Priority"]) == ["Low", "Medium", "High", "Critical"]

    df_team = _dict_to_chart_df(partial_summary["routing_team_counts"], "Routing Team", CANONICAL_ROUTING_TEAMS)
    assert list(df_team["Routing Team"]) == [
        "Finance",
        "Technical Support",
        "Account Support",
        "Service Operations",
        "Customer Support",
    ]
    assert int(df_team.loc[df_team["Routing Team"] == "Customer Support", "count"].iloc[0]) == 0

    cls_tables = build_classification_count_tables(partial_summary)
    assert list(cls_tables["intent"]["Intent"]) == ["Billing", "Technical", "Account", "Service", "General"]
    assert list(cls_tables["sentiment"]["Sentiment"]) == ["Positive", "Neutral", "Negative"]

    rt_dfs = build_routing_chart_dfs(partial_summary)
    assert list(rt_dfs["routing_team"]["Team"])[-1] == "Customer Support"
    assert int(rt_dfs["routing_team"].loc[rt_dfs["routing_team"]["Team"] == "Customer Support", "Count"].iloc[0]) == 0
    assert list(rt_dfs["operational_priority"]["Operational Priority"]) == ["Low", "Medium", "High", "Critical"]
    assert int(rt_dfs["operational_priority"].loc[rt_dfs["operational_priority"]["Operational Priority"] == "Low", "Count"].iloc[0]) == 0

    ref_map = {r["Domain / Effective Intent"]: r["Assigned Routing Team"] for r in ROUTING_MAPPING_REFERENCE}
    assert ref_map["General"] == "Customer Support"


def test_06_dashboard_separates_business_escalation_and_ml_review() -> None:
    """Task 4.4H: Routing view breakdown separates Business Escalation, ML Confidence Review, and No Escalation."""
    from src.dashboard.views.routing import build_escalation_breakdown_df

    df = build_escalation_breakdown_df(
        {"escalation_reason_counts": {"BUSINESS_ESCALATION": 5, "ML_CONFIDENCE_REVIEW": 2}}
    )
    assert list(df["Escalation Reason"]) == ["Business Escalation", "ML Confidence Review", "No Escalation"]
    assert list(df["Reason Code"]) == ["BUSINESS_ESCALATION", "ML_CONFIDENCE_REVIEW", "NONE"]
    assert list(df["Count"]) == [5, 2, 0]

    # Empty / missing escalation_reason_counts still preserves all three canonical rows with 0
    df_empty = build_escalation_breakdown_df({})
    assert list(df_empty["Count"]) == [0, 0, 0]

    # format_ticket_result surfaces escalation_reason_type
    formatted = format_ticket_result(
        {
            "ticket_id": "T-9",
            "correlation_id": "c-9",
            "processing_latency_ms": 1.2,
            "classification": {"intent": {"label": "Billing", "confidence": 0.9}, "sentiment": {"label": "Neutral", "score": 0.8}, "priority": {"label": "High", "confidence": 0.4, "supporting_only": True}},
            "decision": {
                "operational_priority": "High",
                "routing_team": "Finance",
                "escalation_required": True,
                "escalation_level": "Human Review",
                "needs_review": False,
                "escalation_reason_type": "BUSINESS_ESCALATION",
            },
            "resolution": {"status": "ANSWERED", "response": "ok"},
        }
    )
    assert formatted["routing"]["escalation_reason_type"] == "BUSINESS_ESCALATION"
