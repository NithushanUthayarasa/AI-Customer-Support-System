"""Tests for Task 4.4B: TicketHistoryStore and Analytics API Endpoints."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api.dependencies import get_analytics_service
from src.api.main import create_app
from src.api.services.history_store import HistoryStoreUnavailableError, TicketHistoryStore


def _sample_outcome(
    corr_id: str = "corr-1",
    ticket_id: str | None = "TKT-1",
    intent: str = "Billing",
    sentiment: str = "Negative",
    priority: str = "High",
    op_priority: str = "High",
    team: str = "Finance",
    escalated: bool = True,
    needs_review: bool = False,
    rag_status: str = "ANSWERED",
    citations: list[str] | None = None,
    latency_ms: float = 4.0,
) -> dict:
    return {
        "correlation_id": corr_id,
        "ticket_id": ticket_id,
        "timestamp_utc": "2026-12-06T09:00:00+00:00",
        "intent_label": intent,
        "sentiment_label": sentiment,
        "priority_label": priority,
        "operational_priority": op_priority,
        "routing_team": team,
        "escalation_required": escalated,
        "escalation_level": "Human Review" if escalated else "Standard Queue",
        "needs_review": needs_review,
        "rag_status": rag_status,
        "citation_document_ids": citations if citations is not None else ["KB-BILL-001"],
        "processing_latency_ms": latency_ms,
    }


def test_01_history_store_init_empty_insert_and_aggregation(tmp_path: Path) -> None:
    """HistoryStore initializes, handles empty DB, inserts records, and aggregates accurately."""
    db_file = tmp_path / "history.db"
    store = TicketHistoryStore(db_path=db_file)
    store.initialize()
    try:
        assert store.is_ready is True
        empty_summary = store.get_summary()
        assert empty_summary["total_tickets"] == 0
        assert empty_summary["average_processing_latency_ms"] == 0.0
        assert store.get_recent_tickets(limit=10) == []

        assert store.insert_outcome(_sample_outcome("c1", "T1", "Billing", "Negative", "High", "High", "Finance", True, False, "ANSWERED", ["KB-BILL-001"], 4.0)) is True
        assert store.insert_outcome(_sample_outcome("c2", "T2", "Account", "Neutral", "Medium", "Medium", "Account Support", False, True, "ABSTAINED", [], 2.0)) is True
        assert store.insert_outcome(_sample_outcome("c3", "T3", "Billing", "Negative", "High", "High", "Finance", True, False, "ANSWERED", ["KB-BILL-001", "KB-BILL-003"], 6.0)) is True

        recent = store.get_recent_tickets(limit=2)
        assert [r["correlation_id"] for r in recent] == ["c3", "c2"]

        summary = store.get_summary()
        assert summary["total_tickets"] == 3
        assert summary["intent_counts"] == {
            "Billing": 2,
            "Technical": 0,
            "Account": 1,
            "Service": 0,
            "General": 0,
        }
        assert summary["sentiment_counts"] == {"Positive": 0, "Neutral": 1, "Negative": 2}
        assert summary["priority_counts"] == {"Low": 0, "Medium": 1, "High": 2, "Critical": 0}
        assert summary["operational_priority_counts"] == {"Low": 0, "Medium": 1, "High": 2, "Critical": 0}
        assert summary["routing_team_counts"] == {
            "Finance": 2,
            "Technical Support": 0,
            "Account Support": 1,
            "Service Operations": 0,
            "Customer Support": 0,
        }
        assert summary["escalation_count"] == 2
        assert summary["human_review_count"] == 1
        assert summary["rag_status_counts"] == {"ABSTAINED": 1, "ANSWERED": 2}
        assert summary["citation_document_counts"] == {"KB-BILL-001": 2, "KB-BILL-003": 1}
        assert summary["average_processing_latency_ms"] == 4.0
    finally:
        store.close()


def test_02_history_store_corruption_and_failure_handling(tmp_path: Path) -> None:
    """Corrupt SQLite file raises HistoryStoreUnavailableError; failed insert returns False."""
    bad_db = tmp_path / "corrupt.db"
    bad_db.write_bytes(b"not a valid sqlite database file at all")

    store = TicketHistoryStore(db_path=bad_db)
    with pytest.raises(HistoryStoreUnavailableError):
        store.initialize()
    assert store.is_ready is False
    assert store.insert_outcome(_sample_outcome()) is False


def test_03_privacy_schema_excludes_raw_text_and_pii(tmp_path: Path) -> None:
    """SQLite table columns must never include subject, description, query, name, or email."""
    db_file = tmp_path / "privacy.db"
    store = TicketHistoryStore(db_path=db_file)
    store.initialize()
    try:
        cols = {
            row[1]
            for row in store._conn.execute("PRAGMA table_info(ticket_outcomes)").fetchall()
        }
        forbidden = {"subject", "description", "query", "raw_query", "customer_name", "customer_email", "email"}
        assert cols.isdisjoint(forbidden)
    finally:
        store.close()


def test_04_analytics_api_empty_validation_and_error_handling(tmp_path: Path) -> None:
    """Analytics endpoints return 200 on empty DB, 422 on invalid limit, 503 when unavailable, 500 sanitized."""
    app = create_app(history_db_path=tmp_path / "api_empty.db")
    with TestClient(app) as client:
        s_resp = client.get("/api/v1/analytics/summary")
        assert s_resp.status_code == 200
        assert s_resp.json()["total_tickets"] == 0

        t_resp = client.get("/api/v1/analytics/tickets")
        assert t_resp.status_code == 200
        assert t_resp.json() == {"count": 0, "tickets": []}

        assert client.get("/api/v1/analytics/tickets?limit=0").status_code == 422
        assert client.get("/api/v1/analytics/tickets?limit=9999").status_code == 422
        assert client.get("/api/v1/analytics/tickets?order=invalid").status_code == 422

        # Simulate unavailable store -> 503
        app.state.history_store = None
        r503_s = client.get("/api/v1/analytics/summary")
        r503_t = client.get("/api/v1/analytics/tickets")
        assert r503_s.status_code == 503
        assert r503_t.status_code == 503
        assert "ticket_history.db" not in r503_s.text

    # Sanitized 500 on unexpected error
    mock_svc = MagicMock()
    mock_svc.get_summary.side_effect = RuntimeError(r"D:\secret\db_crash")
    app_err = create_app(history_db_path=tmp_path / "err.db")
    app_err.dependency_overrides[get_analytics_service] = lambda: mock_svc
    with TestClient(app_err, raise_server_exceptions=False) as c_err:
        r500 = c_err.get("/api/v1/analytics/summary")
        assert r500.status_code == 500
        assert r500.json() == {"error": "internal_server_error", "detail": "An unexpected error occurred."}
        assert "db_crash" not in r500.text


def test_05_end_to_end_ticket_process_persists_to_sqlite_without_pii(tmp_path: Path) -> None:
    """Submitting tickets via /api/v1/tickets/process persists PII-free outcomes reflected in analytics API."""
    db_path = tmp_path / "e2e_history.db"
    raw_subject = "SENSITIVE_SUBJECT_Alice_Smith"
    raw_desc = "Customer alice.smith@example.com was charged twice for subscription renewal."

    app = create_app(history_db_path=db_path)
    with TestClient(app) as client:
        p1 = client.post(
            "/api/v1/tickets/process",
            headers={"X-Request-ID": "e2e-corr-1"},
            json={"ticket_id": "TKT-901", "subject": raw_subject, "description": raw_desc},
        )
        assert p1.status_code == 200

        p2 = client.post(
            "/api/v1/tickets/process",
            headers={"X-Request-ID": "e2e-corr-2"},
            json={"subject": "Password reset", "description": "How long does a password reset link remain valid?"},
        )
        assert p2.status_code == 200

        summary = client.get("/api/v1/analytics/summary").json()
        assert summary["total_tickets"] == 2
        assert summary["escalation_count"] >= 1

        tickets = client.get("/api/v1/analytics/tickets?limit=10").json()
        assert tickets["count"] == 2
        assert [t["correlation_id"] for t in tickets["tickets"]] == ["e2e-corr-2", "e2e-corr-1"]
        assert tickets["tickets"][1]["ticket_id"] == "TKT-901"

    # Inspect raw SQLite file directly to confirm PII & raw text are completely absent
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute("SELECT * FROM ticket_outcomes").fetchall()
        assert len(rows) == 2
        dumped = str(rows)
        assert "SENSITIVE_SUBJECT" not in dumped
        assert "Alice_Smith" not in dumped
        assert "alice.smith@example.com" not in dumped
        assert raw_desc not in dumped
    finally:
        conn.close()


def test_06_storage_failure_does_not_break_ticket_processing(tmp_path: Path) -> None:
    """If SQLite insert fails during /api/v1/tickets/process, ticket processing still returns 200."""
    app = create_app(history_db_path=tmp_path / "fail_insert.db")
    with TestClient(app) as client:
        app.state.history_store.close()  # Force insert_outcome to fail safely
        resp = client.post(
            "/api/v1/tickets/process",
            json={"description": "How long does a password reset link remain valid?"},
        )
        assert resp.status_code == 200
        assert resp.json()["resolution"]["status"] == "ANSWERED"


def test_07_history_store_idempotent_correlation_id_and_test_isolation(tmp_path: Path) -> None:
    """Duplicate correlation_id is ignored, distinct IDs insert separately, and default DB is isolated."""
    import src.api.services.history_store as hs_mod

    assert hs_mod.DEFAULT_HISTORY_DB_PATH.parent == tmp_path

    store = TicketHistoryStore(db_path=tmp_path / "idempotent.db")
    store.initialize()
    try:
        assert store.insert_outcome(_sample_outcome(corr_id="dup-corr-1", ticket_id="T-1")) is True
        assert store.insert_outcome(_sample_outcome(corr_id="dup-corr-1", ticket_id="T-1")) is True
        assert store.insert_outcome(_sample_outcome(corr_id="uniq-corr-2", ticket_id="T-2")) is True

        # Missing correlation_id safely generates a unique ID
        no_corr = _sample_outcome(corr_id="", ticket_id="T-3")
        assert store.insert_outcome(no_corr) is True

        summary = store.get_summary()
        assert summary["total_tickets"] == 3
        recent = store.get_recent_tickets(limit=10)
        assert len(recent) == 3
    finally:
        store.close()


def test_08_analytics_summary_canonical_zero_counts_and_general_routing(tmp_path: Path) -> None:
    """Empty/partial DB returns all canonical zero-count categories and General routes to Customer Support."""
    app = create_app(history_db_path=tmp_path / "canonical.db")
    with TestClient(app) as client:
        empty = client.get("/api/v1/analytics/summary").json()
        assert list(empty["intent_counts"].keys()) == ["Billing", "Technical", "Account", "Service", "General"]
        assert list(empty["sentiment_counts"].keys()) == ["Positive", "Neutral", "Negative"]
        assert list(empty["priority_counts"].keys()) == ["Low", "Medium", "High", "Critical"]
        assert list(empty["operational_priority_counts"].keys()) == ["Low", "Medium", "High", "Critical"]
        assert list(empty["routing_team_counts"].keys()) == [
            "Finance",
            "Technical Support",
            "Account Support",
            "Service Operations",
            "Customer Support",
        ]
        assert empty["intent_counts"]["General"] == 0
        assert empty["sentiment_counts"]["Positive"] == 0

        # General product-info query routes to Customer Support through live API
        proc = client.post(
            "/api/v1/tickets/process",
            json={
                "subject": "Product recommendation",
                "description": "Which product is best for my small business requirements?",
            },
            headers={"X-Correlation-ID": "gen-route-1"},
        )
        assert proc.status_code == 200
        assert proc.json()["decision"]["routing_team"] == "Customer Support"

        after = client.get("/api/v1/analytics/summary").json()
        assert after["total_tickets"] == 1
        assert after["routing_team_counts"]["Customer Support"] == 1
        assert after["routing_team_counts"]["Finance"] == 0
        assert after["intent_counts"]["General"] == 1
        assert after["intent_counts"]["Billing"] == 0


def test_09_escalation_reason_type_api_consistency_and_legacy_db_migration(tmp_path: Path) -> None:
    """Task 4.4H: /decision, /tickets/process, /analytics, and legacy SQLite migration stay consistent."""
    legacy_db = tmp_path / "legacy_history.db"
    conn = sqlite3.connect(str(legacy_db))
    conn.execute(
        """
        CREATE TABLE ticket_outcomes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            correlation_id TEXT NOT NULL,
            ticket_id TEXT,
            timestamp_utc TEXT NOT NULL,
            intent_label TEXT NOT NULL,
            sentiment_label TEXT NOT NULL,
            priority_label TEXT NOT NULL,
            operational_priority TEXT NOT NULL,
            routing_team TEXT NOT NULL,
            escalation_required INTEGER NOT NULL,
            escalation_level TEXT NOT NULL,
            needs_review INTEGER NOT NULL,
            rag_status TEXT NOT NULL,
            citation_document_ids TEXT NOT NULL,
            processing_latency_ms REAL NOT NULL
        );
        """
    )
    # Seed legacy rows without escalation_reason_type column
    conn.execute(
        """
        INSERT INTO ticket_outcomes (
            correlation_id, ticket_id, timestamp_utc, intent_label, sentiment_label, priority_label,
            operational_priority, routing_team, escalation_required, escalation_level, needs_review,
            rag_status, citation_document_ids, processing_latency_ms
        ) VALUES ('leg-biz', 'T-1', '2026-12-06T00:00:00Z', 'Billing', 'Negative', 'High', 'High', 'Finance', 1, 'Human Review', 0, 'ANSWERED', '[]', 2.0)
        """
    )
    conn.execute(
        """
        INSERT INTO ticket_outcomes (
            correlation_id, ticket_id, timestamp_utc, intent_label, sentiment_label, priority_label,
            operational_priority, routing_team, escalation_required, escalation_level, needs_review,
            rag_status, citation_document_ids, processing_latency_ms
        ) VALUES ('leg-ml', 'T-2', '2026-12-06T00:00:00Z', 'Account', 'Neutral', 'Medium', 'Medium', 'Account Support', 0, 'Human Review', 1, 'ABSTAINED', '[]', 2.0)
        """
    )
    conn.commit()
    conn.close()

    app = create_app(history_db_path=legacy_db)
    with TestClient(app) as client:
        # Legacy rows remain preserved and get derived escalation_reason_type
        hist = client.get("/api/v1/analytics/tickets?limit=10").json()["tickets"]
        by_id = {t["correlation_id"]: t for t in hist}
        assert by_id["leg-biz"]["escalation_reason_type"] == "BUSINESS_ESCALATION"
        assert by_id["leg-ml"]["escalation_reason_type"] == "ML_CONFIDENCE_REVIEW"

        # /decision and /tickets/process agree on escalation semantics
        payload = {
            "subject": "Double charge",
            "description": "I was charged twice for my subscription and nobody has responded for three days.",
        }
        dec_resp = client.post("/api/v1/decision", json=payload)
        proc_resp = client.post("/api/v1/tickets/process", json=payload)
        assert dec_resp.status_code == 200 and proc_resp.status_code == 200
        d1 = dec_resp.json()
        d2 = proc_resp.json()["decision"]
        for field in ("escalation_required", "escalation_level", "needs_review", "escalation_reason_type"):
            assert d1[field] == d2[field]
        assert d1["escalation_reason_type"] == "BUSINESS_ESCALATION"

        summary = client.get("/api/v1/analytics/summary").json()
        assert summary["business_escalation_count"] == 2
        assert summary["ml_confidence_review_count"] == 1
        assert summary["escalation_reason_counts"] == {
            "BUSINESS_ESCALATION": 2,
            "ML_CONFIDENCE_REVIEW": 1,
            "NONE": 0,
        }
